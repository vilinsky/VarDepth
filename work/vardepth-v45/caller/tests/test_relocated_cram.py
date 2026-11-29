"""Read the same molecules from BAM and reference-dependent CRAM after moving the FASTA."""
import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pysam

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'postlib'))
from read_features32 import run


class RelocatedCram(unittest.TestCase):
    def test_molecule_features_use_supplied_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rng = random.Random(5901)
            seq = ''.join(rng.choice('ACGT') for _ in range(6000))
            reference = folder / 'source.fa'
            reference.write_text('>chr22\n'+seq+'\n')
            pysam.faidx(str(reference))
            bam = folder / 'reads.bam'
            cram = folder / 'reads.cram'
            header = dict(HD={'VN':'1.6','SO':'coordinate'}, SQ=[{'SN':'chr22','LN':len(seq)}],
                          RG=[{'ID':'library1','SM':'sample','LB':'library1'}])
            position = 3100
            alt = next(b for b in 'ACGT' if b != seq[position])
            with pysam.AlignmentFile(str(bam), 'wb', header=header) as writer:
                for i in range(4000):
                    start = i+250
                    read = pysam.AlignedSegment(writer.header)
                    read.query_name = 'molecule'+str(i)
                    read.reference_id = 0
                    read.reference_start = start
                    read.cigarstring = '100M'
                    read.mapping_quality = 60
                    read.flag = 0
                    has_alt = start <= position < start+100 and i%2 == 0
                    read.query_sequence = (seq[start:position]+alt+seq[position+1:start+100]
                                           if has_alt else seq[start:start+100])
                    read.query_qualities = [36]*100
                    read.set_tag('NM', int(has_alt))
                    read.set_tag('RG', 'library1')
                    writer.write(read)
            with pysam.AlignmentFile(str(bam), 'rb') as reader, pysam.AlignmentFile(
                    str(cram), 'wc', template=reader, reference_filename=str(reference),
                    format_options=[b'embed_ref=0', b'no_ref=0']) as writer:
                for read in reader:
                    writer.write(read)
            for alignment in (bam, cram):
                pysam.index(str(alignment))
            moved = folder / 'moved.fa'
            reference.rename(moved)
            Path(str(reference)+'.fai').rename(str(moved)+'.fai')
            keys = folder / 'keys.json'
            keys.write_text(json.dumps([[position, seq[position], alt]]))
            matrices = []
            # Avoid opportunistic downloads or globally cached references in this regression.
            with patch.dict('os.environ', {'REF_PATH':str(folder/'empty'/'%s'),
                                           'REF_CACHE':str(folder/'cache'/'%s')}):
                for alignment in (bam, cram):
                    out = folder / alignment.suffix[1:]
                    args = SimpleNamespace(chrom='chr22', start=3000, end=3200, keys=str(keys),
                                           bam=str(alignment), reference=str(moved), out=str(out))
                    with contextlib.redirect_stdout(io.StringIO()):
                        run(args)
                    with np.load(out/'read_features.npz') as payload:
                        matrices.append(payload['x'])
            self.assertEqual(matrices[0].shape, (1,40))
            np.testing.assert_array_equal(matrices[0],matrices[1])
            self.assertEqual(round(float(np.expm1(matrices[1][0,0]))), 100)
            self.assertAlmostEqual(float(matrices[1][0,5]), .5)


if __name__ == '__main__':
    unittest.main()
