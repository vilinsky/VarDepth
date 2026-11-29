"""Compare assembly implementations on the same synthetic and public HG002 observations.

From the candidate repository, run
    python benchmark/assembly45.py --baseline ../vardepth-baseline --data ../mixed_depth --out timings.json

The recorded baseline is commit 96b56f8ef197. Both implementations use the
candidate Python projection adapter and its C++17 kernel, built in a temporary
directory. Python, NumPy, pysam, and a C++17 compiler are required.
"""
import argparse
import collections
import contextlib
import hashlib
import importlib.util
import json
import platform
import random
import shutil
import statistics
import sys
import tempfile
import time
import unittest
from pathlib import Path

import pysam

REPO = Path(__file__).resolve().parents[1]
NATIVE = Path('caller/native/caller')
BAMS = {'WGS': 'HG002.wgs.bam', 'WES': 'HG002.wes.bam',
        'lowcov': 'HG002.p0.05.seed17.low.bam', 'hybrid': 'HG002.p0.05.seed17.merged.bam'}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_projection(tmp, new):
    # Keep the Linux release cache immutable. Use both implementations with the same native alignment kernel.
    for filename in ['project.cpp', 'projection.py', 'native_build.py']:
        shutil.copyfile(new / filename, tmp / filename)
    shutil.copyfile(new / 'base/alignment_queries.py', tmp / 'alignment_queries.py')
    sys.path.insert(0, str(tmp))


def install_linux_projection(tmp, caller):
    """Load the distributed native modules and let the product manage a private C++ kernel cache."""
    import importlib
    import sysconfig
    if sys.platform != 'linux' or platform.machine() != 'x86_64' or sys.version_info[:2] != (3, 12):
        raise ValueError('The shipped extensions require Linux x86_64 and CPython 3.12')
    suffix = sysconfig.get_config_var('EXT_SUFFIX')
    names = ['proposals', 'baseline_proposals', 'projection', 'pysam_observations', 'base/alignment_queries']
    files = [Path(name+suffix) for name in names]
    files += [Path(name) for name in ('assembly.py','native_build.py','project.cpp','build/libproject.so','build/project.sha256')]
    files += [p.relative_to(caller) for p in caller.glob('*.hpp')]
    for relative in files:
        dest = tmp/relative
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(caller/relative, dest)
    sys.path[:0] = [str(tmp), str(tmp/'base')]
    modules = {Path(name).name: importlib.import_module(Path(name).name) for name in names}
    assembly = importlib.import_module('assembly')
    if modules['proposals'].assemble_propose is not assembly.propose:
        raise ValueError('The compiled proposals module did not load this assembly implementation')
    hashes = {}
    for relative in files[:len(names)]:
        binary = Path(modules[relative.name.split('.')[0]].__file__).resolve()
        if binary != tmp/relative or sha(binary) != sha(caller/relative):
            raise ValueError(f'Unexpected extension for {relative}')
        hashes[str(relative)] = sha(binary)
    if sha(Path(assembly.__file__)) != sha(caller/'assembly.py'):
        raise ValueError('The imported assembly source differs from the selected caller')
    return assembly, modules, hashes


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def random_fixture(seed):
    rng = random.Random(seed)
    ref = ''.join(rng.choices('ACGT', k=40)) if seed % 3 else 'ACGT' * 10
    observations = []
    for i in range(rng.randint(0, 35)):
        left = rng.randint(0, 20)
        right = rng.randint(left + 7, 40)
        seq = ref[left:right]
        position = rng.randint(3, len(seq) - 4)
        action = rng.randrange(4)
        if action == 0:
            seq = seq[:position] + rng.choice('ACGT') + seq[position + 1:]
        elif action == 1:
            seq = seq[:position] + rng.choice(['A', 'AT', 'GGG']) + seq[position:]
        elif action == 2:
            seq = seq[:position] + seq[position + 1:]
        key = (str(rng.randrange(2)), str(rng.randrange(2)), 'read' + str(i // 2))
        observations.append((key, left, right, seq))
        if i % 3 == 0:  # Same sequence, independent physical molecule.
            observations.append((('sample', 'lib', str(i)), left, right, seq))
        if i % 5 == 0:  # Duplicate mates must not inflate support.
            observations.append(observations[-1])
    templates = [ref, ref] if seed % 2 else [ref, ref[:18] + 'AA' + ref[18:]]
    return ref, templates, observations


def scaling_fixture(molecules):
    ref = 'ACGTCAGTGCTAGCATGCTAGTCAGTACGATCGTACGTAGCTAGCTAGC'
    obs = []
    for j, (left, right, pos) in enumerate([(2, 25, 10), (14, 40, 27), (5, 35, 20)]):
        for ins in ['AA', 'GG', 'TT']:
            seq = ref[left:pos] + ins + ref[pos:right]
            obs.extend(((j, ins, i), left, right, seq) for i in range(molecules))
    return ref, [ref], obs, lambda s: True


def differential_checks(before, after, candidate):
    for seed in range(220):
        ref, templates, obs = random_fixture(seed)
        valid = lambda sequence: len(sequence) <= len(ref) + 8 and sequence[:2] == ref[:2]
        options = dict(maximum=[1, 2, 8, 36][seed % 4], rounds=[0, 1, 2][seed % 3],
                       beam=[0, 2, 8, 48][seed % 4])
        if before.assemble(ref, templates, obs, valid, **options) != after.assemble(ref, templates, obs, valid, **options):
            raise ValueError(f'Assembly differential mismatch for random seed {seed}')

    ref = 'ACGTCAGTGCTAGCATGCTAGTCAGTACGATCGTACG'
    alt = ref[:10] + 'AA' + ref[10:]
    obs = [('mate', 0, len(ref), alt), ('mate', 2, 22, alt[2:24]),
           ('different', 2, 22, alt[2:24]), ('other', 14, 34, ref[14:34])]
    if before.assemble(ref, [ref], obs, lambda s: True) != after.assemble(ref, [ref], obs, lambda s: True):
        raise ValueError('Assembly differential mismatch for overlapping mates')
    sys.modules['assembly'] = after
    tests = load('caller_tests', candidate / 'tests/test_assembly.py')
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(tests))
    if not result.wasSuccessful():
        raise ValueError('Shipped candidate assembly tests failed')


def compare(functions, calls, loops, pairs):
    def batch(fn):
        for _ in range(loops):
            for args in calls:
                fn(*args)
    expected = [functions[0](*args) for args in calls]
    if any(functions[1](*args) != result for args, result in zip(calls, expected)):
        raise ValueError("Ordered alleles or assembly statistics differ")
    timings = [[], []]
    for pair in range(pairs):
        for i in (range(2) if pair % 2 == 0 else (1, 0)):
            start = time.perf_counter()
            batch(functions[i])
            timings[i].append((time.perf_counter() - start) / loops)
    medians = list(map(statistics.median, timings))
    return dict(inputs=len(calls), exact_outputs_equal=True, loops=loops, paired_repeats=pairs,
                baseline_seconds=timings[0], candidate_seconds=timings[1], baseline_median=medians[0],
                candidate_median=medians[1], speedup=medians[0]/medians[1])


def collect_seeds(bam, ref, start, stop):
    """CIGAR-derived anchors only. The program never opens a truth file."""
    events = collections.defaultdict(set)
    for read in bam.fetch('chr22', start, stop):
        if read.is_unmapped or read.is_secondary or read.is_supplementary or read.is_duplicate or read.is_qcfail:
            continue
        if not 20 <= read.mapping_quality < 255 or not read.query_sequence:
            continue
        q = 0
        p = read.reference_start
        for op, n in read.cigartuples or []:
            if op in (1, 2) and 1 <= n <= 50 and start <= p-1 < stop:
                r = ref.fetch('chr22', p-1, p + (n if op == 2 else 0)).upper()
                alt = r[:1] + (read.query_sequence[q:q+n].upper() if op == 1 else '')
                if not set(r + alt) - set('ACGT'):
                    events[p-1, r, alt].add(read.query_name)
            if op in (0, 1, 4, 7, 8):
                q += n
            if op in (0, 2, 3, 7, 8):
                p += n
    return {key for key, names in events.items() if len(names) >= 2}


def select_anchors(ref, wgs, wes, capture_bed):
    # Fixed 1 Mb interval with separate caps on the inside- and outside-capture seed groups.
    start, stop = 20_000_000, 21_000_000
    candidates = sorted(collect_seeds(wgs, ref, start, stop) | collect_seeds(wes, ref, start, stop))
    capture = []
    for line in capture_bed.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == 'chr22' and int(fields[1]) < stop and int(fields[2]) > start:
            capture.append((int(fields[1]), int(fields[2])))
    groups = {False: [], True: []}
    for candidate in candidates:
        inside = any(a <= candidate[0] < b for a,b in capture)
        groups[inside].append(candidate)
    rows = []
    for group in groups.values():
        take = min(40, len(group))
        for i in range(take):
            p, r, alt = group[i * len(group) // take]
            left, right = p-20, p+len(r)+20
            original = ref.fetch('chr22', left, right).upper()
            alleles = [original]
            for x, ref_allele, alt_allele in candidates:
                if left <= x and x+len(ref_allele) <= right:
                    alt_haplotype = original[:x-left] + alt_allele + original[x-left+len(ref_allele):]
                    if alt_haplotype not in alleles:
                        alleles.append(alt_haplotype)
            rows.append(dict(chrom='chr22', start0=left, end0=right, alleles=alleles[:16], added_alleles=0))
    return rows, {str(key):len(value) for key,value in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True, help='Root of the baseline VarDepth checkout')
    parser.add_argument('--candidate', type=Path, default=REPO, help='Root of the candidate checkout (default: this repository)')
    parser.add_argument('--data', type=Path, required=True,
                        help='Directory with chr22.fa and .fai, idt_capture.grch38.bed and the four indexed HG002 BAMs: '+', '.join(BAMS.values()))
    parser.add_argument('--out', type=Path, required=True, help='New timing receipt (JSON)')
    parser.add_argument('--backend', choices=['portable','linux'], default='portable',
                        help='Use the portable projection setup or the distributed CPython 3.12 Linux extensions')
    parser.add_argument('--smoke', action='store_true', help='Run the same inputs once per stage; use default mode for timings')
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    base = args.baseline.resolve() / NATIVE
    new = args.candidate.resolve() / NATIVE
    data = args.data.resolve()
    if base == new:
        parser.error('The baseline and candidate checkouts must be distinct')
    with tempfile.TemporaryDirectory(prefix='vardepth-assembly-') as tmp, contextlib.ExitStack() as files:
        if args.backend == 'linux':
            after, linux_modules, linux_hashes = install_linux_projection(Path(tmp), new)
        else:
            install_projection(Path(tmp), new)
            after = load('assembly_after', new / 'assembly.py')
        before = load('assembly_before', base / 'assembly.py')
        differential_checks(before, after, new)
        synthetic_loops, kernel_loops = (1, 1) if args.smoke else (5, 10)
        pairs, proposal_pairs = (1, 1) if args.smoke else (7, 5)
        synthetic = {}
        for n in [2, 30, 200]:
            call = scaling_fixture(n)
            synthetic[len(call[2])] = compare((before.assemble, after.assemble), [call], synthetic_loops, pairs)
        reference = files.enter_context(pysam.FastaFile(str(data/'chr22.fa')))
        alignments = {mode: files.enter_context(pysam.AlignmentFile(str(data / filename), 'rb'))
                      for mode, filename in BAMS.items()}
        rows, groups = select_anchors(reference, alignments['WGS'], alignments['WES'], data/'idt_capture.grch38.bed')
        if not rows:
            raise ValueError('No CIGAR-supported HG002 seed contexts in the fixed interval')
        real = {}
        def fetch(start, end):
            return reference.fetch('chr22', start, end).upper()
        for mode, bam in alignments.items():
            groups_rg = {r['ID']:r.get('LB',r['ID']) for r in bam.header.to_dict().get('RG',[])}
            bams = {'HG002': [(bam,groups_rg,'no-RG')]}
            calls = [(row,row,bams,fetch) for row in rows]
            # Capture precisely the kernel arguments produced by the released BAM-to-proposal adapter.
            prepared = []
            original_assemble = before.assemble
            def capture_args(*args, **kwargs):
                prepared.append((*args, kwargs.get('maximum', 36)))
                return original_assemble(*args, **kwargs)
            before.assemble = capture_args
            try:
                full_outputs = [before.propose(*call) for call in calls]
            finally:
                before.assemble = original_assemble
            real[mode] = dict(
                kernel=compare((before.assemble, after.assemble), prepared, kernel_loops, pairs),
                propose=compare((before.propose, after.propose), calls, 1, proposal_pairs),
                observations=sum(len(c[2]) for c in prepared),
                examined=sum(stats.get('examined',0) for row,stats in full_outputs),
                added_alleles=sum(stats['added'] for row,stats in full_outputs))
        result = dict(platform=platform.platform(), python=platform.python_version(), pysam=pysam.__version__,
            component='assembly.assemble and BAM-to-proposal assembly.propose', whole_caller_timed=False, smoke=args.smoke,
            comparison='Before/after same seed catalog, exact returned ordered alleles and all metadata; no truth used',
            interval_bed0=['chr22',20_000_000,21_000_000], reference='GRCh38', sample='HG002', eligible_indels_by_capture=groups,
            sampled_indels=len(rows), seed_contexts_bed0=[[r['start0'], r['end0']] for r in rows], selection='Equally spaced by index, up to 40 in and 40 out of IDT capture, WGS/WES CIGAR support >=2 distinct read names in either library; 20 bp context',
            synthetic=synthetic, real=real, randomized_equivalence_cases=220,
            allele_weights_unchanged=all(sha(base.parent/'model'/name) == sha(new.parent/'model'/name)
                                         for name in ('read-model.pt', 'fusion-model.pt')),
            source_sha={path.name+'_'+label:sha(path) for label,path in [('base',base/'assembly.py'),('new',new/'assembly.py')]},
            input_sha256={name:sha(data/name) for name in [*BAMS.values(),'chr22.fa','idt_capture.grch38.bed']})
        if args.backend == 'linux':
            result['native_dispatch'] = dict(compiled_module_sha256=linux_hashes,
                proposals_imported_candidate=(linux_modules['proposals'].assemble_propose is after.propose),
                loaded_projection_kernel_sha256=sha(Path(linux_modules['projection']._LIB._name)))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x') as receipt:
            json.dump(result, receipt, indent=2)
            receipt.write('\n')
        print(json.dumps({k:[v['kernel']['speedup'],v['propose']['speedup']] for k,v in real.items()}))


if __name__ == '__main__':
    main()
