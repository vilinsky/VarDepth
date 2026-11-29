"""Score the prespecified HG002 pilot on matched GIAB masks, one callset per run."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import pysam

import compact45
from targeted45 import read_counts

CHROM = 'chr22'
START, STOP = 20_000_000, 21_000_000
PADDING = 0  # Use the common output interval, even when callers receive more input context.
MASKS = {'wgs': ('all',), 'lowpass': ('all',), 'wes': ('all', 'capture'),
         'hybrid': ('all', 'capture', 'outside')}


def project(source, dst, reference, accepted_samples, start, stop):
    """Preserve called-allele dosage and context. Method-specific aliases are explicit."""
    counts = {'input_records': 0, 'pass_nonref': 0, 'SNP': 0, 'INDEL': 0, 'OTHER': 0}
    with pysam.VariantFile(source) as vc, pysam.FastaFile(reference) as fa:
        samples = list(vc.header.samples)
        if len(samples) != 1 or samples[0] not in accepted_samples:
            raise ValueError(f'Unexpected sample in {source.name}: {samples}')
        header = pysam.VariantHeader()
        header.contigs.add(CHROM, length=fa.get_reference_length(CHROM))
        header.formats.add('GT', 1, 'String', 'Diploid genotype')
        header.add_sample('HG002')
        with pysam.VariantFile(dst, 'wz', header=header) as output:
            for rec in vc.fetch(CHROM, start-PADDING, stop+PADDING):
                if rec.start < start-PADDING or rec.start >= stop+PADDING:
                    continue
                if rec.contig != CHROM:
                    raise ValueError('Unexpected contig in regional fetch')
                counts['input_records'] += 1
                if set(rec.filter).difference({'PASS', '.'}):
                    continue
                call = rec.samples[0]
                gt = call.get('GT')
                if not gt or len(gt) != 2 or None in gt or not any(gt):
                    continue
                if fa.fetch(CHROM,rec.start,rec.start+len(rec.ref)).upper() != rec.ref.upper():
                    raise ValueError(f'VCF disagrees with {reference.name} in benchmark region')
                alleles = [0] + sorted(set(gt) - {0})
                row = output.new_record(contig=CHROM, start=rec.start,
                                        alleles=tuple(rec.alleles[i] for i in alleles))
                row.filter.add('PASS')
                row.samples[0]['GT'] = tuple(alleles.index(i) for i in gt)
                row.samples[0].phased = call.phased
                output.write(row)
                counts[compact45.call_class(row)] += 1
                counts['pass_nonref'] += 1
    pysam.tabix_index(str(dst), preset='vcf')
    return {'counts': counts,'sample_in_file': samples[0],'projected_sha256': compact45.digest(dst)}


def evaluate(args):
    panel_snps_only = args.method == 'quilt2'
    if args.snp_only and not panel_snps_only:
        raise ValueError('The SNP-only declaration is reserved for the panel comparator')
    final = args.out / (args.assay+'-'+args.method+'.json')
    args.out.mkdir(parents=True,exist_ok=True)
    if final.exists():
        raise FileExistsError(final)
    start, stop = args.bounds
    if not 0 <= start < stop:
        raise ValueError('Invalid BED-style benchmark coordinates')
    compact45.CHROM, compact45.BEGIN, compact45.END = CHROM, start, stop
    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
        work = Path(scratch)
        masks = compact45.make_masks(args,work)
        truth, query = work/'truth.vcf.gz', work/'query.vcf.gz'
        q = project(args.calls,query,args.reference,{'HG002','NA24385',*args.query_alias},start,stop)
        b = project(args.truth,truth,args.reference,{'HG002','NA24385'},start,stop)
        if not b['counts']['pass_nonref']:
            raise ValueError('No evaluable GIAB truth in benchmark interval')
        if panel_snps_only and (q['counts']['INDEL'] or q['counts']['OTHER']):
            raise ValueError('Declared SNP-only panel contains other PASS genotypes')
        rtg = ['java','-Xmx1600m','-jar',str(args.rtg_jar)]
        version = subprocess.check_output(rtg+['version'], text=True).splitlines()[0]
        metrics = {}
        for mask in MASKS[args.assay]:
            match = work / ('rtg-'+mask)
            compact45.run(rtg+['vcfeval','-b',truth,'-c',query,'-t',args.sdf,
                               '--evaluation-regions',work/(mask+'.bed'),'--threads','2',
                               '--no-roc','--output-mode','split','-o',match], work/'rtg.log')
            result = read_counts(match)
            if panel_snps_only:
                result = {'classes':{'SNP':result['classes']['SNP']}, 'short_indels_1_50':None,
                          'reason':'QUILT2 reference preparation retained biallelic SNPs from the common SNP and indel panel'}
            metrics[mask] = result
        record = {'assay':args.assay,'method':args.method,'sample':'HG002', 'region_bed0':[CHROM,start,stop],
                  'evaluation_context_bp':PADDING,'rtg':version,'rtg_jar_sha256':compact45.digest(args.rtg_jar),
                  'reference_sha256':compact45.digest(args.reference),'input_sha256':compact45.digest(args.calls),
                  'truth_input_sha256':compact45.digest(args.truth),'masks':masks,'query':q,'truth':b,
                  'matched':metrics,'script_sha256':compact45.digest(Path(__file__))}
        compact45.save(final,record)
    print(f'Completed {args.assay} {args.method}',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('calls','truth','reference','sdf','rtg-jar','confident','capture','outside','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--method',choices=['v45','v46','v46r','quilt2','deepvariant','deepvariant_wes_preset','v44'],required=True)
    p.add_argument('--assay',choices=MASKS,required=True)
    p.add_argument('--query-alias',action='append',default=[],help='Verified single-sample name for a public callset')
    p.add_argument('--bounds',type=int,nargs=2,default=(START,STOP),metavar=('START','STOP'),help='Prespecified zero-based, half-open chr22 interval')
    p.add_argument('--snp-only',action='store_true',help='Optional explicit declaration for QUILT2, which always reports SNPs only')
    evaluate(p.parse_args())
