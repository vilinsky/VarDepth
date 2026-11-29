"""Attribute final false negatives to prefilter versus postfilter RTG matches on the same truth."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import pysam
from compact45 import call_class, digest, evaluation_view, run, save, split_counts

BINS = ('1-5', '6-25', '26-50', '>50')
SCOPES = {'wgs': 'all', 'wes': 'capture', 'hybrid': 'capture'}


def bin_indel(record):
    if call_class(record) != 'INDEL':
        return None
    gt = record.samples[0]['GT']
    size = max(abs(len(record.alleles[i]) - len(record.ref)) for i in gt if i)
    if size <= 5:
        return '1-5'
    if size <= 25:
        return '6-25'
    if size <= 50:
        return '26-50'
    return '>50'


def truth_key(record):
    # Same truth VCF in both runs. Keep genotype dosage and all source alleles.
    return record.chrom, record.start, record.alleles, tuple(sorted(record.samples[0]['GT']))


def collect(directory, expected):
    strata = {size: Counter() for size in BINS}
    truth = {}
    for metric, name in [('truth_tp','tp-baseline'), ('fn','fn'), ('query_tp','tp'), ('fp','fp')]:
        with pysam.VariantFile(directory/f'{name}.vcf.gz') as variants:
            for rec in variants:
                size = bin_indel(rec)
                if size is None:
                    continue
                strata[size][metric] += 1
                if metric in ('truth_tp','fn'):
                    key = truth_key(rec)
                    if key in truth:
                        raise ValueError('An indel truth genotype appears twice in split output; cannot attribute it')
                    truth[key] = (size, metric)
    # Independently tie all per-size counts back to the previous complete RTG report.
    for metric in ('truth_tp','query_tp','fn','fp'):
        if sum(row[metric] for row in strata.values()) != expected['INDEL'][metric]:
            raise ValueError(f'Per-length {metric} totals differ from paired RTG report')
    rows = {size: count_metrics(values) for size,values in strata.items()}
    return truth, rows


def count_metrics(counts):
    row = {k:int(counts.get(k,0)) for k in ('truth_tp','query_tp','fn','fp')}
    query_total = row['query_tp'] + row['fp']
    truth_total = row['truth_tp'] + row['fn']
    p = row['query_tp']/query_total if query_total else None
    r = row['truth_tp']/truth_total if truth_total else None
    f1 = 2*p*r/(p+r) if p is not None and r is not None and p+r else None
    if f1 is None and (query_total or truth_total):
        f1 = 0.
    return dict(**row, query_count=query_total, truth_count=truth_total, precision=p, recall=r, f1=f1)


def small_indels(bins):
    # Aggregate the four denominators before computing precision, recall and F1.
    totals = {k:sum(bins[size][k] for size in BINS[:3]) for k in ('truth_tp','query_tp','fn','fp')}
    return count_metrics(totals)


def transitions(prefilter, final, final_fn):
    if prefilter.keys() != final.keys():
        raise ValueError('Evaluations have different assessed truth genotypes; attribution is not comparable')
    counts = {size:Counter() for size in BINS}
    for key,(size,start) in prefilter.items():
        end_size, end = final[key]
        if size != end_size:
            raise ValueError('Truth genotype changed indel size between assessments')
        counts[size][f'{start}_to_{end}'] += 1
    rows = {s:{name:row[name] for name in ('fn_to_fn','truth_tp_to_fn','fn_to_truth_tp','truth_tp_to_truth_tp')}
            for s,row in counts.items()}
    rows['all_indels'] = {k:sum(row[k] for row in rows.values()) for k in next(iter(rows.values()))}
    if rows['all_indels']['fn_to_fn'] + rows['all_indels']['truth_tp_to_fn'] != final_fn:
        raise ValueError('Final FN count does not close')
    return rows


def existing(directory, mode_metadata, method, mask):
    # compact45 deduplicates evaluation when multiple methods produce identical PASS genotypes.
    target = mode_metadata['pass_gt_sha256'][method]
    for earlier, h in mode_metadata['pass_gt_sha256'].items():
        candidate = directory / f'{earlier}-{mask}'
        if h == target and (candidate/'summary.txt').is_file():
            return candidate
    raise FileNotFoundError(f'Missing original RTG split for {method}, {mask}')


def analyze(args):
    results = args.pilot/'results.json'
    primary = json.loads(results.read_text())
    if primary['protocol'] != 'paired-hg005-chr20-10mb-v1':
        raise ValueError('Expected completed compact45 chr20 benchmark')
    work = args.pilot/'work'
    truth = work/'truth.vcf.gz'
    if digest(truth) != primary['truth']['pass_gt_sha256']:
        raise ValueError('Truth VCF differs from the completed benchmark')
    rtg = [args.java,'-Xmx'+args.java_memory,'-jar',args.rtg_jar] if args.rtg_jar else [args.rtg]
    report = {'pilot_results_sha256':digest(results), 'script_sha256':digest(Path(__file__)),
              'truth_sha256':digest(truth), 'reference_window_sha256':primary['reference_window_sha256'],
              'method':'Diploid RTG vcfeval split. Evaluate emitted sensitive PASS GTs before v44 using the same confidence/capture masks, truth and reference. Match truth-side IDs between RTG runs.',
              'interpretation':'fn_to_fn stayed unmatched in both runs; truth_tp_to_fn matched only before filtering. Removing a neighboring variant can also change a haplotype match. This does not localize an error to assembly or the focal genotype.',
              'length_bin':'Maximum absolute ALT minus REF length in bases over called ALT alleles; each RTG INDEL record enters one bin, including a separate >50 bin. Query and truth TP counts refer to their respective VCF representations.',
              'modes':{}, 'small_indels_all_assays':{}}
    with tempfile.TemporaryDirectory(prefix='.indel-causes-', dir=work) as temp:
        scratch = Path(temp)
        version = scratch/'rtg-version.txt'
        run(rtg+['version'], version)
        if version.read_text().splitlines()[0] != primary['runtime']['rtg_version']:
            raise ValueError('RTG version differs from the paired benchmark')
        for assay, mode in primary['modes'].items():
            directory = work/assay
            final_cache = {}
            by_mask = {}
            for method, per_mask in mode['evaluation'].items():
                for mask, scores in per_mask.items():
                    path = existing(directory,mode,method,mask)
                    if path not in final_cache:
                        final_cache[path] = collect(path,scores)
                    _, bins = final_cache[path]
                    by_mask.setdefault(mask,{})[method] = {'short_indels_1_50':small_indels(bins),
                                                          'by_length':bins,'all_indels':scores['INDEL']}
            report['small_indels_all_assays'][assay] = by_mask
            if assay not in SCOPES:
                continue
            mask = SCOPES[assay]
            sensitive = directory/'sensitivity.vcf.gz'
            bed = work/f'{mask}.bed'
            if digest(sensitive) != mode['sensitivity_sha256'] or digest(bed) != primary['masks'][mask]['sha256']:
                raise ValueError(f'{assay} inputs differ from paired evaluation')
            query = scratch/f'{assay}-query.vcf.gz'
            key = evaluation_view(sensitive,query)
            match = next((m for m,h in mode['pass_gt_sha256'].items() if h == key),None)
            if match is None:
                before_dir = scratch/f'{assay}-candidates'
                run(rtg+['vcfeval','--baseline',truth,'--calls',query,'--template',args.sdf,
                         '--evaluation-regions',bed,'--no-roc','--output-mode','split',
                         '--threads',str(args.threads),'--output',before_dir], scratch/f'{assay}.log')
                totals = split_counts(before_dir)
            else:
                before_dir = existing(directory,mode,match,mask)
                totals = mode['evaluation'][match][mask]
            before, prebins = collect(before_dir,totals)
            assay_report = {'mask':mask, 'mask_sha256':digest(bed),'candidate_pass_gt_sha256':key,
                            'prefilter':{'all_indels':totals['INDEL'],'short_indels_1_50':small_indels(prebins),'by_length':prebins},'final':{}}
            for method, per_mask in mode['evaluation'].items():
                dest = existing(directory,mode,method,mask)
                expected = per_mask[mask]
                after, bins = final_cache[dest]
                cross = transitions(before,after,expected['INDEL']['fn'])
                assay_report['final'][method] = {'all_indels':expected['INDEL'],'by_length':bins,
                                                'truth_transitions':cross}
            report['modes'][assay] = assay_report
    if not report['small_indels_all_assays']:
        raise ValueError('No evaluated modes in the completed pilot')
    if args.output.exists():
        raise FileExistsError(args.output)
    save(args.output,report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pilot','sdf','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--rtg',default='rtg')
    group.add_argument('--rtg-jar',type=Path)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--java',default='java')
    parser.add_argument('--java-memory',default='2g')
    analyze(parser.parse_args())
