"""Exploratory final operating points on the completed compact HG005 pilot; export results.json only."""
import argparse
import hashlib
import itertools
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pysam
from compact45 import BEGIN, CHROM, END, FILTER, STRATA, differences, digest, evaluation_view, intersect, intervals, run, save, split_counts
from indel_errors45 import collect, existing, small_indels

MODES = ('lowpass', 'wes', 'hybrid', 'wgs')
PAIR_ORDER = (('before', 'after'), ('after', 'before'))


def same(actual, expected, label):
    if actual != expected:
        raise ValueError(f'{label} differs from the paired reference')


def artifact(path):
    return {'vcf_sha256': digest(path), 'index_sha256': digest(Path(str(path)+'.tbi'))}


def receipt(path):
    return json.loads(Path(str(path)+'.filter.json').read_text())


def verify_receipt(path, source_hash, model_hash, count):
    info = receipt(path)
    same(info['success'], True, 'receipt status')
    same(info['genotype_quality_phase_preserved'], True, 'field audit')
    same(info['source_sha256'], source_hash, 'filter input')
    same(info['model_sha256'], model_hash, 'filter weights')
    same(info['counts']['records'], count, 'record count')
    files = artifact(path)
    same(info['output_sha256'], files['vcf_sha256'], 'persisted VCF')
    return files, info


def verify_scoped(output, corrected, trained, capture):
    # Independent of regions45: use a sorted interval sweep and compare every complete VCF row.
    spans = intervals(capture)
    cursor = total = inside = 0
    with pysam.VariantFile(corrected) as base, pysam.VariantFile(trained) as refined, pysam.VariantFile(output) as candidate:
        for b,t,r in itertools.zip_longest(base,refined,candidate):
            if b is None or t is None or r is None or r.contig != CHROM or not BEGIN <= r.start < END:
                raise ValueError('Different scoped reference rows or coordinates outside pilot window')
            while cursor < len(spans) and spans[cursor][1] <= r.start:
                cursor += 1
            apply_refinement = cursor < len(spans) and spans[cursor][0] <= r.start
            expected = t if apply_refinement else b
            same(str(r), str(expected), 'serialized scoped GT/phase, alleles, FILTER, V44P or evidence')
            total += 1
            inside += int(apply_refinement)
    return {'rows':total, 'inside_capture':inside, 'outside_capture':total-inside}


def verify_sdf(rtg, sdf, expected, directory):
    # Bind the actual RTG reference to the previously hashed pilot window.
    with (directory/'sdf.log').open('w') as log:
        cmd = list(map(str, rtg+['sdf2fasta','-i',sdf,'-o','-','--names','--no-gzip',
                                '--line-length','100000',CHROM]))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log)
        with proc.stdout:
            h = hashlib.sha256()
            offset = headers = consumed = 0
            for line in proc.stdout:
                if line.startswith(b'>'):
                    headers += 1
                    continue
                seq = line.strip()
                a,b = max(0,BEGIN-offset), min(len(seq),END-offset)
                if a < b:
                    h.update(seq[a:b].upper())
                    consumed += b-a
                offset += len(seq)
        if proc.wait():
            raise RuntimeError(f'RTG sdf2fasta failed; see {directory}/sdf.log')
    same((headers,consumed,h.hexdigest()), (1,END-BEGIN,expected), 'RTG reference window')


def metrics(directory, expected=None):
    rows = split_counts(directory)
    if expected is not None:
        same(rows, expected, 'pilot RTG split counts')
    _, bins = collect(directory, rows)
    return dict(rows, SHORT_INDEL_1_50=small_indels(bins))


def paired_run(a, work, info, mode, target, digests):
    old = work/mode
    src = old/'sensitivity.vcf.gz'
    source_hash = digest(src)
    same(source_hash, info['sensitivity_sha256'], 'pilot sensitivity input')
    count = info['raw']['records']
    scoped = mode in ('wes','hybrid')
    model = a.model if mode == 'lowpass' else a.trained_model
    refs = {}
    for m in ('before', 'corrected', 'corrected_trained'):
        path = old/(m+'-0.vcf.gz')
        refs[m] = verify_receipt(path,source_hash,digests['trained' if m == 'corrected_trained' else 'base'],count)
    original_invariant = refs['before'][1]['invariant_sha256']
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               BLIS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    paths, proofs = {}, {}
    runs = {'before':[], 'after':[]}
    scope_check = None
    for pair, order in enumerate(PAIR_ORDER, 1):
        for label in order:
            out = target/f'{label}-{pair}.vcf.gz'
            before = label == 'before'
            weights = a.model if before else model
            script = a.baseline_filter/'apply44.py' if before else a.filter_dir/'fast45.py'
            cmd = [sys.executable,script,'--source',src,'--output',out,'--model',weights]
            if scoped and not before:
                cmd += ['--indel-regions',a.capture]
            timing = run(cmd, target/f'{label}-{pair}.log',env)
            files, result = verify_receipt(out,source_hash,digests['base' if before or mode=='lowpass' else 'trained'],count)
            same(result['invariant_sha256'], original_invariant, 'source genotype/evidence/phase digest')
            if before or not scoped:
                other = 'before' if before else ('corrected' if mode=='lowpass' else 'corrected_trained')
                same(files, refs[other][0], 'VCF/index of '+other)
            else:
                same(result['indel_regions']['sha256'],digests['capture'],'capture BED')
                same(result['indel_regions']['rule'],'original_VCF_POS_minus_one_in_BED_0based_half_open','capture membership')
                if pair == 1:
                    scope_check = verify_scoped(out,old/'corrected-0.vcf.gz',old/'corrected_trained-0.vcf.gz',a.capture)
                    same(scope_check['rows'],count,'scoped row count')
            if label in proofs:
                same(files,proofs[label],'replicate VCF and index')
            else:
                proofs[label] = files
                paths[label] = out
            timing.update(internal_wall_seconds=result['wall_seconds'],internal_cpu_seconds=result['cpu_seconds'])
            save(target/f'{label}-{pair}.timing.json',dict(timing,**files,invariant_sha256=original_invariant))
            runs[label].append(timing)
    medians = {m:{k:statistics.median(r[k] for r in rows) for k in rows[0]} for m,rows in runs.items()}
    ratios = [b['wall_seconds']/c['wall_seconds'] for b,c in zip(runs['before'],runs['after'])]
    measurement = dict(runs=runs,medians=medians,pair_order=PAIR_ORDER,before_over_after_wall=ratios,
                       median_paired_speedup=statistics.median(ratios))
    return paths,dict(invariant_sha256=original_invariant,artifacts=proofs,scoped_rows=scope_check,
                      source_sha256=source_hash,filter_timing=measurement)


def score_mode(a, rtg, pilot, work, mode, target, paths):
    info = pilot['modes'][mode]
    quality = {}
    query_hashes = {}
    for arm, path in paths.items():
        query = target/(arm+'-pass.vcf.gz')
        query_hashes[arm] = key = evaluation_view(path, query)
        if arm == 'before':
            same(key,info['pass_gt_sha256']['before'],'baseline PASS genotypes')
        elif mode in ('wgs','lowpass'):
            same(key,info['pass_gt_sha256']['corrected' if mode=='lowpass' else 'corrected_trained'],
                 'unscoped PASS genotypes')
        matches = [m for m,h in info['pass_gt_sha256'].items() if h == key]
        quality[arm] = {}
        for mask in STRATA[mode]:
            if matches:
                method = matches[0]
                dest = existing(work/mode,info,method,mask)
                result = metrics(dest, info['evaluation'][method][mask])
            else:
                dest = target/f'{arm}-{mask}'
                cmd = rtg+['vcfeval','--baseline',work/'truth.vcf.gz','--calls',query,'--template',a.sdf,
                           '--evaluation-regions',work/(mask+'.bed'),'--no-roc','--output-mode','split',
                           '--threads','1','--output',dest]
                run(cmd,target/f'{arm}-{mask}.log')
                result = metrics(dest)
            quality[arm][mask] = {'metrics':result, 'rtg':('exact_query_reuse:'+matches[0] if matches else 'new')}
    deltas = {}
    for mask in STRATA[mode]:
        b,c = quality['before'][mask]['metrics'],quality['after'][mask]['metrics']
        d = differences(b,c)
        short = 'SHORT_INDEL_1_50'
        d[short] = {k:(c[short][k]-b[short][k] if c[short][k] is not None and b[short][k] is not None else None)
                    for k in ('truth_tp','query_tp','fp','fn','f1')}
        deltas[mask] = d
    return dict(evaluation=quality,deltas_vs_before=deltas,pass_gt_sha256=query_hashes)


def pin(cpu):
    available = os.sched_getaffinity(0)
    chosen = min(available) if cpu is None else cpu
    if chosen not in available:
        raise ValueError(f'CPU {chosen} unavailable; allowed CPUs {sorted(available)}')
    os.sched_setaffinity(0,{chosen})
    same(os.sched_getaffinity(0),{chosen},'process affinity')
    return chosen


def main(a):
    cpu = pin(a.cpu)
    result = a.pilot/'results.json'
    pilot = json.loads(result.read_text())
    same(pilot['protocol'],'paired-hg005-chr20-10mb-v1','pilot protocol')
    same(set(pilot['modes']),set(MODES),'completed HG005 assays')
    same(pilot['filter_backend'],'numpy','primary tree backend')
    work = a.pilot/'work'
    digests = {'base':digest(a.model),'trained':digest(a.trained_model),'capture':digest(a.capture)}
    same(digests['base'],pilot['model_sha256'],'base model'); same(digests['trained'],pilot['trained_sha256'],'trained model')
    for name,h in pilot['scripts_sha256']['before'].items():
        same(digest(a.baseline_filter/name),h,'frozen '+name)
    for mask, values in pilot['masks'].items():
        same(digest(work/(mask+'.bed')),values['sha256'],mask+' evaluation mask')
    same(intersect(intervals(a.capture),intervals(work/'all.bed')),intervals(work/'capture.bed'),'confident capture targets')
    same(digest(work/'truth.vcf.gz'),pilot['truth']['pass_gt_sha256'],'benchmark truth')
    a.out.mkdir(parents=True,exist_ok=True)
    directory = a.out/'work'
    directory.mkdir()
    rtg = [a.java,'-Xmx'+a.java_memory,'-jar',a.rtg_jar] if a.rtg_jar else [a.rtg]
    run(rtg+['version'],directory/'rtg-version.txt')
    same((directory/'rtg-version.txt').read_text().splitlines()[0],pilot['runtime']['rtg_version'],'RTG version')
    verify_sdf(rtg,a.sdf,pilot['reference_window_sha256'],directory)
    report = {'protocol':'exploratory-operating45-v1','input_pilot_sha256':digest(result),'cpu_affinity':[cpu],
              'timing_scope':'Filter CLI wall and child CPU seconds, including startup, BED load and index. Two pairs.',
              'method':'Lowpass corrected v44, WGS trained indel, WES and hybrid trained indel only at original capture anchors.',
              'selection':'Operating points selected after original HG005 pilot. This reuses that sample and interval.',
              'digests':digests,'scripts_sha256':{p.name:digest(p) for p in sorted(a.filter_dir.glob('*.py'))},
              'harness_sha256':digest(Path(__file__)),'modes':{}}
    for mode in MODES:
        target = directory/mode
        target.mkdir()
        paths,outcome = paired_run(a,work,pilot['modes'][mode],mode,target,digests)
        outcome.update(score_mode(a,rtg,pilot,work,mode,target,paths))
        report['modes'][mode] = outcome
        save(a.out/'partial.json',report)
        print(f'Completed {mode}',flush=True)
    save(a.out/'results.json',report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['pilot','baseline-filter','capture','sdf','out']:
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--filter-dir',type=Path,default=FILTER)
    p.add_argument('--model',type=Path,default=FILTER/'model44.json')
    p.add_argument('--trained-model',type=Path,default=FILTER/'model45_indel.json')
    p.add_argument('--cpu',type=int)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--rtg',default='rtg')
    g.add_argument('--rtg-jar',type=Path)
    p.add_argument('--java',default='java')
    p.add_argument('--java-memory',default='2g')
    main(p.parse_args())
