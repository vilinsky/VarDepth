"""Paired HG005 chr20 filter pilot. Export results.json only (no variant-level data)."""
import argparse
import collections
import gzip
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pysam

CHROM, BEGIN, END = 'chr20', 30_000_000, 40_000_000
FILTER = Path(__file__).resolve().parents[1] / 'filter'
STRATA = {'wgs': ['all'], 'lowpass': ['all'], 'wes': ['all', 'capture'],
          'hybrid': ['all', 'capture', 'outside']}
CLASSES = ('ALL', 'SNP', 'INDEL', 'OTHER')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def intervals(path):
    found = []
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as bed:
        for line in bed:
            row = line.split()
            if not row or row[0] != CHROM:
                continue
            start, end = max(BEGIN, int(row[1])), min(END, int(row[2]))
            if start < end:
                found.append((start, end))
    merged = []
    for start, end in sorted(found):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def intersect(left, right):
    common = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if start < end:
            common.append((start, end))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return common


def make_masks(args, work):
    confident = intervals(args.confident)
    cap, outside = intervals(args.capture), intervals(args.outside)
    if intersect(cap, outside):
        raise ValueError('Capture and outside masks overlap in the pilot region')
    bands = {'all': confident, 'capture': intersect(confident, cap),
             'outside': intersect(confident, outside)}
    masks = {}
    for name, spans in bands.items():
        if not spans:
            raise ValueError(f'No confident bases in {name} in the preselected region')
        p = work / (name + '.bed')
        p.write_text(''.join(f'{CHROM}\t{s}\t{e}\n' for s, e in spans))
        masks[name] = dict(bases=sum(e-s for s, e in spans), sha256=digest(p))
    return masks


def crop(path, out, reference, truth=False, truth_sample=None):
    with pysam.VariantFile(path) as source:
        samples = list(source.header.samples)
        if truth_sample and truth:
            source.subset_samples([truth_sample])
        elif len(samples) != 1:
            raise ValueError(f'Expected a single HG005 sample in {path}; for a multisample truth use --truth-sample')
        if not truth and samples != ['HG005']:
            raise ValueError(f'Expected raw HG005 VCF in {path}, got {samples}')
        if not truth and ('V42OF' in source.header.info or 'V44OF' in source.header.info):
            raise ValueError('Supply raw calls before v42 selection or v44 filtering')
        if CHROM not in source.header.contigs:
            raise ValueError(f'{CHROM} missing from {path}')
        try:
            records = source.fetch(CHROM, BEGIN, END)
        except (ValueError, OSError):
            records = iter(source)
        count = 0
        kinds = collections.Counter()
        with pysam.VariantFile(out, 'wz', header=source.header) as target:
            for r in records:
                if r.contig != CHROM or not BEGIN <= r.start < END:
                    continue
                offset = r.start-BEGIN
                match_bases = min(len(r.ref), END-r.start)
                if reference[offset:offset+match_bases] != r.ref[:match_bases].upper():
                    raise ValueError('VCF REF disagrees with indexed reference in pilot interval')
                count += 1
                gt = r.samples[0].get('GT')
                if not gt or len(gt) != 2 or None in gt:
                    kinds['incomplete_or_non_diploid'] += 1
                elif not any(gt):
                    kinds['homref'] += 1
                else:
                    kinds['complete_nonref'] += 1
                    if len(set(gt) - {0}) < len(r.alleles)-1:
                        kinds['complete_nonref_with_unused_alt'] += 1
                target.write(r)
    if not count:
        raise ValueError(f'No input records in pilot interval in {path}')
    pysam.tabix_index(str(out), preset='vcf')
    return {'records': count, 'genotype_counts': dict(kinds), 'sha256': digest(out)}


def evaluation_view(path, target):
    """PASS complete diploid non-reference GTs. Unused ALTs have no match semantics."""
    with pysam.VariantFile(path) as source:
        name = next(iter(source.header.samples))
        h = pysam.VariantHeader()
        h.contigs.add(CHROM, length=source.header.contigs[CHROM].length)
        h.formats.add('GT', 1, 'String', 'Genotype')
        h.add_sample(name)
        with pysam.VariantFile(target, 'wz', header=h) as out:
            for r in source:
                if set(r.filter) - {'PASS', '.'}:
                    continue
                c = r.samples[name]
                gt = c.get('GT')
                if not gt or len(gt) != 2 or None in gt or not any(gt):
                    continue
                indices = [0] + sorted(set(gt) - {0})
                v = out.new_record(contig=CHROM, start=r.start,
                                   alleles=tuple(r.alleles[i] for i in indices))
                v.filter.add('PASS')
                v.samples[name]['GT'] = tuple(indices.index(i) for i in gt)
                v.samples[name].phased = c.phased
                out.write(v)
    pysam.tabix_index(str(target), preset='vcf')
    return digest(target)


def run(command, log, env=None):
    """External elapsed time includes startup, I/O and index creation for filters."""
    start = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with log.open('w') as output:
        result = subprocess.run([str(x) for x in command], stdout=output,
                                stderr=subprocess.STDOUT, env=env)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    if result.returncode:
        raise RuntimeError(f'Process exited {result.returncode}; see {log}')
    return {'wall_seconds': time.perf_counter()-start,
            'cpu_seconds': (after.ru_utime-before.ru_utime)+(after.ru_stime-before.ru_stime)}


def call_class(record):
    gt = record.samples[0]['GT']
    alleles = [record.ref] + [record.alleles[i] for i in sorted(set(gt)-{0})]
    if len(alleles) == 1 or any(not a or set(a.upper()) - set('ACGT') for a in alleles):
        return 'OTHER'
    while min(map(len, alleles)) > 1 and len({a[-1] for a in alleles}) == 1:
        alleles = [a[:-1] for a in alleles]
    while min(map(len, alleles)) > 1 and len({a[0] for a in alleles}) == 1:
        alleles = [a[1:] for a in alleles]
    if all(len(a) == 1 for a in alleles):
        return 'SNP'
    if all(len(a) != len(alleles[0]) for a in alleles[1:]):
        return 'INDEL'
    return 'OTHER'


def split_counts(directory):
    counts = {k: {} for k in CLASSES}
    for key, name in [('truth_tp', 'tp-baseline'), ('query_tp', 'tp'), ('fp', 'fp'), ('fn', 'fn')]:
        found = collections.Counter()
        with pysam.VariantFile(directory / (name+'.vcf.gz')) as variants:
            for v in variants:
                found['ALL'] += 1
                found[call_class(v)] += 1
        for k in CLASSES:
            counts[k][key] = found[k]
    # --no-roc emits one unthresholded aggregate. Independently verify the four split files.
    rows = [line.split() for line in (directory/'summary.txt').read_text().splitlines()
            if line.split()[:1] == ['None']]
    if len(rows) != 1 or [int(x) for x in rows[0][1:5]] != [
            counts['ALL'][k] for k in ('truth_tp', 'query_tp', 'fp', 'fn')]:
        raise ValueError(f'vcfeval split VCFs disagree with summary in {directory}')
    for row in counts.values():
        tq, tt = row['query_tp'], row['truth_tp']
        called, truth = tq+row['fp'], tt+row['fn']
        p = tq/called if called else None
        r = tt/truth if truth else None
        f = 2*p*r/(p+r) if p and r else (0.0 if called or truth else None)
        row.update(precision=p, recall=r, f1=f)
    return counts


def differences(before, after):
    return {k: {field: (after[k][field]-before[k][field]
                        if after[k][field] is not None and before[k][field] is not None else None)
                for field in ('truth_tp', 'query_tp', 'fp', 'fn', 'f1')} for k in CLASSES}


def filters(args, sensitivity, directory, raw_count):
    configurations = {'before': (args.baseline_filter, args.model),
                      'corrected': (FILTER, args.model)}
    if args.indel_model:
        configurations['corrected_indel'] = (FILTER, args.indel_model)
    if args.trained_model:
        configurations['corrected_trained'] = (FILTER, args.trained_model)
    methods = list(configurations)
    runs = {m: [] for m in methods}
    files = {}
    checksums = {}
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    orders = []
    for i in range(args.repeats):
        # Each complete block of rotations balances each method's position in the run order.
        seq = methods if (i//len(methods))%2 == 0 else list(reversed(methods))
        shift = i%len(seq)
        order = seq[shift:] + seq[:shift]
        orders.append(order)
        for m in order:
            scripts, model = configurations[m]
            out = directory / f'{m}-{i}.vcf.gz'
            script = 'native44.py' if args.native_library else 'apply44.py'
            cmd = [sys.executable, scripts/script, '--source', sensitivity, '--output', out, '--model', model]
            if args.native_library:
                cmd += ['--library', args.native_library]
            timing = run(cmd, directory/f'{m}-{i}.log', env)
            receipt = json.loads(Path(str(out)+'.filter.json').read_text())
            if not receipt['success'] or receipt['counts']['records'] != raw_count:
                raise ValueError('Incomplete filter output')
            output_sha = receipt['output_sha256']
            if m in files and output_sha != checksums[m]:
                raise ValueError('Non-deterministic filter output across timing repeats')
            timing['filter_internal_wall_seconds'] = receipt['wall_seconds']
            timing['filter_internal_cpu_seconds'] = receipt['cpu_seconds']
            runs[m].append(timing)
            if m not in files:
                files[m] = out
                checksums[m] = output_sha
            else:
                out.unlink()
                Path(str(out)+'.tbi').unlink()
    paired = {}
    for m in methods[1:]:
        wall = [runs['before'][i]['wall_seconds']/t['wall_seconds'] for i, t in enumerate(runs[m])]
        paired[m] = {'before_over_after_wall_ratio_per_pair': wall,
                     'median_paired_speedup': statistics.median(wall)}
    summaries = {m: {'runs': v, 'median_wall_seconds': statistics.median(t['wall_seconds'] for t in v),
                     'median_cpu_seconds': statistics.median(t['cpu_seconds'] for t in v)}
                 for m, v in runs.items()}
    return files, dict(methods=summaries, order=orders, paired=paired)


def pilot(args):
    raw = {}
    for spec in args.raw:
        name, sep, source = spec.partition('=')
        name = 'lowpass' if name == 'lowcov' else name
        if not sep or name not in STRATA or name in raw:
            raise ValueError('--raw requires a unique wgs, lowcov/lowpass, wes or hybrid label and a path')
        raw[name] = Path(source)
    if args.repeats < 1 or args.threads < 1:
        raise ValueError('--repeats and --threads must be positive')
    base = json.loads(args.model.read_text())
    if 'indel_refinement' in base:
        raise ValueError('--model must be the original v44 model')
    for model in (args.indel_model, args.trained_model):
        if model is None:
            continue
        refined = json.loads(model.read_text())
        if not refined.get('indel_refinement') or any(refined[k] != base[k] for k in
                                                      ['classes', 'context_window_bp', 'coverage_bins', 'feature_names']):
            raise ValueError('Refinement must use identical frozen v44 trees, bins and feature schema')
    args.out.mkdir(parents=True, exist_ok=True)
    work = args.out/'work'
    work.mkdir()
    masks = make_masks(args, work)
    with pysam.FastaFile(args.reference) as fa:
        reference = fa.fetch(CHROM, BEGIN, END).upper()
    if len(reference) != END-BEGIN:
        raise ValueError('Reference does not span the pilot window')
    rtg = ([args.java, '-Xmx'+args.java_memory, '-jar', args.rtg_jar] if args.rtg_jar else [args.rtg])
    run(rtg+['version'], work/'rtg-version.txt')
    report = {'protocol': 'paired-hg005-chr20-10mb-v1', 'hg005_used_in_development': True,
              'assays_requested': list(raw), 'filter_repeats': args.repeats, 'masks': masks,
              'scope': 'Filter runtime only; matched raw calls in the fixed 10 Mb window, excluding crop, v42 and vcfeval',
              'quality_scope': 'Genotype-aware RTG vcfeval split, full PASS operating point, both TP denominators. '
                               'SNP: all called alleles trim to 1 base; INDEL: all called nonreference alleles '
                               'change length; OTHER: remaining records. RTG runs across types within each mask.',
              'reference_window_sha256': hashlib.sha256(reference.encode()).hexdigest(),
              'model_sha256': digest(args.model), 'refinement_sha256': digest(args.indel_model) if args.indel_model else None,
              'trained_sha256': digest(args.trained_model) if args.trained_model else None,
              'filter_backend': 'native' if args.native_library else 'numpy',
              'native_library_sha256': digest(args.native_library) if args.native_library else None,
              'runtime': {'python': sys.version.split()[0], 'pysam': pysam.__version__,
                          'rtg_version': (work/'rtg-version.txt').read_text().splitlines()[0]},
              'scripts_sha256': {}, 'modes': {}}
    for label, scripts in [('before', args.baseline_filter), ('candidate', FILTER)]:
        report['scripts_sha256'][label] = {p.name: digest(p) for p in sorted(scripts.glob('*.py'))}
    report['scripts_sha256']['harness'] = digest(Path(__file__))
    truth_crop = work/'truth-crop.vcf.gz'
    report['truth'] = crop(args.truth, truth_crop, reference, True, args.truth_sample)
    truth = work/'truth.vcf.gz'
    report['truth']['pass_gt_sha256'] = evaluation_view(truth_crop, truth)
    for mode, source in raw.items():
        directory = work/mode
        directory.mkdir()
        cropped = directory/'raw.vcf.gz'
        input_meta = crop(source, cropped, reference)
        sensitivity = directory/'sensitivity.vcf.gz'
        v42 = run([sys.executable, FILTER/'select_calls42.py', '--source', cropped,
                   '--output', sensitivity, '--profile', 'sensitivity'], directory/'selection.log')
        files, timings = filters(args, sensitivity, directory, input_meta['records'])
        evaluation, reuse, pass_digests = {}, {}, {}
        for method, src in files.items():
            query = directory/(method+'-query.vcf.gz')
            key = evaluation_view(src, query)
            pass_digests[method] = key
            if key in reuse:
                evaluation[method] = evaluation[reuse[key]]
                continue
            reuse[key] = method
            evaluation[method] = {}
            for mask in STRATA[mode]:
                dest = directory/(method+'-'+mask)
                cmd = rtg+['vcfeval', '--baseline', truth, '--calls', query, '--template', args.sdf,
                           '--evaluation-regions', work/(mask+'.bed'), '--no-roc',
                           '--output-mode', 'split', '--threads', str(args.threads), '--output', dest]
                run(cmd, directory/(method+'-'+mask+'.log'))
                evaluation[method][mask] = split_counts(dest)
        deltas = {m: {s: differences(evaluation['before'][s], byclass) for s, byclass in maskscores.items()}
                  for m, maskscores in evaluation.items() if m != 'before'}
        report['modes'][mode] = {'raw': input_meta, 'sensitivity_sha256': digest(sensitivity),
                                 'v42_timing': v42, 'filter_timing': timings, 'pass_gt_sha256': pass_digests,
                                 'evaluation': evaluation, 'deltas_vs_before': deltas}
        save(args.out/'partial.json', report)
        print(f'Completed {mode}', flush=True)
    save(args.out/'results.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', action='append', required=True, metavar='MODE=FILE')
    for opt in ('truth', 'reference', 'sdf', 'confident', 'capture', 'outside', 'baseline-filter', 'out'):
        p.add_argument('--'+opt, type=Path, required=True)
    p.add_argument('--model', type=Path, default=FILTER/'model44.json')
    p.add_argument('--indel-model', type=Path)
    p.add_argument('--trained-model', type=Path, help='Additional preselected fitted refinement using the same frozen v44 trees')
    p.add_argument('--native-library', type=Path)
    p.add_argument('--truth-sample', help='Explicit sample selector for multisample truth')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--threads', type=int, default=2)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--rtg', default='rtg')
    g.add_argument('--rtg-jar', type=Path)
    p.add_argument('--java', default='java')
    p.add_argument('--java-memory', default='2g')
    pilot(p.parse_args())
