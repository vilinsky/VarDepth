"""Run ten paired development trials, seal the selection, and evaluate one independent HG006 window."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
import sys

PILOTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PILOTS / n) for n in ('pilot47', 'pilot48', 'pilot49')]
from drive48 import write
from paired48 import counts, paired
from prepare47 import digest
from rounds47 import wait_for
from run47 import invoke, score
from study49 import assess

PROTOCOL = Path(__file__).with_name('protocol.json')
PLAN = json.loads(PROTOCOL.read_bytes())
NUMBERS = PLAN['cycles']
DEV = list(PLAN['development'])
CODE = ('caller/assembly50.py', 'caller/repeat49.py', 'caller/postlib/haplotypes49.py',
        'benchmark/pilot50/study50.py', 'benchmark/pilot50/assemblies50.py', 'benchmark/pilot50/protocol.json')


def read(path):
    return json.loads(path.read_bytes())


def run_cycle(root, study, ns, assay='wgs30'):
    region = read(study / 'data/INPUTS.json')
    is_wgs = assay == 'wgs30'
    mode = 'wgs' if is_wgs else assay
    d = study / 'data'
    base = study / ('trials/v48/' + mode + '.vcf.gz' if study.name == 'holdout' else 'original/base.vcf.gz')
    directory = study / ('v50-' + mode)
    if (directory / 'RUN.json').exists():
        if read(directory / 'RUN.json')['cycles'] != list(ns):
            raise ValueError('Existing product belongs to a different selection')
        return directory
    cmd = [sys.executable, root / 'base/caller/assembly50.py', '--assay', assay, '--sample', region['sample'],
           '--base', base, '--out', directory, '--cycles', *map(str, ns)]
    if is_wgs:
        cmd += ['--bam', d / 'wgs.bam', '--reference', d / 'chr22.fa', '--chrom', region['chrom'],
                '--bounds', *map(str, region['holdout_bed0'])]
        for name in ('gatk', 'strelka'):
            folder = study / 'assembly' / name
            cmd += ['--' + name, folder / 'calls.vcf.gz', '--' + name + '-reference', folder / 'reference.g.vcf.gz']
    invoke(cmd, study / ('v50-' + mode + '.log'))
    return directory


def metrics(study, mode, method):
    return read(study / 'scores' / f'{mode}-{method}.json')['metrics']


def pair_values(m):
    return {'snp':m['classes']['SNP'], 'indel':m['short_indels_1_50']}


def study_wgs(root, name, ns):
    st = root / 'study' / name
    wait_for([st / 'READY', *(st / 'assembly' / kind / 'COMPLETE.json' for kind in ('gatk', 'strelka')),
              root / 'chr22.sdf/mainIndex'])
    fresh = name == 'holdout'
    if fresh:
        wait_for([st / 'scores/wgs-v48.json', st / 'deepvariant/wgs/complete.json'])
    directory = run_cycle(root, st, ns)
    sources = {'v48': st / ('trials/v48/wgs.vcf.gz' if fresh else 'original/base.vcf.gz'),
               'deepvariant': st / ('deepvariant/wgs/calls.vcf.gz' if fresh else 'original/dv.vcf.gz'),
               **{n: st / 'assembly' / n / 'calls.vcf.gz' for n in ('gatk', 'strelka')},
               **{f'c{i:02d}': directory / f'cycle{i}.vcf.gz' for i in ns}}
    def check(name, path):
        if fresh:
            assess(root, st, name, path, tandem=True)
        else:
            score(root, root / 'base', st, 'wgs', name, path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(check, method, p) for method, p in sources.items()]:
            future.result()
    return {m: pair_values(metrics(st, 'wgs', m)['all']) for m in sources}


def develop(root):
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {n: pool.submit(study_wgs, root, n, NUMBERS) for n in DEV}
        folds = {n: j.result() for n, j in jobs.items()}
    ranks = []
    for cycle in NUMBERS:
        key = f'c{cycle:02d}'
        delta = {c: [fold[key][c]['f1']-fold['v48'][c]['f1'] for fold in folds.values()] for c in ('snp','indel')}
        worst = min(min(v) for v in delta.values())
        eligible = worst >= -1e-12
        rank = [int(eligible), 0 if eligible else worst, 0 if eligible else min(delta['indel']),
                mean(delta['indel']), mean(delta['snp']), -cycle]
        ranks.append({'cycle':cycle,'rank':rank,'delta':delta})
    winner = max(ranks, key=lambda v:v['rank'])
    folder = root / 'freeze'
    folder.mkdir(exist_ok=True)
    write(folder / 'DEVELOPMENT.json', {'windows':folds,'selection':ranks})
    write(folder / 'FREEZE.json', {'cycle': winner['cycle'],'gate_passed':bool(winner['rank'][0]),
          'dev_sha256':digest(folder / 'DEVELOPMENT.json'),
          'code_sha256':{p:digest(root / 'base' / p) for p in CODE},
          'utc':datetime.now(timezone.utc).isoformat(),'holdout':PLAN['test']})


def protect(root, study, cycle, assay):
    wait_for([study / 'scores' / (assay + '-v48.json')])
    out = run_cycle(root, study, [cycle], assay)
    original = study / 'trials/v48' / (assay + '.vcf.gz')
    result = out / f'cycle{cycle}.vcf.gz'
    hashes = {}
    for ext in ('', '.tbi'):
        old = digest(Path(str(original) + ext))
        new = digest(Path(str(result) + ext))
        if old != new:
            raise ValueError('Protected call file changed: ' + assay + ext)
        hashes['vcf' + ext] = new
    score(root, root / 'base', study, assay, 'v50', result, keep=False)
    prior = metrics(study, assay, 'v48')
    present = metrics(study, assay, 'v50')
    if prior != present:
        raise ValueError(f'Protected assay metrics differ for {assay}')
    return {'byte_identical':hashes,'paired_metrics':{k:pair_values(v) for k,v in present.items()}}


def holdout(root):
    folder = root / 'freeze'
    wait_for([folder / 'FREEZE.json'])
    lock = read(folder / 'FREEZE.json')
    if digest(folder / 'DEVELOPMENT.json') != lock['dev_sha256'] or any(
            digest(root / 'base' / k) != h for k,h in lock['code_sha256'].items()):
        raise ValueError('Frozen candidate changed')
    study = root / 'study/holdout'
    n = lock['cycle']
    with ThreadPoolExecutor(max_workers=3) as pool:
        wgs = pool.submit(study_wgs, root, 'holdout', [n])
        others = {m:pool.submit(protect, root, study, n, m) for m in ('wes','lowpass','hybrid')}
        all_wgs = wgs.result()
        safe = {m:j.result() for m,j in others.items()}
    winner = f'c{n:02d}'
    paired_res = {}
    for method in ('v48','deepvariant','gatk','strelka'):
        paired_res[method]={}
        for cls in ('SNP','indel'):
            a, m = counts(study, 'wgs', winner, 'all', cls)
            b, control = counts(study, 'wgs', method, 'all', cls)
            if m['mask'] != control['mask'] or any(m[k] != control[k] for k in ('sample','truth_sha256','reference_sha256','engine_sha256')):
                raise ValueError('Incompatible metrics')
            stat = paired(a,b)
            if stat:
                stat.pop('one_sided_lower_adjusted_18',None)
            paired_res[method][cls]=stat
    reps = {m:pair_values(read(study/'tandem'/(m+'.json'))['metrics']['all']) for m in all_wgs}
    primary = {c:all_wgs[winner][c]['f1'] >= all_wgs['deepvariant'][c]['f1'] for c in ('snp','indel')}
    result = {'cycle':n,'wgs':all_wgs,'paired':paired_res,'protected':safe,'tandem':reps,
              'point_target_vs_deepvariant':primary,'test':PLAN['test'],'inputs':read(study/'data/INPUTS.json')}
    write(root/'RESULT.json',result)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('stage',choices=('development','holdout'))
    a=p.parse_args()
    (develop if a.stage=='development' else holdout)(a.root.resolve())
