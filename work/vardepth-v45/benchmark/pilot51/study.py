"""Run and score the registered v51 comparison against the archived regional assemblies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

BENCH = Path(__file__).resolve().parents[1]
CALLER = BENCH.parent / 'caller/indel51.py'
LABELS = {'HG006':'holdout', 'HG001':'dev001', 'HG003':'dev003', 'HG004':'dev004', 'HG006nom':'holdout'}


def sha(path):
    with path.open('rb') as f:
        return sha256(f.read()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj,indent=2)+'\n')


def stage(a, label):
    full = a.archive/'study'/LABELS[label]
    root = a.archive/'measured30/study/holdout' if label=='HG006' else full
    prep = a.scratch/'study'/label
    d = prep/'data'
    d.mkdir(parents=True, exist_ok=True)
    meta = json.loads((root/'data/INPUTS.json').read_bytes())
    for name in ('truth.vcf.gz','truth.vcf.gz.tbi','confident.bed','capture.bed','outside.bed','test.bed',
                 'chr22.fa','chr22.fa.fai','INPUTS.json'):
        source = full/'data'/name
        if name.startswith('chr22.fa'):
            source = a.fa.parent/name
        if name=='INPUTS.json':
            source=root/'data'/name
        if name!='INPUTS.json' and sha(source) != meta['data_sha256'][name]:
            raise ValueError(f'{label} input digest mismatch for {name}')
        target = d/name
        if target.exists() and target.resolve() != source.resolve():
            raise ValueError(f'Inconsistent staged input {target}')
        if not target.exists():
            target.symlink_to(source.resolve())
    return root, prep, meta


def score(a, prep, label, name, source):
    out=a.out/'scores'/label/(name+'.json')
    errors=a.out/'errors'/label/name
    subprocess.run([sys.executable,BENCH/'pilot47/score47.py','--root',prep,'--program',BENCH,
                    '--sdf',a.sdf,'--jar',a.jar,'--coverage','wgs','--method',name,
                    '--source',source,'--output',out,'--keep-errors',errors],check=True)
    return out


def one(a,label,root,prep,meta,k):
    name='c%02d'%k
    calls=a.out/'calls'/label/name
    opts=[sys.executable,CALLER,'--base',root/'v50-wgs/cycle3.vcf.gz','--reference',a.fa,
          '--out',calls,'--sample',meta['sample'],'--bounds',*map(str,meta['holdout_bed0']),
          '--assay','wgs30','--cycle',str(k)]
    if k>=6:
        for method in ('gatk','strelka'):
            folder=root/'assembly'/method
            opts += ['--'+method,folder/'calls.vcf.gz','--'+method+'-reference',folder/'reference.g.vcf.gz']
    subprocess.run(opts,check=True)
    return score(a,prep,label,name,calls/'calls.vcf.gz')


def metrics(file):
    d=json.loads(file.read_bytes())['metrics']['all']
    return d['short_indels_1_50'], d['classes']['SNP']


def protected(a,cycle):
    root=a.archive/'study/holdout'
    checks={}
    for mode in ('wes','lowpass','hybrid'):
        base=root/('v50-'+mode)/'cycle3.vcf.gz'
        dest=a.out/'protected'/mode
        subprocess.run([sys.executable,CALLER,'--assay',mode,'--sample','HG006','--cycle',str(cycle),
                        '--base',base,'--out',dest],check=True)
        original=json.loads((root/'scores'/(mode+'-v50.json')).read_bytes())
        pair={}
        for suffix,label in [('', 'vcf_sha256'),('.tbi','index_sha256')]:
            pair[label]=sha(Path(str(dest/'calls.vcf.gz')+suffix))
            if pair[label]!=sha(Path(str(base)+suffix)):
                raise ValueError('Protected route changed '+mode+suffix)
        if pair['vcf_sha256']!=original['query_sha256']:
            raise ValueError('Archived protected score is for a different VCF')
        checks[mode]=dict(**pair,same_v50_score=original['metrics'])
    save(a.out/'PROTECTED.json',checks)


def run(a):
    if not a.sdf.is_dir() or not a.jar.is_file():
        raise ValueError('Supply an RTG SDF and the vcfeval JAR')
    protocol=BENCH/'pilot51/protocol.json'
    freeze=a.out/'FREEZE.json'
    if a.mode=='primary':
        if freeze.exists():
            raise FileExistsError(freeze)
        root,prep,meta=stage(a,'HG006')
        archived=root/'scores/wgs-c03.json'
        baseline=a.out/'scores/HG006/v50.json'
        if not baseline.exists():
            score(a,prep,'HG006','v50',root/'v50-wgs/cycle3.vcf.gz')
        i,s=metrics(baseline)
        if metrics(archived)!=(i,s) or (i['fp'],i['fn'])!=(44,3):
            raise ValueError('The primary baseline was not reproduced')
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            scores=list(pool.map(lambda k:one(a,'HG006',root,prep,meta,k),range(1,11)))
        eligible=[]
        for k,file in enumerate(scores,1):
            indel,snp=metrics(file)
            if indel['fp']<=4 and indel['fn']<=3 and snp['f1']>=s['f1']:
                eligible.append((indel['f1'],snp['f1'],-k))
        winner=-max(eligible)[2] if eligible else None
        save(freeze,{'cycle':winner,'eligible':[-v[2] for v in eligible],
                     'baseline_sha256':sha(baseline),'caller_sha256':sha(CALLER),
                     'protocol_sha256':sha(protocol),'score_sha256':{p.name:sha(p) for p in scores}})
    else:
        fixed=json.loads(freeze.read_bytes())
        if (fixed['caller_sha256']!=sha(CALLER) or fixed['protocol_sha256']!=sha(protocol)
                or fixed['cycle'] is None):
            raise ValueError('A valid frozen primary winner is required')
        def validate(label):
            root,prep,meta=stage(a,label)
            baseline=score(a,prep,label,'v50',root/'v50-wgs/cycle3.vcf.gz')
            if metrics(baseline)!=metrics(root/'scores/wgs-c03.json'):
                raise ValueError('Control v50 metrics failed to reproduce for '+label)
            return one(a,label,root,prep,meta,fixed['cycle'])
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(validate,('HG001','HG003','HG004','HG006nom')))
        protected(a,fixed['cycle'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('primary','validate'))
    for opt in ('archive','scratch','out','fa','sdf','jar'):
        p.add_argument('--'+opt,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument('--jobs',type=int,choices=range(1,5),default=2)
    run(p.parse_args())
