"""Measure candidate rules on development HG005, then freeze a per-assay policy."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
from pathlib import Path
import sys
import time
import traceback
from run47 import invoke, score, MODES


def dependencies(root):
    sys.path.insert(0,str(root/'base/training'))
    sys.path.insert(0,str(root/'base/caller'))
    import train_context47 as train
    import reconcile47 as rec
    return train,rec


ROUNDS={
  '01':dict(channels=('native','pileup'), model='logistic', without=('context','fragment')),
  '02':dict(channels=('native','glimpse'), model='hist'),
  '03':dict(channels=('native','glimpse-flat'), model='hist'),
  '04':dict(channels=('native','pileup2'), model='hist'),
  '05':dict(channels=('native','pileup','pileup2','freebayes'), model='hist'),
  '06':dict(channels=('native','glimpse','glimpse-flat','pileup','pileup2','freebayes'), model='logistic'),
  '07':dict(channels=('native','glimpse','glimpse-flat','pileup','pileup2','freebayes'), model='hist'),
  '08':dict(channels=('native','glimpse','glimpse-flat','pileup','pileup2','freebayes'), model='hist', without=('context',)),
  '09':dict(channels=('native','glimpse','glimpse-flat','pileup','pileup2','freebayes'), model='hist', without=('fragment',)),
  '10':dict(view='split', action='split-only'),
  '11':dict(view='split', channels=('native','glimpse','glimpse-flat','pileup','pileup2','freebayes'), model='hist'),
  '12':dict(view='split', parent='11', action='repeat-guard'),
  '13':dict(view='split', parent='11', action='add-only'),
  '14':dict(view='split', parent='11', action='filter-only'),
}


def modify(policy,action):
    for by_type in policy['rules'].values():
        for category,rule in by_type.items():
            if not rule:continue
            if action=='dual-gap':rule['singleton_min']=2
            if action=='strict-switch':
                rule['switch']=max(.88,rule['switch']);rule['margin']=max(.25,rule['margin'])
            if action=='repeat-guard':
                rule['repeat_guard']=True
                rule['singleton_min']=2
                rule['switch']=max(rule['switch'],.73)
            if action=='filter-only':
                rule['add']=1.01;rule['switch']=1.01
            if action=='add-only':
                rule['keep']=0.;rule['switch']=1.01


def fits(root,stage,candidate,vals,k):
    train,_=dependencies(root)
    dest=k/'policy.json'
    if dest.exists():return
    d=stage/'data';meta=json.loads((d/'INPUTS.json').read_bytes())
    begin,end=meta['holdout_bed0'];split=(begin+end)//2
    if vals.get('action')=='split-only':
        policy={'schema':'vardepth-context-v1','channels':[],
                'models':{},'features':list(train.NAMES),
                'rules':{m:{'snp':None,'indel':None} for m in MODES}}
        provenance={'action':'split-only'}
    elif 'action' in vals and 'model' not in vals:
        policy=json.loads((root/'rounds'/vals['parent']/'policy.json').read_bytes())
        modify(policy,vals['action'])
        provenance={'parent':vals['parent'],'action':vals['action']}
    else:
        vals=dict(vals)
        if 'parent' in vals:
            parent=ROUNDS[vals['parent']]
            vals={**parent,**vals}
        without=vals.get('without',())
        excluded=tuple(n for group in without for n in (train.CONTEXT if group=='context' else train.FRAGMENTS))
        policy,provenance=train.build({m:stage/'tables'/(m+'.npz') for m in MODES},d/'truth.vcf.gz',
                               d/'chr22.fa',d/'confident.bed',meta['chrom'],begin,split,end,
                               vals['channels'],vals['model'],excluded)
    (k/'fit.json').write_text(json.dumps(provenance,indent=2)+'\n')
    policy['round']=candidate
    policy['baseline_view']=vals.get('view','original')
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(policy,allow_nan=False,separators=(',',':'))+'\n');tmp.replace(dest)


def candidate_run(root,study,policy,mode,tag,out,keep_errors=False):
    rules=json.loads(policy.read_bytes())
    view=(rules['assays'][mode] if rules['schema']=='vardepth-context-selection-v1' else rules).get('baseline_view','original')
    prepared=study if view=='original' else study.parent/('split-'+study.name)
    d=study/'data';calls=out/(mode+'.vcf.gz')
    logs=out/'logs';logs.mkdir(exist_ok=True)
    string_deps=[root/'base/caller/reconcile47.py','apply','--baseline',prepared/'base'/mode/'calls.vcf.gz',
                 '--reference',d/'chr22.fa','--table',prepared/'tables'/(mode+'.npz'),'--policy',policy,'--out',calls]
    if not Path(str(calls)+'.json').exists():
        invoke([sys.executable,*string_deps],logs/(mode+'.log'))
    score(root,root/'base',study,mode,tag,calls,keep=keep_errors)


def score_all(root,study,policy,tag,k,keep_errors=False):
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(candidate_run,root,study,policy,m,tag,k,keep_errors):m for m in MODES}
        for job in as_completed(jobs):
            job.result()


def stats(study,mode,tag):
    v=json.loads((study/'scores'/(mode+'-'+tag+'.json')).read_bytes())['metrics']
    groups=[('all','all')]
    groups+= [('outside','outside')] if mode=='hybrid' else []
    groups+= [('capture','capture')] if mode=='wes' else []
    summary={}
    for label,band in groups:
        for name,field in [('snp',v[band]['classes']['SNP']),('indel',v[band]['short_indels_1_50'])]:
            if field['truth_tp']+field['fn']:
                summary[label+'/'+name]=field['f1']
    return summary


def choose(root,study,finished,dest):
    trained=[str(n).zfill(2) for n in finished]
    selections,detail={},{}
    for mode in MODES:
        base=stats(study,mode,'v46r');rank=[]
        for idx in trained:
            post=stats(study,mode,'r'+idx)
            delta={k:post[k]-v for k,v in base.items()}
            # Do not trade away any measured class to improve another one. Tiny WES
            # capture masks participate whenever their truth class is evaluable.
            if delta and min(delta.values())>=-1e-10 and sum(delta.values())>1e-10:
                rank.append((sum(delta.values()),idx,delta))
        if rank:
            _,picked,values=max(rank,key=lambda row:(row[0],-int(row[1])))
            chosen=json.loads((root/'rounds'/picked/'policy.json').read_bytes())
            detail[mode]={'round':picked,'development_delta':values,'baseline_view':chosen['baseline_view']}
        else:
            picked=trained[0]
            chosen=json.loads((root/'rounds'/picked/'policy.json').read_bytes())
            chosen['rules'][mode]={'snp':None,'indel':None}
            detail[mode]={'round':'v46r','development_delta':{k:0. for k in base},'baseline_view':'original'}
        selections[mode]=chosen
    final={'schema':'vardepth-context-selection-v1','assays':selections,'decision':detail}
    dest.write_text(json.dumps(final,allow_nan=False,separators=(',',':'))+'\n')
    (dest.parent/'selection.json').write_text(json.dumps(detail,indent=2)+'\n')
    return detail


def wait_for(paths,hours=1.):
    limit=time.monotonic()+hours*3600
    while not all(p.is_file() for p in paths):
        if time.monotonic()>limit:raise TimeoutError('Timed out awaiting inputs')
        time.sleep(5)


def main(a):
    root=a.root.resolve(); folder=root/'rounds';folder.mkdir(exist_ok=True)
    dev=root/'study/development'
    if a.kind=='confirm':
        ready=folder/'final/policy.json'
        out=root/'final-confirm';out.mkdir(exist_ok=True)
        wait_for([folder/'final/FREEZE.json',ready])
        data=json.loads((folder/'final/FREEZE.json').read_bytes())
        if dependencies(root)[1].digest(ready)!=data['policy_sha256']:
            raise ValueError('The confirmation policy changed after the freeze')
        chosen=json.loads(ready.read_bytes())
        for m in MODES:
            view=chosen['assays'][m].get('baseline_view','original')
            study=root/'study'/('confirm' if view=='original' else 'split-confirm')
            wait_for([study/'tables'/(m+'.npz')])
        score_all(root,root/'study/confirm',ready,'v47',out,keep_errors=True)
        return
    wait_for([dev/'tables'/(m+'.npz') for m in MODES]+[dev/'scores'/(m+'-v46r.json') for m in MODES])
    if a.kind=='select':
        live=[key for key in ROUNDS if all((dev/'scores'/(m+'-r'+key+'.json')).is_file() for m in MODES)]
        if len(live)!=len(ROUNDS):raise RuntimeError(f'Completed measured rounds {live}')
        dest=folder/'final';dest.mkdir(exist_ok=True); policy=dest/'policy.json'
        print(json.dumps(choose(root,dev,live,policy),indent=2),flush=True)
        score_all(root,dev,policy,'v47',dest,keep_errors=True)
        _,rec=dependencies(root)
        from datetime import datetime,timezone
        freeze={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'policy_sha256':rec.digest(policy),
                'code_sha256':{str(path.relative_to(root)):rec.digest(path) for path in (
                    root/'base/caller/reconcile47.py',root/'base/caller/postlib/context47.py',
                    root/'base/caller/split_context47.py',Path(__file__))},'round_count':15,
                'fit_and_selection':'HG005 only','confirmation_sample':'HG002',
                'confirmation_results_opened_during_selection':False}
        (dest/'FREEZE.json').write_text(json.dumps(freeze,indent=2)+chr(10))
        return
    for key in a.rounds:
        k=folder/key;k.mkdir(exist_ok=True)
        view=ROUNDS[key].get('view','original')
        training=dev if view=='original' else root/'study/split-development'
        wait_for([training/'tables'/(m+'.npz') for m in MODES])
        fits(root,training,key,ROUNDS[key],k)
        score_all(root,dev,k/'policy.json','r'+key,k)
        print('Measured round',key,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['rounds','select','confirm'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--rounds',nargs='+',choices=ROUNDS,default=list(ROUNDS))
    main(p.parse_args())
