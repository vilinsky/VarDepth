"""Verify score lineage against inputs, tool outputs and the frozen policy before transfer."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

MODES=('lowpass','wgs2','wgs8','wgs','wes','hybrid')
AUDIT=('lowpass','wgs','wes','hybrid')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda:stream.read(1 << 20),b''):h.update(data)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def validate_metric(q):
    tq,tt,fp,fn=[q[k] for k in ('query_tp','truth_tp','fp','fn')]
    if any(type(n)!=int or n<0 for n in (tq,tt,fp,fn)):raise ValueError('Negative or invalid counts')
    p=tq/(tq+fp) if tq+fp else None
    r=tt/(tt+fn) if tt+fn else None
    f=2*p*r/(p+r) if p and r else (0.0 if tq+tt+fp+fn else None)
    for k,v in [('precision',p),('recall',r),('f1',f)]:
        actual=q[k]
        if actual!=v and (actual is None or v is None or not math.isclose(actual,v,rel_tol=0,abs_tol=1e-12)):
            raise ValueError(f'Count-derived {k} mismatch with reported {actual}')


def verified_scores(path,data,meta,source,expected,depth,engine,mode):
    act=load(path)
    assert act['sample']==meta['sample'] and act['region_bed0']==[meta['chrom'],*meta['holdout_bed0']]
    assert act['assay']==mode and act['method']==expected
    paths={'truth':data/'truth.vcf.gz','reference':data/'chr22.fa','query':source,'engine':engine}
    for name,p in paths.items():
        assert act[name+'_sha256']==sha(p),(name,path)
    for k,q in act['mask'].items():
        assert q=={n:depth['masks'][k][n] for n in ('bases','sha256')}
    for mask,items in act['metrics'].items():
        if expected=='quilt2':
            assert items['short_indels_1_50'] is None and set(items['classes'])=={'SNP'}
        for row in items['classes'].values():validate_metric(row)
        if items['short_indels_1_50'] is not None:validate_metric(items['short_indels_1_50'])
    return act


def run(root,dest,stage):
    files={}
    def add(name,path):
        if name in files:raise ValueError(name)
        files[name]=path.read_bytes()
        if name.endswith('.json'):json.loads(files[name])
    def value(name,entry):
        files[name]=(json.dumps(entry,indent=2,allow_nan=False)+'\n').encode()
    engine=root/'package/RTG.jar'
    add('INPUTS.json',root/'study/INPUTS.json')
    if stage=='study':
        freeze=load(root/'rounds/final/FREEZE.json')
        policy=root/'rounds/final/policy.json';assert sha(policy)==freeze['policy_sha256']
        add('FREEZE.json',root/'rounds/final/FREEZE.json');add('POLICY.json',policy)
        add('SELECTION.json',root/'rounds/final/selection.json')
        old=root/'rounds'
        for n in range(1,15):
            label=f'{n:02}'
            report=old/label/'fit.json'
            plus=old/label/'policy.json'
            add('rounds/fit-'+label+'.json',report)
            value('rounds/policy-receipt-'+label+'.json',{'sha256':sha(plus),'round':label})
        verified=0
        for case in ('audit','development','confirm'):
            q=root/'study'/case; data=q/'data'; meta=load(data/'INPUTS.json')
            depth=load(q/'DEPTHS.json')
            add(case+'/DEPTHS.json',q/'DEPTHS.json')
            add(case+'/PANEL.json',data/'HG002_PANEL.json')
            panel_file=data/'panel.bcf'; panel=load(data/'HG002_PANEL.json')
            assert panel['sha256']==sha(panel_file) and panel['target_and_parents_absent']
            modes=AUDIT if case=='audit' else MODES
            for mode in modes:
                native=load(q/'native'/mode/'FINAL.json')
                b=q/'base'/mode
                bam_sha=meta['data_sha256'][mode+'.bam']
                assert bam_sha==native['input_bam_sha256']==sha(data/(mode+'.bam'))
                assert native['input_panel_sha256']==panel['sha256']
                assert native['guard_output_sha256']==sha(q/'raw'/mode/'calls.vcf.gz')
                baseline=b/'calls.vcf.gz'; receipt=load(Path(str(baseline)+'.filter.json'))
                assert receipt['output_sha256']==sha(baseline)
                add(case+'/native/'+mode+'.json',q/'native'/mode/'FINAL.json')
                steps={}
                for source in ['glimpse','glimpse-flat','pileup','pileup2','freebayes']:
                    step=q/'evidence'/mode/source
                    steps[source]={**load(step/'complete.json'),'vcf_sha256':sha(step/'calls.vcf.gz')}
                value(case+'/evidence/'+mode+'.json',steps)
                methods={'v46r':baseline}
                if case=='development':
                    for num in range(1,15):
                        label=f'{num:02}'
                        methods['r'+label]=q.parent/'split-development/base'/mode/'calls.vcf.gz' if num==10 else root/'rounds'/label/(mode+'.vcf.gz')
                    methods['v47']=root/'rounds/final'/(mode+'.vcf.gz')
                if case=='confirm':
                    candidate=root/'final-confirm'/(mode+'.vcf.gz')
                    check=load(Path(str(candidate)+'.json'))
                    assert check['policy_sha256']==sha(policy) and check['output_sha256']==sha(candidate)
                    methods['v47']=candidate
                    methods['split-only']=q.parent/'split-confirm/base'/mode/'calls.vcf.gz'
                    add(case+'/final/'+mode+'.json',Path(str(candidate)+'.json'))
                for method,callset in methods.items():
                    p=q/'scores'/(mode+'-'+method+'.json')
                    verified_scores(p,data,meta,callset,method,depth,engine,mode)
                    verified+=1
                    add(case+'/scores/'+p.name,p)
                if case!='audit':
                    split=q.parent/('split-'+case)/'base'/mode/'calls.vcf.gz'
                    add(case+'/split/'+mode+'.json',Path(str(split)+'.json'))
            for mode in AUDIT:
                method='v47' if case=='confirm' else 'v46r'
                p=q/'audit'/(mode+'-'+method+'.json')
                a=load(p)
                assert a['comparison_sha256']==sha(q/'scores'/p.name)
                add(case+'/audit/'+p.name,p)
        q=root/'study/confirm'
        add('confirm/CONTEXT_SOURCES.json',root/'giab-v36/COMPLETE.json')
        for label in ('AllTandemRepeats','lowmappabilityall'):
            for mode in ('lowpass','wgs','hybrid'):
                reference_mask=None
                for method in ('v46r','v47','deepvariant'):
                    p=q/'contexts'/f'{mode}-{label}-{method}.json'
                    record=load(p)
                    observed_mask=record.get('mask',{})
                    if reference_mask is None:reference_mask=observed_mask
                    assert reference_mask==observed_mask
                    for band,values in record['metrics'].items():
                        for item in (*values['classes'].values(),values['short_indels_1_50']):
                            validate_metric(item)
                    add('confirm/contexts/'+p.name,p)
        for name in ('base/caller/reconcile47.py','base/caller/postlib/context47.py','base/caller/split_context47.py','ops/rounds47.py'):
            assert freeze['code_sha256'][name]==sha(root/name),name
        imports={}
        for n,p in [('GLIMPSE2_phase',root/'package/GLIMPSE2_phase'),('GLIMPSE2_split_reference',root/'package/GLIMPSE2_split_reference'),
                    ('FreeBayes',root/'package/bin/freebayes'), ('RTG',engine)]:
            imports[n]=sha(p)
        value('TOOLS.json',{'sha256':imports,'caller_environment':load(root/'CALLER_ENV.json')})
        value('STUDY_VERIFIED.json',{'regional_bam_hashes_matched':True,'reference_panel_hashes_matched':True,
                  'frozen_policy_and_code_hashes_matched':True,'count_verified_score_files':verified})
    else:
        q=root/'study/confirm';data=q/'data';meta=load(data/'INPUTS.json')
        depth=load(q/'DEPTHS.json')
        paper_panel=load(data/'HG002_PANEL.json')
        records={}
        for tool in ('deepvariant','quilt2'):
            records[tool]=[]
            for mode in MODES:
                folder=q/tool/mode
                receipt=load(folder/'complete.json')
                calls=folder/'calls.vcf.gz'
                assert receipt['input_bam_sha256']==meta['data_sha256'][mode+'.bam']==sha(data/(mode+'.bam'))
                assert receipt['output_sha256']==sha(calls) and receipt['truth_used_for_calling'] is False
                if tool=='quilt2':assert receipt['panel']['source_sha256']==paper_panel['sha256']
                else:assert receipt['model_type']==('WES' if mode=='wes' else 'WGS')
                p=q/'scores'/(mode+'-'+tool+'.json')
                verified_scores(p,data,meta,calls,tool,depth,engine,mode)
                add('confirm/scores/'+p.name,p)
                receipt.pop('program_arguments',None)
                receipt['output_index_sha256']=sha(Path(str(calls)+'.tbi'))
                records[tool].append(receipt)
        value('COMPARATORS_VERIFIED.json',records)
    checks={name:hashlib.sha256(payload).hexdigest() for name,payload in files.items()}
    value('TRANSFER_'+stage.upper()+'.json',checks)
    with tarfile.open(dest,'w:gz') as tar:
        for name,payload in files.items():
            m=tarfile.TarInfo(name);m.size=len(payload);m.mode=0o600
            tar.addfile(m,io.BytesIO(payload))
    print('Score files and receipts',len(checks),'SHA-256',sha(dest))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=('study','comparators'),required=True)
    a=p.parse_args();run(a.root.resolve(),a.out,a.stage)
