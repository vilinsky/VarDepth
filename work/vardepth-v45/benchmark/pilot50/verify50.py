"""Independently check the restored input, frozen-policy, output and scoring identities."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify(root, repo):
    lock=read(root/'freeze/FREEZE.json')
    if not all(sha(repo/p)==expected for p,expected in lock['code_sha256'].items()):
        raise ValueError('Working code does not match the evaluation freeze')
    if sha(root/'freeze/DEVELOPMENT.json')!=lock['dev_sha256']:
        raise ValueError('Development archive mismatch')
    caller=repo/'caller'
    locked=read(caller/'RELEASE_LOCK.json')['files']
    if not all(sha(caller/p)==v for p,v in locked.items()):
        raise ValueError('Frozen v41 core mismatch')
    for n in ('dev001','dev003','dev004'):
        s=root/'study'/n
        old,new=(read(s/p/'INPUTS.json')['data_sha256'] for p in ('original','data'))
        if not all(old[k]==new[k] for k in ('wgs.bam','chr22.fa','confident.bed','truth.vcf.gz')):
            raise ValueError(f'Changed retrospective inputs for {n}')
    orig=root/'study/holdout'
    m30=root/'measured30/study/holdout'
    orig_meta=read(orig/'data/INPUTS.json')
    exact=read(m30/'data/INPUTS.json')
    if (exact['parent_bam_sha256']!=orig_meta['data_sha256']['wgs.bam'] or
            abs(exact['mean_mq20_bq20_depth']['wgs']-30)>.5 or
            exact['downsampling']['seed']!=5050 or
            read(root/'measured30/RESULT.json')['policy_sha256']!=sha(root/'freeze/FREEZE.json') or
            sha(repo/'benchmark/pilot50/matched30.py')!=read(root/'measured30/RESULT.json')['extra_runner_sha256']):
        raise ValueError('Measured-depth experiment mismatch')
    panel=read(orig/'data/PANEL.json')
    if exact['data_sha256']['panel.bcf'] != panel['sha256'] or exact['data_sha256']['panel.bcf.csi'] != panel['index_sha256']:
        raise ValueError('The measured-depth run used a different panel or index')
    for k in ('truth.vcf.gz','confident.bed','outside.bed','capture.bed','chr22.fa'):
        if exact['data_sha256'][k]!=orig_meta['data_sha256'][k]:
            raise ValueError('Mismatched shared evaluation input '+k)
    code=lock['cycle']
    observed={}
    for tag,s in [('original',orig),('measured30',m30)]:
        data=read(s/'data/INPUTS.json')
        bam=data['data_sha256']['wgs.bam']
        if (read(s/'native/wgs/FINAL.json')['input_bam_sha256']!=bam or
                read(s/'deepvariant/wgs/complete.json')['input_bam_sha256']!=bam or
                any(read(s/'assembly'/t/'COMPLETE.json')['wgs_sha256']!=bam for t in ('gatk','strelka'))):
            raise ValueError('WGS methods used different calls or alignments')
        paths={'v48':s/'trials/v48/wgs.vcf.gz','deepvariant':s/'deepvariant/wgs/calls.vcf.gz',
               'gatk':s/'assembly/gatk/calls.vcf.gz','strelka':s/'assembly/strelka/calls.vcf.gz',
               f'c{code:02d}':s/'v50-wgs'/f'cycle{code}.vcf.gz'}
        for name,path in paths.items():
            score=read(s/'scores'/f'wgs-{name}.json')
            if score['query_sha256']!=sha(path) or score['truth_sha256']!=data['data_sha256']['truth.vcf.gz']:
                raise ValueError(f'Score identity mismatch for {tag} {name}')
        observed[tag]=bam
    for mode in ('wes','lowpass','hybrid'):
        for suffix in ('','.tbi'):
            origfile=orig/'trials/v48'/(mode+'.vcf.gz'+suffix)
            trial=orig/('v50-'+mode)/(f'cycle{code}.vcf.gz'+suffix)
            if sha(origfile)!=sha(trial):
                raise ValueError(f'Callset regression for {mode}')
        old=read(orig/'scores'/f'{mode}-v48.json')
        new=read(orig/'scores'/f'{mode}-v50.json')
        if any(old[i]!=new[i] for i in ('metrics','mask','reference_sha256','truth_sha256','engine_sha256','query_sha256')):
            raise ValueError(f'Assay-specific validation mismatch for {mode}')
    if not set(('HG005','HG006','HG007','NA24631','NA24694','NA24695'))<=set(panel['excluded_requested']) or not panel['target_and_parents_absent']:
        raise ValueError('Holdout panel exclusion mismatch')
    return {'frozen_code_files':len(lock['code_sha256']),'release_files':len(locked),'dev_windows_verified':3,
            'cycle':code,'same_bam_for_native_GATK_Strelka_DeepVariant':observed,
            'protected_assays_verified':['wes','lowpass','hybrid'],'result':'verified'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path);p.add_argument('repo',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(verify(a.results,a.repo),indent=2)+'\n')
