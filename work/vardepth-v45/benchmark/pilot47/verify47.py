"""Verify all archived genotype scores and code identities without reading individual data."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from export47 import AUDIT, MODES, validate_metric

REPO=Path(__file__).resolve().parents[2]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def verify(root):
    for stage in ('STUDY','COMPARATORS'):
        manifest=read(root/('TRANSFER_'+stage+'.json'))
        for name,expected in manifest.items():
            if sha(root/name)!=expected:
                raise ValueError(f'Aggregate fingerprint mismatch: {name}')
    locks=read(root/'FREEZE.json')
    assert sha(root/'POLICY.json')==locks['policy_sha256']==sha(REPO/'caller/policy47.json')
    for name,sig in locks['code_sha256'].items():
        path=REPO/name[5:] if name.startswith('base/') else REPO/'benchmark/pilot47'/Path(name).name
        assert sha(path)==sig,name
    inputs=read(root/'INPUTS.json')
    titles={case:info['sample'] for case,info in inputs['regions'].items()}
    assert titles=={'audit':'HG002','development':'HG005','confirm':'HG002'}
    policy=read(root/'POLICY.json')
    selection=read(root/'SELECTION.json')
    assert selection==policy['decision']
    covered=0
    for label in titles:
        stage=root/label
        sample=inputs['regions'][label]
        meta=read(stage/'DEPTHS.json')
        panel=read(stage/'PANEL.json')
        assert meta['sample']==sample['sample'] and panel['target_and_parents_absent']
        required=('v46r',) if label=='audit' else ('v46r','v47',*[f'r{i:02}' for i in range(1,15)]) if label=='development' else ('v46r','v47','split-only','deepvariant','quilt2')
        methods=AUDIT if label=='audit' else MODES
        comparator={}
        if label=='confirm':
            comp=read(root/'COMPARATORS_VERIFIED.json')
            for tool,results in comp.items():
                assert set(row['assay'] for row in results)==set(methods)
                comparator.update({(tool,row['assay']):row for row in results})
        for mode in methods:
            rs=read(stage/'native'/(mode+'.json'))
            assert rs['input_bam_sha256']==sample['data_sha256'][mode+'.bam']
            assert rs['input_panel_sha256']==panel['sha256']
            assert rs['caller_lock_sha256']==sha(REPO/'caller/RELEASE_LOCK.json')
            baselines={}
            for tool in required:
                p=stage/'scores'/(mode+'-'+tool+'.json');v=read(p)
                assert v['method']==tool and v['assay']==mode and v['sample']==sample['sample']
                assert v['region_bed0']==[sample['chrom'],*sample['holdout_bed0']]
                assert v['reference_sha256']==sample['data_sha256']['chr22.fa']
                assert v['truth_sha256']==sample['data_sha256']['truth.vcf.gz']
                assert {k:{'sha256':q['sha256'],'bases':q['bases']} for k,q in meta['masks'].items()}==v['mask']
                if (tool,mode) in comparator:
                    cmp=comparator[tool,mode]
                    assert cmp['input_bam_sha256']==rs['input_bam_sha256']
                    assert cmp['output_sha256']==v['query_sha256']
                    assert cmp['truth_used_for_calling'] is False
                    if tool=='quilt2':assert cmp['panel']['source_sha256']==panel['sha256']
                if tool in ('v47','split-only') and label=='confirm':
                    cert=read(stage/('final' if tool=='v47' else 'split')/(mode+'.json'))
                    assert cert['output_sha256']==v['query_sha256']
                for band,stat in v['metrics'].items():
                    if tool=='quilt2':
                        assert stat['short_indels_1_50'] is None and set(stat['classes'])=={'SNP'}
                    tab=dict(stat['classes'])
                    short=stat['short_indels_1_50']
                    if short:tab['short_indels_1_50']=short
                    for name,metric in tab.items():
                        validate_metric(metric)
                        covered+=1
                        if tool=='v46r':
                            baselines[band,name]=metric['truth_tp']+metric['fn']
                        else:
                            assert metric['truth_tp']+metric['fn']==baselines[band,name],(label,mode,tool,band,name)
        if label=='development':
            for mode in MODES:
                for field,delta in selection[mode]['development_delta'].items():
                    band,kind=field.split('/')
                    stats=[read(stage/'scores'/f'{mode}-{method}.json')['metrics'][band] for method in ('v46r','v47')]
                    rows=[x['classes']['SNP'] if kind=='snp' else x['short_indels_1_50'] for x in stats]
                    assert math.isclose(rows[1]['f1']-rows[0]['f1'],delta,rel_tol=0,abs_tol=1e-12)
    return {'recalculated_metric_rows':covered,'policy_before_confirmation':locks['confirmation_results_opened_during_selection'] is False,
            'regional_input_hashes_matched':True,'both_comparators_verified':True,'all_15_cycles_verified':True}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    directory=p.parse_args().out
    result=verify(directory)
    (directory/'LOCAL_VERIFIED.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
