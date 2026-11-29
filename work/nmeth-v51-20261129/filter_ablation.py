"""Counterfactual v44 decisions at fixed candidate records, tree ensemble and canonical allele representation."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pysam
from score_external import HERE,PROTOCOL,score

sys.path.insert(0,str(HERE/'base/filter'))
from apply44 import apply
from canonical44 import scoring_input
from features43 import infer,features,key_and_kind
from policy44 import depth_groups

MODEL=HERE/'base/filter/model44.json'
MODES=('Pooled-calibration','Depth-calibration','Depth-thresholds','Complete-v44')
SOFT={'PASS','.','','LowQual'}
def gkey(rec):
    return rec.pos,rec.alleles,tuple(rec.samples[0]['GT'])
def passing(path):
    with pysam.VariantFile(path) as vf:
        return Counter(gkey(r) for r in vf if not set(r.filter)-{'PASS','.'} and r.samples[0].get('GT') and None not in r.samples[0]['GT'] and any(r.samples[0]['GT']))
def run_case(case):
    for assay in ('lowpass','wgs'):
        st=HERE/'study'/case
        source=st/'base'/assay/'sensitivity.vcf.gz'
        directory=st/'filter-ablation'/assay;directory.mkdir(parents=True,exist_ok=True)
        paths=[directory/(key+'.vcf.gz') for key in MODES]
        model=json.loads(MODEL.read_text());width=model['context_window_bp']
        if not (directory/'VERIFIED.json').is_file():
            if not Path(str(paths[-1])+'.filter.json').exists():apply(source,paths[-1],MODEL)
            with TemporaryDirectory(dir=directory) as tmp,scoring_input(source,width,tmp) as (sample,header,median,rows),ExitStack() as stack:
                out=[stack.enter_context(pysam.VariantFile(p,'wz',header=header)) for p in paths[:-1]]
                items=[];by_kind={0:[],1:[]};expected=Counter();counts=Counter()
                for r,view in rows:
                    original=r.info.get('V42OF') if 'V42OF' in header.info else None
                    if isinstance(original,tuple):original=';'.join(original)
                    orig=original or ';'.join(r.filter)
                    eligible=view is not None and (set(r.filter)|set(orig.split(';')))<=SOFT
                    kind=key_and_kind(view,sample)[1] if eligible else None
                    fallback=eligible and kind is None and orig=='LowQual'
                    current=view is not None and not set(r.filter)-{'PASS','.'}
                    flags=[bool(current and not fallback)]*3+[bool(current or fallback)]
                    if kind is not None:
                        context=median.get((r.chrom,r.start//width),float('nan'))
                        by_kind[kind].append((len(items),features(view,sample,context)))
                    items.append((r.copy(),flags))
                for kind,group in by_kind.items():
                    if not group:continue
                    pars=model['classes'][('SNV','INDEL')[kind]]
                    xx=np.asarray([x for _,x in group],dtype=np.float32)
                    bins=depth_groups(xx,model['coverage_bins']);raw=infer(pars,xx)
                    pooled=np.interp(raw,pars['calibration']['x'],pars['calibration']['y'])
                    strat=np.empty(len(raw))
                    for group_id in np.unique(bins):
                        sel=bins==group_id;curve=pars['depth_calibrations'][str(group_id)]
                        strat[sel]=np.interp(raw[sel],curve['x'],curve['y'])
                    old=np.where(bins<3,pars['thresholds']['low'],pars['thresholds']['high'])
                    new=np.asarray(pars['depth_thresholds'])[bins]
                    for (j,_),f,g,h in zip(group,pooled>=old,strat>=old,strat>=new):
                        items[j][1][:]=[f,g,h,h]
                for record,flags in items:
                    for m,writer,keep in zip(MODES,out,flags):
                        if keep:
                            record.filter.clear();record.filter.add('PASS');writer.write(record);counts[m]+=1
                    if flags[3]:expected[gkey(record)]+=1
            if expected!=passing(paths[-1]):raise ValueError('Full ablation fails production v44 equivalence '+case+' '+assay)
            for p in paths[:-1]:pysam.tabix_index(str(p),preset='vcf',force=True)
            (directory/'VERIFIED.json').write_text(json.dumps({'complete_PASS_nonref_records':sum(expected.values()),'matched_production_v44':True,'other_counts':counts},indent=2)+'\n')
        score(assay,case,list(zip(MODES,paths)))
    print(case,flush=True)
if __name__=='__main__':
    os.environ['PATH']='/usr/local/opt/openjdk@17/bin:'+os.environ['PATH']
    with ThreadPoolExecutor(2) as pool:list(pool.map(run_case,[f'{s}-{n}' for n in (1,2) for s in PROTOCOL['external_donors']]))
