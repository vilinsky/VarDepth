"""Fit sparse-indel specialists on tagged HG005 sensitivity calls and RTG query labels."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pysam
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'filter'))
from features43 import NAMES as BASE_NAMES, depth_profile, features, key_and_kind
from policy44 import decisions
from regions45 import IndelRegions
from sparse46 import ASSAYS, NAMES, probability, supplementary


def digest(path):
    with Path(path).open('rb') as handle:
        h = hashlib.sha256()
        for part in iter(lambda:handle.read(1<<20),b''):
            h.update(part)
    return h.hexdigest()


def labelled(case, capture, profiles, width):
    source, query = Path(case['source']),Path(case['query'])
    if source not in profiles:
        profiles[source] = depth_profile(source,width)
    context = profiles[source]
    # Both historical tags (source and serial) and newer window-qualified tags
    # begin with the source digest. Compare the locus and GT on every matched row.
    prefix = f"vd45_{digest(source)[:20]}_"
    labels = {}
    for y,name in [(1,'tp.vcf.gz'),(0,'fp.vcf.gz')]:
        with pysam.VariantFile(Path(case['vcfeval'])/name) as stream:
            for v in stream:
                if v.chrom!=case['chrom'] or not v.id or not v.id.startswith(prefix):
                    raise ValueError('Expected stable query row IDs from training/label_indel45.py')
                if v.id in labels:
                    raise ValueError('Duplicate RTG label')
                labels[v.id] = (y, v.start, v.alleles, tuple(sorted(v.samples['HG005']['GT'])))
    matched=set(); xs=[]; ys=[]
    with pysam.VariantFile(query) as stream:
        if list(stream.header.samples)!=['HG005']:
            raise ValueError('This protocol trains only on HG005')
        for v in stream.fetch(case['chrom'],case['start'],case['end']):
            if not v.id or not v.id.startswith(prefix):
                raise ValueError('Query row does not originate from the declared source and window')
            if v.id not in labels or not case['start']<=v.start<case['end']:
                continue
            if case['assay']!='lowpass' and capture.contains(v.chrom,v.start):
                continue
            if key_and_kind(v,'HG005')[1]!=1:
                continue
            if v.id in matched:
                raise ValueError('Repeated tagged query ID')
            y, position, alleles, gt = labels[v.id]
            if (v.start, v.alleles, tuple(sorted(v.samples['HG005']['GT']))) != (position, alleles, gt):
                raise ValueError('RTG query label disagrees with original position, alleles or genotype')
            matched.add(v.id)
            xs.append(features(v,'HG005',context.get((v.chrom,v.start//width),np.nan))+supplementary(v,'HG005'))
            ys.append(y)
    return np.asarray(xs,dtype=np.float32).reshape(-1,len(NAMES)),np.asarray(ys,dtype=np.int8)


def f1(y, pred):
    return float(2 * np.sum((y==1)&pred)/max(1,y.sum()+pred.sum()))


def export(fit):
    trees=[]
    for predictors in fit._predictors:
        tree=[]
        for n in predictors[0].nodes:
            if n['is_leaf']:
                tree.append([float(n['value'])])
            else:
                # sklearn uses +infinity for a split on missingness alone.
                threshold = float(n['num_threshold'])
                tree.append([int(n['feature_idx']),None if threshold == np.inf else threshold,bool(n['missing_go_to_left']),
                             int(n['left']),int(n['right'])])
        trees.append(tree)
    return {'intercept':float(fit._baseline_prediction.item()),'trees':trees}


def run(args):
    manifest=json.loads(args.manifest.read_text()); parent=json.loads(args.base.read_text())
    capture=IndelRegions(args.capture); profiles={}; outcome={}; metrics={}
    for assay in ASSAYS:
        dataset={}; provenance=[]
        for split,chrom in [('train','chr16'),('calibration','chr14')]:
            selected=[r for r in manifest[split] if r['assay']==assay]
            bounds=sorted((r['start'],r['end']) for r in selected)
            if bounds!=[(22000000,32000000),(45000000,75000000)] or any(r['chrom']!=chrom for r in selected):
                raise ValueError(f'Unregistered {split} windows for {assay}')
            mats=[labelled(r,capture,profiles,parent['context_window_bp']) for r in selected]
            x=np.concatenate([m[0] for m in mats]);y=np.concatenate([m[1] for m in mats]);dataset[split]=(x,y)
            for r in selected:
                provenance.append({k:r[k] for k in ('chrom','start','end')} | {
                    'split':split, 'query_sha256':digest(r['query']), 'profile_source_sha256':digest(r['source']),
                    'tp_sha256':digest(Path(r['vcfeval'])/'tp.vcf.gz'),'fp_sha256':digest(Path(r['vcfeval'])/'fp.vcf.gz')})
        x,y=dataset['train'];z,t=dataset['calibration']; before=decisions(parent['classes']['INDEL'],z[:,:len(BASE_NAMES)],parent['coverage_bins'])[0]
        sizes={s:{'tp':int(v[1].sum()),'fp':int(len(v[1])-v[1].sum())} for s,v in dataset.items()}
        report={'labels':sizes,'before_calibration_label_f1':f1(t,before),'files':provenance}
        outcome[assay]=None
        if min(sizes['train'].values())>=50 and min(sizes['calibration'].values())>=25:
            fit=HistGradientBoostingClassifier(max_iter=80,learning_rate=.08,max_leaf_nodes=8,min_samples_leaf=60,
                                                l2_regularization=8,early_stopping=False,random_state=4601)
            with threadpool_limits(limits=1):
                fit.fit(x,y)
                skl=fit.predict_proba(z)[:,1]
            candidate=export(fit); p=probability(candidate,z)
            if not np.allclose(p,skl,rtol=1e-12,atol=1e-12):
                raise ValueError('Portable inference disagrees with the fitted classifier')
            options=[(f1(t,p>=cut),-abs(cut-.5),cut) for cut in np.arange(2,39)/40]
            best,_,cut=max(options);candidate['threshold']=float(cut)
            report.update(calibration_label_f1=best,threshold=float(cut))
            if best>report['before_calibration_label_f1']:
                outcome[assay]=candidate
        report['selected']=outcome[assay] is not None;metrics[assay]=report
        print(assay,sizes,report['before_calibration_label_f1'],report.get('calibration_label_f1'),report.get('threshold'),flush=True)
    data={'schema':'vardepth-sparse-indel-v1','feature_names':NAMES,'assays':outcome,
          'parent_sha256':{'lowpass':digest(args.base),'wes':digest(args.high_model),'hybrid':digest(args.high_model)},
          'training':metrics,'training_capture_sha256':capture.sha256}
    encoded=json.dumps(data,separators=(',',':'),allow_nan=False)+'\n'
    with args.output.open('x') as w:
        w.write(encoded)
    with args.report.open('x') as w:
        json.dump({'model_sha256':digest(args.output),'assays':metrics},w,indent=2,allow_nan=False);w.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','capture','base','high-model','output','report'):
        p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
