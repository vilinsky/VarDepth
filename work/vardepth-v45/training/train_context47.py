"""Fit small-variant genotype arbitration on disjoint training and calibration intervals."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pysam
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'caller'))
from reconcile47 import (CHANNELS, CONTEXT, FRAGMENTS, NAMES, COVERAGES, coverage_bed, read_table,
                          record_genotype, selected_features, ranking, small_key, digest)
from train_sparse46 import export


def truth_for(path,reference,callable_bed,chrom,sample,begin,end):
    with pysam.FastaFile(reference) as f:sequence=f.fetch(chrom).upper()
    confident=coverage_bed(callable_bed,chrom,len(sequence))
    ambiguous=np.zeros_like(confident)
    keys={}
    with pysam.VariantFile(path) as truth:
        if list(truth.header.samples)!=[sample]:
            raise ValueError('Truth and calibration sample differ')
        for row in truth.fetch(chrom,max(0,begin-512),min(len(sequence),end+512)):
            gt=record_genotype(row.samples[0])
            if None in gt or not any(gt) or set(row.filter)-{'PASS','.'}:continue
            unique=set(gt)-{0}
            key=small_key(row.start,row.ref,row.alleles[next(iter(unique))],sequence) if len(unique)==1 else None
            if key is not None:
                keys[key]=sum(a!=0 for a in gt)
            if key is None or len(row.ref)>1 or any(len(row.alleles[i])!=1 for i in unique):
                p=key[0] if key else row.start
                ambiguous[max(0,p-8):p+len(row.ref)+9]=True
    return keys,confident,ambiguous


def labels(catalog,truth,confident,ambiguous):
    results=np.full((len(catalog),2),-1,np.int8)
    for i,(pos,ref,alt,*_) in enumerate(catalog):
        key=pos,ref,alt
        if not confident[pos]:continue
        dose=truth.get(key)
        if dose:
            results[i]=[int(dose==1),int(dose==2)]
        elif not ambiguous[pos]:
            results[i]=[0,0]
    return results


def fit_one(x,y,kind):
    if len(set(y))!=2:raise ValueError('Insufficient training labels')
    if kind=='logistic':
        fill=[float(np.median(col[np.isfinite(col)])) if np.isfinite(col).any() else 0. for col in x.T]
        features=np.where(np.isnan(x),fill,x)
        center=features.mean(axis=0); scale=features.std(axis=0)
        scale[scale<.0001]=1.
        norm=(features-center)/scale
        fit=LogisticRegression(C=.8,max_iter=500).fit(norm,y)
        return {'type':kind,'fill':fill,'center':center.tolist(),'scale':scale.tolist(),
                'weights':fit.coef_[0].tolist(),'bias':float(fit.intercept_[0])}
    size=95 if kind=='hist' else 60
    fit=HistGradientBoostingClassifier(max_iter=size,max_leaf_nodes=7,min_samples_leaf=24,
                                       learning_rate=.06,l2_regularization=3,random_state=73).fit(x,y)
    return {'type':'hist',**export(fit)}


def masks(catalog):
    pos=np.array([r[0] for r in catalog])
    indel=np.array([len(r[1])!=len(r[2]) for r in catalog])
    return pos,indel


def rule_option(add,keep=None,switch=None,margin=.16,singleton_min=2):
    return dict(add=add,keep=add if keep is None else keep,
                switch=max(.65,add) if switch is None else switch,margin=margin,singleton_min=singleton_min)


def choose_rule(scores,catalog,label,subset,guard=0.):
    """Select an approximate calibration rule. RTG is used for final decisions."""
    idx=np.flatnonzero(subset & (label[:,0]>=0))
    if not len(idx):return None,None
    old=np.asarray([catalog[i][3] for i in idx]);probability=scores[idx]
    true=np.argmax(label[idx],axis=1)+1
    true[~label[idx].any(axis=1)]=0
    slots=np.arange(len(idx));best=probability.argmax(1)+1
    ntruth=int(np.count_nonzero(true))
    if not ntruth:return None,None
    pbest=probability[slots,best-1];pold=probability[slots,np.maximum(old-1,0)]
    def metrics(call):
        tp=np.count_nonzero((call==true)&(true>0))
        k=np.count_nonzero(call)
        return 2*tp/(k+ntruth),tp/ntruth,int(k),int(tp)
    base=metrics(old); winner=base;policy=None
    for add,keep,margin in product((.45,.55,.65,.75,.85,.93),(.25,.40,.55,.70,.85),(.08,.18,.30)):
        chosen=np.where(old, np.where(pold>=keep,old,0), np.where(pbest>=add,best,0))
        switch=(old>0)&(best!=old)&(pbest>=max(.65,add))&(pbest-pold>=margin)
        chosen[switch]=best[switch]
        result=metrics(chosen)
        if result[:2]>winner[:2] and result[1]>=base[1]-guard:
            winner=result;policy=rule_option(add,keep,margin=margin,singleton_min=1)
    return policy,{'baseline':base,'chosen':winner,'simple_truth_rows':ntruth,'labelled_rows':len(idx)}


def build(tables,truth,reference,bed,chrom,begin,split,end,channels,kind,excluded):
    loaded={name:read_table(path) for name,path in tables.items()}
    sample=next(iter(loaded.values()))[2]['sample']
    truth_catalog,confident,ambiguous=truth_for(truth,reference,bed,chrom,sample,begin,end)
    policy={'schema':'vardepth-context-v1','channels':list(channels),'features':list(NAMES),
            'excluded_features':list(excluded),'models':{},'rules':{},'training_sample':sample,
            'training_interval0':[chrom,begin,split],'calibration_interval0':[chrom,split,end],
            'training_input_sha256':{name:digest(path) for name,path in tables.items()}}
    training=defaultdict(list); activity={}
    for name,(x,c,meta) in loaded.items():
        if meta['sample']!=sample or meta['assay']!=name or meta['region0']!=[chrom,begin,end]:
            raise ValueError('Loading a nonregistered table into calibration')
        if set(channels)-set(meta['channels']):raise ValueError('Missing an active source in calibration')
        l=labels(c,truth_catalog,confident,ambiguous)
        pos,indel=masks(c)
        filtered=selected_features(x,policy)
        features=filtered.reshape(-1,2,len(NAMES))
        for mode,condition in [('indel',indel),('snp',~indel)]:
            idx=np.flatnonzero((pos<split)&condition&(l[:,0]>=0))
            training[mode].append((features[idx].reshape(-1,len(NAMES)),l[idx].reshape(-1)))
        activity[name]=l
    with threadpool_limits(limits=1):
        for mode,array in training.items():
            x=np.concatenate([pair[0] for pair in array]);y=np.concatenate([pair[1] for pair in array])
            policy['models'][mode]=fit_one(x,y,kind)
    provenance={}
    for name,(x,c,meta) in loaded.items():
        pos,indel=masks(c)
        _,scores=ranking(x,c,policy)
        rule={}
        provenance[name]={}
        for mode,condition in [('indel',indel),('snp',~indel)]:
            rule[mode],provenance[name][mode]=choose_rule(scores,c,activity[name],(pos>=split)&condition)
        policy['rules'][name]=rule
    return policy,provenance


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table',action='append',required=True)
    p.add_argument('--truth',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--confident',type=Path,required=True)
    p.add_argument('--interval',nargs=3,type=int,required=True,metavar=('BEGIN','SPLIT','END'))
    p.add_argument('--chrom',required=True)
    p.add_argument('--channels',nargs='+',choices=CHANNELS,required=True)
    p.add_argument('--model',choices=('logistic','hist','hist-regularized'),default='hist')
    p.add_argument('--without',choices=('context','fragment'),action='append',default=[])
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    tables={name:Path(path) for name,path in map(lambda x:x.split('=',1),a.table)}
    excluded=set()
    for name in a.without:excluded.update(CONTEXT if name=='context' else FRAGMENTS)
    policy,report=build(tables,a.truth,a.reference,a.confident,a.chrom,*a.interval,a.channels,a.model,sorted(excluded))
    with a.out.open('x') as file:
        file.write(json.dumps(policy,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(report,allow_nan=False))
