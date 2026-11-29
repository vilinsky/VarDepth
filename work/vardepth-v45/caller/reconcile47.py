"""Reconcile small, normalized diploid variants using read and panel evidence."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import pysam

HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'postlib'))
from context47 import count_fragments, gap_candidates, local_context, reference_and_bam, small_key

CHANNELS=('native','glimpse','glimpse-flat','pileup','pileup2','freebayes')
COVERAGES=('lowpass','wgs2','wgs8','wgs','wes','hybrid')
CONTEXT=('run1','run2','entropy','equivalent_span','GC','nearest_seed_bp','other_alleles_5bp')
FRAGMENTS=('log_ref','log_alt','minor_strand','alt_mq','alt_bq','alt_end','log_starts','log_ambiguous','alt_fraction')
PER_CHANNEL=('same_dosage','posterior','other_dosage','log10_ratio_ref','log_dp','log_alt_depth','gq')
NAMES=(('dosage','baseline_gt','indel_length','assay_wes','assay_hybrid','target')+CONTEXT+FRAGMENTS+
      tuple(f'{source}.{metric}' for source in CHANNELS for metric in PER_CHANNEL))


def digest(path):
    with open(path,'rb') as stream:
        h=hashlib.sha256()
        for data in iter(lambda:stream.read(1 << 20),b''):h.update(data)
        return h.hexdigest()


def record_genotype(call):
    gt=call.get('GT')
    return gt if gt and len(gt)==2 and None not in gt else (None,None)


def simple_record(row, reference):
    genotype=record_genotype(row.samples[0])
    called=set(genotype)-{None,0}
    if len(called)!=1:return None
    index=next(iter(called))
    key=small_key(row.start,row.ref,row.alleles[index],reference)
    return (key,genotype.count(index)) if key else None


def pass_variant(row):
    gt=record_genotype(row.samples[0])
    return None not in gt and any(gt) and not set(row.filter)-{'PASS','.'}


def coverage_bed(path,chrom,n):
    cov=np.zeros(n,dtype=np.bool_)
    if path is not None:
        import gzip
        op=gzip.open if str(path).endswith('.gz') else open
        with op(path,'rt') as stream:
            for line in stream:
                f=line.split()
                if f and f[0]==chrom:cov[int(f[1]):int(f[2])]=True
    return cov


def field(values,index):
    return values[index] if values and len(values)>index and values[index] is not None else np.nan


def value(sample,key):
    observed=sample.get(key)
    return float(observed) if observed is not None else np.nan


@dataclass(frozen=True)
class Channel:
    dosage: int
    probabilities: tuple
    log_likelihood: tuple
    depth: float
    support: float
    quality: float

    def features(self,dose):
        q = self.log_likelihood
        variant = self.probabilities
        ratio = np.clip(q[dose]-q[0],-100,100)
        return (int(self.dosage==dose),variant[dose],variant[3-dose],ratio,
                np.log1p(self.depth),np.log1p(self.support),self.quality)

    @property
    def proposed(self):
        return self.dosage>0 or max(np.nan_to_num(self.probabilities[1:],nan=0.))>=.08


def channel_row(row,index):
    sample=row.samples[0]
    gt=record_genotype(sample)
    dose=gt.count(index) if all(a in (0,index) for a in gt) else -1
    triplet=(0,index*(index+1)//2,index*(index+1)//2+index)
    gp=sample.get('GP')
    likelihood=sample.get('PL')
    scale=-.1
    if likelihood is None:
        likelihood=sample.get('GL')
        scale=1
    lp=tuple(scale*field(likelihood,i) for i in triplet)
    depth=value(sample,'ADP') if sample.get('ADP') is not None else value(sample,'DP')
    alt=field(sample.get('AAD') or sample.get('AD'),index)
    if np.isnan(alt):alt=value(sample,'AO') if isinstance(sample.get('AO'),(float,int)) else field(sample.get('AO'),index-1)
    return Channel(dose,tuple(field(gp,i) for i in triplet),lp,depth,alt,value(sample,'GQ'))


def gather(path,sample,reference,chrom,start,stop):
    values={}
    with pysam.VariantFile(path) as stream:
        if list(stream.header.samples)!=[sample]:
            raise ValueError(f'Unexpected sample in {Path(path).name}')
        for row in stream.fetch(chrom,max(0,start-512),min(len(reference),stop+512)):
            for index,alt in enumerate(row.alts or (),1):
                key=small_key(row.start,row.ref,alt,reference)
                if key is None or not start<=key[0]<stop:continue
                entry=channel_row(row,index)
                if key in values:
                    # Evidence for the same representation is correlated. Prefer the strongest record.
                    old=values[key]
                    if (entry.proposed,np.nan_to_num(entry.depth),np.nan_to_num(entry.quality)) <= (old.proposed,np.nan_to_num(old.depth),np.nan_to_num(old.quality)):
                        continue
                values[key]=entry
    return values


def originals(path,sample,reference,chrom,begin,end):
    """Collect PASS variants and their simple keys. Overlapping complex records remain indivisible."""
    simple={}
    immutable=[]
    with pysam.VariantFile(path) as stream:
        if list(stream.header.samples)!=[sample]:raise ValueError('Unexpected baseline sample')
        header=stream.header.copy()
        for row in stream.fetch(chrom,begin,end):
            if not begin<=row.start<end or not pass_variant(row):continue
            key=simple_record(row,reference)
            if key is None or not begin<=key[0][0]<end:immutable.append(row)
            else:
                simple.setdefault(key[0],[]).append((key[1],row))
    for key in tuple(simple):
        if len(simple[key])>1:
            immutable.extend(row for _,row in simple.pop(key))
        else:simple[key]=simple[key][0]
    return header,simple,immutable


def geometry(keys):
    """Distance and density of proposed small variants, grouping by anchor."""
    from bisect import bisect_left,bisect_right
    positions=sorted(key[0] for key in keys)
    return {
        pos:(min(pos-positions[i-1] if i else 100,positions[j]-pos if j<len(positions) else 100,100),
             bisect_right(positions,pos+5)-bisect_left(positions,pos-5)-1)
        for pos in set(positions) for i,j in [(bisect_left(positions,pos),bisect_right(positions,pos))]
    }


def build_table(baseline,sources,bam_path,reference_path,sample,chrom,start,stop,assay,capture):
    if assay not in COVERAGES:
        raise ValueError('Unknown assay')
    if assay in ('wes','hybrid') and not capture:
        raise ValueError('Supply the capture design for WES and hybrid')
    if set(sources)-set(CHANNELS):
        raise ValueError('Unknown evidence channel')
    with pysam.AlignmentFile(bam_path,reference_filename=str(reference_path)) as bam:
        reference=reference_and_bam(reference_path,bam,chrom)
        if not 0<=start<stop<=len(reference):raise ValueError('Invalid region')
        if {group.get('SM') for group in bam.header.to_dict().get('RG',[])}!={sample}:
            raise ValueError('BAM read groups do not identify the requested sample')
        target=coverage_bed(capture,chrom,len(reference))
        _,current,immutable=originals(baseline,sample,reference,chrom,start,stop)
        channels={name:gather(path,sample,reference,chrom,start,stop) for name,path in sources.items()}
        observed=gap_candidates(bam,reference,chrom,start,stop)
        keys=set(current)|observed|{key for values in channels.values() for key,e in values.items() if e.proposed}
        fragment=count_fragments(bam,reference,chrom,start,stop,keys)
    positions=geometry(keys)
    matrix=[]; catalog=[]
    missing=(np.nan,)*len(PER_CHANNEL)
    for key in sorted(keys):
        pos,ref,alt=key
        refs,alts,reverse,mq,bq,tail,starts,ambig=fragment[key]
        common=(abs(len(ref)-len(alt)),int(assay=='wes'),int(assay=='hybrid'),int(target[pos]),
                *local_context(reference,key),*positions[pos],
                math.log1p(refs),math.log1p(alts),min(reverse,alts-reverse)/alts if alts else np.nan,
                mq if alts else np.nan,bq if alts else np.nan,tail if alts else np.nan,
                math.log1p(starts),math.log1p(ambig),alts/(refs+alts) if refs+alts else np.nan)
        dosage=current.get(key,(0,))[0]
        evidence=[channels.get(name,{}).get(key) for name in CHANNELS]
        for dose in (1,2):
            matrix.append((dose,int(dosage==dose),*common,
                           *(v for e in evidence for v in (e.features(dose) if e else missing))))
        catalog.append((pos,ref,alt,dosage,refs,alts,int(key in observed)))
    return np.asarray(matrix,dtype=np.float32).reshape(-1,len(NAMES)),catalog,len(immutable)


def save_table(path, matrix,catalog,meta):
    with tempfile.NamedTemporaryFile(dir=path.parent) as handle:
        np.savez_compressed(handle,x=matrix,catalog=np.array(catalog,dtype=str).reshape(-1,7),
                            metadata=json.dumps(meta,allow_nan=False))
        handle.flush()
        os.link(handle.name,path)


def read_table(path):
    with np.load(path,allow_pickle=False) as file:
        x=file['x'];meta=json.loads(str(file['metadata']))
        catalog=[(int(a),b,c,*map(int,(d,e,f,g))) for a,b,c,d,e,f,g in file['catalog']]
    if meta['features']!=list(NAMES) or x.shape!=(2*len(catalog),len(NAMES)):
        raise ValueError('An incompatible VarDepth feature table was supplied')
    return x,catalog,meta


def predict(model,x):
    """Evaluate a portable fitted logistic model or gradient-boosted tree ensemble."""
    if model['type']=='logistic':
        finite=np.where(np.isnan(x),model['fill'],x)
        scores=np.asarray((finite-model['center'])/model['scale'])@model['weights']+model['bias']
        return 1/(1+np.exp(-np.clip(scores,-60,60)))
    if model['type']!='hist':raise ValueError('Unknown model type')
    scores=np.full(len(x),model['intercept'],dtype=np.float64)
    x=x.astype(np.float64)
    for tree in model['trees']:
        pending=[(0,np.arange(len(x)))]
        while pending:
            index,rows=pending.pop()
            if not len(rows):
                continue
            node=tree[index]
            if len(node)==1:
                scores[rows]+=node[0]
                continue
            feature,threshold,missing_left,left,right=node
            values=x[rows,feature]
            choose_left=np.where(np.isnan(values),missing_left,values <= (np.inf if threshold is None else threshold))
            pending.extend(((left,rows[choose_left]),(right,rows[~choose_left])))
    return 1/(1+np.exp(-np.clip(scores,-60,60)))


def selected_features(matrix,policy):
    matrix=matrix.copy()
    for name in policy.get('excluded_features', []):
        matrix[:,NAMES.index(name)]=np.nan
    for channel in CHANNELS:
        if channel not in policy['channels']:
            start=NAMES.index(channel+'.same_dosage')
            matrix[:,start:start+len(PER_CHANNEL)]=np.nan
    return matrix


def ranking(matrix,catalog,policy):
    matrix=selected_features(matrix,policy)
    scores=np.zeros((len(catalog),2))
    for typ in ('snp','indel'):
        ids=[i for i,(_,ref,alt,*_) in enumerate(catalog) if (len(ref)!=len(alt))==(typ=='indel')]
        if not ids:continue
        index=np.asarray(ids)
        scores[index]=predict(policy['models'][typ],matrix[2*index[:,None]+np.arange(2)].reshape(-1,matrix.shape[1])).reshape(-1,2)
    return matrix,scores


def decisions(matrix,catalog,policy,assay,ranked=None):
    if ranked is None:
        ranked=ranking(matrix,catalog,policy)
    matrix,scores=ranked
    keep, new={},[]
    counts=Counter()
    for i,(pos,ref,alt,old,refs,alts,novel_gap) in enumerate(catalog):
        key=pos,ref,alt
        mode='indel' if len(ref)!=len(alt) else 'snp'
        rule=policy['rules'][assay].get(mode)
        if rule is None:
            if old:keep[key]=old
            continue
        row=scores[i]; best=int(np.argmax(row))+1
        if old:
            if best!=old and row[best-1]>=rule['switch'] and row[best-1]-row[old-1]>=rule['margin']:
                keep[key]=best;counts['switch_'+mode]+=1
            elif row[old-1]>=rule['keep']:
                keep[key]=old
            else:
                counts['drop_'+mode]+=1
        elif row[best-1]>=rule['add']:
            inputs=matrix[2*i]
            has_evidence=any(np.isfinite(inputs[NAMES.index(name+'.posterior')]) for name in policy['channels'])
            if novel_gap and not has_evidence and alts<rule.get('singleton_min',2):
                continue
            if mode=='indel' and rule.get('repeat_guard') and max(inputs[NAMES.index('run1')],inputs[NAMES.index('run2')]-2)>=6 and alts<2:
                columns=[NAMES.index(name+'.posterior') for name in ('glimpse','glimpse-flat')]
                supports_dosage=np.any(matrix[2*i+best-1,columns]>=.90)
                if not supports_dosage or refs>=3:
                    continue
            new.append((float(row[best-1]),best,key,refs,alts))
    return keep,new,scores,counts


def write(baseline,reference,output,chrom,start,stop,sample,keep,add,scores,catalog,policy,stats):
    header,current,immutable=originals(baseline,sample,reference,chrom,start,stop)
    header.add_meta('VarDepth_context_policy_sha256',value=digest(policy))
    header.formats.add('V47P',1,'Float','Score for the selected diploid genotype from the v47 reconciliation model')
    header.info.add('V47',1,'String','v47 reconciliation change: added or genotype change')
    data={tuple(row[:3]):(i,row[4:6]) for i,row in enumerate(catalog)}
    records=list(immutable)
    occupied=np.zeros(stop-start+512,dtype=np.bool_)
    def fill(pos,length):
        occupied[max(0,pos-start):pos-start+length]=True
    for original in immutable:fill(original.start,len(original.ref))
    for key,dose in keep.items():
        before,row=current[key]
        records.append(row if dose==before else new_record(header,chrom,sample,key,dose,data[key][1],scores[data[key][0],dose-1],'genotype'))
        # A normalized replacement can move the coordinate; use the interval actually emitted.
        fill(records[-1].start,len(records[-1].ref))
    for confidence,dose,key,refs,alts in sorted(add,key=lambda row:(-row[0],row[2],row[1])):
        pos,ref,alt=key
        if occupied[pos-start:pos-start+len(ref)].any():
            stats['blocked_overlap']+=1
            continue
        records.append(new_record(header,chrom,sample,key,dose,(refs,alts),confidence,'added'))
        fill(pos,len(ref));stats['add_indel' if len(ref)!=len(alt) else 'add_snp']+=1
    with pysam.VariantFile(output,'wz',header=header) as stream:
        for row in sorted(records,key=lambda r:(r.start,r.alleles)):
            row.translate(header);stream.write(row)
    pysam.tabix_index(str(output),preset='vcf')
    return len(records)


def new_record(header,chrom,sample,key,dose,support,confidence,change):
    pos,ref,alt=key
    row=header.new_record(contig=chrom,start=pos,alleles=(ref,alt))
    row.filter.add('PASS'); row.info['V47']=change
    call=row.samples[sample]
    call['GT']=(0,1) if dose==1 else (1,1)
    call['V47P']=round(float(confidence),7)
    if 'AD' in header.formats:call['AD']=tuple(support)
    if 'DP' in header.formats:call['DP']=sum(support)
    return row


def apply(table_path,baseline,reference_path,policy_path,output,prepared=None,ranked=None):
    start_time=time.monotonic()
    x,catalog,meta=read_table(table_path) if prepared is None else prepared
    policy=json.loads(policy_path.read_text())
    if policy['schema']=='vardepth-context-selection-v1':
        policy=policy['assays'][meta['assay']]
    if policy['schema']!='vardepth-context-v1' or policy['features']!=list(NAMES):
        raise ValueError('Unsupported reconciliation model')
    if sorted(policy['channels'])!=sorted(meta['channels']):
        # A policy may mask existing feature channels. Every active channel must have been computed.
        if set(policy['channels'])-set(meta['channels']):raise ValueError('Missing evidence channel in table')
    if digest(baseline)!=meta['baseline_sha256'] or digest(reference_path)!=meta['reference_sha256']:
        raise ValueError('Feature table does not match baseline VCF and reference bytes')
    chrom,left,right=meta['region0']
    targets=[output,Path(str(output)+'.tbi'),Path(str(output)+'.json')]
    if any(p.exists() for p in targets):raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as d:
        temp=Path(d)/'out.vcf.gz'
        changes=Counter(); active=meta['assay']
        if all(v is None for v in policy['rules'][active].values()):
            shutil.copyfile(baseline,temp)
            shutil.copyfile(str(baseline)+'.tbi',str(temp)+'.tbi')
            n=None
        else:
            keep,add,scores,changes=decisions(x,catalog,policy,active,ranked)
            with pysam.FastaFile(reference_path) as f:reference=f.fetch(chrom).upper()
            n=write(baseline,reference,temp,chrom,left,right,meta['sample'],keep,add,scores,catalog,policy_path,changes)
        receipt=Path(d)/'audit.json'
        result={'assay':active,'output_sha256':digest(temp),'baseline_sha256':meta['baseline_sha256'],
                'policy_sha256':digest(policy_path),'records':n,'changes':dict(changes),
                'seconds':time.monotonic()-start_time,'region0':meta['region0']}
        receipt.write_text(json.dumps(result,indent=2)+'\n')
        created=[]
        try:
            for src,dest in zip([temp,Path(str(temp)+'.tbi'),receipt],targets):
                os.link(src,dest);created.append((src,dest))
        except OSError:
            for src,dest in reversed(created):
                if dest.exists() and os.path.samefile(src,dest):dest.unlink()
            raise
    return result


def source_paths(items):
    paths={}
    for text in items:
        name,sep,path=text.partition('=')
        if not sep or name in paths or name not in CHANNELS:
            raise ValueError('Supply each known input channel once as channel=VCF')
        paths[name]=Path(path)
    return paths


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare')
    for k in ('baseline','reference','bam','out'):
        prep.add_argument('--'+k,type=Path,required=True)
    for k in ('sample','chrom','assay'):
        prep.add_argument('--'+k,required=True)
    for k in ('begin','end'):
        prep.add_argument('--'+k,type=int,required=True)
    prep.add_argument('--capture',type=Path)
    prep.add_argument('--evidence',action='append',default=[])
    run=sub.add_parser('apply')
    for k in ('baseline','reference','table','policy','out'):
        run.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if a.command=='apply':
        print(json.dumps(apply(a.table,a.baseline,a.reference,a.policy,a.out)))
    else:
        channels=source_paths(a.evidence); started=time.monotonic()
        matrix,catalog,n=build_table(a.baseline,channels,a.bam,a.reference,a.sample,a.chrom,a.begin,a.end,a.assay,a.capture)
        meta={'sample':a.sample,'region0':[a.chrom,a.begin,a.end],'assay':a.assay,'channels':sorted(channels),
              'features':list(NAMES),'evidence_sha256':{k:digest(path) for k,path in channels.items()},
              'baseline_sha256':digest(a.baseline),'reference_sha256':digest(a.reference),
              'bam_sha256':digest(a.bam),'immutable_pass':n,'seconds':time.monotonic()-started}
        save_table(a.out,matrix,catalog,meta)
        print(json.dumps(dict(meta,candidates=len(catalog))))


if __name__=='__main__':
    main()
