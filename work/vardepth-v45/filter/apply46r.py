"""Limit v46 indel reranking to paired exchanges among v45 calls within each 1-Mb bin."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pysam
from apply44 import apply, sha
from canonical44 import scoring_input
from fast45 import PairedAudit
from features43 import features, key_and_kind
from regions45 import IndelRegions
from sparse46 import ASSAYS, SparsePolicy, probability, supplementary

FILTER=Path(__file__).resolve().parent
BLOCK=1_000_000
BUDGETS=(50,100,200,500)   # basis points of eligible indels per aligned bin


def parent_filter(source, target, assay, capture):
    if assay not in (*ASSAYS,'wgs') or (assay in ('wes','hybrid')) != (capture is not None):
        raise ValueError('Supply a capture BED exactly for WES and hybrid')
    parent=FILTER/('model44.json' if assay=='lowpass' else 'model45_indel.json')
    audit=PairedAudit();receipt=apply(source,target,parent,capture,record_audit=audit)
    if audit.pending is not None:raise ValueError('Unmatched parent audit')
    return receipt


def swaps(scores, passed, indices, budgets):
    """Each accepted replacement has a strictly larger score than its paired outgoing call."""
    inc=np.flatnonzero(~passed);out=np.flatnonzero(passed)
    inc=inc[np.argsort(-scores[inc],kind='stable')];out=out[np.argsort(scores[out],kind='stable')]
    maximum=min(len(inc),len(out),len(indices)*max(budgets)//10_000)
    useful=int(np.count_nonzero(scores[inc[:maximum]]>scores[out[:maximum]]))
    result={}
    for budget in budgets:
        count=min(useful,len(indices)*budget//10_000)
        result[budget]=set(indices[inc[:count]].tolist()+indices[out[:count]].tolist())
    return result


def rank_calls(parent_calls, parent_sha, assay, capture, directory, budgets):
    if any(b not in BUDGETS for b in budgets):raise ValueError('Invalid swap budget')
    model=SparsePolicy(FILTER/'model46_sparse.json',assay,parent_sha)
    if not model.active:raise ValueError('The frozen sparse model lacks this assay')
    scope=IndelRegions(capture) if capture else None
    flips={b:set() for b in budgets};accepted=[];xs=[];ids=[];last=None;counts=Counter()
    def flush():
        if not ids:return
        scores=probability(model.model,np.asarray(xs,dtype=np.float32))
        ranked=swaps(scores,np.asarray(accepted,dtype=bool),np.asarray(ids),budgets)
        for budget,indices in ranked.items():flips[budget].update(indices)
        counts.update(eligible=len(ids),parent_pass=sum(accepted),bins=1)
        accepted.clear();xs.clear();ids.clear()
    base=json.loads((FILTER/'model44.json').read_bytes());width=base['context_window_bp']
    with scoring_input(parent_calls,width,directory) as (sample,header,median,rows):
        if scope:scope.validate(header)
        for serial,(record,view) in enumerate(rows):
            block=(record.chrom,record.start//BLOCK)
            if block!=last:flush();last=block
            if view is None or 'V44OF' not in record.info or set(record.filter) not in ({'PASS'},{'V44LowConfidence'}):continue
            if scope and scope.contains(record.chrom,record.start):continue
            if key_and_kind(view,sample)[1]!=1:continue
            ids.append(serial);accepted.append('PASS' in record.filter)
            xs.append(features(view,sample,median.get((record.chrom,record.start//width),np.nan))+supplementary(view,sample))
        flush()
    return flips,dict(counts)


def write_calls(parent, dest, changes, assay, budget, policy_sha, transition_delta=None):
    invariant=hashlib.sha256();audit=PairedAudit();seen=set();net=Counter()
    with pysam.VariantFile(parent) as source:
        header=source.header.copy();header.add_meta('VarDepth_indel_reranking_sha256',value=policy_sha)
        header.add_meta('VarDepth_indel_swap_budget_bps',value=str(budget));header.add_meta('VarDepth_indel_reranking_assay',value=assay)
        with pysam.VariantFile(dest,'wz',header=header) as out:
            for i,rec in enumerate(source):
                before=audit(rec);rec.translate(header)
                if i in changes:
                    passed=set(rec.filter)=={'PASS'}
                    if not passed and set(rec.filter)!={'V44LowConfidence'}:raise ValueError('Unexpected parent FILTER')
                    rec.filter.clear();rec.filter.add('V44LowConfidence' if passed else 'PASS');seen.add(i)
                    net[rec.chrom,rec.start//BLOCK]+= -1 if passed else 1
                    if transition_delta is not None:
                        originally_passing=rec.info['V44OF'] in ('PASS','.','')
                        if originally_passing:transition_delta['demoted']+=1 if passed else -1
                        else:transition_delta['promoted']+= -1 if passed else 1
                after=audit(rec)
                if before!=after:raise ValueError('Reranking changed genotype, evidence or phase')
                invariant.update(after);out.write(rec)
    if audit.pending is not None or seen!=changes or any(net.values()):raise ValueError('Reranking invariant failed')
    pysam.tabix_index(str(dest),preset='vcf');return invariant.hexdigest()


def run(source, output, assay, capture=None, policy=FILTER/'model46r.json'):
    started=time.monotonic();cpu=time.process_time()
    if assay=='wgs':return parent_filter(source,output,assay,capture)
    policy=Path(policy);rule=json.loads(policy.read_bytes())
    if (rule.get('schema')!='vardepth-indel-swaps-v1' or rule['block_bp']!=BLOCK or
        rule['model46_sha256']!=sha(FILTER/'model46_sparse.json')):raise ValueError('Unsupported reranking policy')
    if assay not in ASSAYS:raise ValueError('Unknown assay')
    budget=rule['budget_basis_points'][assay]
    if budget==0:return parent_filter(source,output,assay,capture)
    target=Path(output);target.parent.mkdir(parents=True,exist_ok=True)
    targets=[target,Path(str(target)+'.tbi'),Path(str(target)+'.filter.json')]
    if any(t.exists() for t in targets):raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='.v46r-') as tmp:
        work=Path(tmp); old=work/'old.vcf.gz';r=parent_filter(source,old,assay,capture)
        changes,counts=rank_calls(old,r['model_sha256'],assay,capture,work,[budget]);new=work/'new.vcf.gz'
        policy_sha=sha(policy);deltas=Counter()
        invariant=write_calls(old,new,changes[budget],assay,budget,policy_sha,deltas)
        if invariant!=r['invariant_sha256']:raise ValueError('Reranked calls differ from parent invariant')
        counts_final=Counter(r['counts']);counts_final.update(deltas)
        r=dict(r,version='0.46.0-recall-dev1',output_sha256=sha(new),parent_output_sha256=r['output_sha256'],
               parent_wall_seconds=r['wall_seconds'],parent_cpu_seconds=r['cpu_seconds'],counts=dict(counts_final),
               wall_seconds=time.monotonic()-started,cpu_seconds=time.process_time()-cpu,
               reranking={'assay':assay,'policy_sha256':policy_sha,'budget_basis_points':budget,'pairs':len(changes[budget])//2,**counts})
        receipt=work/'receipt.json';receipt.write_text(json.dumps(r,indent=2)+'\n');linked=[]
        try:
            for src,dest in zip([new,Path(str(new)+'.tbi'),receipt],targets):os.link(src,dest);linked.append((src,dest))
        except OSError:
            for src,dest in reversed(linked):
                if dest.exists() and os.path.samefile(src,dest): dest.unlink()
            raise
    return r


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--assay',choices=(*ASSAYS,'wgs'),required=True);parser.add_argument('--capture',type=Path)
    parser.add_argument('--policy',type=Path,default=FILTER/'model46r.json')
    a=parser.parse_args();print(json.dumps(run(a.source,a.output,a.assay,a.capture,a.policy)))
