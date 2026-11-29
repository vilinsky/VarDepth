"""Choose the WES operating point on original HG005 calibration windows using genomic RTG counts."""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pysam

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'benchmark'))
from compact45 import digest, run
import compact45
from targeted45 import read_counts
from indel_errors45 import count_metrics

CANDIDATES = [n/100 for n in range(15,71,5)]
WINDOWS = [(22_000_000,32_000_000),(45_000_000,75_000_000)]


def merged(rows):
    return count_metrics({field:sum(r[field] for r in rows) for field in ('query_tp','truth_tp','fp','fn')})


def prepare(raw, confident, start, end, directory):
    directory.mkdir()
    source=directory/'sensitive.vcf.gz'
    with pysam.VariantFile(raw) as reader, pysam.VariantFile(source,'wz',header=reader.header) as writer:
        if list(reader.header.samples)!=['HG005'] or 'V42OF' not in reader.header.info or 'V44P' in reader.header.formats:
            raise ValueError('Expected HG005 sensitivity VCF, prior to v44')
        for record in reader.fetch('chr14',start-50_000,end+50_000):
            writer.write(record)
    compact45.CHROM,compact45.BEGIN,compact45.END='chr14',start,end
    spans=compact45.intervals(confident)
    mask=directory/'confident.bed'
    mask.write_text(''.join(f'chr14\t{a}\t{b}\n' for a,b in spans))
    return source,mask


def evaluate(args,case):
    directory,source,conf,start,end,policy=case
    directory.mkdir()
    vcf=directory/'out.vcf.gz'; cli=REPO/'filter'
    if policy is None:
        script=[cli/'fast45.py','--model',cli/'model45_indel.json','--indel-regions',args.capture]
    else:
        script=[cli/'apply46.py','--assay','wes','--capture',args.capture,'--policy',policy]
    run([sys.executable,'-B',*script,'--source',source,'--output',vcf],directory/'filter.log')
    query=directory/'pass.vcf.gz'; compact45.evaluation_view(vcf,query)
    rtg=directory/'rtg'
    run([args.java,'-Xmx900m','-jar',args.rtg_jar,'vcfeval','--threads','1','--no-roc','--output-mode','split',
         '--region',f'chr14:{start-49999}-{end+50000}','-t',args.sdf,'-e',conf,'-b',args.truth,'-c',query,'-o',rtg],directory/'compare.log')
    return read_counts(rtg)['short_indels_1_50']


def main(args):
    model=json.loads(args.initial.read_text());method=model['assays']['wes']
    if method is None:
        raise ValueError('Initial fitted WES trees required')
    initial=method['threshold'];runs={}; variants={}
    with tempfile.TemporaryDirectory(dir=args.temp_dir) as tmp:
        work=Path(tmp)
        for cut in CANDIDATES:
            method['threshold']=cut; f=work/f'threshold-{cut:.2f}.json';f.write_text(json.dumps(model,allow_nan=False));variants[str(cut)]=f
        for start,end in WINDOWS:
            d=work/f'{start}-{end}';source,mask=prepare(args.source,args.confident,start,end,d)
            options={'v45':None,**variants};jobs=[(d/k,source,mask,start,end,v) for k,v in options.items()]
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
                measured=list(pool.map(lambda case:evaluate(args,case),jobs))
            runs[f'{start}-{end}']=dict(zip(options,measured))
            print(start,end,{k:round(r['f1'],5) for k,r in zip(options,measured)},flush=True)
    pooled={k:merged([q[k] for q in runs.values()]) for k in ('v45',*variants)}
    eligible=[cut for cut in CANDIDATES if pooled[str(cut)]['f1']>pooled['v45']['f1'] and
              all(q[str(cut)]['f1']>=q['v45']['f1'] for q in runs.values())]
    chosen=max(eligible,key=lambda cut:(pooled[str(cut)]['f1'],-abs(cut-initial))) if eligible else None
    if chosen is None:model['assays']['wes']=None
    else: method['threshold']=chosen
    provenance={'original_sha256':digest(args.initial),'criterion':'max pooled genomic F1 with both windows >= v45',
                'source_sha256':digest(args.source),'capture_sha256':digest(args.capture),'truth_sha256':digest(args.truth),
                'confident_sha256':digest(args.confident),'initial_threshold':initial,'selected_threshold':chosen,
                'rtg_jar_sha256':digest(args.rtg_jar),'windows':runs,'pooled':pooled}
    model['wes_genomic_calibration']={k:v for k,v in provenance.items() if k not in ('windows','pooled')}
    with args.output.open('x') as w: w.write(json.dumps(model,separators=(',',':'),allow_nan=False)+'\n')
    with args.report.open('x') as w: w.write(json.dumps(dict(**provenance,selected_model_sha256=digest(args.output)),indent=2,allow_nan=False)+'\n')
    print('Selected',chosen,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('initial','source','truth','confident','capture','sdf','rtg-jar','output','report'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--java',default='java');p.add_argument('--jobs',type=int,default=2);p.add_argument('--temp-dir',type=Path)
    args=p.parse_args(); main(args)
