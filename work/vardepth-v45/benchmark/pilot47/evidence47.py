"""Gather reusable read-only and population likelihoods for VarDepth development."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import tempfile

from run47 import invoke


def ensure_glimpse(root, study):
    data=study/'data'; folder=study/'evidence'; folder.mkdir(exist_ok=True)
    meta=json.loads((data/'INPUTS.json').read_bytes())
    low,high=meta['holdout_bed0']; left,right=meta['input_bed0']
    core=f'chr22:{low+1}-{high}'; context=f'chr22:{left+1}-{right}'
    final=folder/'glimpse-reference.json'
    if not final.exists():
        seconds=invoke([root/'package/GLIMPSE2_split_reference','--reference',data/'panel.bcf','--map',data/'chr22.b38.gmap.gz',
                        '--input-region',context,'--output-region',core,'--output',folder/'panel'],folder/'split.log')
        paths=list(folder.glob('panel*.bin'))
        if len(paths)!=1:raise ValueError(f'Expected a unique GLIMPSE panel for {study.name}')
        final.write_text(json.dumps({'bin':str(paths[0]),'wall_seconds':seconds,'core':core,'context':context}))
    return json.loads(final.read_text()), meta


def pileup(bam, reference, context, folder, alternate, log):
    raw=folder/'mpileup.bcf'; dest=folder/'calls.vcf.gz'
    args=['bcftools','mpileup','-Ob','-f',reference,'-r',context,'-a','FORMAT/AD,FORMAT/ADF,FORMAT/ADR,FORMAT/DP',
          '-q','20','-Q','15','-d','500','-m','2','-F','0.03','-o',raw,bam]
    if alternate:args.insert(2,'--indels-2.0')
    run=invoke(args,log)
    run+=invoke(['bcftools','call','-m','-v','-f','GQ,GP','-Oz','-o',dest,raw],log)
    raw.unlink()
    return run


def freebayes(bam, reference, context, folder, log):
    raw=folder/'freebayes.vcf';dest=folder/'calls.vcf.gz'
    with raw.open('w') as output:
        # FreeBayes uses zero-based, half-open intervals.
        run=invoke(['freebayes','-f',reference,'-r',context,'--min-alternate-count','2',
                    '--min-alternate-fraction','0.08','--min-mapping-quality','20',
                    '--min-base-quality','15',bam],log,stdout=output)
    run+=invoke(['bcftools','sort','-Oz','-o',dest,raw],log);raw.unlink()
    return run


def one(root,study,mode,kind,plans):
    folder=study/'evidence'/mode/kind; folder.mkdir(parents=True,exist_ok=True)
    flag=folder/'complete.json'
    if flag.exists():return
    log=folder/'run.log';data=study/'data';bam=data/(mode+'.bam'); ref=data/'chr22.fa';g,meta=plans
    vcf=folder/'calls.vcf.gz'
    if kind.startswith('glimpse'):
        raw=folder/'imputed.bcf'
        command=[root/'package/GLIMPSE2_phase','--reference',g['bin'],'--bam-file',bam,'--ind-name',meta['sample'],
                 '--fasta',ref,'--contigs-fai',data/'chr22.fa.fai','--output',raw,'--seed','73']
        if kind=='glimpse':command+=['--call-indels']
        run=invoke(command,log)
        run+=invoke(['bcftools','view','-Oz','-o',vcf,raw],log)
        raw.unlink()
    elif kind=='freebayes':
        left,right=meta['input_bed0'];run=freebayes(bam,ref,f'chr22:{left}-{right}',folder,log)
    else:run=pileup(bam,ref,g['context'],folder,kind=='pileup2',log)
    run+=invoke(['bcftools','index','-tf',vcf],log)
    flag.write_text(json.dumps({'wall_seconds':run,'kind':kind,'coverage':mode})+'\n')


def main(root, labels, kinds, modes):
    tasks=[]
    for region in labels:
        study=root/'study'/region
        setup=ensure_glimpse(root,study)
        for mode in modes:
            tasks += [(root,study,mode,kind,setup) for kind in kinds]
    fails=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        future={pool.submit(one,*job):job[1:4] for job in tasks}
        for done in as_completed(future):
            job=future[done]
            try:done.result()
            except Exception as exc:
                fails.append(job);print('Failed',job,exc,flush=True)
            else:print('Completed',job,flush=True)
    if fails:raise RuntimeError(f'Evidence tasks failed: {fails}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--sets',nargs='+',default=['development','confirm'])
    parser.add_argument('--kinds',nargs='+',default=['glimpse','glimpse-flat','pileup','pileup2'])
    parser.add_argument('--modes',nargs='+',default=['lowpass','wgs2','wgs8','wgs','wes','hybrid'])
    a=parser.parse_args()
    main(a.root.resolve(),a.sets,a.kinds,a.modes)
