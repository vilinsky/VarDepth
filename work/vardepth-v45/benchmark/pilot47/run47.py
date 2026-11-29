"""Prepare one native baseline, or run the independent matched benchmark tools."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

MODES=('lowpass','wgs2','wgs8','wgs','wes','hybrid')
HERE=Path(__file__).resolve().parent


def invoke(argv, log, cpus=None, *, stdout=None):
    command=[os.fspath(a) for a in argv]
    if cpus is not None:command=['taskset','-c',cpus,*command]
    start=time.monotonic()
    with open(log,'a') as f:
        f.write(shlex.join(command)+'\n');f.flush()
        if stdout is None:stdout=f
        subprocess.run(command,stdout=stdout,stderr=f,check=True)
    return time.monotonic()-start


def score(root, repo, study, mode, method, vcf, keep=False):
    dest=study/'scores'/(mode+'-'+method+'.json')
    if dest.exists():return
    output=study/'errors'/(mode+'-'+method)
    cmd=[sys.executable,HERE/'score47.py','--root',study,'--program',repo/'benchmark','--sdf',root/'chr22.sdf',
         '--jar',root/'package/RTG.jar','--method',method,'--coverage',mode,'--source',vcf,'--output',dest]
    if keep:cmd+=['--keep-errors',output]
    invoke(cmd, study/'scores'/('log-'+mode+'-'+method+'.txt'))


def native(root, repo, study, mode, cpus):
    stage=study/'logs';stage.mkdir(exist_ok=True)
    raw=study/'raw'/mode/'calls.vcf.gz'
    if not (study/'native'/mode/'FINAL.json').exists():
        invoke([root/'callenv/bin/python',HERE/'run_native.py','--root',study,'--caller',repo/'caller','--mode',mode,
                '--threads','2'], stage/('native-'+mode+'.log'), cpus)
    f=study/'base'/mode;f.mkdir(parents=True,exist_ok=True)
    log=stage/('filter-'+mode+'.log');select=repo/'filter/select_calls42.py'; filter_script=repo/'filter/apply46r.py'
    call, sensitive=f/'calls.vcf.gz',f/'sensitivity.vcf.gz'
    if not sensitive.exists():
        invoke([sys.executable,select,'--profile','sensitivity','--source',raw,'--output',sensitive],log,cpus)
    if not (f/'calls.vcf.gz.filter.json').exists():
        # Mid-depth whole genome modes exercise the same WGS recipe and its own site-local coverage checks.
        assay='wgs' if mode in ('wgs2','wgs8') else mode
        command=[sys.executable,filter_script,'--assay',assay,'--source',sensitive,'--output',call]
        if assay in ('wes','hybrid'):command+=['--capture',study/'data/capture.bed']
        invoke(command,log,cpus)
    score(root,repo,study,mode,'v46r',call,keep=study.name!='confirm')


def prepare(root, repo):
    ref=root/'study/reference/chr22.fa'
    if not (root/'chr22.sdf').exists():
        invoke(['java','-jar',root/'package/RTG.jar','format','-o',root/'chr22.sdf',ref],root/'sdf.log')
    for label in ('audit','development','confirm'):
        data=root/'study'/label/'data'
        if not (data/'panel.bcf.csi').exists():
            l,r=json.loads((data/'INPUTS.json').read_bytes())['input_bed0']
            vcf=data/'panel.bcf';log=root/('panel-'+label+'.log')
            invoke(['bcftools','view','--no-version','-r',f'chr22:{l+1}-{r}','-Ob','-o',vcf,root/'panel/panel.bcf'],log)
            invoke(['bcftools','index',vcf],log)
            invoke([sys.executable,HERE/'verify_panel.py','--data',data,'--panel',vcf,'--out',data/'HG002_PANEL.json'],log)
        (data.parent/'scores').mkdir(exist_ok=True)
        (data.parent/'errors').mkdir(exist_ok=True)


def comparators(root, repo, study, method, modes, cpus, keep_errors=False):
    trial=study/method
    run=[sys.executable,HERE/'comparator47.py',method,'--data',study/'data','--out',trial,
         '--cpus',cpus,'--threads',str(cpu_count(cpus)), '--modes',*modes]
    # A scorer failure must never interrupt a running comparator. Its receipt
    # still lets a later invocation retry just the scoring.
    pending=set(modes)
    failures={}
    with (study/(method+'.log')).open('a') as log:
        service=subprocess.Popen(run,stdout=log,stderr=subprocess.STDOUT)
        while pending:
            for mode in sorted(pending):
                folder=trial/mode
                if not (folder/'complete.json').is_file():
                    continue
                try:
                    score(root,repo,study,mode,method,folder/'calls.vcf.gz',keep=keep_errors or study.name=='audit')
                except Exception as error:
                    failures[mode]=str(error)
                pending.remove(mode)
            status=service.poll()
            if status is not None:
                if not any((trial/m/'complete.json').is_file() for m in pending):
                    break
                continue
            if pending:
                time.sleep(4)
        status=service.wait()
    if status or pending or failures:
        raise RuntimeError(f'{method} status {status}, score errors {failures}, unfinished modes {sorted(pending)}')


def cpu_count(cpus):
    return sum(int(y[-1])-int(y[0])+1 for y in [s.split('-') for s in cpus.split(',')])


def native_queue(root, repo, queue):
    remaining=list(queue)
    slots=['0-1','2-3','4-5','6-7','8-9','10-11']
    def launch(pool, cpu):
        region, mode=remaining.pop(0)
        return pool.submit(native,root,repo,root/'study'/region,mode,cpu),cpu,(region,mode)
    failures=[]
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        active=[launch(pool,cpu) for cpu in slots if remaining]
        while active:
            completed=next(as_completed([item[0] for item in active]))
            i=next(i for i,item in enumerate(active) if item[0]==completed)
            future,cpu,key=active.pop(i)
            try:future.result()
            except Exception as exc:
                failures.append(key);print('Failed',key,str(exc),flush=True)
            else:print('Finished',key,flush=True)
            if remaining:active.append(launch(pool,cpu))
    if failures:raise RuntimeError(f'Native baselines failed: {failures}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=['prepare','native','deepvariant','quilt2'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--set',choices=['audit','development','confirm'],default='confirm')
    parser.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    parser.add_argument('--cpus',default='12-15')
    a=parser.parse_args()
    root=a.root.resolve(); repo=root/'base'; study=root/'study'/a.set
    if a.kind=='prepare':prepare(root,repo)
    elif a.kind=='native':
        queue=[('development',m) for m in MODES]+[('audit',m) for m in ('lowpass','wgs','hybrid','wes')]+[('confirm',m) for m in MODES]
        native_queue(root,repo,queue)
    else: comparators(root,repo,study,a.kind,a.modes,a.cpus)
