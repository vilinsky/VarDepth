"""Truth-blind inference with the fixed policies. No truth file or score is used in this program."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
REPO=ROOT/'base'
BENCH=REPO/'benchmark'
sys.path[:0]=[str(BENCH/'pilot47'),str(BENCH/'pilot48')]
from run47 import invoke
from evidence47 import ensure_glimpse,one as evidence
from drive48 import split_study,SOURCES
from split_tables47 import run as split_features
from build_tables47 import one as table

def phase(study):
    return ensure_glimpse(ROOT,study)

def call(study,assay,wait_assembly=0):
    start=time.monotonic()
    d=study/'data'; log=study/(assay+'-run.log'); policy=ROOT/'package/v47-policy.json'; policy48=ROOT/'package/v48-policy.json'
    meta=json.loads((d/'INPUTS.json').read_bytes());sample=meta['sample']
    def run(args):return invoke([sys.executable,*args],log)
    plan=phase(study)
    def native():
        if (study/'native'/assay/'FINAL.json').exists():return
        if platform.system()=='Darwin' or os.environ.get('VARDEPTH_BUILD_PANEL_IO')=='1':run([ROOT/'native_mac.py','--root',study,'--mode',assay,'--threads','2'])
        else:run([BENCH/'pilot47/run_native.py','--caller',REPO/'caller','--root',study,'--mode',assay,'--threads','2'])
    with ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(native)]
        jobs += [pool.submit(evidence,ROOT,study,assay,kind,plan) for kind in SOURCES]
        for job in as_completed(jobs): job.result()
    orig=study/'base'/assay;orig.mkdir(parents=True,exist_ok=True)
    v46=orig/'calls.vcf.gz'; sensitive=orig/'sensitivity.vcf.gz'
    if not sensitive.exists():run([REPO/'filter/select_calls42.py','--profile','sensitivity','--source',study/'raw'/assay/'calls.vcf.gz','--output',sensitive])
    if not (orig/'calls.vcf.gz.filter.json').exists():
        cmd=[REPO/'filter/apply46r.py','--source',sensitive,'--output',v46,'--assay',assay]
        if assay in ('wes','hybrid'):cmd+=['--capture',d/'capture.bed']
        run(cmd)
    split=split_study(ROOT,study)
    split_features(ROOT,study,split,assay,SOURCES)
    rule=json.loads(policy.read_bytes())['assays'][assay]
    prepared=split if rule.get('baseline_view','original')=='split' else study
    if prepared==study:
        (study/'tables').mkdir(exist_ok=True); table(ROOT,study,assay,SOURCES)
    v47=study/'v47'/(assay+'.vcf.gz'); v47.parent.mkdir(exist_ok=True)
    if not Path(str(v47)+'.json').exists():run([REPO/'caller/reconcile47.py','apply','--baseline',prepared/'base'/assay/'calls.vcf.gz',
        '--reference',d/'chr22.fa','--table',prepared/'tables'/(assay+'.npz'),'--policy',policy,'--out',v47])
    features=split/'tables'/(assay+'.npz');anchors=split/'anchors'/(assay+'.json')
    if not anchors.exists():run([REPO/'caller/anchored_reconcile48.py','prepare','--table',features,'--bam',d/(assay+'.bam'),'--reference',d/'chr22.fa','--out',anchors])
    p48=json.loads(policy48.read_bytes())[assay]; source=v47 if p48['source']=='v47' else split/'base'/assay/'calls.vcf.gz'
    v48=study/'v48'/(assay+'.vcf.gz');v48.parent.mkdir(exist_ok=True)
    if not Path(str(v48)+'.json').exists():run([REPO/'caller/anchored_reconcile48.py','apply','--table',features,'--evidence',anchors,'--source',source,'--reference',d/'chr22.fa','--policy',policy48,'--out',v48])
    args=['--assay','wgs30' if assay=='wgs' else assay,'--sample',sample]
    pre_assembly_wait=time.monotonic()
    waiting=0.
    if assay=='wgs':
        args+=['--reference',d/'chr22.fa','--bounds',*map(str,meta['holdout_bed0'])]
        for program in ('gatk','strelka'):
            src=study/'assembly'/program
            while not (src/'COMPLETE.json').is_file() and time.monotonic()-pre_assembly_wait<wait_assembly:
                time.sleep(3)
            if not (src/'COMPLETE.json').exists():raise RuntimeError('Complete matched WGS assemblies before adjudication')
            args+=['--'+program,src/'calls.vcf.gz','--'+program+'-reference',src/'reference.g.vcf.gz']
        waiting=time.monotonic()-pre_assembly_wait
    v50=study/'v50'/assay;v51=study/'v51'/assay
    v50_reads=['--bam',d/'wgs.bam'] if assay=='wgs' else []
    if not (v50/'RUN.json').exists():run([REPO/'caller/assembly50.py','--base',v48,'--out',v50,'--cycles','3',*v50_reads,*args])
    if not (v51/'RUN.json').exists():run([REPO/'caller/indel51.py','--base',v50/'cycle3.vcf.gz','--out',v51,'--cycle','10',*args])
    receipt=v51/'processing.json'
    if not receipt.exists():
        receipt.write_text(json.dumps(dict(wall_seconds_this_invocation=time.monotonic()-start-waiting,assembly_external_wait_seconds=waiting,system=platform.system(),sample=sample,assay=assay),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sets',nargs='+',required=True);p.add_argument('--modes',nargs='+',default=['hybrid']);p.add_argument('--jobs',type=int,default=2);p.add_argument('--wait-assembly',type=int,default=0);args=p.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    failures=[]
    with ThreadPoolExecutor(args.jobs) as pool:
        for mode in args.modes:
            js={pool.submit(call,ROOT/'study'/label,mode,args.wait_assembly):label for label in args.sets}
            for job in as_completed(js):
                try:job.result();print('Completed',js[job],mode,flush=True)
                except Exception as err:failures.append((js[job],mode,str(err)));print('Failed',*failures[-1],flush=True)
    if failures:sys.exit(1)
