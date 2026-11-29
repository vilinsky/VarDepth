"""Run the exact v45 native caller on a regional core, then its frozen guard/post stages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def main(args):
    import pysam
    r=args.root.resolve(); c=args.caller.resolve(); d=r/'data'; mode=args.mode
    provenance=json.loads((d/'INPUTS.json').read_bytes())
    sample=provenance['sample']; lo,hi=provenance['holdout_bed0']
    assert 0<=lo<hi and (d/'test.bed').read_text()==f'chr22\t{lo}\t{hi}\n'
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    sys.path.insert(0,str(c))
    from native.runtime45 import private_runtime
    base=r/'native'/mode; base.mkdir(parents=True,exist_ok=True)
    raw=r/'raw'/mode
    native=base/'native.vcf.gz'; vcf=raw/'calls.vcf.gz'
    state={'sample':sample,'mode':mode,'core':f'chr22:{lo+1}-{hi}','padding':200000,'phase':False,
           'input_panel_sha256':sha(d/'panel.bcf'),'input_bam_sha256':sha(d/(mode+'.bam'))}
    if (base/'COMPLETE_NATIVE.json').exists():
        prior=json.loads((base/'COMPLETE_NATIVE.json').read_text());assert all(prior[k]==v for k,v in state.items()) and sha(native)==prior['output_sha256']
        state=prior
    else:
        with private_runtime(c,'RELEASE_LOCK.json','files',base) as (runtime,manifest,lock):
            state['caller_lock_sha256']=lock
            code=runtime/'native'; txt=[sys.executable,'-B',code/'caller/genome.py','--checkpoint',code/'model/read-model.pt','--trust-checkpoint',code/'model/fusion-model.pt','--config',code/'selected_config.json','--reference',d/'chr22.fa','--bam',sample+'='+str(d/(mode+'.bam')),'--region',state['core'],'--panel',d/'panel.bcf','--genetic-map',d/'chr22.b38.gmap.gz','--padding-bp','200000','--chunk-bp','4000000','--cpu-threads',str(args.threads),'--jobs','1','--component-jobs','1','--evidence-jobs','1','--device','cpu','--pairhmm-backend','cpu','--compact-neural','--neural-cpu-threads','1','--output',native,'--work-dir',base/'work']
            start=time.monotonic()
            with (base/'native.log').open('a') as f:subprocess.run([str(t) for t in txt],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
            if not Path(str(native)+'.tbi').exists():pysam.tabix_index(str(native),preset='vcf',force=True)
            state['native_wall_s']=time.monotonic()-start
        state['output_sha256']=sha(native);(base/'COMPLETE_NATIVE.json').write_text(json.dumps(state,indent=2)+'\n')
    if not (raw/'COMPLETE.json').exists():
        if raw.exists():raise RuntimeError(f'Incomplete post directory {raw}, inspect before retry')
        raw.parent.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'-B',c/'vardepth45.py','--native-vcf',native,'--skip-phase','--reference',d/'chr22.fa','--bam',d/(mode+'.bam'),'--panel',d/'panel.bcf','--genetic-map',d/'chr22.b38.gmap.gz','--sample',sample,'--chrom','chr22','--threads',str(args.threads),'--out',raw]
        with (base/'post.log').open('a') as f:subprocess.run([str(t) for t in command],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    post=json.loads((raw/'COMPLETE.json').read_text());assert post['success'] and post['sha256']==sha(vcf) and not post['phase_enabled'] and post['release_lock_sha256']==state['caller_lock_sha256']
    state['guard_output_sha256']=post['sha256']; state['post_wall_s']=post['wall_seconds']; state['correction_needed']=post['correction_needed'];state['rows']=0
    with pysam.VariantFile(vcf) as f:
        assert list(f.header.samples)==[sample]
        for row in f:
            assert lo<=row.start<hi and row.chrom=='chr22'
            state['rows']+=1
    assert state['rows']>0
    (base/'FINAL.json').write_text(json.dumps(state,indent=2)+'\n')
    print(f'Completed {mode}, rows {state["rows"]}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--caller',type=Path,required=True);p.add_argument('--mode',choices=['wgs','lowpass','wes','hybrid','wgs2','wgs8'],required=True);p.add_argument('--threads',type=int,default=2);main(p.parse_args())
