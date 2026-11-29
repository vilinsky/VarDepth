"""Measure coverage on the registered capture design, including zero-depth bases."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from summarize import HERE,OUT,PEOPLE,tsv

def coverage(case):
    d=HERE/'study'/case/'data';meta=json.loads((d/'INPUTS.json').read_text())
    a,b=meta['holdout_bed0'];spans=[]
    for line in (HERE/'evaluation'/case/'data/capture.bed').read_text().splitlines():
        chrom,x,y=line.split()[:3];lo=max(a,int(x));hi=min(b,int(y))
        if lo<hi:
            if spans and lo<=spans[-1][1]:spans[-1]=(spans[-1][0],max(spans[-1][1],hi))
            else:spans.append((lo,hi))
    n=sum(y-x for x,y in spans)
    with TemporaryDirectory() as tmp:
        bed=Path(tmp)/'capture.bed';bed.write_text(''.join(f'chr22\t{x}\t{y}\n' for x,y in spans))
        command=['samtools','depth','-s','-q','20','-Q','20','-G','SUPPLEMENTARY','-b',bed,'-r',f'chr22:{a+1}-{b}',d/'wes.bam',d/'hybrid.bam']
        total=[0,0];covered=[0,0]
        with subprocess.Popen(command,stdout=subprocess.PIPE,text=True) as job:
            for line in job.stdout:
                for i,x in enumerate(line.split()[2:]):
                    v=int(x);total[i]+=v;covered[i]+=int(v>=10)
            if job.wait():raise RuntimeError(case)
    return dict(sample=meta['sample'],window=case[-1],core_bp=b-a,capture_bp=n,
        **{k+'_mean_core_depth':v for k,v in meta['mean_mq20_bq20_depth'].items()},
        WES_target_mean=total[0]/n,hybrid_target_mean=total[1]/n,WES_target_fraction_10x=covered[0]/n,hybrid_target_fraction_10x=covered[1]/n)

if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(coverage,[f'{s}-{i}' for s in PEOPLE+['HG002'] for i in (1,2)]))
    tsv(OUT/'source-data/assays.tsv',rows)
    print([(r['sample'],r['window'],round(r['WES_target_mean'],1)) for r in rows])
