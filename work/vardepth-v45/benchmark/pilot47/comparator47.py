"""Run versioned comparator containers on identical HG002 inputs, without mounting truth."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path


BUFFER = 1000000
MODES = ('lowpass','wgs2','wgs8','hybrid','wes','wgs')
DV = 'google/deepvariant:1.10.0'
QUILT = 'quay.io/biocontainers/r-quilt:2.0.4--r44h503566f_0'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def run(args, log=None):
    if log is None:
        return subprocess.check_output(args, text=True)
    with log.open('wb') as f:
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True)


def mounted(files, writable=False):
    flags = []
    for path, name in files:
        if not path.exists():
            raise FileNotFoundError(path)
        flags += ['-v', f'{path.resolve()}:{name}:' + ('rw' if writable else 'ro')]
    return flags


def run_group(out):
    return 'vardepth-comparator-' + hashlib.sha256(os.fsencode(out.resolve())).hexdigest()[:24]


def container(image, entry, readonly, out, args, cpus):
    group = run_group(out.parent)
    return ['sudo', 'docker', 'run', '--rm', '--name', group, '--label', f'vardepth.output={group}', '--network', 'none', '--user', f'{os.getuid()}:{os.getgid()}',
            '--cpuset-cpus', cpus, '--memory', '11g', '-e', 'HOME=/tmp', '-e','OMP_NUM_THREADS=1',
            '-e','OPENBLAS_NUM_THREADS=1'] + mounted(readonly) + mounted([(out, '/result')],True) + [
            '--entrypoint',entry,image] + args


def genetic_map(source, target):
    with gzip.open(source, 'rt') as f:
        if f.readline().split() != ['pos','chr','cM']:
            raise ValueError('Unexpected GLIMPSE map header')
        points = [(int(p),float(cm)) for p,chrom,cm in (line.split() for line in f) if chrom in ('22','chr22')]
    if len(points) < 2 or any(b <= a or n < m for (a,m),(b,n) in zip(points,points[1:])):
        raise ValueError('Map order or chromosome mismatch')
    with target.open('w') as f:
        f.write('position COMBINED_rate(cM/Mb) Genetic_Map(cM)\n')
        for i,(pos,cm) in enumerate(points):
            rate = 1.e6*(points[i+1][1]-cm)/(points[i+1][0]-pos) if i+1 < len(points) else 0.
            f.write(f'{pos} {rate:.12g} {cm-points[0][1]:.12g}\n')


def make_quilt_panel(a, work):
    # QUILT's STITCH reader applies its native SNP/phase/uniqueness rules. Supply all
    # alleles from the same source panel as VarDepth and leave those choices to QUILT.
    source = a.data/'panel.bcf'
    vcf = work/'panel.vcf.gz'
    run(['bcftools','view','--no-version','-r',a.context_region,
         '-Oz','-o',vcf,source],work/'panel-convert.log')
    run(['bcftools','index','-tf',vcf],work/'index.log')
    genetic_map(a.data/'chr22.b38.gmap.gz',work/'map.txt')
    return {'source_sha256':digest(source),'vcf_sha256':digest(vcf),
            'source_records':int(run(['bcftools','index','-n',vcf]).strip()),
            'source_map_sha256':digest(a.data/'chr22.b38.gmap.gz')}


def prepare_directory(dest, marker):
    # Keep a failed attempt for inspection and give its retry an empty working directory.
    if dest.exists() and not (dest / marker).is_file() and any(dest.iterdir()):
        attempts = dest.parent / '.incomplete'
        attempts.mkdir(exist_ok=True)
        archive = Path(tempfile.mkdtemp(prefix=dest.name+'-', dir=attempts))
        dest.rename(archive / 'files')
    dest.mkdir(exist_ok=True)


def save_receipt(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def main(a):
    a.data = a.data.resolve()
    a.out = a.out.resolve()
    a.out.mkdir(exist_ok=True, parents=True)
    with (a.out / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another comparator writer owns {a.out}') from error
        # A container can survive the process that launched it. Check the Docker daemon too.
        label = 'vardepth.output=' + run_group(a.out)
        if run(['sudo','docker','ps','--all','--quiet','--filter','label='+label]).strip():
            raise RuntimeError(f'An earlier container still owns {a.out}')
        run_assays(a)


def run_assays(a):
    root=Path(__file__).resolve().parent
    meta=json.loads((a.data/'INPUTS.json').read_bytes())
    left,right=meta['holdout_bed0']; sample=meta['sample']
    a.context_region=f'chr22:{left-BUFFER+1}-{right+BUFFER}'
    qstart=f'--regionStart={left+1}';qend=f'--regionEnd={right}';qbuffer=f'--buffer={BUFFER}'
    if a.hybrid_wes_preset and (a.method!='deepvariant' or a.modes!=['hybrid']):
        raise ValueError('The alternate WES preset is only defined for DeepVariant in hybrid mode')
    image=DV if a.method=='deepvariant' else QUILT
    description=json.loads(run(['sudo','docker','image','inspect',image]))[0]
    # Resolve the mutable tag once to the locally verified immutable image id.
    image_id=description['Id']; common={'method':a.method,'image_tag':image,'image_id':image_id,
          'repo_digests':description['RepoDigests'],'test_interval_bed0':['chr22',left,right],
          'caller_context_bed0':['chr22',left-BUFFER,right+BUFFER], 'truth_used_for_calling':False}
    if a.method=='quilt2':
        work=a.out/'reference';prepare_directory(work,'ready.json')
        panel_receipt=work/'ready.json'
        if not panel_receipt.exists():
            stats=make_quilt_panel(a,work)
            cli=root/'QUILT2_prepare_reference.R'
            inputs=[(cli,'/cli/prepare.R')]
            args=['/cli/prepare.R','--reference_vcf_file=/result/panel.vcf.gz','--genetic_map_file=/result/map.txt',
                  '--chr=chr22',qstart,qend,qbuffer,'--nGen=100',
                  '--outputdir=/result','--output_file=/result/panel.RData']
            start=time.monotonic();run(container(image_id,'Rscript',inputs,work,args,a.cpus),work/'prepare.log')
            stats.update(test_interval_bed0=common['test_interval_bed0'], caller_context_bed0=common['caller_context_bed0'],seconds=time.monotonic()-start,prepared_sha256=digest(work/'panel.RData'),image_id=image_id,
                         cli_sha256=digest(cli));save_receipt(panel_receipt,stats)
        stats=json.loads(panel_receipt.read_text())
        if stats.get('test_interval_bed0', None)!=common['test_interval_bed0']:
            raise ValueError('Prepared reference belongs to another reporting interval')
        if stats['source_sha256']!=digest(a.data/'panel.bcf') or stats['image_id']!=image_id or stats['prepared_sha256']!=digest(work/'panel.RData'):
            raise ValueError('Prepared reference does not match supplied panel/engine')
        common.update(panel=stats,scope='unaltered input allele catalog; native STITCH parser skips non-SNPs, missing/unphased sites and repeated positions; short-indel score not applicable')
    for mode in a.modes:
        bam=a.data/(mode+'.bam');dest=a.out/('hybrid-wes-preset' if a.hybrid_wes_preset else mode);prepare_directory(dest,'complete.json')
        call=dest/'calls.vcf.gz'; receipt=dest/'complete.json'
        row={**common,'assay':mode,'input_bam_sha256':digest(bam)}
        if a.method=='deepvariant':
            row['model_type']='WES' if (mode=='wes' or a.hybrid_wes_preset) else 'WGS'
            row['reference_sha256']=digest(a.data/'chr22.fa')
        if receipt.is_file():
            previous=json.loads(receipt.read_text())
            if any(previous[k]!=v for k,v in row.items()) or digest(call)!=previous['output_sha256']:
                raise ValueError('Stored calls refer to different measured inputs')
            continue
        inputs=[(bam,'/reads/reads.bam'),(Path(str(bam)+'.bai'),'/reads/reads.bam.bai')]
        if a.method=='quilt2':
            (dest/'bams.txt').write_text('/reads/reads.bam\n');(dest/'samples.txt').write_text(sample+'\n')
            cli=root/'QUILT2.R';inputs += [(cli,'/cli/run.R'),(work/'panel.RData','/panel/panel.RData')]
            args=['/cli/run.R','--prepared_reference_filename=/panel/panel.RData','--bamlist=/result/bams.txt',
                  '--sampleNames_file=/result/samples.txt','--method=diploid','--chr=chr22',qstart,
                  qend,qbuffer,'--nGen=100','--seed=17',f'--nCores={a.threads}',
                  '--outputdir=/result','--output_filename=/result/calls.vcf.gz']
            entry='Rscript';row['cli_sha256']=digest(cli)
        else:
            model=row['model_type']
            inputs += [(a.data/'chr22.fa','/reference/chr22.fa'),(a.data/'chr22.fa.fai','/reference/chr22.fa.fai')]
            args=['--model_type='+model,'--ref=/reference/chr22.fa','--reads=/reads/reads.bam','--sample_name='+sample,
                  '--regions='+a.context_region,'--output_vcf=/result/calls.vcf.gz',f'--num_shards={a.threads}',
                  '--intermediate_results_dir=/result/intermediate','--logging_dir=/result/logs']
            entry='/opt/deepvariant/bin/run_deepvariant'
        start=time.monotonic();run(container(image_id,entry,inputs,dest,args,a.cpus),dest/'run.log')
        run(['bcftools','index','-tf',call],dest/'index.log')
        names=run(['bcftools','query','-l',call]).splitlines();assert names==[sample],names
        row['wall_seconds']=time.monotonic()-start;row['output_sha256']=digest(call);row['records']=int(run(['bcftools','index','-n',call]));row['program_arguments']=args
        save_receipt(receipt,row);print(f'Completed {a.method} {mode}: {row["records"]} records',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('method',choices=['quilt2','deepvariant']);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--modes',nargs='+',choices=MODES,default=MODES);p.add_argument('--hybrid-wes-preset',action='store_true');p.add_argument('--threads',type=int,default=4);p.add_argument('--cpus',default='8-11');main(p.parse_args())
