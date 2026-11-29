"""Apply one paired RTG scoring protocol across the registered coverages."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pysam


def main(root, program, sdf, jar, coverage, source, method, output, keep_errors, subset=None):
    if output.exists():
        raise FileExistsError(output)
    sys.path.insert(0, str(program))
    import compact45 as common
    from targeted45 import read_counts
    data = root/'data'; meta=json.loads((data/'INPUTS.json').read_bytes())
    sample=meta['sample']; chrom=meta['chrom']; start,stop=meta['holdout_bed0']
    common.CHROM, common.BEGIN, common.END = chrom, start, stop
    args=argparse.Namespace(confident=data/'confident.bed',capture=data/'capture.bed',outside=data/'outside.bed')
    only_snps=method=='quilt2'
    strata=('all','capture','outside') if coverage in ('wes','hybrid') else ('all',)
    aliases = {'HG001': 'NA12878', 'HG002': 'NA24385', 'HG003': 'NA24149', 'HG004': 'NA24143',
               'HG005': 'NA24631', 'HG006': 'NA24694'}
    allowed = {sample, aliases.get(sample, sample)}
    if keep_errors:
        if keep_errors.exists():raise FileExistsError(keep_errors)
        keep_errors.mkdir(parents=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        w=Path(scratch)
        if subset is not None:
            confidence=common.intervals(args.confident)
            subset_spans=common.intervals(subset)
            spans=common.intersect(confidence,subset_spans)
            if coverage=='hybrid':
                spans=common.intersect(spans,common.intervals(args.outside))
            if not spans:
                common.save(output,{'sample':sample,'assay':coverage,'method':method,
                                    'region_bed0':[chrom,start,stop],'metrics':{},'reason':'No confident bases in selected stratum',
                                    'annotation_sha256':common.digest(subset)})
                return
            (w/'all.bed').write_text(''.join(f'{chrom}\t{a}\t{b}\n' for a,b in spans))
            mask={'all':{'bases':sum(b-a for a,b in spans),'sha256':common.digest(w/'all.bed')}}
            strata=('all',)
        else:
            mask=common.make_masks(args,w)
        def convert(src, dest):
            num=0
            with pysam.VariantFile(src) as inp, pysam.FastaFile(data/'chr22.fa') as fa:
                seen=list(inp.header.samples)
                if len(seen)!=1 or seen[0] not in allowed:
                    raise ValueError(f'Unexpected sample {seen} for {sample}')
                h=pysam.VariantHeader();h.contigs.add(chrom,length=fa.get_reference_length(chrom))
                h.formats.add('GT',1,'String','Diploid genotype');h.add_sample(sample)
                with pysam.VariantFile(dest,'wz',header=h) as out:
                    for row in inp.fetch(chrom,start,stop):
                        if not start<=row.start<stop or set(row.filter)-{'PASS','.'}:continue
                        gt=row.samples[0].get('GT')
                        if not gt or len(gt)!=2 or None in gt or gt==(0,0):continue
                        if fa.fetch(chrom,row.start,row.start+len(row.ref)).upper()!=row.ref.upper():
                            raise ValueError('Reference mismatch in PASS query')
                        ids=[0,*sorted(set(gt)-{0})]; alleles=tuple(row.alleles[i] for i in ids)
                        if only_snps and src==source and any(len(a)!=1 for a in alleles):
                            raise ValueError('QUILT2 unexpectedly contains a non-SNP')
                        projected=out.new_record(contig=chrom,start=row.start,alleles=alleles)
                        projected.samples[0]['GT']=tuple(ids.index(i) for i in gt)
                        projected.samples[0].phased=row.samples[0].phased
                        projected.filter.add('PASS')
                        out.write(projected);num+=1
            pysam.tabix_index(str(dest),preset='vcf')
            return num
        truth,query=w/'truth.vcf.gz',w/'query.vcf.gz'
        truth_n=convert(data/'truth.vcf.gz',truth); query_n=convert(source,query)
        if not truth_n:raise ValueError('Empty truth projection for '+chrom)
        metrics={}
        for stratum in strata:
            rtg=w/stratum
            with (w/'rtg.log').open('a') as log:
                subprocess.run(['java','-Xmx1800m','-jar',jar,'vcfeval','-b',truth,'-c',query,'-t',sdf,
                                '--evaluation-regions',w/(stratum+'.bed'),'--threads','2','--no-roc','--output-mode','split','-o',rtg],
                               check=True,stdout=log,stderr=subprocess.STDOUT)
            values=read_counts(rtg)
            metrics[stratum]=({'classes':{'SNP':values['classes']['SNP']},'short_indels_1_50':None} if only_snps else values)
            if keep_errors:
                dest=keep_errors/stratum; dest.mkdir()
                for name in ('fp.vcf.gz','fn.vcf.gz','tp.vcf.gz','tp-baseline.vcf.gz'):
                    p=rtg/name
                    shutil.copy2(p,dest/name)
                    if (rtg/(name+'.tbi')).exists():shutil.copy2(rtg/(name+'.tbi'),dest/(name+'.tbi'))
        record={'sample':sample,'assay':coverage,'region_bed0':[chrom,start,stop],'mask':mask,'method':method,
                'projected_truth':truth_n,'projected_query':query_n,'truth_sha256':common.digest(data/'truth.vcf.gz'),
                'query_sha256':common.digest(source),'reference_sha256':common.digest(data/'chr22.fa'),
                'engine_sha256':common.digest(jar),'metrics':metrics}
        if subset is not None:
            record['annotation_sha256']=common.digest(subset)
            record['capture_scope']='outside' if coverage=='hybrid' else 'all'
        common.save(output,record)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','program','sdf','jar','source','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('coverage','method'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--keep-errors',type=Path)
    parser.add_argument('--subset',type=Path)
    a=parser.parse_args()
    main(a.root,a.program,a.sdf,a.jar,a.coverage,a.source,a.method,a.output,a.keep_errors,a.subset)
