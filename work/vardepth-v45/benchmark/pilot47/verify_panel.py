"""Verify every panel REF, family exclusion and regional coordinate span."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import pysam


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    setup=json.loads((args.data/'INPUTS.json').read_bytes());core=setup['holdout_bed0'];span=setup['input_bed0'];excluded='HG002 HG003 HG004 NA24385 NA24149 NA24143 HG005 HG006 HG007 NA24631 NA24694 NA24695 NA12877 NA12878 NA12889 NA12890 NA12891 NA12892'.split();ct=Counter();selected=Counter()
    with pysam.FastaFile(str(args.data/'chr22.fa')) as reference,pysam.VariantFile(args.panel) as panel:
        ids=list(panel.header.samples);assert len(ids)==3196 and not set(ids)&set(excluded)
        for r in panel.fetch('chr22',*span):
            assert r.stop>span[0] and r.start<span[1] and len(r.alleles)==2
            assert r.ref.upper()==reference.fetch(r.chrom,r.start,r.start+len(r.ref)).upper()
            key='snp' if len(r.ref)==len(r.alts[0])==1 else 'indel';ct[key]+=1
            if core[0]<=r.start<core[1]:selected[key]+=1
    if not all(ct[k] for k in ('snp','indel')):raise ValueError('Missing variant class')
    value={'sha256':sha(args.panel),'index_sha256':sha(Path(str(args.panel)+'.csi')),'source_url':'https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20201028_3202_phased/CCDG_14151_B01_GRM_WGS_2020-08-05_chr22.filtered.shapeit2-duohmm-phased.vcf.gz','sample_count':len(ids),'excluded_requested':excluded,'target_and_parents_absent':True,'filters':['biallelic SNP or indel','minor allele count >=1'],'region_bed0':span,'records_by_type':dict(ct),'test_window_records':dict(selected),'all_reference_alleles_match':True};args.out.write_text(json.dumps(value,indent=2)+'\n');print(dict(ct),dict(selected),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True,type=Path);p.add_argument('--panel',required=True,type=Path);p.add_argument('--out',required=True,type=Path);run(p.parse_args())
