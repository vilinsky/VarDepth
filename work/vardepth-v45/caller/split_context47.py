"""Decompose compound calls only when both original allele sequences reconstruct exactly."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import pysam

from reconcile47 import HERE, digest, pass_variant, record_genotype, simple_record, small_key

sys.path.insert(0,str(HERE/'postlib'))
DNA=frozenset('ACGT')


def edit(key):
    """Remove common flanks while keeping the coordinate of a possibly empty edit."""
    pos,ref,alt=key
    while ref and alt and ref[0]==alt[0]:
        pos+=1;ref=ref[1:];alt=alt[1:]
    while ref and alt and ref[-1]==alt[-1]:
        ref=ref[:-1];alt=alt[:-1]
    return pos,ref,alt


def private_projector(scratch):
    source=HERE/'postlib/projection.py'
    spec=importlib.util.spec_from_file_location('_vardepth47_private_projection',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HERE=scratch
    shutil.copyfile(HERE/'postlib/project.cpp',scratch/'project.cpp')
    return module.project


def primitives(begin, reference, alt, genome, projector):
    mapping,gaps=projector(reference,alt)
    raw=[(begin+i,reference[i],alt[j]) for i,j in enumerate(mapping) if j>=0 and reference[i]!=alt[j]]
    for offset,deleted,inserted in gaps:
        start=begin+offset
        if start<=0:return None
        anchor=genome[start-1]
        raw.append((start-1,anchor+deleted,anchor+inserted))
    normalized=[small_key(*row,genome) for row in raw]
    if None in normalized or len(normalized)!=len(set(normalized)):return None
    return set(normalized)


def reconstruction(begin,ref,alts,genome,projector):
    by_haplotype=[]
    for alt in alts:
        if any(b not in DNA for b in ref+alt) or max(len(ref),len(alt))>256:
            return None
        current=primitives(begin,ref,alt,genome,projector)
        if current is None:return None
        by_haplotype.append(current)
    union=sorted(set.union(*by_haplotype))
    if len(union)<2:return None
    left=min(begin,union[0][0])
    right=max(begin+len(ref),*(p+len(r) for p,r,_ in union))
    # VCF may encode overlapping alleles only within a compound record here.
    if any(p+len(r)>next_p for (p,r,_),(next_p,_,_) in zip(union,union[1:])):
        return None
    for alt,keys in zip(alts,by_haplotype):
        expected=genome[left:begin]+alt+genome[begin+len(ref):right]
        built=[];cursor=left
        for pos,deleted,inserted in sorted(edit(key) for key in keys):
            if pos<cursor or genome[pos:pos+len(deleted)]!=deleted:
                return None
            built.extend((genome[cursor:pos],inserted));cursor=pos+len(deleted)
        if ''.join(built)+genome[cursor:right]!=expected:
            return None
    return [(key,tuple(int(key in keys) for keys in by_haplotype)) for key in union]


def run(source,reference,chrom,begin,end,output):
    destinations=[output,Path(str(output)+'.tbi'),Path(str(output)+'.json')]
    if any(f.exists() for f in destinations):raise FileExistsError(output)
    with pysam.FastaFile(reference) as fa,pysam.VariantFile(source) as data:
        seq=fa.fetch(chrom).upper()
        original=[row for row in data.fetch(chrom,begin,end) if begin<=row.start<end and pass_variant(row)]
        header=data.header.copy()
    header.info.add('V47Parent',1,'Integer','Original compound call VCF position, one-based')
    if 'PS' not in header.formats:
        header.formats.add('PS',1,'Integer','Phase set')
    header.add_meta('VarDepth_compounds',value='exactly reconstructed diploid sequences during optional component normalization')
    occupied=Counter()
    for row in original:
        if len(row.ref)<=256:
            occupied.update(range(row.start,row.start+len(row.ref)))
        else:
            # Larger events are protected with their entire reference span.
            occupied.update(range(row.start,min(len(seq),row.stop)))
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='.vd47-projection-') as build:
        return emit(original,header,occupied,seq,chrom,begin,end,source,destinations,private_projector(Path(build)))


def emit(original,header,occupied,seq,chrom,begin,end,source,destinations,projector):
    output=destinations[0]
    records=[];stat=Counter()
    for row in original:
        if simple_record(row,seq) is not None:
            records.append(row);continue
        gt=record_genotype(row.samples[0]);alt=tuple(row.alleles[i] for i in gt)
        split=reconstruction(row.start,row.ref,alt,seq,projector)
        if split is None or any(
                p<begin or p>=end or any(occupied[i]>(0 if not row.start<=i<row.stop else 1)
                                          for i in range(p,p+len(ref)))
                for (p,ref,_),_ in split):
            records.append(row);stat['kept_compound']+=1;continue
        stat['split_compound']+=1
        for (pos,ref,change),dose in split:
            emitted=header.new_record(contig=chrom,start=pos,alleles=(ref,change))
            emitted.filter.add('PASS');emitted.info['V47Parent']=row.pos
            call=emitted.samples[0];call['GT']=dose;call.phased=True
            inherited=row.samples[0].get('PS') if row.samples[0].phased else None
            call['PS']=int(inherited) if inherited is not None else row.pos
            records.append(emitted);stat['emitted_components']+=1
            occupied.update(i for i in range(pos,pos+len(ref)) if not row.start<=i<row.stop)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        out=Path(scratch)/'split.vcf.gz'
        with pysam.VariantFile(out,'wz',header=header) as stream:
            for row in sorted(records,key=lambda r:(r.start,r.alleles)):
                row.translate(header);stream.write(row)
        pysam.tabix_index(str(out),preset='vcf')
        report={'sample':list(header.samples)[0],'region0':[chrom,begin,end],
                 'counts':dict(stat),'source_sha256':digest(source),'output_sha256':digest(out)}
        info=out.parent/'audit.json'
        info.write_text(json.dumps(report,indent=2)+'\n')
        linked=[]
        try:
            for src,dst in zip((out,Path(str(out)+'.tbi'),info),destinations):
                os.link(src,dst);linked.append((src,dst))
        except OSError:
            for src,dst in reversed(linked):
                if dst.exists() and os.path.samefile(src,dst):dst.unlink()
            raise
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','reference','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--chrom',required=True);p.add_argument('--bounds',nargs=2,type=int,required=True)
    a=p.parse_args();print(json.dumps(run(a.source,a.reference,a.chrom,*a.bounds,a.out)))
