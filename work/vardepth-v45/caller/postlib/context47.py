"""Read-supported small-variant candidates and independent fragment evidence."""
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import math

import pysam

from candidate_normalizer import normalize_biallelic

DNA = frozenset('ACGT')
MATCH = (0, 7, 8)


def small_key(start, ref, alt, reference):
    if not ref or not alt or not set(ref+alt) <= DNA or ref == alt:
        return None
    if not start >= 0 or reference[start:start+len(ref)] != ref:
        raise ValueError(f'Alleles disagree with the reference at {start+1}')
    if abs(len(ref)-len(alt)) > 50:
        return None
    pos, ref, alt = normalize_biallelic(start, ref, alt, reference)
    if (len(ref)==len(alt)==1 or
            (min(len(ref),len(alt))==1 and len(ref)!=len(alt)
             and (ref[0]==alt[0] or (pos==0 and ref[-1]==alt[-1])))):
        return pos, ref, alt
    return None


def supports_read(read, min_mapping=15):
    return (not read.flag & (4 | 256 | 512 | 1024 | 2048)
            and min_mapping <= read.mapping_quality < 255 and read.query_qualities is not None)


@dataclass(frozen=True)
class Observation:
    allele: int
    quality: int
    mapping: int
    end_distance: int
    reverse: bool
    start: int


def segments(read, reference):
    """Return contiguous match runs and quality-filtered sequence edits."""
    query=read.query_sequence.upper()
    qs=read.query_qualities
    p,q=read.reference_start,0
    runs=[];gaps={}
    for opcode, length in read.cigartuples or []:
        if opcode in MATCH:
            if runs and runs[-1][1]==p and runs[-1][2]+runs[-1][1]-runs[-1][0]==q:
                left,_,offset=runs[-1]
                runs[-1]=(left,p+length,offset)
            else:runs.append((p,p+length,q))
            p+=length;q+=length
        elif opcode in (1,2):
            inserted=length if opcode==1 else 0
            deleted=length if opcode==2 else 0
            if length<=50 and p>0 and q>=3 and q+inserted+3<=len(query):
                flank=min(qs[q-2:q+inserted+2])
                if flank>=15:
                    ref=reference[p-1:p+deleted]
                    alt=reference[p-1]+query[q:q+inserted]
                    key=small_key(p-1,ref,alt,reference)
                    if key is not None:
                        gaps[key]=Observation(1,flank,read.mapping_quality,min(q,len(query)-q-inserted),
                                               read.is_reverse,read.reference_start)
            p+=deleted;q+=inserted
        elif opcode==3:
            p+=length
        elif opcode==4:
            q+=length
    return runs,gaps


def reference_span(key, reference):
    """Use anchors beyond the rightmost position equivalent in a tandem repeat."""
    pos, ref, alt=key
    if len(ref)==len(alt):return pos,pos+1
    if pos==0 and ref[0]!=alt[0]:
        return 0,min(len(reference),len(ref)+2)
    sequence=alt[1:] if len(ref)==1 else ref[1:]
    anchor=pos+len(ref)
    index=0
    while anchor < len(reference) and reference[anchor]==sequence[index%len(sequence)]:
        anchor+=1;index+=1
    return max(0,pos-1),min(len(reference),anchor+2)


def cycle_count(sequence, period):
    streak=peak=0
    for i in range(period,len(sequence)):
        streak=streak+1 if sequence[i]==sequence[i-period] else 0
        peak=max(peak,streak)
    return peak+period if sequence else 0


def local_context(reference, key):
    pos,ref,alt=key
    window=reference[max(0,pos-10):min(len(reference),pos+len(ref)+11)]
    entropy=0.
    for base in DNA:
        p=window.count(base)/len(window)
        if p:entropy-=p*math.log2(p)
    return (cycle_count(window,1),cycle_count(window,2),round(entropy,6),
            reference_span(key,reference)[1]-pos, (window.count('G')+window.count('C'))/len(window))


def gap_candidates(bam, reference, chrom, begin, end):
    """Keep alternate gaps on one good fragment so population-absent alleles can be scored."""
    keys=set()
    for read in bam.fetch(chrom,max(0,begin-512),min(len(reference),end+512)):
        if not supports_read(read,20) or not any(o in (1,2) for o,_ in read.cigartuples or []):
            continue
        _,gaps=segments(read, reference)
        keys.update(key for key,e in gaps.items() if begin<=key[0]<end and e.end_distance>=5)
    return keys


def summarize(values):
    groups=([x for x in values if x.allele==0],[x for x in values if x.allele==1])
    ref,alt=groups
    if not alt:
        return (len(ref),0,0,0,0,0,0,len(values)-len(ref))
    return (len(ref),len(alt),sum(x.reverse for x in alt),
            sum(x.mapping for x in alt)/len(alt),
            sum(x.quality for x in alt)/len(alt),
            sum(x.end_distance for x in alt)/len(alt),
            len({x.start for x in alt}),len(values)-len(ref)-len(alt))


def count_fragments(bam, reference, chrom, start, stop, keys):
    # Pairs contribute once. A fragment with mutually exclusive observations is ambiguous.
    by_position=defaultdict(list)
    bounds={}
    for key in keys:
        by_position[key[0]].append(key)
        bounds[key]=reference_span(key,reference)
    positions=sorted(by_position)
    groups={g['ID']:g.get('LB') or g['ID'] for g in bam.header.to_dict().get('RG',[])}
    per_key=defaultdict(dict)
    for read in bam.fetch(chrom,max(0,start-512),min(len(reference),stop+512)):
        if not supports_read(read):continue
        end=read.reference_end
        if end is None:continue
        lo=bisect_left(positions,read.reference_start)
        hi=bisect_left(positions,end)
        if lo==hi and not any(o in (1,2) for o,_ in read.cigartuples or []):continue
        lib=groups.get(read.get_tag('RG'),'unknown') if read.has_tag('RG') else 'unknown'
        fragment=(lib,read.query_name)
        runs,observed=segments(read,reference)
        qs=read.query_qualities
        sequence=read.query_sequence.upper()
        def record(key, obs):
            old=per_key[key].get(fragment)
            if old is None:per_key[key][fragment]=obs
            elif old.allele!=obs.allele:
                per_key[key][fragment]=Observation(-1,0,0,0,False,0)
            elif (obs.quality,obs.mapping,obs.end_distance)>(old.quality,old.mapping,old.end_distance):
                per_key[key][fragment]=obs
        for key,obs in observed.items():
            if key in bounds:record(key,obs)
        for i in range(lo,hi):
            pos=positions[i]
            for key in by_position[pos]:
                if key in observed:continue
                left,right=bounds[key]
                for begin,finish,q0 in runs:
                    if begin>left or finish<right:continue
                    offset=q0+pos-begin
                    if qs[offset]<15:break
                    ref,alt=key[1:]
                    if len(ref)==len(alt)==1:
                        base=sequence[offset]
                        allele=0 if base==ref else (1 if base==alt else -1)
                    else:
                        # Matching length across both repeat flanks supplies reference-gap evidence.
                        if any(x[0]<=right and x[0]+len(x[1])>=left for x in observed):
                            allele=-1
                        else:allele=0
                    record(key,Observation(allele,qs[offset],read.mapping_quality,
                                             min(offset,len(qs)-offset-1),read.is_reverse,read.reference_start))
                    break
    empty=summarize(())
    return {key:summarize(per_key[key].values()) if key in per_key else empty for key in keys}


def reference_and_bam(path,bam,chrom):
    with pysam.FastaFile(path) as fasta:
        reference=fasta.fetch(chrom).upper()
    if bam.get_reference_length(chrom)!=len(reference):
        raise ValueError('BAM/CRAM and reference lengths differ')
    return reference
