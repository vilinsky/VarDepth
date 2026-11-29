"""Two rounds of partial-window sequence proposals; no inferred flank evidence.

Candidate generation uses read sequences alone. Read likelihoods must later be
recomputed; the score here is only a bounded proposal-ranking heuristic.
"""
import collections
from projection import common_anchors,crop_observation,expand_compound_context,project

def splice(template,mapping,left,right,sequence):
 a,b=int(mapping[left]),int(mapping[right-1])+1
 if a<0 or b<=a or b>len(template):return None
 return template[:a]+sequence+template[b:]

def assemble(reference,templates,observations,valid,maximum=36,rounds=2,beam=48):
    """Keep the original ordered prefix; merge visible windows on a bounded beam.

    Observations are (physical molecule ID, left, right, sequence), in reference
    coordinates relative to the padded context. Duplicate mates share an ID.
    """
    original = list(dict.fromkeys(templates))
    if not observations or rounds <= 0:
        return original, dict(eligible=0, examined=len(original), rounds=rounds, proposals={})
    retained = original
    seen = set(original)
    observed_windows = {}
    alternative_support = collections.defaultdict(lambda: collections.defaultdict(set))
    for molecule, left, right, observed in observations:
        # An unchanged window can restore a part of an alternate template in round two.
        observed_windows[left, right, observed] = None
        if observed != reference[left:right]:
            alternative_support[left, right][observed].add(molecule)

    mappings = {allele: project(reference, allele)[0] for allele in original}
    support = {}

    def score(allele, mapping):
        spans = {}
        for (left, right), molecules_by_sequence in alternative_support.items():
            first = int(mapping[left])
            end = int(mapping[right - 1]) + 1
            if first < 0 or end <= first:
                continue
            for molecule in molecules_by_sequence.get(allele[first:end], ()):
                spans[molecule] = max(spans.get(molecule, 0), right - left)
        return len(spans), sum(spans.values())

    def ranked_proposals():
        return sorted((allele for allele, (count, _) in support.items() if count >= 2),
                      key=lambda allele: (-support[allele][0], -support[allele][1], allele))

    for iteration in range(rounds):
        proposals = set()
        for template in retained:
            mapping = mappings[template]
            for left, right, observed in observed_windows:
                allele = splice(template, mapping, left, right, observed)
                if allele is not None and allele not in seen and valid(allele):
                    proposals.add(allele)
        for allele in sorted(proposals):
            support[allele] = score(allele, project(reference, allele)[0])
        seen.update(proposals)
        if iteration + 1 < rounds:
            retained = original + ranked_proposals()[:max(0, beam - len(original))]
            # Release projection arrays for discarded proposals before the next round.
            mappings = {a: mappings[a] if a in mappings else project(reference, a)[0]
                        for a in retained}

    ranked = ranked_proposals()
    selected = ranked[:max(0, min(24, maximum - len(original)))]
    return original + selected, dict(
        eligible=len(ranked), examined=len(seen), rounds=rounds,
        proposals={a: dict(distinct_molecules=support[a][0], summed_observed_span=support[a][1])
                   for a in selected},
    )

def propose(row,original,bams,fetch,maximum=36):
 start,old=expand_compound_context(row['start0'],row['alleles'],fetch);end=start+len(old[0])
 prefix=fetch(start-3,start);suffix=fetch(end,end+3)
 if len(prefix)!=3 or len(suffix)!=3 or len(old)>=maximum:return row,dict(added=0)
 reference=prefix+old[0]+suffix;templates=[prefix+a+suffix for a in old]
 maps,safe=common_anchors(start-3,reference,templates,fetch);observations=[]
 for sample,inputs in bams.items():
  for bam,rg,fallback in inputs:
   for read in bam.fetch(row['chrom'],max(0,start-3),end+3):
    if read.is_unmapped or read.is_secondary or read.is_supplementary or read.is_duplicate or read.is_qcfail:continue
    if not 20<=read.mapping_quality<255 or read.query_qualities is None:continue
    obs=crop_observation(read,start-3,reference,templates,maps,safe)
    if obs is None or (sum(obs['qualities'])/len(obs['qualities']))<25 or any(b not in 'ACGT' for b in obs['sequence']):continue
    if min(obs['qualities'][:3]+obs['qualities'][-3:])<20:continue
    library=rg.get(read.get_tag('RG'),fallback) if read.has_tag('RG') else fallback
    observations.append(((sample,library,read.query_name),obs['left']-(start-3),obs['right']-(start-3),obs['sequence']))
 observations=sorted(set(observations));lf=original['start0']-start;rf=end-original['end0']
 def valid(sequence):
  inner=sequence[3:-3]
  return (sequence.startswith(prefix) and sequence.endswith(suffix) and bool(inner) and abs(len(inner)-len(old[0]))<=50
          and (not lf or inner[:lf]==old[0][:lf]) and (not rf or inner[-rf:]==old[0][-rf:]))
 alleles,stats=assemble(reference,templates,observations,valid,maximum=maximum)
 new=[s[3:-3] for s in alleles];added=len(new)-len(old)
 summary=dict(stats,added=added,observations=len(observations),inference_truth_used=False)
 return dict(row,start0=start,end0=end,alleles=new,added_alleles=row['added_alleles']+added,assembled_proposals=summary),summary
