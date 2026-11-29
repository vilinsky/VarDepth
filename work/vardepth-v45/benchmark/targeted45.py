"""Paired chr17–22 target benchmark; normal filter code, full 50-kb context, sparse emission."""
import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import gzip
from itertools import zip_longest
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile

import pysam
import numpy as np
import compact45 as compact
import indel_errors45
from indel_errors45 import BINS, collect, count_metrics, small_indels

HERE = Path(__file__).resolve()
FILTER = HERE.parents[1]/'filter'
METHODS = ('before','corrected','corrected_trained')
SCOPED = 'corrected_trained_in_capture'
CHROMS = tuple(f'chr{i}' for i in range(17,23))
EXCLUDED = (30_000_000,40_000_000)
PAD = 1000


def child():
    """Use the specified release's modules in its own interpreter."""
    action,scripts,source,model_file,profile_file,destination,library = sys.argv[2:]
    sys.path.insert(0,scripts)
    import apply44
    import features43
    if action == 'profile':
        width = json.loads(Path(model_file).read_text())['context_window_bp']
        if width != 50_000:
            raise ValueError('Expected 50 kb context')
        profile = features43.depth_profile(source,width)
        Path(profile_file).write_text(json.dumps([[c,b,v] for (c,b),v in sorted(profile.items())]))
        return
    if action != 'apply':
        raise ValueError('Invalid child action')
    if library != '-':
        import native44
        native44.activate(library)
    profile = {(c,b):v for c,b,v in json.loads(Path(profile_file).read_text())}
    if hasattr(apply44,'scoring_input'):
        standard = apply44.scoring_input
        @contextmanager
        def full_context(source, width, directory):
            with standard(source,width,directory) as (sample,header,unused,rows):
                yield sample, header, profile, rows
        apply44.scoring_input = full_context
    else:
        apply44.depth_profile = lambda source,width:profile
    apply44.apply(source,destination,model_file)


def merge(regions):
    merged = []
    for lo,hi in sorted(regions):
        if lo >= hi:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0],max(merged[-1][1],hi))
        else:
            merged.append((lo,hi))
    return merged


def masks(path):
    data = {c:[] for c in CHROMS}
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:
        for line in f:
            row = line.split()
            if len(row)>=3 and row[0] in data:
                data[row[0]].append((int(row[1]),int(row[2])))
    return {c:merge(v) for c,v in data.items()}


def exclude_pilot(regions, chrom):
    if chrom != 'chr20':
        return regions
    start,end = EXCLUDED
    return merge(pair for lo,hi in regions for pair in [(lo,min(start,hi)),(max(end,lo),hi)])


def padded(regions, length):
    return merge((max(0,lo-PAD),min(length,hi+PAD)) for lo,hi in regions)


def subset(source, output, chrom, regions, truth_sample=None):
    ends = [hi for lo,hi in regions]
    with pysam.VariantFile(source) as vf:
        if truth_sample:
            vf.subset_samples([truth_sample])
        elif len(vf.header.samples)!=1:
            raise ValueError('Expected one sample after optional truth selection')
        if chrom not in vf.header.contigs or not regions:
            raise ValueError(f'Missing contig or empty target list: {chrom}')
        try:
            stream = vf.fetch(chrom, regions[0][0], regions[-1][1])
        except (ValueError,OSError):
            stream = iter(vf)
        n = 0
        with pysam.VariantFile(output,'wz',header=vf.header) as out:
            for rec in stream:
                if rec.contig != chrom:
                    continue
                index = bisect_right(ends,rec.start)
                if index < len(regions) and regions[index][0] < max(rec.start+1,rec.stop):
                    out.write(rec)
                    n += 1
    pysam.tabix_index(str(output), preset='vcf')
    return n


def execute(command, log):
    env = dict(os.environ, OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with log.open('w') as f:
        result = subprocess.run([str(x) for x in command],stdout=f,stderr=subprocess.STDOUT,env=env)
    if result.returncode:
        raise ValueError(f"{Path(str(command[0])).name} failed: {log.read_text()[-3000:]}")


def filter_rows(args, raw, ranges, chrom, out):
    compact.CHROM = chrom
    cropped,sensitivity = out/'raw.vcf.gz',out/'sensitivity.vcf.gz'
    n = subset(raw,cropped,chrom,ranges)
    execute([sys.executable,FILTER/'select_calls42.py','--source',cropped,'--output',sensitivity,
             '--profile','sensitivity'],out/'select.log')
    hashes, inputs = {}, {}
    for method in METHODS:
        scripts = args.baseline_filter if method=='before' else FILTER
        model = args.trained_model if method=='corrected_trained' else args.model
        profile = out/('old-profile.json' if method=='before' else 'canonical-profile.json')
        if not profile.exists():
            # v42 changes FILTER and one provenance tag only, and preserves all depth anchors.
            execute([sys.executable,HERE,'_','profile',scripts,raw,model,profile,'-','-'],out/f'{method}-profile.log')
        result = out/(method+'.vcf.gz')
        execute([sys.executable,HERE,'_','apply',scripts,sensitivity,model,profile,result,args.native_library or '-'],
                out/(method+'.log'))
        receipt = json.loads(Path(str(result)+'.filter.json').read_text())
        if not receipt['success'] or receipt['counts']['records'] != n:
            raise ValueError('Incomplete normal-filter output')
        query = out/(method+'-gt.vcf.gz')
        hashes[method] = compact.evaluation_view(result,query)
        inputs[method] = query
    return inputs,hashes,n


def validate_pilot(args, cap):
    base = json.loads((args.verify_pilot/'results.json').read_text())
    if (base['model_sha256'] != compact.digest(args.model) or base['trained_sha256'] != compact.digest(args.trained_model)
            or base['native_library_sha256'] != (compact.digest(args.native_library) if args.native_library else None)):
        raise ValueError('Models or inference backend differ from primary pilot')
    chrom='chr20'
    source = args.verify_pilot/'work'/'wes'/'raw.vcf.gz'
    if compact.digest(source) != base['modes']['wes']['raw']['sha256']:
        raise ValueError('Primary smoke source digest differs')
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        t=Path(tmp)
        full=t/'full'; sparse=t/'sparse'; full.mkdir(); sparse.mkdir()
        original = base['modes']['wes']['pass_gt_sha256']
        query, hashes, _ = filter_rows(args,source,[EXCLUDED],chrom,full)
        if any(hashes[m] != original[m] for m in METHODS):
            raise ValueError(f'Full-interval PASS genotypes differ from primary pilot: {hashes} vs {original}')
        windows = compact.intersect(padded(cap[chrom],EXCLUDED[1]),[EXCLUDED])
        _, narrow, _ = filter_rows(args,source,windows,chrom,sparse)
        for m in METHODS:
            expected = t/(m+'-restricted.vcf.gz')
            subset(query[m],expected,chrom,windows)
            if compact.digest(expected) != narrow[m]:
                raise ValueError(f'Sparse target-window PASS genotypes differ from projected primary output: {m}')
    return {'full_pilot_pass_gt_sha256':hashes,'target_window_pass_gt_sha256':narrow,'exact_match':True}


def merge_filtered(corrected, trained, capture_regions, output, chrom):
    """Use the normal filter's BED rule on each original VCF anchor."""
    count=0
    with pysam.VariantFile(corrected) as left, pysam.VariantFile(trained) as right:
        if tuple(left.header.samples)!=tuple(right.header.samples) or len(left.header.samples)!=1:
            raise ValueError('Different samples or non-single-sample filter results')
        capture_regions.validate(left.header)
        with pysam.VariantFile(output,'wb',header=left.header) as selected:
            previous=-1
            for a,b in zip_longest(left,right):
                if a is None or b is None:
                    raise ValueError('Different numbers of filtered candidate rows')
                ac,bc=a.samples[0],b.samples[0]
                if (a.contig!=chrom or a.start<previous or (a.contig,a.start,a.alleles,a.id,ac['GT'],ac.phased)
                        !=(b.contig,b.start,b.alleles,b.id,bc['GT'],bc.phased)):
                    raise ValueError('Filtered genotype streams differ in row, allele, genotype, phase or order')
                previous=a.start
                use=b if capture_regions.contains(chrom,a.start) else a
                use.translate(selected.header)
                selected.write(use)
                count+=1
    return count


def read_counts(path):
    counts = compact.split_counts(path)
    _,bins = collect(path,counts)
    return {'classes':counts, 'indel_length':bins,'short_indels_1_50':small_indels(bins)}


def cached_case(args,case,signature):
    label=case['assay']+'-'+case['chrom']
    saved=args.out/(label+'.json')
    if not saved.exists():
        return None
    old=json.loads(saved.read_text())
    if not args.can_reuse_cache:
        raise ValueError(f'Cannot verify the RTG wrapper payload for cached {label}; use a fresh --out or --rtg-jar')
    if old['signature'] != signature or old['source_sha256'] != compact.digest(Path(case['source'])):
        raise ValueError(f'Different inputs, reference, software or options for cached {label}; use a fresh --out')
    return old


def run_case(inputs):
    args, case, capture, confident, signature = inputs
    chrom,assay,raw = case['chrom'],case['assay'],Path(case['source'])
    label = assay+'-'+chrom
    saved = args.out/(label+'.json')
    previous=cached_case(args,case,signature)
    if previous is not None:
        return previous
    with pysam.VariantFile(raw) as vf:
        if list(vf.header.samples) != ['HG005'] or 'V42OF' in vf.header.info or 'V44P' in vf.header.formats:
            raise ValueError('Supply original public HG005 calls before filtering')
        length = vf.header.contigs[chrom].length
    targets = exclude_pilot(capture,chrom)
    ranges = padded(targets,length)
    assessed = compact.intersect(targets,confident)
    if not assessed:
        raise ValueError(f'No confident target bases: {chrom}')
    with tempfile.TemporaryDirectory(dir=args.out,prefix=label+'-') as tmp:
        t = Path(tmp)
        context_truth = t/'truth-context.vcf.gz'
        subset(args.truth,context_truth,chrom,ranges,args.truth_sample)
        compact.CHROM=chrom
        truth=t/'truth-GT.vcf.gz'
        truth_hash=compact.evaluation_view(context_truth,truth)
        mask=t/'evaluate.bed'
        mask.write_text(''.join(f'{chrom}\t{s}\t{e}\n' for s,e in assessed))
        queries,hashes,n = filter_rows(args,raw,ranges,chrom,t)
        if args.include_scoped:
            sys.path.insert(0,str(FILTER))
            from regions45 import IndelRegions
            merged = t/'scoped.bcf'
            count = merge_filtered(t/'corrected.vcf.gz',t/'corrected_trained.vcf.gz',
                                   IndelRegions(args.capture),merged,chrom)
            if count != n:
                raise ValueError('Scoped merge has a different candidate row count')
            queries[SCOPED] = t/'scoped-GT.vcf.gz'
            hashes[SCOPED] = compact.evaluation_view(merged,queries[SCOPED])
        command = [args.java,'-Xmx'+args.java_memory,'-jar',args.rtg_jar] if args.rtg_jar else [args.rtg]
        unique, results = {},{}
        for method in queries:
            if hashes[method] not in unique:
                dest = t/(method+'-rtg')
                execute(command+['vcfeval','--baseline',truth,'--calls',queries[method],'--template',args.sdf,
                    '--evaluation-regions',mask,'--threads',str(args.threads),'--no-roc','--output-mode','split',
                    '--output',dest],t/(method+'-rtg.log'))
                unique[hashes[method]] = read_counts(dest)
            results[method]=unique[hashes[method]]
        result={'assay':assay,'chrom':chrom,'signature':signature,'source_sha256':compact.digest(raw),
                'candidate_context_records':n,'capture_bp':sum(b-a for a,b in targets),
                'assessed_bp':sum(b-a for a,b in assessed),'mask_sha256':compact.digest(mask),
                'truth_pass_gt_sha256':truth_hash,'query_pass_gt_sha256':hashes,'results':results}
    compact.save(saved,result)
    print(f'Completed {label}',flush=True)
    return result


def aggregate(rows, method_names=METHODS):
    final={}
    for assay in sorted({x['assay'] for x in rows}):
        subset_rows=[x for x in rows if x['assay']==assay]
        methods={}
        for method in method_names:
            pool={}
            for group,labels in [('classes',compact.CLASSES),('indel_length',BINS)]:
                bins={}
                for label in labels:
                    bins[label]=count_metrics({k:sum(r['results'][method][group][label][k] for r in subset_rows)
                                               for k in ('query_tp','truth_tp','fn','fp')})
                pool[group]=bins
            pool['short_indels_1_50']=small_indels(pool['indel_length'])
            methods[method]=pool
        final[assay]={'chromosomes':[r['chrom'] for r in subset_rows],
                      'all_six_chromosomes':len(subset_rows)==6,
                      'assessed_bp':sum(r['assessed_bp'] for r in subset_rows), 'results':methods}
    return final


def cache_signature(plan):
    return hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def reference_digest(path):
    """Cover names and contents, including nested SDFs and symlinked storage."""
    entries = []
    def visit(directory, ancestors):
        real = directory.resolve()
        if real in ancestors:
            raise ValueError(f'Cyclic reference directory: {directory}')
        for item in directory.iterdir():
            if item.is_dir():
                visit(item,ancestors | {real})
            elif item.is_file():
                entries.append((item.relative_to(path).as_posix(),compact.digest(item)))
            else:
                raise ValueError(f'Reference contains an unreadable or nonregular entry: {item}')
    visit(path,set())
    if not entries:
        raise ValueError('Reference SDF contains no files')
    return {'file_count':len(entries),'sha256':cache_signature(sorted(entries))}


def rtg_identity(args):
    launcher = shutil.which(str(args.java if args.rtg_jar else args.rtg))
    if not launcher:
        raise FileNotFoundError('RTG or its Java launcher was not found')
    launcher = Path(launcher).absolute()
    artifacts = {'launcher_sha256':compact.digest(launcher)}
    if args.rtg_jar:
        artifacts['engine_jar_sha256'] = compact.digest(args.rtg_jar)
        cmd = [str(launcher),'-Xmx'+args.java_memory,'-jar',str(args.rtg_jar),'version']
    else:
        cmd = [str(launcher),'version']
    env = os.environ.copy()
    if not args.rtg_jar:
        # A launcher script may select a different RTG.jar through a site configuration.
        # The JVM's class path reports the payload actually launched for RTG version.
        env['JDK_JAVA_OPTIONS'] = (env.get('JDK_JAVA_OPTIONS','') + ' -XshowSettings:properties').strip()
    proc = subprocess.run(cmd,check=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
    lines = [line.strip() for line in proc.stdout.splitlines()]
    versions = [line for line in lines if line.startswith(('Product:', 'Core Version:', 'JVM:'))]
    if not any(line.startswith('Product:') for line in versions):
        raise ValueError('Could not identify RTG from its version output')
    artifacts['version'] = versions
    if not args.rtg_jar:
        classpaths = [line.partition('=')[2].strip() for line in lines if line.startswith('java.class.path =')]
        for cp in reversed(classpaths):
            jars = [Path(v) for v in cp.split(os.pathsep)]
            if jars and all(v.is_absolute() and v.suffix.lower()=='.jar' and v.is_file() for v in jars):
                artifacts['engine_classpath_sha256'] = [compact.digest(v) for v in jars]
                break
        if 'engine_classpath_sha256' not in artifacts:
            with launcher.open('rb') as stream:
                magic = stream.read(4)
            native = magic==b'\x7fELF' or magic[:2]==b'MZ' or magic in (
                bytes.fromhex('feedface'),bytes.fromhex('feedfacf'),bytes.fromhex('cefaedfe'),
                bytes.fromhex('cffaedfe'),bytes.fromhex('cafebabe'),bytes.fromhex('cafebabf'))
            if not native:
                artifacts['unresolved_wrapper_payload'] = True
    return artifacts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['sources','truth','confident','capture','sdf','baseline-filter','model','trained-model','verify-pilot','out']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--include-scoped',action='store_true',
                   help='Also evaluate the trained indel policy only at anchors in the capture BED')
    p.add_argument('--truth-sample')
    p.add_argument('--native-library',type=Path)
    p.add_argument('--rtg',default='rtg')
    p.add_argument('--rtg-jar',type=Path)
    p.add_argument('--java',default='java')
    p.add_argument('--java-memory',default='2g')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--jobs',type=int,default=1)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cases=json.loads(args.sources.read_text())
    if not cases or any(r['assay'] not in ('wes','hybrid') or r['chrom'] not in CHROMS for r in cases):
        raise ValueError('Supply only WES or hybrid sources on chr17–22')
    if len({(r['assay'],r['chrom']) for r in cases})!=len(cases):
        raise ValueError('Duplicate source assay and chromosome')
    cap,conf = masks(args.capture),masks(args.confident)
    runtime = rtg_identity(args)
    args.can_reuse_cache = not runtime.get('unresolved_wrapper_payload',False)
    plan={'protocol':'HG005-targeted-chr17-22-v1','excluded_chr20_0based':EXCLUDED,'context_bp':PAD,
          'reference_sdf':str(args.sdf),'reference_sdf_contents':reference_digest(args.sdf),
          'evaluator_sha256':compact.digest(HERE),
          'benchmark_helpers_sha256':{Path(m.__file__).name:compact.digest(Path(m.__file__))
                                      for m in (compact,indel_errors45)},
          'rtg':runtime,'rtg_threads':args.threads,
          'runtime_versions':{'python':sys.version,'numpy':np.__version__,'pysam':pysam.__version__},
          'truth_sha256':compact.digest(args.truth),'capture_sha256':compact.digest(args.capture),
          'confident_sha256':compact.digest(args.confident),'base_sha256':compact.digest(args.model),
          'trained_sha256':compact.digest(args.trained_model),'truth_sample':args.truth_sample,
          'backend_sha256':compact.digest(args.native_library) if args.native_library else None,
          'filter_scripts_sha256':{n:{p.name:compact.digest(p) for p in sorted(d.glob('*.py'))}
                                   for n,d in [('before',args.baseline_filter),('candidate',FILTER)]}}
    method_names = METHODS
    if args.include_scoped:
        method_names = (*METHODS,SCOPED)
        plan['scoped_policy'] = {'method':SCOPED,'selection':'exploratory after the original chr20 comparison',
                                 'rule':'Original VCF POS-1 in the zero-based half-open capture BED'}
    signature=cache_signature(plan)
    # Validate caches before writing new parity or chromosome results into the directory.
    checked={(r['assay'],r['chrom']):cached_case(args,r,signature) for r in cases}
    parity=validate_pilot(args,cap)
    compact.save(args.out/'parity.json',parity)
    tasks=[(args,r,cap[r['chrom']],conf[r['chrom']],signature) for r in cases
           if checked[(r['assay'],r['chrom'])] is None]
    if args.jobs==1:
        rows=[run_case(x) for x in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows=list(pool.map(run_case,tasks))
    checked.update({(r['assay'],r['chrom']):r for r in rows})
    rows=[checked[(r['assay'],r['chrom'])] for r in cases]
    compact.save(args.out/'results.json',{'plan':plan,'pilot_parity':parity,'pooled':aggregate(rows,method_names),'per_chromosome':rows,
        'scope':'Regional clinical-target research benchmark on previously development-exposed HG005. Normal full-context filters; RTG matching context is target plus 1 kb. Counts summed before computing F1. No whole-caller time estimate.'})


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='_':
        child()
    else:
        main()
