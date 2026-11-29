"""Score completed baseline callsets missed by an interrupted scheduler."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import time
from run47 import score,MODES
root=Path(sys.argv[1]).resolve()
end=time.monotonic()+2700
jobs=[(root/'study'/s,m) for s in ('development','audit','confirm') for m in MODES if s!='audit' or m not in ('wgs2','wgs8')]
while jobs:
    for stage,mode in jobs.copy():
        result=stage/'scores'/(mode+'-v46r.json')
        if result.exists():
            jobs.remove((stage,mode));continue
        if (stage/'base'/mode/'calls.vcf.gz.filter.json').exists():
            # Native runner will publish a score normally; avoid racing it while active.
            status=root/'score-running'
            old_log=stage/'scores'/('log-'+mode+'-v46r.txt')
            if old_log.exists() and 'ModuleNotFoundError' in old_log.read_text():
                score(root,root/'base',stage,mode,'v46r',stage/'base'/mode/'calls.vcf.gz',keep=stage.name!='confirm')
                jobs.remove((stage,mode))
    if jobs and time.monotonic()>end:raise TimeoutError(jobs)
    if jobs:time.sleep(5)
