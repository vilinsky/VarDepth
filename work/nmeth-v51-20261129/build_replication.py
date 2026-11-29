"""Prepare chromosome-specific benchmark adapters, leaving all method and model files intact."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
R = HERE.with_name('nmeth-rep20-20261129')
O = PROJECT / 'outputs/nmeth-v51-20261129'
D = O / 'replication'
R.mkdir(exist_ok=True)
D.mkdir(exist_ok=True)
plan = json.loads((O / 'REPLICATION_PROTOCOL.json').read_bytes())
proto = dict(external_donors=plan['donors'], windows_chr20_bed0=plan['windows_bed0'],
             preregistered_design=plan, revision=plan['caller_revision'])
(D / 'PROTOCOL.json').write_text(json.dumps(proto, indent=2) + '\n')

def adapter(source, dest):
    content = source.read_text().replace('chr22', 'chr20').replace('50818468', '64444167')
    content = content.replace('50_818_468', '64_444_167').replace("('22','chr20')","('20','chr20')")
    content = content.replace('ac37ec46683600f808cdd41eac1d55cd', 'b18e6c531b0bd70e949a7fc20859cb01')
    content = content.replace('work/neural-data/reference/chr20', 'work/neural-independent/data/reference/chr20')
    content = content.replace("'outputs/nmeth-v51-20261129'", "'outputs/nmeth-v51-20261129/replication'")
    content = content.replace("PROJECT/'work/vardepth-v45/benchmark'", "HERE/'base/benchmark'")
    content = content.replace('len(px)==4', 'len(px)==len(PEOPLE)')
    if source.name == 'assay_data.py':
        content = content.replace("PEOPLE+['HG002']", 'PEOPLE')
    if source.name == 'run_study.py':
        content = content.replace("'--sample',sample]", "'--sample',sample,'--chrom',meta['chrom']]")
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(content)

for filename in ('stage_public','panel','prepare_inputs','check_identity','run_study','native_mac',
                 'routed','score_external','summarize','discordance','assay_data','read_rescue'):
    adapter(HERE / (filename + '.py'), R / (filename + '.py'))
source = HERE / 'base/benchmark'
for rel in ('.','pilot47','pilot48','pilot51'):
    for item in (source / rel).glob('*.py'):
        adapter(item,R/'base/benchmark'/rel/item.name)
for name in ('caller','training','filter'):
    dest = R / 'base' / name
    if not dest.exists():dest.symlink_to((HERE/'base'/name).resolve())
for name in ('nygc.index','exome.index','hprc-callsets.csv','beagle.jar','consensus.lifted.bed',
             'localbin','package','panel_io_macos_x86_64'):
    dest = R / name
    if not dest.exists():dest.symlink_to((HERE/name).resolve())
