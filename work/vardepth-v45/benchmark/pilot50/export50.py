"""Export regional callsets, exact scores and provenance; verify every retained byte on restore."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def export(root, destination):
    if destination.exists() or not all((root / f).is_file() for f in ('RESULT.json', 'measured30/RESULT.json')):
        raise ValueError('Export requires a completed study and a new archive')
    paths = {'RESULT.json', 'DEPTH_STRATA.json', 'freeze/DEVELOPMENT.json', 'freeze/FREEZE.json'}
    def add(path):
        if path.is_file():
            paths.add(path.relative_to(root).as_posix())
    for p in (root / 'package').glob('*'):
        if p.suffix in ('.json','.bed'):
            add(p)
    for p in ('setup.log', 'prepare.log', 'prepare-dev.log','NATIVE_IMAGE','sdf.log','assembly.log'):
        add(root / p)
    for name in ('dev001','dev003','dev004','holdout'):
        st = root / 'study' / name
        for pattern in ('data/INPUTS.json','data/PANEL.json','data/*.bed','data/truth.vcf.gz*',
                        'original/*.vcf.gz*','original/INPUTS.json','v50-*/RUN.json',
                        'v50-wgs/*.vcf.gz*','scores/*.json','tandem/*.json','assembly/*/COMPLETE.json',
                        'assembly/*/calls.vcf.gz*','assembly/*/reference.g.vcf.gz*','assembly/*/run.log'):
            for path in st.glob(pattern):
                add(path)
        if name=='holdout':
            for pattern in ('trials/v48/*.vcf.gz*','deepvariant/wgs/*.vcf.gz*','deepvariant/wgs/complete.json',
                            'native/*/FINAL.json','evidence/*/*/complete.json','errors/wgs-*/all/*.vcf.gz*',
                            'tandem/*/all/*.vcf.gz*','v50-*/cycle*.vcf.gz*'):
                for path in st.glob(pattern):
                    add(path)
    measured = root/'measured30'
    for file in ('PLAN.json', 'RESULT.json'):
        add(measured/file)
    st = measured/'study/holdout'
    for pattern in ('data/INPUTS.json', 'scores/wgs-*.json', 'tandem/*.json', 'v50-wgs/*',
                    'assembly/*/COMPLETE.json', 'assembly/*/calls.vcf.gz*', 'assembly/*/reference.g.vcf.gz*',
                    'assembly/*/run.log', 'trials/v48/*.vcf.gz*', 'deepvariant/wgs/*.vcf.gz*',
                    'deepvariant/wgs/complete.json', 'native/wgs/FINAL.json', 'evidence/*/*/complete.json',
                    'errors/wgs-*/all/*.vcf.gz*', 'tandem/*/all/*.vcf.gz*', 'subsample.log'):
        for path in st.glob(pattern):
            add(path)
    with tarfile.open(destination,'x:gz',compresslevel=2,dereference=True) as archive:
        entries = {}
        for name in sorted(paths):
            p = root / name
            entries[name] = sha(p)
            archive.add(p, arcname=name, recursive=False)
        b = (json.dumps(entries,indent=2)+'\n').encode()
        info=tarfile.TarInfo('MANIFEST.json')
        info.size=len(b)
        archive.addfile(info,io.BytesIO(b))
    print(json.dumps({'files':len(paths),'bytes':destination.stat().st_size,'sha256':sha(destination)}))


def restore(archive_path, destination, expected):
    if sha(archive_path) != expected or destination.exists():
        raise ValueError('Transport checksum mismatch or existing destination')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp, tarfile.open(archive_path) as ar:
        stage=Path(tmp)/'readback'
        stage.mkdir()
        observed=set()
        for member in ar:
            name=PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts or member.name in observed:
                raise ValueError(f'Unsafe or duplicate archive entry: {member.name}')
            target=stage/name
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:
                shutil.copyfileobj(ar.extractfile(member),f)
            observed.add(member.name)
        declared=json.loads((stage/'MANIFEST.json').read_bytes())
        if observed != set(declared)|{'MANIFEST.json'} or any(sha(stage/k)!=v for k,v in declared.items()):
            raise ValueError('Extracted bytes do not match the manifest')
        report={'sha256':expected,'bytes':archive_path.stat().st_size,'files_verified':len(declared)}
        (stage/'READBACK.json').write_text(json.dumps(report,indent=2)+'\n')
        stage.rename(destination)
        print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    e=sub.add_parser('export')
    e.add_argument('root',type=Path)
    e.add_argument('archive',type=Path)
    r=sub.add_parser('restore')
    r.add_argument('archive',type=Path)
    r.add_argument('destination',type=Path)
    r.add_argument('expected')
    a=p.parse_args()
    if a.action=='export':
        export(a.root.resolve(),a.archive)
    else:
        restore(a.archive,a.destination,a.expected)
