"""Unpack a transfer only after verifying every aggregate and the archive SHA-256."""
import argparse
import hashlib
from pathlib import Path
import json
import tarfile


def unpack(archive, expected_sha256, destination):
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=expected_sha256:
        raise ValueError('Aggregate archive changed in transit')
    with tarfile.open(archive,'r:gz') as package:
        to_write={}
        for item in package.getmembers():
            filename=Path(item.name)
            if not item.isfile() or filename.is_absolute() or '..' in filename.parts or filename.suffix!='.json' or item.name in to_write:
                raise ValueError('Unexpected member: '+item.name)
            to_write[item.name]=package.extractfile(item).read()
            json.loads(to_write[item.name])
    seals=[n for n in to_write if n.startswith('TRANSFER_')]
    if len(seals)!=1:raise ValueError('Expected one transfer manifest')
    expected=json.loads(to_write[seals[0]])
    observed={k:hashlib.sha256(v).hexdigest() for k,v in to_write.items() if k!=seals[0]}
    if observed!=expected:raise ValueError('One or more files failed the transfer manifest')
    for name,contents in to_write.items():
        out=destination/name
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.is_file():
            if out.read_bytes()!=contents:raise ValueError('Local file differs from verified archive: '+name)
            continue
        with out.open('xb') as f:f.write(contents)
    print('Verified and read back',len(expected),'aggregate or model files')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('sha256');p.add_argument('dest',type=Path)
    a=p.parse_args()
    unpack(a.archive,a.sha256,a.dest)
