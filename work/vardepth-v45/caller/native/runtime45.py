"""Run verified package files in a private writable directory for each invocation."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import stat
import tempfile


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_files(root, files):
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Invalid manifest path: {name}')
        if file_digest(root / relative) != expected:
            raise ValueError(f'Release content changed: {name}')


@contextmanager
def private_runtime(root, manifest_name, file_key, directory=None):
    """Copy only manifested files. Native build workers may update their own copies."""
    manifest_path = root / manifest_name
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    files = manifest[file_key]
    verify_files(root, files)
    with tempfile.TemporaryDirectory(prefix='vardepth-runtime-', dir=directory) as name:
        runtime = Path(name)
        for relative in files:
            dest = runtime / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, dest)
            dest.chmod(stat.S_IMODE(dest.stat().st_mode) | stat.S_IWUSR)
        (runtime / manifest_name).write_bytes(raw)
        verify_files(runtime, files)
        try:
            yield runtime, manifest, hashlib.sha256(raw).hexdigest()
        finally:
            if manifest_path.read_bytes() != raw:
                raise ValueError(f'Release manifest changed during execution: {manifest_name}')
            verify_files(root, files)
