"""Build the frozen standalone HTSlib reader for the host ABI inside the verified private runtime."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import platform

here=Path(__file__).resolve().parent
caller=here/'base/caller'
bench=caller.parent/'benchmark'
sys.path[:0]=[str(caller),str(bench/'pilot47')]
from native import runtime45
import run_native

original=runtime45.private_runtime
@contextmanager
def runtime(*args,**kw):
    with original(*args,**kw) as (root,manifest,lock):
        base=root/'native/caller/base'
        source=base/'core/panel_io.cpp'
        target=base/'build/panel_io'
        mac=platform.system()=='Darwin'
        cache=here/('panel_io_macos_x86_64' if mac else 'panel_io_linux_x86_64')
        if not cache.exists():
            tmp=cache.with_suffix('.'+str(__import__('os').getpid()))
            flags=subprocess.check_output(['pkg-config','--cflags','--libs','htslib'],text=True).split()
            compiler=['clang++','-arch','x86_64'] if mac else ['c++']
            subprocess.run([*compiler,'-std=c++17','-O3','-Wall','-Wextra',source,*flags,'-o',tmp],check=True)
            tmp.replace(cache)
        shutil.copyfile(cache,target)
        (args[3]/'LOCAL_BUILD.json').write_text(json.dumps(dict(platform='macOS arm64 with x86_64 HTSlib subprocess' if mac else 'Linux x86_64 with distribution HTSlib',
           release_lock=lock,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),local_executable_sha256=hashlib.sha256(cache.read_bytes()).hexdigest()),indent=2)+'\n')
        yield root,manifest,lock
runtime45.private_runtime=runtime
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--mode',required=True);p.add_argument('--threads',type=int,default=2)
    a=p.parse_args();a.caller=caller;run_native.main(a)
