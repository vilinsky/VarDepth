"""Verify native cache isolation across runs, including source-integrity errors."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CALLER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CALLER))
from native.runtime45 import file_digest, private_runtime
import vardepth41


class PrivateRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'package'
        self.scratch = Path(self.tmp.name) / 'scratch'
        self.scratch.mkdir()
        build = self.root / 'build'
        build.mkdir(parents=True)
        self.binary = Path('build/libproject.' + ('dylib' if sys.platform == 'darwin' else 'so'))
        (self.root/'native_build.py').write_bytes((CALLER/'native/caller/native_build.py').read_bytes())
        (self.root/'project.cpp').write_text('int version() { return 1; }')
        (self.root/self.binary).write_bytes(b'packaged kernel')
        (build/'project.sha256').write_text('previous toolchain')
        (self.root/'VERSION.json').write_text('{"version":"test"}')
        files = {str(p.relative_to(self.root)): file_digest(p) for p in self.root.rglob('*') if p.is_file()}
        self.lock = self.root/'RELEASE_LOCK.json'
        self.lock.write_text(json.dumps({'version':'test','files':files}))
        self.source = {**files,'RELEASE_LOCK.json':file_digest(self.lock)}

    def runtime(self):
        return private_runtime(self.root,'RELEASE_LOCK.json','files',self.scratch)

    def test_per_run_recompilation_leaves_all_packaged_bytes_untouched(self):
        with self.runtime() as (first, _, _), self.runtime() as (second, _, _):
            self.assertNotEqual(first, second)
            for runtime in (first,second):
                spec = importlib.util.spec_from_file_location('test_native_build', runtime/'native_build.py')
                build = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(build)
                def compiler(command, check):
                    Path(command[-1]).write_bytes(b'rebuilt kernel')
                with patch.object(build,'build_identity',return_value=b'new toolchain'), patch.object(
                        build.subprocess,'run',side_effect=compiler) as compile_kernel:
                    self.assertEqual(build.build_library(runtime/'project.cpp').read_bytes(), b'rebuilt kernel')
                    build.build_library(runtime/'project.cpp')
                    compile_kernel.assert_called_once()
                self.assertNotEqual((runtime/'build/project.sha256').read_text(), 'previous toolchain')
            self.assertEqual((self.root/self.binary).read_bytes(), b'packaged kernel')
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(self.source, {n:file_digest(self.root/n) for n in self.source})
        with self.runtime() as (third,_,_):
            self.assertEqual((third/self.binary).read_bytes(), b'packaged kernel')

    def test_caller_publishes_completion_only_after_rechecking_source(self):
        out = self.scratch/'job'
        argv = ['vardepth45.py','--bam','sample.bam','--reference','ref.fa','--panel','panel.bcf',
                '--genetic-map','map.gz','--chrom','chr1','--sample','test','--out',str(out)]
        def corrupt_source(args, runtime, *unused):
            self.assertNotEqual(runtime, self.root)
            self.assertEqual((runtime/'project.cpp').read_bytes(), (self.root/'project.cpp').read_bytes())
            (self.root/'project.cpp').write_text('modified during invocation')
            return {'success': True}
        with patch.object(sys,'argv',argv), patch.object(vardepth41,'HERE',self.root), patch.object(
                vardepth41,'run',side_effect=corrupt_source):
            with self.assertRaisesRegex(ValueError, 'Release content changed: project.cpp'):
                vardepth41.main()
        self.assertFalse((out/'COMPLETE.json').exists())
        with self.assertRaisesRegex(ValueError, 'Release content changed: project.cpp'), self.runtime():
            self.fail('Invalid source passed entry validation')


if __name__ == '__main__':
    unittest.main()
