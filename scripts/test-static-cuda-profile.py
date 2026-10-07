#!/usr/bin/env python3
"""Exercise the static CUDA PLE build contract with a mocked Linux toolchain."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name('build-static-cuda.sh')


class StaticCudaProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='strata-cuda-profile-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / 'repo'
        (self.repo / 'scripts').mkdir(parents=True)
        (self.repo / 'engine/strata').mkdir(parents=True)
        shutil.copyfile(SCRIPT, self.repo / 'scripts/build-static-cuda.sh')
        checker = self.repo / 'scripts/check-static-cuda-elf.py'
        checker.write_text('raise SystemExit(0)\n')
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        (self.bin / 'uname').write_text('#!/bin/sh\necho Linux\n')
        (self.bin / 'cmake').write_text(
            '#!/usr/bin/env python3\n'
            'import json, os, pathlib, sys\n'
            'with open(os.environ["CMAKE_CAPTURE"], "a") as out: out.write(json.dumps(sys.argv[1:])+"\\n")\n'
            'if "--build" in sys.argv:\n'
            ' b=pathlib.Path(sys.argv[sys.argv.index("--build")+1]); b.mkdir(parents=True, exist_ok=True)\n'
            ' p=b/"strata"; p.write_text("#!/bin/sh\\necho help\\n"); p.chmod(0o755)\n')
        for executable in self.bin.iterdir(): executable.chmod(0o755)
        self.capture = self.root / 'cmake.jsonl'
        self.build = self.root / 'build'
        subprocess.run(['git', 'init', '-q', str(self.repo)], check=True)
        subprocess.run(['git', '-C', str(self.repo), 'add', '.'], check=True)
        subprocess.run(['git', '-C', str(self.repo), '-c', 'user.email=fixture@example.invalid',
                        '-c', 'user.name=Fixture', 'commit', '-qm', 'mock toolchain fixture'], check=True)

    def run_profile(self, value='unset', source_revision=None):
        env = dict(os.environ)
        env.update(PATH=f'{self.bin}{os.pathsep}{env["PATH"]}',
                   STRATA_BUILD_DIR=str(self.build), CMAKE_CAPTURE=str(self.capture),
                   CUDA_ARCHITECTURES='120')
        env.pop('STRATA_KAR_PLE', None)
        env.pop('SOURCE_REVISION', None)
        if value != 'unset':
            env['STRATA_KAR_PLE'] = value
        if source_revision is not None:
            env['SOURCE_REVISION'] = source_revision
        return subprocess.run(['bash', str(self.repo / 'scripts/build-static-cuda.sh')],
                              env=env, text=True, capture_output=True)

    def captured_configure(self):
        calls = [json.loads(line) for line in self.capture.read_text().splitlines()]
        configure = next(call for call in reversed(calls) if '-S' in call)
        return {arg.split('=', 1)[0]: arg.split('=', 1)[1]
                for arg in configure if arg.startswith('-D') and '=' in arg}

    def test_defaults_off_and_explicitly_keeps_static_cuda_runtime(self):
        result = self.run_profile()
        self.assertEqual(result.returncode, 0, result.stderr)
        flags = self.captured_configure()
        self.assertEqual(flags['-DSTRATA_CUDA_STATIC'], 'ON')
        self.assertEqual(flags['-DSTRATA_NEXT_EXPERIMENTAL_KAR_PLE'], 'OFF')
        self.assertEqual(flags['-DSTRATA_NEXT_EXPERIMENTAL_KAR_EXPERTS'], 'OFF')
        self.assertEqual(flags['-DSTRATA_NEXT_EXPERIMENTAL_PLE_TRACE'], 'OFF')
        self.assertEqual(flags['-DSTRATA_NEXT_KAR_DIR'], str(self.repo / 'gpu/kar'))
        features = json.loads((self.build / 'BUILD-FEATURES.json').read_text())
        self.assertFalse(features['features']['kar_ple'])
        self.assertTrue(features['features']['cuda_static_runtime'])
        self.assertTrue(features['features']['cxx_static_runtime'])

    def test_enabled_profile_is_build_only_and_expert_arm_stays_off(self):
        result = self.run_profile('1')
        self.assertEqual(result.returncode, 0, result.stderr)
        flags = self.captured_configure()
        self.assertEqual(flags['-DSTRATA_NEXT_EXPERIMENTAL_KAR_PLE'], 'ON')
        self.assertEqual(flags['-DSTRATA_NEXT_EXPERIMENTAL_KAR_EXPERTS'], 'OFF')
        self.assertEqual(flags['-DSTRATA_NEXT_EXPERIMENTAL_PLE_TRACE'], 'OFF')
        self.assertTrue(json.loads((self.build / 'BUILD-FEATURES.json').read_text())['features']['kar_ple'])

    def test_explicit_disable_resets_an_existing_cmake_cache(self):
        self.assertEqual(self.run_profile('1').returncode, 0)
        result = self.run_profile('0')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.captured_configure()['-DSTRATA_NEXT_EXPERIMENTAL_KAR_PLE'], 'OFF')
        self.assertFalse(json.loads((self.build / 'BUILD-FEATURES.json').read_text())['features']['kar_ple'])

    def test_invalid_values_fail_before_cmake(self):
        for value in ('', 'true', 'ON', '2', '01'):
            with self.subTest(value=value):
                self.capture.unlink(missing_ok=True)
                result = self.run_profile(value)
                self.assertEqual(result.returncode, 2)
                self.assertIn('exactly 0 or 1', result.stderr)
                self.assertFalse(self.capture.exists())

    def test_archive_checkout_records_explicit_exact_source_revision(self):
        revision = 'a1' * 20
        (self.repo / '.git').rename(self.repo / '.git-hidden')
        result = self.run_profile('1', source_revision=revision)
        self.assertEqual(result.returncode, 0, result.stderr)
        features = json.loads((self.build / 'BUILD-FEATURES.json').read_text())
        self.assertEqual(features['source_revision'], revision)

    def test_invalid_source_revision_fails_before_cmake(self):
        result = self.run_profile('1', source_revision='not-a-commit')
        self.assertEqual(result.returncode, 2)
        self.assertIn('SOURCE_REVISION must be an exact lowercase 40-character Git commit', result.stderr)
        self.assertFalse(self.capture.exists())


if __name__ == '__main__':
    unittest.main()
