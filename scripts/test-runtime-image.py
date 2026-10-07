#!/usr/bin/env python3
"""Package corruption and ABI rejection without Docker or GPU access."""
import importlib.util
import hashlib
import json
import subprocess
from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('builder', Path(__file__).with_name('build-runtime-image.py'))
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.pkg, self.stage = root/'package', root/'stage'
        self.pkg.mkdir(); self.stage.mkdir()
        self.provenance = {'schema_version': 1, 'kind': 'static-cuda-preview',
            'source_revision': 'a'*40, 'target': 'x86_64-unknown-linux-musl',
            'engine': {'embedded': True, 'target_os': 'linux', 'target_arch': 'x86_64',
                       'declared_source_revision': 'a'*40, 'bytes': 3, 'sha256': 'b'*64},
            'engine_elf_audit': {'toolkit_shared_libraries': False,
                               'host_glibc_required': True, 'minimum_glibc': '2.43'}}
        features = {'schema_version': 1, 'source_revision': 'a'*40,
                    'cuda_architectures': '120',
                    'features': {'cuda': True, 'cuda_static_runtime': True, 'cxx_static_runtime': True,
                                 'kar_ple': False, 'kar_experts': False, 'ple_trace': False}}
        canonical = (json.dumps(features, sort_keys=True, indent=2) + '\n').encode()
        self.provenance['build_features'] = features
        self.provenance['build_features_sha256'] = hashlib.sha256(canonical).hexdigest()
        (self.pkg/b.NAME).write_bytes(b'not executable; validator does not execute input')
        self.write()

    def write(self):
        (self.pkg/'PROVENANCE.json').write_text(json.dumps(self.provenance))
        (self.pkg/'SHA256SUMS').write_text(''.join(f'{b.digest(self.pkg/n)}  {n}\n' for n in (b.NAME, 'PROVENANCE.json')))
        self.sha = b.digest(self.pkg/'SHA256SUMS')

    def freeze(self, fixture=False):
        return b.freeze(self.pkg, self.stage, self.sha, fixture)

    def test_frozen_bytes_and_explicit_abi_gate(self):
        p = self.freeze()
        (self.pkg/b.NAME).write_bytes(b'modified source after freeze')
        self.assertNotEqual((self.pkg/b.NAME).read_bytes(), (self.stage/b.NAME).read_bytes())
        self.assertEqual(b.check_glibc(p, 'glibc 2.43\n'), '2.43')
        with self.assertRaisesRegex(ValueError, 'below engine'):
            b.check_glibc(p, 'glibc 2.39\n')
        with self.assertRaises(ValueError): b.check_glibc(p, 'musl 1.2.5')

    def test_static_cuda_feature_receipt_is_preserved_and_digest_checked(self):
        features = {'schema_version': 1, 'source_revision': 'a'*40,
                    'cuda_architectures': '120',
                    'features': {'cuda': True, 'cuda_static_runtime': True, 'cxx_static_runtime': True, 'kar_ple': True,
                                 'kar_experts': False, 'ple_trace': False}}
        canonical = (json.dumps(features, sort_keys=True, indent=2) + '\n').encode()
        self.provenance['build_features'] = features
        self.provenance['build_features_sha256'] = hashlib.sha256(canonical).hexdigest()
        self.write()
        p = self.freeze()
        self.assertTrue(p['build_features']['features']['kar_ple'])
        self.provenance['build_features_sha256'] = '0'*64
        self.write()
        shutil.rmtree(self.stage)
        self.stage.mkdir()
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.freeze()

    def test_image_receipt_carries_ple_profile_without_gpu_claim(self):
        self.provenance['build_features']['features']['kar_ple'] = True
        canonical = (json.dumps(self.provenance['build_features'], sort_keys=True, indent=2) + '\n').encode()
        self.provenance['build_features_sha256'] = hashlib.sha256(canonical).hexdigest()
        self.write()
        args = SimpleNamespace(base=b.BASE, package=self.pkg, receipt_sha256=self.sha, cpu_fixture=False)
        image = 'sha256:' + 'c'*64
        calls = []
        def docker(*argv, **kwargs):
            calls.append(argv)
            if argv[0] == 'build':
                Path(argv[argv.index('--iidfile')+1]).write_text(image)
            return SimpleNamespace(stdout='')
        engine_info = json.dumps(self.provenance['engine'])
        with patch.object(b, 'docker', side_effect=docker), \
             patch.object(b, 'isolated_run', side_effect=['glibc 2.43', engine_info, 'help']):
            result = b.assemble(args)
        self.assertEqual(result['build_features']['kar_ple'], True)
        self.assertEqual(result['build_features_sha256'], self.provenance['build_features_sha256'])
        self.assertFalse(result['gpu_tested'])
        self.assertFalse(any('--gpus' in call for call in calls))

    def test_pinned_receipt_rejects_replaced_hashes(self):
        (self.pkg/'SHA256SUMS').write_text('a'*64 + '  ../outside\n')
        with self.assertRaisesRegex(ValueError, 'pinned receipt'): self.freeze()

    def test_corrupt_binary(self):
        (self.pkg/b.NAME).write_bytes(b'corruption')
        with self.assertRaisesRegex(ValueError, 'checksum'): self.freeze()

    def test_duplicate_or_traversal_receipt_even_with_matching_pin(self):
        for data in ['a'*64+'  ../outside\n', (self.pkg/'SHA256SUMS').read_text()*2]:
            with self.subTest(data=data), tempfile.TemporaryDirectory() as stage:
                (self.pkg/'SHA256SUMS').write_text(data)
                with self.assertRaisesRegex(ValueError, 'receipt'):
                    b.freeze(self.pkg, Path(stage), b.digest(self.pkg/'SHA256SUMS'), False)

    def test_no_extra_files_or_symlinks(self):
        extra = self.pkg/'private-model'
        extra.write_text('fixture')
        with self.assertRaisesRegex(ValueError, 'exactly'): self.freeze()
        extra.unlink()
        (self.pkg/b.NAME).unlink()
        (self.pkg/b.NAME).symlink_to('/dev/null')
        with self.assertRaises(OSError): self.freeze()

    def test_fixture_requires_explicit_flag_and_architecture_is_checked(self):
        self.provenance['kind'] = 'cpu-fixture'; self.write()
        with self.assertRaisesRegex(ValueError, 'fixture mode'): self.freeze()
        with tempfile.TemporaryDirectory() as stage:
            self.assertEqual(b.freeze(self.pkg, Path(stage), self.sha, True)['kind'], 'cpu-fixture')
        self.provenance['engine']['target_arch'] = 'aarch64'; self.write()
        with tempfile.TemporaryDirectory() as stage:
            with self.assertRaisesRegex(ValueError, 'identity'): b.freeze(self.pkg, Path(stage), self.sha, True)

    def test_bad_package_never_reaches_docker(self):
        args = SimpleNamespace(base=b.BASE, package=self.pkg, receipt_sha256='0'*64, cpu_fixture=False)
        with patch.object(b, 'docker') as docker:
            with self.assertRaisesRegex(ValueError, 'pinned receipt'): b.assemble(args)
            docker.assert_not_called()

    def test_failed_image_identity_removes_only_created_image(self):
        args = SimpleNamespace(base=b.BASE, package=self.pkg, receipt_sha256=self.sha, cpu_fixture=False)
        image = 'sha256:' + 'c'*64
        calls = []
        def docker(*argv, **kwargs):
            calls.append(argv)
            if argv[0] == 'build':
                Path(argv[argv.index('--iidfile')+1]).write_text(image)
            return SimpleNamespace(stdout='')
        with patch.object(b, 'docker', side_effect=docker), patch.object(b, 'isolated_run', side_effect=['glibc 2.43', '{}']):
            with self.assertRaisesRegex(ValueError, 'metadata differs'): b.assemble(args)
        self.assertEqual(calls[-1], ('image','rm',image))
        self.assertFalse(any('--gpus' in call for call in calls))

    def test_missing_elf_audit_and_size_bound(self):
        self.provenance['engine_elf_audit'] = {}; self.write()
        with self.assertRaisesRegex(ValueError, 'ELF audit'): self.freeze()
        with tempfile.TemporaryDirectory() as stage:
            with self.assertRaisesRegex(ValueError, 'size limit'):
                b.frozen_file(self.pkg/b.NAME, Path(stage)/'out', 1)


class IsolatedProbeTests(unittest.TestCase):
    def setUp(self):
        reporter = patch.object(b, '_report_best_effort')
        reporter.start()
        self.addCleanup(reporter.stop)

    def fake_docker(self, calls, *, wait_stdout='0\n', wait_stderr='', wait_rc=0,
                    logs_stdout='probe output\n', logs_stderr='', logs_rc=0,
                    start_error=None, wait_error=None, cleanup_error=None, logs_size=None):
        container = None

        def invoke(*args, timeout=30, check=True):
            nonlocal container
            calls.append((args, timeout, check))
            if args[0] == 'create':
                container = args[args.index('--name') + 1]
                return SimpleNamespace(stdout='a' * 64 + '\n', stderr='', returncode=0)
            if args[0] == 'start':
                self.assertEqual(args[1], container)
                if start_error is not None:
                    raise start_error
                return SimpleNamespace(stdout=container + '\n', stderr='', returncode=0)
            if args[0] == 'wait':
                self.assertEqual(args[1], container)
                if wait_error is not None:
                    raise wait_error
                return SimpleNamespace(stdout=wait_stdout, stderr=wait_stderr, returncode=wait_rc)
            if args[0] == 'logs':
                self.assertEqual(args[-1], container)
                stdout = logs_stdout if logs_size is None else 'x' * logs_size
                return SimpleNamespace(stdout=stdout, stderr=logs_stderr, returncode=logs_rc)
            if args[:2] == ('inspect', '--format'):
                self.assertEqual(args[-1], container)
                raise OSError('synthetic inspect unavailable')
            if args[0] == 'inspect':
                self.assertEqual(args[-1], container)
                raise OSError('synthetic inspect unavailable')
            if args[:2] == ('rm', '-f'):
                self.assertEqual(args[-1], container)
                if cleanup_error is not None:
                    raise cleanup_error
                return SimpleNamespace(stdout='', stderr='', returncode=0)
            raise AssertionError(f'unexpected Docker call: {args!r}')

        return invoke

    def test_probe_uses_long_infrastructure_deadline_and_original_cli_deadline(self):
        calls = []
        with patch.object(b, 'docker', side_effect=self.fake_docker(calls)):
            output = b.isolated_run('sha256:' + 'a' * 64, ['engine-info'], entrypoint='strata-next')
        self.assertEqual(output, 'probe output\n')
        operations = [call[0][0] for call in calls]
        self.assertEqual(operations, ['create', 'start', 'wait', 'logs', 'rm'])
        create, start, wait, logs, remove = calls
        self.assertEqual(create[1], 120)
        self.assertEqual(start[1], 120)
        self.assertEqual(wait[1], 30)
        self.assertEqual(logs[1], 30)
        self.assertEqual(remove[1], 10)
        self.assertNotIn('--rm', create[0])
        self.assertEqual(create[0][create[0].index('--network') + 1], 'none')
        self.assertIn('--read-only', create[0])
        self.assertIn('--cap-drop', create[0])
        self.assertIn('65532:65532', create[0])
        self.assertIn('strata-next', create[0])
        self.assertEqual(start[0][1], create[0][create[0].index('--name') + 1])
        self.assertEqual(wait[0][1], start[0][1])
        self.assertEqual(logs[0][-1], start[0][1])
        self.assertEqual(remove[0][-1], start[0][1])

    def test_probe_rejects_malformed_wait_status_and_bounds_both_streams(self):
        for status in ('', '0\n1\n', '-1\n', '256\n'):
            with self.subTest(status=status):
                calls = []
                with patch.object(b, 'docker', side_effect=self.fake_docker(calls, wait_stdout=status)):
                    with self.assertRaisesRegex(ValueError, 'malformed CLI exit status|outside 0..255'):
                        b.isolated_run('image', ['engine-help'])
                self.assertEqual([x[0][0] for x in calls[:3]], ['create', 'start', 'wait'])
                self.assertEqual(calls[-1][0][0:2], ('rm', '-f'))

        for stream in ('stdout', 'stderr'):
            with self.subTest(stream=stream):
                calls = []
                kwargs = {'logs_size': b.PROBE_OUTPUT_LIMIT + 1} if stream == 'stdout' else {
                    'logs_stderr': 'x' * (b.PROBE_OUTPUT_LIMIT + 1)}
                with patch.object(b, 'docker', side_effect=self.fake_docker(calls, **kwargs)):
                    with self.assertRaisesRegex(ValueError, f'CLI {stream} exceeds'):
                        b.isolated_run('image', ['engine-help'])
                self.assertEqual(calls[-1][0][0:2], ('rm', '-f'))

    def test_nonzero_cli_exit_preserves_both_streams(self):
        calls = []
        with patch.object(b, 'docker', side_effect=self.fake_docker(
                calls, wait_stdout='17\n', logs_stdout='help stdout', logs_stderr='help stderr')):
            with self.assertRaises(subprocess.CalledProcessError) as raised:
                b.isolated_run('image', ['engine-help'])
        self.assertEqual(raised.exception.returncode, 17)
        self.assertEqual(raised.exception.output, 'help stdout')
        self.assertEqual(raised.exception.stderr, 'help stderr')
        self.assertEqual([x[0][0] for x in calls[:4]], ['create', 'start', 'wait', 'logs'])
        self.assertEqual(calls[-1][0][0:2], ('rm', '-f'))

    def test_infrastructure_timeout_keeps_original_across_broken_reporting_and_cleanup(self):
        calls = []
        timeout = subprocess.TimeoutExpired(['docker', 'start'], 120)
        with patch.object(b, 'docker', side_effect=self.fake_docker(
                calls, start_error=timeout,
                cleanup_error=subprocess.TimeoutExpired(['docker', 'rm'], 10))), \
             patch.object(b, '_report_best_effort', side_effect=BrokenPipeError('closed stderr')):
            with self.assertRaises(subprocess.TimeoutExpired) as raised:
                b.isolated_run('image', ['engine-info'])
        self.assertIs(raised.exception, timeout)
        operations = [x[0][0] for x in calls]
        self.assertEqual(operations, ['create', 'start', 'inspect', 'logs', 'rm'])
        container = calls[0][0][calls[0][0].index('--name') + 1]
        self.assertTrue(all(call[0][-1] == container for call in calls[2:]))
        self.assertTrue(all(call[1] <= 10 for call in calls[2:]))

    def test_application_timeout_is_not_extended_by_infrastructure_deadlines(self):
        calls = []
        timeout = subprocess.TimeoutExpired(['docker', 'wait'], 30)
        with patch.object(b, 'docker', side_effect=self.fake_docker(calls, wait_error=timeout)):
            with self.assertRaises(subprocess.TimeoutExpired) as raised:
                b.isolated_run('image', ['engine-help'])
        self.assertIs(raised.exception, timeout)
        self.assertEqual([x[1] for x in calls[:3]], [120, 120, 30])
        self.assertEqual(calls[-1][0][:2], ('rm', '-f'))

    def test_cleanup_failure_after_success_is_not_silently_ignored(self):
        calls = []
        with patch.object(b, 'docker', side_effect=self.fake_docker(
                calls, cleanup_error=OSError('synthetic cleanup failure'))):
            with self.assertRaisesRegex(OSError, 'synthetic cleanup failure'):
                b.isolated_run('image', ['engine-info'])
        self.assertEqual(calls[-1][0][0:2], ('rm', '-f'))
        self.assertEqual(calls[-1][1], 10)


if __name__ == '__main__':
    unittest.main()
