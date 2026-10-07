#!/usr/bin/env python3
"""Package corruption and ABI rejection without Docker or GPU access."""
import importlib.util
import hashlib
import json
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


if __name__ == '__main__':
    unittest.main()
