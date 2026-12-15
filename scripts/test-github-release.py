#!/usr/bin/env python3
"""Contract tests for preview release publishing: the workflow's grants, the artifacts and the GitHub calls."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('publisher', Path(__file__).with_name('publish-github-release.py'))
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)

TOKEN = 'fixture-action-token'
REVISION = 'a' * 40

# A pull request's ref is refs/pull/..., so neither condition can hold for one.
PUBLISH_CONDITIONS = frozenset({
    "github.event_name != 'pull_request' && (github.ref == 'refs/heads/main' || startsWith(github.ref, 'refs/tags/v'))",
    "startsWith(github.ref, 'refs/tags/v')",
})


def workflow_permissions(lines, indent):
    """Read the workflow's explicit permission maps; reject ambiguous syntax.

    This is deliberately a bounded contract parser for the committed workflow,
    not a general YAML loader. Anchors, inline maps, duplicate keys and broad
    grants fail closed rather than being interpreted differently from GitHub.
    """
    headers = [index for index, line in enumerate(lines)
               if re.match(r'^' + ' ' * indent + r'permissions:', line)]
    if not headers:
        return None
    if len(headers) != 1:
        raise ValueError('duplicate permissions map')
    start = headers[0]
    if lines[start].split(':', 1)[1].split('#', 1)[0].strip():
        raise ValueError('permissions must be an explicit map')
    result = {}
    for line in lines[start + 1:]:
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        spaces = len(line) - len(line.lstrip(' '))
        if spaces <= indent:
            break
        field = re.fullmatch(' ' * (indent + 2) + r'([a-z][a-z-]*):\s*(read|write|none)\s*(?:#.*)?', line)
        if field is None or field[1] in result:
            raise ValueError('invalid or duplicate permission scope')
        result[field[1]] = field[2]
    if not result:
        raise ValueError('empty permissions map')
    return result


def publisher_workflow_contract(text):
    if len(text.encode()) > 128 * 1024 or len(text.splitlines()) > 4096:
        raise ValueError('workflow exceeds contract limits')
    lines = text.splitlines()
    if any(re.match(r'^ *\t', line) for line in lines):
        raise ValueError('tab indentation is unsupported')
    roots = [index for index, line in enumerate(lines) if line == 'jobs:']
    if len(roots) != 1:
        raise ValueError('expected one explicit jobs map')
    start = roots[0]
    if workflow_permissions(lines[:start], 0) != {'contents': 'read'}:
        raise ValueError('workflow default must remain contents read-only')
    jobs, current = {}, None
    for line in lines[start + 1:]:
        if line.strip() and not line.startswith((' ', '#')):
            raise ValueError('unexpected root after jobs')
        header = re.fullmatch(r'  ([a-zA-Z0-9_-]+):\s*(?:#.*)?', line)
        if header:
            current = header[1]
            if current in jobs or len(jobs) >= 128:
                raise ValueError('invalid job map')
            jobs[current] = []
        elif (line.strip() and not line.lstrip().startswith('#')
              and len(line) - len(line.lstrip(' ')) == 2):
            raise ValueError('job must use an explicit block map')
        elif current is not None:
            jobs[current].append(line)
        elif line.strip() and not line.lstrip().startswith('#'):
            raise ValueError('unsupported jobs syntax')
    publishers = set()
    call = re.compile(r'(?:^|[\s;&|])python3?(?:\.\d+)?(?:\s+-[A-Za-z]+)*\s+[\"\']?(?:\./)?scripts/publish-github-release\.py[\"\']?(?:\s|$)')
    for name, section in jobs.items():
        commands = []
        for index, line in enumerate(section):
            run = re.fullmatch(r'        run:\s*(.*)', line)
            if run is None:
                continue
            if run[1] in ('|', '|-', '|+', '>', '>-', '>+'):
                for body in section[index + 1:]:
                    if body.strip() and len(body) - len(body.lstrip(' ')) <= 8:
                        break
                    if not body.lstrip().startswith('#'):
                        commands.append(body.strip())
            else:
                commands.append(run[1])
        publishes = any(call.search(command) and '--verify-only' not in command for command in commands)
        scopes = workflow_permissions(section, 4)
        if publishes:
            if scopes != {'contents': 'write'}:
                raise ValueError('publisher requires exactly contents write')
            conditions = [line[len('    if: '):] for line in section if line.startswith('    if: ')]
            if len(conditions) != 1 or conditions[0] not in PUBLISH_CONDITIONS:
                raise ValueError('publisher must be unreachable from a pull request')
            publishers.add(name)
        elif scopes is not None and any(level == 'write' for level in scopes.values()):
            raise ValueError('nonpublisher job must not receive writable scopes')
    if len(publishers) != 2:
        raise ValueError('expected two actual publisher jobs')
    return publishers, jobs


class PublisherWorkflowTests(unittest.TestCase):
    def workflow(self):
        path = Path(__file__).resolve().parent.parent / '.github/workflows/linux.yml'
        with path.open('rb') as source:
            data = source.read(128 * 1024 + 1)
        self.assertLessEqual(len(data), 128 * 1024)
        return data.decode()

    def test_actual_publisher_commands_have_narrow_job_permissions(self):
        publishers, jobs = publisher_workflow_contract(self.workflow())
        self.assertGreater(len(jobs), len(publishers))
        # Discovery follows the executed command, not a hard-coded job name.
        original = sorted(publishers)[0]
        renamed = self.workflow().replace(f'  {original}:\n', '  renamed-publication-fixture:\n', 1)
        renamed_publishers, _ = publisher_workflow_contract(renamed)
        self.assertIn('renamed-publication-fixture', renamed_publishers)
        self.assertNotIn(original, renamed_publishers)

    def test_permission_and_trigger_regressions_are_rejected_before_publication(self):
        text = self.workflow()
        publishers, jobs = publisher_workflow_contract(text)
        nonpublisher = sorted(set(jobs) - publishers)[0]
        mutations = (
            text.replace('permissions:\n  contents: read', 'permissions:\n  contents: write', 1),
            text.replace('      contents: write', '      contents: read', 1),
            text.replace('      contents: write', '      contents: write\n      actions: write', 1),
            text.replace(f'  {nonpublisher}:\n', f'  {nonpublisher}:\n    permissions:\n      contents: write\n', 1),
            text.replace("github.event_name != 'pull_request' && ", '', 1),
            text.replace("    if: startsWith(github.ref, 'refs/tags/v')\n", '', 1),
            text.replace(' --verify-only', '', 1),
            text + '\n  inline-job: {permissions: write-all, steps: []}\n',
            text + '\n  alias-job: *publisher-job\n',
            text + '\n  anchored-job: &publisher-job\n    permissions:\n      contents: write\n',
        )
        for index, mutation in enumerate(mutations):
            with self.subTest(regression=index):
                self.assertNotEqual(mutation, text)
                with self.assertRaises(ValueError):
                    publisher_workflow_contract(mutation)


class FakeReleases:
    """Stands for GitHub behind the publisher's client: keeps what was sent, answers as the releases API does."""

    def __init__(self):
        self.payload = None
        self.assets = {}
        self.finalized = False
        self.fail_create = False
        self.fail_upload = False
        self.asset_overrides = {}

    def __call__(self, repository, token):
        self.repository, self.token = repository, token
        return self

    def create(self, payload):
        self.payload, self.assets, self.finalized = payload, {}, False
        if self.fail_create:
            raise RuntimeError('GitHub API call failed: HTTP 403')
        return dict(payload, id=73, html_url='https://github.invalid/owner/repo/releases/tag/untagged')

    def upload(self, release_id, path):
        assert release_id == 73 and not self.finalized
        if self.fail_upload:
            raise RuntimeError('GitHub API call failed: HTTP 500')
        content = path.read_bytes()
        self.assets[path.name] = hashlib.sha256(content).hexdigest()
        record = {'name': path.name, 'state': 'uploaded', 'size': len(content),
                  'digest': 'sha256:' + self.assets[path.name]}
        record.update(self.asset_overrides)
        return record

    def finalize(self, release_id):
        self.finalized = True
        return dict(self.payload, id=release_id, draft=False, html_url='https://github.invalid/owner/repo/releases/x')


class PublisherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.github = FakeReleases()
        self.write_artifacts()

    def publish(self, tag='cuda-preview-42-1', profile='cuda', repository='owner/repo', token=TOKEN,
                target=REVISION):
        return publisher.publish(repository, token, tag, target, 'title', 'notes', self.directory, profile,
                                 client=self.github)

    def write_artifacts(self):
        directory = self.directory
        (directory / publisher.PACKAGE_BINARY).write_bytes(b'embedded-engine-fixture')
        engine_sha = hashlib.sha256(b'cuda-engine-fixture').hexdigest()
        features = {'schema_version': 1, 'source_revision': REVISION, 'cuda_architectures': '120',
                    'features': {'cuda': True, 'cuda_static_runtime': True, 'cxx_static_runtime': True,
                                 'kar_ple': False, 'kar_experts': False, 'ple_trace': False}}
        feature_sha = publisher.canonical_sha(features)
        base = 'ubuntu@sha256:' + 'b' * 64
        package_provenance = {
            'schema_version': 1, 'kind': 'static-cuda-preview', 'source_revision': REVISION,
            'target': 'x86_64-unknown-linux-musl', 'gpu_tested': False, 'model_tested': False,
            'clean_node_tested': False,
            'engine': {'sha256': engine_sha, 'embedded': True, 'target_os': 'linux',
                       'target_arch': 'x86_64', 'declared_source_revision': REVISION, 'bytes': 19},
            'engine_elf_audit': {'toolkit_shared_libraries': False, 'host_glibc_required': True,
                                 'minimum_glibc': '2.39'},
            'loader_probe': {'environment': 'pinned-runtime-container', 'base': base, 'glibc': '2.43',
                             'image_id': 'sha256:' + 'b' * 64, 'user': '65532:65532', 'gpu_tested': False},
            'build_features': features, 'build_features_sha256': feature_sha,
        }
        (directory / 'PROVENANCE.json').write_text(json.dumps(package_provenance))
        package_files = [publisher.PACKAGE_BINARY, 'PROVENANCE.json']
        (directory / 'SHA256SUMS').write_text(''.join(
            f'{publisher.file_sha256(directory / name)}  {name}\n' for name in package_files))
        receipt = publisher.file_sha256(directory / 'SHA256SUMS')
        (directory / 'runtime-image.tar').write_bytes(b'runtime-image-' * 180000)
        image_provenance = {
            'schema_version': 1, 'kind': 'static-cuda-preview', 'source_revision': REVISION,
            'image': 'sha256:' + 'c' * 64, 'base': base, 'base_glibc': '2.43',
            'gpu_tested': False, 'model_tested': False, 'package_receipt_sha256': receipt,
            'build_features': features['features'], 'build_features_sha256': feature_sha,
            'qualification': 'Non-root GPU-hidden embedded identity and loader help only.',
        }
        (directory / 'IMAGE-PROVENANCE.json').write_text(json.dumps(image_provenance))
        (directory / 'CUDA-TOOLCHAIN.json').write_text(json.dumps({
            'source': REVISION, 'driver_tested': False, 'model_tested': False,
            'builder_image_id': 'sha256:' + 'd' * 64, 'cuda_architectures': '120',
            'build_features': features['features'], 'build_features_sha256': feature_sha,
            'docker_builder': {'source_commit': REVISION, 'engine_sha256': engine_sha,
                              'image_id': 'sha256:' + 'd' * 64, 'build_features_sha256': feature_sha,
                              'runtime_image_id': image_provenance['image'],
                              'runtime_archive_sha256': publisher.file_sha256(directory / 'runtime-image.tar')},
        }))
        (directory / 'CUDA-LICENSES.tar').write_bytes(b'license archive')
        image_files = ['runtime-image.tar', 'IMAGE-PROVENANCE.json', 'CUDA-TOOLCHAIN.json', 'CUDA-LICENSES.tar']
        (directory / 'IMAGE-SHA256SUMS').write_text(''.join(
            f'{publisher.file_sha256(directory / name)}  {name}\n' for name in image_files))

    def test_publishes_exact_hashed_assets_as_a_prerelease(self):
        result = self.publish()
        self.assertEqual(result['release_id'], 73)
        self.assertEqual(result['target'], REVISION)
        self.assertEqual(self.github.payload, {
            'tag_name': 'cuda-preview-42-1', 'target_commitish': REVISION, 'name': 'title',
            'body': 'notes', 'draft': True, 'prerelease': True,
        })
        self.assertTrue(self.github.finalized)
        self.assertEqual(set(self.github.assets), publisher.ASSETS)
        self.assertEqual({asset['name']: asset['sha256'] for asset in result['assets']}, self.github.assets)

    def test_checksum_failure_precedes_api_call(self):
        (self.directory / publisher.PACKAGE_BINARY).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'SHA256SUMS checksum mismatch'):
            self.publish()
        self.assertIsNone(self.github.payload)

    def test_wrong_source_provenance_is_rejected(self):
        path = self.directory / 'IMAGE-PROVENANCE.json'
        image = json.loads(path.read_text())
        image['source_revision'] = 'c' * 40
        path.write_text(json.dumps(image))
        files = ['runtime-image.tar', 'IMAGE-PROVENANCE.json', 'CUDA-TOOLCHAIN.json', 'CUDA-LICENSES.tar']
        (self.directory / 'IMAGE-SHA256SUMS').write_text(''.join(
            f'{publisher.file_sha256(self.directory / name)}  {name}\n' for name in files))
        with self.assertRaisesRegex(ValueError, 'runtime image provenance'):
            self.publish()
        self.assertIsNone(self.github.payload)

    def test_api_failures_do_not_finalize_an_incomplete_release(self):
        for flag in ('fail_create', 'fail_upload'):
            with self.subTest(flag=flag):
                setattr(self.github, flag, True)
                with self.assertRaises(RuntimeError):
                    self.publish()
                self.assertFalse(self.github.finalized)
                setattr(self.github, flag, False)

    def test_unconfirmed_asset_leaves_the_release_draft(self):
        for override in ({'digest': 'sha256:' + 'e' * 64}, {'digest': None}, {'size': 1},
                         {'name': 'other'}, {'state': 'starter'}):
            with self.subTest(override=override):
                self.github.asset_overrides = override
                with self.assertRaisesRegex(ValueError, 'exact bytes'):
                    self.publish()
                self.assertFalse(self.github.finalized)

    def test_unexpected_extra_file_is_rejected(self):
        (self.directory / 'private-key').write_text('never upload')
        with self.assertRaisesRegex(ValueError, 'exactly the CUDA preview files'):
            self.publish()
        self.assertIsNone(self.github.payload)

    def test_invalid_scope_and_target_rejected(self):
        with self.assertRaisesRegex(ValueError, 'owner/name'):
            self.publish(repository='../repo')
        with self.assertRaisesRegex(ValueError, 'full lowercase Git SHA'):
            self.publish(target='ABC')
        self.assertIsNone(self.github.payload)

    def rehash(self):
        for manifest, names in [('SHA256SUMS', publisher.PACKAGE_ASSETS),
                                ('IMAGE-SHA256SUMS', publisher.IMAGE_ASSETS)]:
            (self.directory / manifest).write_text(''.join(
                f'{publisher.file_sha256(self.directory / name)}  {name}\n' for name in sorted(names)))
        image_path = self.directory / 'IMAGE-PROVENANCE.json'
        image = json.loads(image_path.read_text())
        image['package_receipt_sha256'] = publisher.file_sha256(self.directory / 'SHA256SUMS')
        image_path.write_text(json.dumps(image))
        (self.directory / 'IMAGE-SHA256SUMS').write_text(''.join(
            f'{publisher.file_sha256(self.directory / name)}  {name}\n' for name in sorted(publisher.IMAGE_ASSETS)))

    def test_current_producer_receipt_contract(self):
        # Exercise the producer's own validators, not source-text pattern checks.
        for filename in ('build-linux-package.py', 'build-runtime-image.py'):
            spec = importlib.util.spec_from_file_location('producer', Path(__file__).with_name(filename))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                package = json.loads((self.directory / 'PROVENANCE.json').read_text())
                feature_file = root / 'BUILD-FEATURES.json'
                feature_file.write_text(json.dumps(package['build_features'], sort_keys=True, indent=2) + '\n')
                if filename == 'build-linux-package.py':
                    self.assertEqual(module.build_features(feature_file, REVISION),
                                     (package['build_features'], package['build_features_sha256']))
                else:
                    source = root / 'source'
                    stage = root / 'stage'
                    source.mkdir(); stage.mkdir()
                    for name in module.FILES:
                        shutil.copyfile(self.directory / name, source / name)
                    self.assertEqual(module.freeze(source, stage,
                        publisher.file_sha256(source / 'SHA256SUMS'), False), package)
        self.assertEqual(set(publisher.verify_artifacts(self.directory, REVISION)), publisher.ASSETS)

    def test_forged_receipt_bindings_fail_even_with_fresh_checksums(self):
        faults = [('CUDA-TOOLCHAIN.json', ('docker_builder', 'engine_sha256'), 'e' * 64),
                  ('CUDA-TOOLCHAIN.json', ('docker_builder', 'runtime_image_id'), 'sha256:' + 'e' * 64),
                  ('CUDA-TOOLCHAIN.json', ('docker_builder', 'source_commit'), 'e' * 40),
                  ('CUDA-TOOLCHAIN.json', ('docker_builder', 'runtime_archive_sha256'), 'e' * 64),
                  ('CUDA-TOOLCHAIN.json', ('build_features_sha256',), 'e' * 64),
                  ('IMAGE-PROVENANCE.json', ('base',), 'ubuntu@sha256:' + 'e' * 64),
                  ('IMAGE-PROVENANCE.json', ('gpu_tested',), True),
                  ('PROVENANCE.json', ('loader_probe', 'environment'), 'assembly-host'),
                  ('PROVENANCE.json', ('build_features', 'source_revision'), 'e' * 40),
                  ('PROVENANCE.json', ('build_features', 'features', 'kar_experts'), True),
                  ('PROVENANCE.json', ('engine_elf_audit', 'toolkit_shared_libraries'), True),
                  ('PROVENANCE.json', ('engine_elf_audit', 'minimum_glibc'), '99.0'),
                  ('PROVENANCE.json', ('loader_probe', 'glibc'), None)]
        for filename, keys, value in faults:
            with self.subTest(filename=filename, keys=keys):
                self.write_artifacts()
                path = self.directory / filename
                record = json.loads(path.read_text())
                dest = record
                for key in keys[:-1]:
                    dest = dest[key]
                dest[keys[-1]] = value
                path.write_text(json.dumps(record))
                self.rehash()
                with self.assertRaises(ValueError):
                    self.publish()
                self.assertIsNone(self.github.payload)

    def write_cli(self):
        for path in self.directory.iterdir():
            path.unlink()
        (self.directory / publisher.PACKAGE_BINARY).write_bytes(b'synthetic-static-cli')
        (self.directory / 'BUILD-PROVENANCE.txt').write_text(
            f'Commit: {REVISION}\nWorkflow: https://github.invalid/owner/repo/actions/runs/42\nrustc fixture\n')
        (self.directory / 'ELF-AUDIT.txt').write_text(
            'ELF Header:\n  Class: ELF64\n  Machine: Advanced Micro Devices X86-64\nNo dynamic section.\n')
        self.rehash_cli()

    def rehash_cli(self):
        (self.directory / 'SHA256SUMS').write_text(''.join(
            f'{publisher.file_sha256(self.directory / name)}  {name}\n'
            for name in sorted(publisher.CLI_ASSETS - {'SHA256SUMS'})))

    def test_cli_four_assets_and_version_tag_publish_after_all_uploads(self):
        self.write_cli()
        for tag in ('cli-preview-42-1', 'v0.1.0-preview'):
            with self.subTest(tag=tag):
                result = self.publish(tag=tag, profile='cli')
                self.assertEqual({asset['name'] for asset in result['assets']}, publisher.CLI_ASSETS)
                self.assertTrue(self.github.payload['prerelease'])
                self.assertTrue(self.github.finalized)

    def test_cli_mismatch_and_bad_static_audit_fail_before_create(self):
        for fault in ('wrong-commit', 'duplicate-commit', 'dynamic-elf', 'tamper', 'extra-file'):
            with self.subTest(fault=fault):
                self.write_cli()
                provenance = self.directory / 'BUILD-PROVENANCE.txt'
                if fault == 'wrong-commit':
                    provenance.write_text(provenance.read_text().replace(REVISION, 'e' * 40))
                elif fault == 'duplicate-commit':
                    provenance.write_text(provenance.read_text() + f'Commit: {REVISION}\n')
                elif fault == 'dynamic-elf':
                    audit = self.directory / 'ELF-AUDIT.txt'
                    audit.write_text(audit.read_text() + 'INTERP\n')
                elif fault == 'extra-file':
                    (self.directory / 'private-key').write_text('synthetic')
                self.rehash_cli()
                if fault == 'tamper':
                    (self.directory / publisher.PACKAGE_BINARY).write_bytes(b'tampered')
                with self.assertRaises(ValueError):
                    self.publish(tag='cli-preview-42-1', profile='cli')
                self.assertIsNone(self.github.payload)

    def test_missing_cuda_files_are_rejected(self):
        (self.directory / 'CUDA-LICENSES.tar').unlink()
        with self.assertRaises(ValueError):
            publisher.verify_artifacts(self.directory, REVISION)

    def test_static_cuda_exact_six_file_profile(self):
        for name in ('CUDA-TOOLCHAIN.json', 'CUDA-LICENSES.tar'):
            (self.directory / name).unlink()
        (self.directory / 'IMAGE-SHA256SUMS').write_text(''.join(
            f'{publisher.file_sha256(self.directory / name)}  {name}\n'
            for name in sorted(publisher.STATIC_IMAGE_ASSETS)))
        result = self.publish(tag='static-cuda-preview-42-1', profile='static-cuda')
        self.assertEqual({asset['name'] for asset in result['assets']}, publisher.STATIC_ASSETS)
        with self.assertRaises(ValueError):
            publisher.verify_artifacts(self.directory, REVISION, 'cuda')

    def test_profile_tag_isolation(self):
        for tag in ('cli-preview-42-1', 'static-cuda-preview-42-1', 'v0.1.0'):
            with self.assertRaises(ValueError):
                self.publish(tag=tag, profile='cuda')
        self.assertIsNone(self.github.payload)

    def test_invalid_token_is_rejected_without_transport_or_secret_echo(self):
        for token in ('synthetic-secret\r\ninjected', 'synthetic secret', 'x' * 513, 'synthetic-é'):
            with self.subTest(token_kind=len(token)):
                with self.assertRaisesRegex(ValueError, 'bounded printable ASCII') as failure:
                    self.publish(token=token)
                self.assertNotIn(token, str(failure.exception))
                self.assertNotIn('synthetic-secret', str(failure.exception))
                self.assertIsNone(self.github.payload)

    def test_nonregular_and_symlink_files_are_rejected_before_transport(self):
        path = self.directory / 'CUDA-LICENSES.tar'
        path.unlink()
        os.mkfifo(path)
        with self.assertRaisesRegex(ValueError, 'regular artifact'):
            publisher.verify_artifacts(self.directory, REVISION)
        path.unlink()
        path.symlink_to(self.directory / publisher.PACKAGE_BINARY)
        with self.assertRaises(OSError):
            publisher.verify_artifacts(self.directory, REVISION)


class GitHubClientTests(unittest.TestCase):
    def run_client(self, action, returncode=0, stdout=b'{}', stderr=b''):
        calls = []

        def fake_run(arguments, **options):
            calls.append((arguments, options))
            return subprocess.CompletedProcess(arguments, returncode, stdout, stderr)

        with mock.patch.object(publisher.subprocess, 'run', fake_run):
            action(publisher.GitHubReleases('owner/repo', TOKEN))
        return calls

    def test_calls_address_the_release_and_keep_the_token_out_of_arguments(self):
        calls = self.run_client(lambda releases: (releases.create({'draft': True}),
                                                  releases.upload(73, Path('dist/SHA256SUMS')),
                                                  releases.finalize(73)))
        create, upload, finalize = [arguments for arguments, _options in calls]
        self.assertEqual(create, ['gh', 'api', '--method', 'POST', 'repos/owner/repo/releases', '--input', '-'])
        self.assertIn('https://uploads.github.com/repos/owner/repo/releases/73/assets?name=SHA256SUMS', upload)
        self.assertEqual(upload[-2:], ['--input', str(Path('dist/SHA256SUMS'))])
        self.assertEqual(finalize, ['gh', 'api', '--method', 'PATCH', 'repos/owner/repo/releases/73', '--input', '-'])
        for arguments, options in calls:
            self.assertNotIn(TOKEN, ' '.join(arguments))
            self.assertEqual(options['env']['GH_TOKEN'], TOKEN)

    def test_failure_reports_the_status_and_no_response_text(self):
        with self.assertRaisesRegex(RuntimeError, r'HTTP 422$') as failure:
            self.run_client(lambda releases: releases.create({}), returncode=1,
                            stderr=f'gh: {TOKEN} (HTTP 422)'.encode())
        self.assertNotIn(TOKEN, str(failure.exception))


if __name__ == '__main__':
    unittest.main()
