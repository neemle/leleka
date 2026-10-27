#!/usr/bin/env python3
"""Contract tests for private CUDA preview release publishing."""
import hashlib
import importlib.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import tempfile
import threading
from urllib.parse import parse_qs, urlsplit
import unittest
import uuid

spec = importlib.util.spec_from_file_location('publisher', Path(__file__).with_name('publish-gitea-release.py'))
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)

TOKEN = 'fixture-action-token'
REVISION = 'a' * 40


def workflow_permissions(lines, indent):
    """Read the workflow's explicit permission maps; reject ambiguous syntax.

    This is deliberately a bounded contract parser for the committed workflow,
    not a general YAML loader. Anchors, inline maps, duplicate keys and broad
    grants fail closed rather than being interpreted differently from Gitea.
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
    call = re.compile(r'(?:^|[\s;&|])python3?(?:\.\d+)?(?:\s+-[A-Za-z]+)*\s+[\"\']?(?:\./)?scripts/publish-gitea-release\.py[\"\']?(?:\s|$)')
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
        publishes = any(call.search(command) for command in commands)
        scopes = workflow_permissions(section, 4)
        if publishes:
            if scopes != {'contents': 'read', 'releases': 'write'}:
                raise ValueError('publisher requires only contents read and releases write')
            publishers.add(name)
        elif scopes is not None and any(level == 'write' for level in scopes.values()):
            raise ValueError('nonpublisher job must not receive writable scopes')
    if len(publishers) != 4:
        raise ValueError('expected four actual publisher jobs')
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
        self.assertEqual(len(publishers), 4)
        self.assertGreater(len(jobs), len(publishers))
        # Discovery follows the executed command, not a hard-coded job name.
        original = sorted(publishers)[0]
        renamed = self.workflow().replace(f'  {original}:\n', '  renamed-publication-fixture:\n', 1)
        renamed_publishers, _ = publisher_workflow_contract(renamed)
        self.assertIn('renamed-publication-fixture', renamed_publishers)
        self.assertNotIn(original, renamed_publishers)

    def test_permission_regressions_are_rejected_before_publication(self):
        text = self.workflow()
        publishers, jobs = publisher_workflow_contract(text)
        nonpublisher = sorted(set(jobs) - publishers)[0]
        mutations = (
            text.replace('permissions:\n  contents: read', 'permissions:\n  contents: write', 1),
            text.replace('      releases: write', '      releases: read', 1),
            text.replace('      contents: read\n      releases: write', '      contents: write\n      releases: write', 1),
            text.replace(f'  {nonpublisher}:\n', f'  {nonpublisher}:\n    permissions:\n      contents: write\n', 1),
            text.replace('      releases: write', '      releases: write\n      actions: write', 1),
            text + '\n  inline-job: {permissions: write-all, steps: []}\n',
            text + '\n  alias-job: *publisher-job\n',
            text + '\n  anchored-job: &publisher-job\n    permissions:\n      contents: write\n',
        )
        for index, mutation in enumerate(mutations):
            with self.subTest(regression=index):
                self.assertNotEqual(mutation, text)
                with self.assertRaises(ValueError):
                    publisher_workflow_contract(mutation)


class FakeGitea(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.headers.get('Authorization') != f'token {TOKEN}':
            self.send_json(401, {'message': 'bad token'})
            return
        if self.path == '/api/v1/repos/owner/repo/releases':
            body = self.rfile.read(int(self.headers['Content-Length']))
            self.server.release_payload = json.loads(body)
            self.server.current_draft = self.server.release_payload['draft']
            self.server.tag_exists = False
            self.server.finalize_payload = None
            if self.server.fail_create:
                return self.send_json(403, {'message': TOKEN})
            return self.send_json(201, dict(self.server.release_payload, id=73, html_url='http://gitea.invalid/owner/repo/releases/tag/x'))
        parsed = urlsplit(self.path)
        if parsed.path == '/api/v1/repos/owner/repo/releases/73/assets':
            size = int(self.headers['Content-Length'])
            digest = hashlib.sha256()
            content = bytearray()
            remaining = size
            while remaining:
                block = self.rfile.read(min(128 * 1024, remaining))
                if not block:
                    raise AssertionError('truncated streamed request body')
                digest.update(block)
                content.extend(block)
                remaining -= len(block)
            name = parse_qs(parsed.query)['name'][0]
            self.server.assets.append({'name': name, 'size': size, 'sha256': digest.hexdigest()})
            if self.server.fail_asset:
                return self.send_json(500, {'message': TOKEN})
            attachment = str(uuid.UUID(hashlib.sha256(name.encode()).hexdigest()[:32]))
            self.server.downloads[attachment] = bytes(content)
            tag = self.server.release_payload['tag_name']
            release_path = f'/owner/repo/releases/download/{tag}/{name}'
            self.server.release_paths[release_path] = attachment
            initial_path = {
                None: release_path,
                'attachment': f'/attachments/{attachment}',
                'repo-attachment': f'/owner/repo/attachments/{attachment}',
                'repo-release-attachment': f'/owner/repo/releases/attachments/{attachment}',
            }[self.server.initial_attachment_route]
            if self.server.wrong_download:
                initial_path = initial_path.replace(*self.server.wrong_download)
            download = f'http://127.0.0.1:{self.server.server_port}{initial_path}'
            if self.server.foreign_download:
                download = 'https://foreign.invalid/attachments/id'
            return self.send_json(201, {'name': name, 'size': size, 'browser_download_url': download, 'uuid': self.server.uuid_override if self.server.uuid_override is not None else attachment})
        self.send_json(404, {'message': 'unexpected route'})

    def do_GET(self):
        self.server.gets.append((self.path, self.headers.get('Authorization')))
        self.server.get_states.append((self.server.current_draft, self.server.tag_exists))
        if self.headers.get('Authorization') != f'token {TOKEN}':
            return self.send_json(401, {'message': 'bad token'})
        attachment = self.server.release_paths.get(self.path)
        if attachment is not None and self.server.redirect_mode:
            location = f'/attachments/{attachment}'
            if self.server.redirect_mode == 'repo-attachment':
                location = f'/owner/repo/releases/attachments/{attachment}'
            elif self.server.redirect_mode == 'foreign':
                location = self.server.foreign_url + location
            elif self.server.redirect_mode == 'query':
                location += '?token=synthetic'
            elif self.server.redirect_mode == 'credentials':
                location = f'http://user:password@127.0.0.1:{self.server.server_port}{location}'
            elif self.server.redirect_mode == 'wrong-uuid':
                location = '/attachments/00000000-0000-0000-0000-000000000000'
            elif self.server.redirect_mode == 'wrong-route':
                location = '/owner/other/releases/download/tag/asset'
            self.send_response(302)
            self.send_header('Location', location)
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if attachment is None:
            attachment = self.path.rsplit('/', 1)[-1]
        if self.server.redirect_mode in {'loop', 'two-hops'} and '/attachments/' in self.path:
            if self.server.redirect_mode == 'loop' or self.path.startswith('/attachments/'):
                self.send_response(302)
                location = f'/owner/repo/releases/attachments/{attachment}'
                self.send_header('Location', location)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
        content = self.server.downloads.get(attachment)
        if content is None:
            return self.send_json(404, {})
        if self.server.corrupt_download:
            content = b'x' + content[1:]
        self.send_response(200)
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_PATCH(self):
        if self.headers.get('Authorization') != f'token {TOKEN}':
            return self.send_json(401, {'message': 'bad token'})
        if self.path != '/api/v1/repos/owner/repo/releases/73':
            return self.send_json(404, {'message': 'unexpected route'})
        self.server.finalize_payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.current_draft = self.server.finalize_payload['draft']
        self.server.tag_exists = not self.server.current_draft
        self.send_json(200, {'id': 73, 'draft': self.server.finalize_payload['draft']})


class PublisherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), FakeGitea)
        self.server.release_payload = None
        self.server.finalize_payload = None
        self.server.assets = []
        self.server.fail_create = False
        self.server.fail_asset = False
        self.server.downloads = {}
        self.server.release_paths = {}
        self.server.gets = []
        self.server.get_states = []
        self.server.current_draft = True
        self.server.tag_exists = False
        self.server.wrong_download = None
        self.server.initial_attachment_route = None
        self.server.uuid_override = None
        self.server.redirect_mode = None
        self.server.foreign_url = 'http://foreign.invalid'
        self.server.foreign_download = False
        self.server.corrupt_download = False
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)
        self.api_url = f'http://127.0.0.1:{self.server.server_port}/api/v1'
        self.write_artifacts()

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

    def test_uploads_exact_hashed_assets_via_api_v1_and_streams_large_asset(self):
        result = publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                                   'CUDA preview 42.1', 'Build-only preview.', self.directory)
        self.assertEqual(result['release_id'], 73)
        self.assertEqual(result['target'], REVISION)
        self.assertEqual(len(result['assets']), len(publisher.ASSETS))
        self.assertEqual(self.server.release_payload, {
            'tag_name': 'cuda-preview-42-1', 'target_commitish': REVISION, 'name': 'CUDA preview 42.1',
            'body': 'Build-only preview.', 'draft': True, 'prerelease': True,
        })
        self.assertEqual(self.server.finalize_payload, {'draft': False})
        uploaded = {asset['name']: asset for asset in self.server.assets}
        self.assertEqual(set(uploaded), publisher.ASSETS)
        self.assertGreater(uploaded['runtime-image.tar']['size'], publisher.CHUNK_SIZE)
        for name in publisher.ASSETS:
            self.assertEqual(uploaded[name]['sha256'], publisher.file_sha256(self.directory / name))

    def test_checksum_failure_precedes_api_call(self):
        (self.directory / publisher.PACKAGE_BINARY).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'SHA256SUMS checksum mismatch'):
            publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                              'title', 'notes', self.directory)
        self.assertIsNone(self.server.release_payload)

    def test_wrong_source_provenance_is_rejected(self):
        path = self.directory / 'IMAGE-PROVENANCE.json'
        image = json.loads(path.read_text())
        image['source_revision'] = 'c' * 40
        path.write_text(json.dumps(image))
        files = ['runtime-image.tar', 'IMAGE-PROVENANCE.json', 'CUDA-TOOLCHAIN.json', 'CUDA-LICENSES.tar']
        (self.directory / 'IMAGE-SHA256SUMS').write_text(''.join(
            f'{publisher.file_sha256(self.directory / name)}  {name}\n' for name in files))
        with self.assertRaisesRegex(ValueError, 'runtime image provenance'):
            publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                              'title', 'notes', self.directory)
        self.assertIsNone(self.server.release_payload)

    def test_api_failures_redact_token_and_do_not_finalize_incomplete_release(self):
        self.server.fail_create = True
        with self.assertRaisesRegex(RuntimeError, r'HTTP 403$') as failure:
            publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                              'title', 'notes', self.directory)
        self.assertNotIn(TOKEN, str(failure.exception))
        self.assertIsNone(self.server.finalize_payload)

        self.server.fail_create = False
        self.server.fail_asset = True
        with self.assertRaisesRegex(RuntimeError, r'HTTP 500$'):
            publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                              'title', 'notes', self.directory)
        self.assertIsNone(self.server.finalize_payload)

    def test_unexpected_extra_file_and_invalid_route_are_rejected(self):
        (self.directory / 'private-key').write_text('never upload')
        with self.assertRaisesRegex(ValueError, 'exactly the CUDA preview files'):
            publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                              'title', 'notes', self.directory)
        (self.directory / 'private-key').unlink()
        with self.assertRaisesRegex(ValueError, 'API URL'):
            publisher.publish(self.api_url.replace('/api/v1', '/api/v3'), 'owner/repo', TOKEN,
                              'cuda-preview-42-1', REVISION, 'title', 'notes', self.directory)
        self.assertIsNone(self.server.release_payload)

    def test_invalid_scope_and_target_rejected(self):
        with self.assertRaisesRegex(ValueError, 'owner/name'):
            publisher.publish(self.api_url, '../repo', TOKEN, 'cuda-preview-42-1', REVISION,
                              'title', 'notes', self.directory)
        with self.assertRaisesRegex(ValueError, 'full lowercase Git SHA'):
            publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', 'ABC',
                              'title', 'notes', self.directory)
        self.assertIsNone(self.server.release_payload)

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
        import shutil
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
                    publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                                      'title', 'notes', self.directory)
                self.assertIsNone(self.server.release_payload)

    def write_cli(self):
        for path in self.directory.iterdir():
            path.unlink()
        (self.directory / publisher.PACKAGE_BINARY).write_bytes(b'synthetic-static-cli')
        (self.directory / 'BUILD-PROVENANCE.txt').write_text(
            f'Commit: {REVISION}\nWorkflow: https://gitea.invalid/owner/repo/actions/runs/42\nrustc fixture\n')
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
            self.server.assets = []
            result = publisher.publish(self.api_url, 'owner/repo', TOKEN, tag, REVISION,
                                       'CLI preview', 'No engine or model.', self.directory, 'cli')
            self.assertEqual({asset['name'] for asset in result['assets']}, publisher.CLI_ASSETS)
            self.assertTrue(self.server.release_payload['draft'])
            self.assertTrue(self.server.release_payload['prerelease'])
            self.assertEqual(self.server.finalize_payload, {'draft': False})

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
                    publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cli-preview-42-1', REVISION,
                                      'title', 'notes', self.directory, 'cli')
                self.assertIsNone(self.server.release_payload)

    def test_missing_cuda_files_and_cli_upload_fault_leave_no_published_release(self):
        (self.directory / 'CUDA-LICENSES.tar').unlink()
        with self.assertRaises(ValueError):
            publisher.verify_artifacts(self.directory, REVISION)
        self.write_cli()
        self.server.fail_asset = True
        with self.assertRaises(RuntimeError):
            publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cli-preview-42-1', REVISION,
                              'title', 'notes', self.directory, 'cli')
        self.assertTrue(self.server.release_payload['draft'])
        self.assertIsNone(self.server.finalize_payload)

    def test_remote_corruption_and_foreign_download_leave_release_draft(self):
        for flag in ('corrupt_download', 'foreign_download'):
            with self.subTest(flag=flag):
                setattr(self.server, flag, True)
                with self.assertRaises(ValueError):
                    publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                                      'title', 'notes', self.directory)
                self.assertTrue(self.server.release_payload['draft'])
                self.assertIsNone(self.server.finalize_payload)
                setattr(self.server, flag, False)

    def test_static_cuda_exact_six_file_profile(self):
        for name in ('CUDA-TOOLCHAIN.json', 'CUDA-LICENSES.tar'):
            (self.directory / name).unlink()
        (self.directory / 'IMAGE-SHA256SUMS').write_text(''.join(
            f'{publisher.file_sha256(self.directory / name)}  {name}\n'
            for name in sorted(publisher.STATIC_IMAGE_ASSETS)))
        result = publisher.publish(self.api_url, 'owner/repo', TOKEN, 'static-cuda-preview-42-1', REVISION,
                                   'Static preview', 'No hosted toolchain qualification.', self.directory, 'static-cuda')
        self.assertEqual({asset['name'] for asset in result['assets']}, publisher.STATIC_ASSETS)
        with self.assertRaises(ValueError):
            publisher.verify_artifacts(self.directory, REVISION, 'cuda')

    def test_https_policy_and_profile_tag_isolation(self):
        for url in ('http://gitea.invalid/api/v1', 'https://api.github.com/api/v1',
                    'https://user:password@gitea.invalid/api/v1'):
            with self.assertRaises(ValueError):
                publisher.parse_api_url(url)
        for tag in ('cli-preview-42-1', 'static-cuda-preview-42-1', 'v0.1.0'):
            with self.assertRaises(ValueError):
                publisher.publish(self.api_url, 'owner/repo', TOKEN, tag, REVISION,
                                  'title', 'notes', self.directory, 'cuda')
        self.assertIsNone(self.server.release_payload)

    def test_invalid_token_is_rejected_without_transport_or_secret_echo(self):
        for token in ('synthetic-secret\r\ninjected', 'synthetic secret', 'x' * 513, 'synthetic-\u00e9'):
            with self.subTest(token_kind=len(token)):
                with self.assertRaisesRegex(ValueError, 'bounded printable ASCII') as failure:
                    publisher.publish(self.api_url, 'owner/repo', token, 'cuda-preview-42-1', REVISION,
                                      'title', 'notes', self.directory)
                self.assertNotIn(token, str(failure.exception))
                self.assertNotIn('synthetic-secret', str(failure.exception))
                self.assertIsNone(self.server.release_payload)

    def test_nonregular_and_symlink_files_are_rejected_before_transport(self):
        import os
        path = self.directory / 'CUDA-LICENSES.tar'
        path.unlink()
        os.mkfifo(path)
        with self.assertRaisesRegex(ValueError, 'regular artifact'):
            publisher.verify_artifacts(self.directory, REVISION)
        path.unlink()
        path.symlink_to(self.directory / publisher.PACKAGE_BINARY)
        with self.assertRaises(OSError):
            publisher.verify_artifacts(self.directory, REVISION)
        self.assertIsNone(self.server.release_payload)

    def test_release_download_route_and_same_origin_redirects_verify_before_publish(self):
        for mode in (None, 'attachment', 'repo-attachment', 'two-hops'):
            with self.subTest(mode=mode):
                self.server.redirect_mode = mode
                self.server.gets = []
                self.server.get_states = []
                self.server.assets = []
                result = publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                                           'title', 'notes', self.directory)
                self.assertEqual(len(result['assets']), 8)
                self.assertEqual(self.server.finalize_payload, {'draft': False})
                self.assertTrue(any('/owner/repo/releases/download/cuda-preview-42-1/' in path
                                    for path, _auth in self.server.gets))
                self.assertTrue(all(auth == f'token {TOKEN}' for _path, auth in self.server.gets))
                expected_gets = 8 * ({None: 1, 'two-hops': 3}.get(mode, 2))
                self.assertEqual(len(self.server.gets), expected_gets)
                self.assertEqual(self.server.get_states, [(True, False)] * expected_gets)
                self.assertFalse(self.server.current_draft)
                self.assertTrue(self.server.tag_exists)

    def test_foreign_redirect_is_rejected_without_forwarding_token(self):
        foreign = ThreadingHTTPServer(('127.0.0.1', 0), FakeGitea)
        foreign.gets = []
        foreign.get_states = []
        foreign.current_draft = True
        foreign.tag_exists = False
        thread = threading.Thread(target=foreign.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(foreign.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(foreign.shutdown)
        self.server.foreign_url = f'http://127.0.0.1:{foreign.server_port}'
        self.server.redirect_mode = 'foreign'
        with self.assertRaisesRegex(ValueError, 'same-origin'):
            publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                              'title', 'notes', self.directory)
        self.assertEqual(foreign.gets, [])
        self.assertEqual(len(self.server.gets), 1)
        self.assertIsNone(self.server.finalize_payload)

    def test_redirect_limit_and_untrusted_destinations_leave_draft(self):
        for mode in ('loop', 'query', 'credentials', 'wrong-uuid', 'wrong-route'):
            with self.subTest(mode=mode):
                self.server.redirect_mode = mode
                self.server.gets = []
                with self.assertRaises(ValueError):
                    publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                                      'title', 'notes', self.directory)
                self.assertLessEqual(len(self.server.gets), 3)
                self.assertTrue(self.server.release_payload['draft'])
                self.assertIsNone(self.server.finalize_payload)

    def test_fresh_post_attachment_routes_verify_remote_bytes_before_finalizing(self):
        for mode in ('attachment', 'repo-attachment', 'repo-release-attachment'):
            with self.subTest(mode=mode):
                self.server.initial_attachment_route = mode
                self.server.gets = []
                self.server.get_states = []
                result = publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                                           'title', 'notes', self.directory)
                self.assertEqual(len(result['assets']), 8)
                self.assertEqual(len(self.server.gets), 8)
                self.assertEqual(self.server.get_states, [(True, False)] * 8)
                self.assertTrue(all('/attachments/' in path for path, _auth in self.server.gets))
                self.assertTrue(all(auth == f'token {TOKEN}' for _path, auth in self.server.gets))
                for asset in result['assets']:
                    self.assertEqual(asset['sha256'], hashlib.sha256(
                        (self.directory / asset['name']).read_bytes()).hexdigest())
                self.assertEqual(self.server.finalize_payload, {'draft': False})

    def test_fresh_post_attachment_remote_corruption_leaves_draft(self):
        self.server.initial_attachment_route = 'attachment'
        self.server.corrupt_download = True
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                              'title', 'notes', self.directory)
        self.assertEqual(len(self.server.gets), 1)
        self.assertTrue(self.server.current_draft)
        self.assertIsNone(self.server.finalize_payload)

    def test_fresh_post_attachment_untrusted_routes_receive_no_token(self):
        for mode, substitution in (
                ('attachment', ('/attachments/', '/attachments/00000000-0000-0000-0000-000000000000/')),
                ('repo-attachment', ('/owner/repo/', '/owner/other/')),
                ('repo-release-attachment', ('/owner/repo/', '/other/repo/')),
                ('attachment', ('/attachments/', '/attachments/?token=synthetic&uuid=')),
                ('attachment', ('/attachments/', '/attachments/#'))):
            with self.subTest(mode=mode, substitution=substitution):
                self.server.initial_attachment_route = mode
                self.server.wrong_download = substitution
                self.server.gets = []
                with self.assertRaisesRegex(ValueError, 'same-origin'):
                    publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                                      'title', 'notes', self.directory)
                self.assertEqual(self.server.gets, [])
                self.assertIsNone(self.server.finalize_payload)
        self.server.wrong_download = None
        self.server.foreign_download = True
        self.server.gets = []
        with self.assertRaisesRegex(ValueError, 'same-origin'):
            publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                              'title', 'notes', self.directory)
        self.assertEqual(self.server.gets, [])
        self.assertIsNone(self.server.finalize_payload)

    def test_fresh_post_requires_valid_matching_uuid_before_download(self):
        self.server.initial_attachment_route = 'attachment'
        for attachment in ('not-a-uuid', '', 73, '00000000-0000-0000-0000-000000000000'):
            with self.subTest(attachment=attachment):
                self.server.uuid_override = attachment
                self.server.gets = []
                with self.assertRaises(ValueError):
                    publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                                      'title', 'notes', self.directory)
                self.assertEqual(self.server.gets, [])
                self.assertIsNone(self.server.finalize_payload)

    def test_initial_download_url_requires_exact_repository_tag_and_asset(self):
        for substitution in (('/owner/repo/', '/owner/other/'),
                             ('cuda-preview-42-1', 'cuda-preview-43-1'),
                             ('CUDA-LICENSES.tar', 'OTHER.tar')):
            with self.subTest(substitution=substitution):
                self.server.wrong_download = substitution
                self.server.gets = []
                with self.assertRaisesRegex(ValueError, 'same-origin release'):
                    publisher.publish(self.api_url, 'owner/repo', TOKEN, 'cuda-preview-42-1', REVISION,
                                      'title', 'notes', self.directory)
                self.assertEqual(self.server.gets, [])
                self.assertIsNone(self.server.finalize_payload)


if __name__ == '__main__':
    unittest.main()
