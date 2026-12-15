#!/usr/bin/env python3
"""Publish verified CLI or privately built CUDA previews as GitHub pre-releases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from urllib.parse import quote

PACKAGE_BINARY = 'leleka-api-linux-x86_64-musl'
PACKAGE_ASSETS = {PACKAGE_BINARY, 'PROVENANCE.json'}
IMAGE_ASSETS = {'runtime-image.tar', 'IMAGE-PROVENANCE.json', 'CUDA-TOOLCHAIN.json', 'CUDA-LICENSES.tar'}
ASSETS = PACKAGE_ASSETS | IMAGE_ASSETS | {'SHA256SUMS', 'IMAGE-SHA256SUMS'}
STATIC_IMAGE_ASSETS = {'runtime-image.tar', 'IMAGE-PROVENANCE.json'}
STATIC_ASSETS = PACKAGE_ASSETS | STATIC_IMAGE_ASSETS | {'SHA256SUMS', 'IMAGE-SHA256SUMS'}
CLI_ASSETS = {PACKAGE_BINARY, 'BUILD-PROVENANCE.txt', 'ELF-AUDIT.txt', 'SHA256SUMS'}
UPLOAD_URL = 'https://uploads.github.com'
API_TIMEOUT_SECONDS = 1800


def file_sha256(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError(f'not a regular artifact file: {path.name}')
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify_manifest(directory, manifest, expected):
    path = directory / manifest
    lines = path.read_text(encoding='ascii').splitlines()
    entries = {}
    for line in lines:
        match = re.fullmatch(r'([0-9a-f]{64})  ([A-Za-z0-9_.-]+)', line)
        if not match or match[2] in entries:
            raise ValueError(f'invalid {manifest} entry')
        entries[match[2]] = match[1]
    if set(entries) != expected:
        raise ValueError(f'{manifest} does not cover the required artifact set')
    for name, expected_sha in entries.items():
        if file_sha256(directory / name) != expected_sha:
            raise ValueError(f'{manifest} checksum mismatch: {name}')


def read_json(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f'invalid artifact JSON: {path.name}') from error
    if not isinstance(value, dict):
        raise ValueError(f'artifact JSON must be an object: {path.name}')
    return value


def canonical_sha(record):
    return hashlib.sha256((json.dumps(record, sort_keys=True, indent=2) + '\n').encode()).hexdigest()


def valid_digest(value, prefix=''):
    return isinstance(value, str) and re.fullmatch(re.escape(prefix) + r'[0-9a-f]{64}', value) is not None


def verify_artifacts(directory, target, profile='cuda'):
    if profile not in {'cli', 'cuda', 'static-cuda'}:
        raise ValueError('unsupported artifact profile')
    expected = {'cli': CLI_ASSETS, 'cuda': ASSETS, 'static-cuda': STATIC_ASSETS}[profile]
    if not directory.is_dir():
        raise ValueError('artifact directory does not exist')
    paths = list(directory.iterdir())
    if {path.name for path in paths} != expected:
        raise ValueError(f'artifact directory must contain exactly the {profile.upper()} preview files')
    for path in paths:
        file_sha256(path)
    verify_manifest(directory, 'SHA256SUMS', expected - {'SHA256SUMS'} if profile == 'cli' else PACKAGE_ASSETS)
    if profile == 'cli':
        provenance = (directory / 'BUILD-PROVENANCE.txt').read_text(encoding='utf-8')
        commits = re.findall(r'^Commit: (.*)$', provenance, re.MULTILINE)
        if commits != [target] or not re.search(r'^Workflow: https?://\S+$', provenance, re.MULTILINE):
            raise ValueError('CLI build provenance is not bound to this exact commit and workflow')
        audit = (directory / 'ELF-AUDIT.txt').read_text(encoding='utf-8')
        if ('ELF Header:' not in audit or not re.search(r'Class:\s+ELF64', audit) or
                not re.search(r'Machine:\s+Advanced Micro Devices X86-64', audit) or
                'INTERP' in audit or 'NEEDED' in audit):
            raise ValueError('CLI ELF audit does not describe a static x86_64 executable')
    else:
        verify_manifest(directory, 'IMAGE-SHA256SUMS', STATIC_IMAGE_ASSETS if profile == 'static-cuda' else IMAGE_ASSETS)
        package = read_json(directory / 'PROVENANCE.json')
        engine = package.get('engine', {})
        features = package.get('build_features', {})
        feature_sha = package.get('build_features_sha256')
        loader = package.get('loader_probe', {})
        audit = package.get('engine_elf_audit', {})
        if (type(package.get('schema_version')) is not int or package.get('schema_version') != 1 or
                package.get('kind') != 'static-cuda-preview' or
                package.get('target') != 'x86_64-unknown-linux-musl' or package.get('source_revision') != target or
                package.get('gpu_tested') is not False or package.get('model_tested') is not False or
                package.get('clean_node_tested') is not False or not isinstance(engine, dict) or
                engine.get('embedded') is not True or engine.get('declared_source_revision') != target or
                engine.get('target_os') != 'linux' or engine.get('target_arch') != 'x86_64' or
                type(engine.get('bytes')) is not int or not 0 < engine['bytes'] <= 1024**3 or
                not valid_digest(engine.get('sha256')) or not isinstance(loader, dict) or
                loader.get('environment') != 'pinned-runtime-container' or loader.get('gpu_tested') is not False or
                loader.get('user') != '65532:65532' or not valid_digest(loader.get('image_id'), 'sha256:')):
            raise ValueError('combined package provenance is not a CUDA-only preview for this commit')
        if (not isinstance(audit, dict) or audit.get('toolkit_shared_libraries') is not False or
                audit.get('host_glibc_required') is not True or
                not isinstance(audit.get('minimum_glibc'), str) or
                not re.fullmatch(r'[0-9]+\.[0-9]+(?:\.[0-9]+)?', audit['minimum_glibc']) or
                not isinstance(loader.get('glibc'), str) or
                not re.fullmatch(r'[0-9]+\.[0-9]+(?:\.[0-9]+)?', loader['glibc'])):
            raise ValueError('CUDA ELF audit and loader glibc receipts are required')
        minimum = tuple(map(int, audit['minimum_glibc'].split('.')))
        actual = tuple(map(int, loader['glibc'].split('.')))
        if actual + (0,) * (3 - len(actual)) < minimum + (0,) * (3 - len(minimum)):
            raise ValueError('loader glibc is below the engine ELF audit requirement')
        if (not isinstance(features, dict) or set(features) != {
                'schema_version', 'source_revision', 'cuda_architectures', 'features'} or
                type(features.get('schema_version')) is not int or features.get('schema_version') != 1 or
                features.get('source_revision') != target or
                not isinstance(features.get('cuda_architectures'), str) or
                not re.fullmatch(r'[0-9]+(?:-(?:real|virtual))?(?:;[0-9]+(?:-(?:real|virtual))?)*', features['cuda_architectures']) or
                not valid_digest(feature_sha) or canonical_sha(features) != feature_sha):
            raise ValueError('CUDA build feature receipt is not bound to this source and digest')
        values = features['features']
        if (not isinstance(values, dict) or set(values) != {
                'cuda', 'cuda_static_runtime', 'cxx_static_runtime', 'kar_ple', 'kar_experts', 'ple_trace'} or
                any(type(value) is not bool for value in values.values()) or
                any(values[key] is not True for key in ('cuda', 'cuda_static_runtime', 'cxx_static_runtime')) or
                values['kar_experts'] is not False or values['ple_trace'] is not False):
            raise ValueError('unsupported CUDA compile feature selection')
        image = read_json(directory / 'IMAGE-PROVENANCE.json')
        if (type(image.get('schema_version')) is not int or image.get('schema_version') != 1 or
                image.get('kind') != 'static-cuda-preview' or
                image.get('source_revision') != target or not valid_digest(image.get('image'), 'sha256:') or
                not isinstance(image.get('base'), str) or
                not re.fullmatch(r'[a-z0-9][a-z0-9./:_-]*@sha256:[0-9a-f]{64}', image['base']) or
                image.get('base') != loader.get('base') or image.get('base_glibc') != loader.get('glibc') or
                image.get('gpu_tested') is not False or image.get('model_tested') is not False or
                image.get('build_features') != values or image.get('build_features_sha256') != feature_sha or
                image.get('package_receipt_sha256') != file_sha256(directory / 'SHA256SUMS')):
            raise ValueError('runtime image provenance is not qualified for this package and commit')
        if profile == 'cuda':
            toolchain = read_json(directory / 'CUDA-TOOLCHAIN.json')
            builder = toolchain.get('docker_builder')
            if (toolchain.get('source') != target or toolchain.get('driver_tested') is not False or
                    toolchain.get('model_tested') is not False or toolchain.get('build_features') != values or
                    toolchain.get('build_features_sha256') != feature_sha or
                    toolchain.get('cuda_architectures') != features['cuda_architectures'] or
                    not valid_digest(toolchain.get('builder_image_id'), 'sha256:') or
                    not isinstance(builder, dict) or builder.get('source_commit') != target or
                    builder.get('image_id') != toolchain.get('builder_image_id') or
                    builder.get('engine_sha256') != engine['sha256'] or
                    builder.get('build_features_sha256') != feature_sha or
                    builder.get('runtime_image_id') != image['image'] or
                    builder.get('runtime_archive_sha256') != file_sha256(directory / 'runtime-image.tar')):
                raise ValueError('CUDA toolchain provenance is not bound to this commit, engine and runtime image')
    return {path.name: {'size': path.stat().st_size, 'sha256': file_sha256(path)} for path in paths}


class GitHubReleases:
    """The three calls of one publication, made by the `gh` client with the caller's token."""

    def __init__(self, repository, token):
        self.releases = f'repos/{repository}/releases'
        # The token travels in the environment only: argument lists are visible to other processes.
        self.environment = dict(os.environ, GH_TOKEN=token, GH_PROMPT_DISABLED='1')

    def call(self, arguments, body=None):
        result = subprocess.run(['gh', 'api', *arguments], input=body, capture_output=True,
                                env=self.environment, timeout=API_TIMEOUT_SECONDS, check=False)
        if result.returncode != 0:
            # Only the status leaves this function; the response text may repeat what was sent.
            status = re.search(rb'HTTP ([0-9]{3})', result.stderr)
            reason = f'HTTP {status[1].decode()}' if status else f'gh exit {result.returncode}'
            raise RuntimeError(f'GitHub API call failed: {reason}')
        value = json.loads(result.stdout)
        if not isinstance(value, dict):
            raise ValueError('GitHub response must be a JSON object')
        return value

    def create(self, payload):
        return self.call(['--method', 'POST', self.releases, '--input', '-'], json.dumps(payload).encode('utf-8'))

    def upload(self, release_id, path):
        url = f'{UPLOAD_URL}/{self.releases}/{release_id}/assets?name={quote(path.name)}'
        return self.call(['--method', 'POST', '--header', 'Content-Type: application/octet-stream',
                          url, '--input', str(path)])

    def finalize(self, release_id):
        return self.call(['--method', 'PATCH', f'{self.releases}/{release_id}', '--input', '-'], b'{"draft":false}')


def upload_asset(releases, release_id, path, expected):
    asset = releases.upload(release_id, path)
    # `digest` is GitHub's own SHA-256 of the bytes it stored.
    if (asset.get('name') != path.name or asset.get('state') != 'uploaded' or
            asset.get('size') != expected['size'] or asset.get('digest') != 'sha256:' + expected['sha256']):
        raise ValueError(f'GitHub did not confirm the exact bytes of the asset: {path.name}')
    return {'name': path.name, **expected}


def publish(repository, token, tag, target, title, notes, directory, profile='cuda', client=GitHubReleases):
    if not token:
        raise ValueError('GITHUB_TOKEN is required')
    if not isinstance(token, str) or len(token) > 512 or any(not 33 <= ord(char) <= 126 for char in token):
        raise ValueError('GITHUB_TOKEN must be bounded printable ASCII without whitespace')
    repo_parts = repository.split('/')
    if len(repo_parts) != 2 or any(part in {'.', '..'} or not re.fullmatch(r'[A-Za-z0-9_.-]+', part)
                                   for part in repo_parts):
        raise ValueError('repository must be owner/name')
    tag_pattern = {'cuda': r'cuda-preview-[0-9]+-[0-9]+',
                   'static-cuda': r'static-cuda-preview-[0-9]+-[0-9]+',
                   'cli': r'(?:cli-preview-[0-9]+-[0-9]+|v[0-9][A-Za-z0-9_.-]*)'}.get(profile, '')
    if not re.fullmatch(tag_pattern, tag):
        raise ValueError('tag does not match the explicit preview profile')
    if not re.fullmatch(r'[0-9a-f]{40}', target):
        raise ValueError('target must be a full lowercase Git SHA')
    hashes = verify_artifacts(directory, target, profile)
    releases = client(repository, token)
    # A draft has no tag yet; the release and its tag appear only after every asset is confirmed.
    release = releases.create({'tag_name': tag, 'target_commitish': target, 'name': title,
                               'body': notes, 'draft': True, 'prerelease': True})
    release_id = release.get('id')
    if (type(release_id) is not int or release_id <= 0 or release.get('draft') is not True or
            release.get('prerelease') is not True or release.get('tag_name') != tag or
            release.get('target_commitish') != target):
        raise ValueError('GitHub did not confirm the exact draft prerelease identity')
    assets = [upload_asset(releases, release_id, directory / name, hashes[name]) for name in sorted(hashes)]
    finalized = releases.finalize(release_id)
    if (finalized.get('id') != release_id or finalized.get('draft') is not False or
            finalized.get('prerelease') is not True or finalized.get('tag_name') != tag):
        raise ValueError('GitHub did not confirm publication of the complete preview release')
    return {'release_id': release_id, 'release_url': finalized.get('html_url'),
            'tag': tag, 'target': target, 'assets': assets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', default=os.environ.get('GITHUB_REPOSITORY'))
    parser.add_argument('--profile', choices=['cli', 'cuda', 'static-cuda'], required=True)
    parser.add_argument('--tag')
    parser.add_argument('--target', required=True)
    parser.add_argument('--title')
    parser.add_argument('--notes')
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true',
                        help='check the artifact directory and stop: no token, no network, nothing published')
    args = parser.parse_args()
    if not args.verify_only and None in (args.repository, args.tag, args.title, args.notes):
        parser.error('publishing needs --repository, --tag, --title and --notes')
    try:
        if args.verify_only:
            result = verify_artifacts(args.directory, args.target, args.profile)
        else:
            result = publish(args.repository, os.environ.get('GITHUB_TOKEN', ''), args.tag, args.target,
                             args.title, args.notes, args.directory, args.profile)
        print(json.dumps(result, sort_keys=True))
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f'GitHub release publication failed: {error}', file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
