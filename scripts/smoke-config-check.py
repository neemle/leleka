#!/usr/bin/env python3
"""Verify native preflight without launching an engine or releasing a used port."""
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile


def main():
    binary = Path(sys.argv[1]).resolve()
    spec = importlib.util.spec_from_file_location(
        'fixture', Path(__file__).with_name('smoke-worker-cancel.py'))
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    with tempfile.TemporaryDirectory(prefix='leleka-config-check-') as directory, socket.socket() as occupied:
        root = Path(directory)
        fixture.tokenizer(root)
        occupied.bind(('127.0.0.1', 0))
        occupied.listen(1)
        bind = f'127.0.0.1:{occupied.getsockname()[1]}'
        marker = root / 'executed'
        engine = root / 'engine'
        engine.write_text('#!/bin/sh\ntouch executed\nexit 93\n')
        engine.chmod(0o700)
        key_text = 'fixture-only-preflight-secret-00000001'
        key = root / 'key'
        key.write_text(key_text)
        key.chmod(0o600)
        config = root / 'config.json'
        base = {'bind': bind, 'model': 'fixture', 'api_key_file': str(key), 'max_in_flight_requests': 2,
                'engine': {'executable': str(engine), 'tokenizer_dir': str(root),
                           'args': [key_text]}}
        config.write_text(json.dumps(base))
        env = {'PATH': str(root) + os.pathsep + os.defpath}
        count = 0

        def run(extra_env=None, success=True, explicit=True, expected_error=None):
            nonlocal count
            args = [str(binary), 'check-config']
            if explicit:
                args += ['--config', str(config)]
            result = subprocess.run(args, cwd=root, env={**env, **(extra_env or {})},
                                    capture_output=True, text=True, timeout=10)
            assert not marker.exists(), 'preflight executed the worker'
            assert key_text not in result.stdout + result.stderr, 'credential echo'
            assert (result.returncode == 0) == success, result.stderr
            count += 1
            if not success:
                assert not result.stdout, result.stdout
                if expected_error:
                    assert expected_error in result.stderr, result.stderr
                return None
            assert not result.stderr, result.stderr
            report = json.loads(result.stdout)
            assert report['schema_version'] == 1 and report['configuration_valid']
            assert report['readiness_checked'] is False
            assert 'args' not in report and 'api_key_file' not in report
            return report

        result = run()
        assert result['bind'] == bind and result['authentication_enabled']
        assert result['engine'] == 'external' and result['inference_configured']
        assert result['tokenizer_validated']
        assert result['max_in_flight_requests'] == 2
        assert result['generation_timeout_s'] is None
        assert result['queue_timeout_s'] is None
        for seconds in [1, 86400]:
            assert run({'LELEKA_QUEUE_TIMEOUT_S': str(seconds)})['queue_timeout_s'] == seconds
        for seconds in ['0', '-1', '86401', '1.5', 'bad']:
            run({'LELEKA_QUEUE_TIMEOUT_S': seconds}, success=False)
        config.write_text(json.dumps({**base, 'queue_timeout_s': 12}))
        assert run()['queue_timeout_s'] == 12
        assert run({'LELEKA_QUEUE_TIMEOUT_S': '3'})['queue_timeout_s'] == 3
        config.write_text(json.dumps({**base, 'queue_timeout_s': 0}))
        run(success=False)
        config.write_text(json.dumps(base))
        assert result['shutdown_grace_s'] == 0
        for seconds in [0, 20]:
            assert run({'LELEKA_SHUTDOWN_GRACE_S': str(seconds)})['shutdown_grace_s'] == seconds
        for seconds in ['-1', '21', '1.5', 'bad']:
            run({'LELEKA_SHUTDOWN_GRACE_S': seconds}, success=False, expected_error='configuration or API key')
        config.write_text(json.dumps({**base, 'shutdown_grace_s': 21}))
        run(success=False, expected_error='configuration or API key')
        assert run({'LELEKA_SHUTDOWN_GRACE_S': '0'})['shutdown_grace_s'] == 0
        config.write_text(json.dumps({**base, 'shutdown_grace_s': 5}))
        assert run()['shutdown_grace_s'] == 5
        assert run({'LELEKA_SHUTDOWN_GRACE_S': '20'})['shutdown_grace_s'] == 20
        config.write_text(json.dumps(base))
        for seconds in [1, 86400]:
            assert run({'LELEKA_GENERATION_TIMEOUT_S': str(seconds)})['generation_timeout_s'] == seconds
        for seconds in [0, 86401]:
            run({'LELEKA_GENERATION_TIMEOUT_S': str(seconds)}, success=False, expected_error='configuration or API key')
            config.write_text(json.dumps({**base, 'engine': {**base['engine'], 'generation_timeout_s': seconds}}))
            run(success=False, expected_error='configuration or API key')
            assert run({'LELEKA_GENERATION_TIMEOUT_S': '1'})['generation_timeout_s'] == 1
            config.write_text(json.dumps(base))
        config.write_text(json.dumps({**base, 'engine': {**base['engine'], 'generation_timeout_s': 30}}))
        assert run()['generation_timeout_s'] == 30
        config.write_text(json.dumps(base))
        for capacity in [1, 256]:
            assert run({'LELEKA_MAX_IN_FLIGHT_REQUESTS': str(capacity)})['max_in_flight_requests'] == capacity
        for capacity in [0, 257]:
            run({'LELEKA_MAX_IN_FLIGHT_REQUESTS': str(capacity)}, success=False, expected_error='configuration or API key')
            config.write_text(json.dumps({**base, 'max_in_flight_requests': capacity}))
            run(success=False, expected_error='configuration or API key')
            assert run({'LELEKA_MAX_IN_FLIGHT_REQUESTS': '1'})['max_in_flight_requests'] == 1
            config.write_text(json.dumps(base))
        assert run({'LELEKA_CONFIG': str(config)}, explicit=False) == result
        assert run({'LELEKA_CONFIG': str(root / 'missing')}) == result  # CLI precedence
        assert run({'LELEKA_MODEL_ID': 'overridden'})['model'] == 'overridden'
        for executable in ['engine', './engine']:
            assert run({'LELEKA_ENGINE_EXE': executable})['engine'] == 'external'
        engine.chmod(0o600)
        run(success=False, expected_error='engine executable')
        engine.chmod(0o700)
        for executable in [str(root / 'missing'), str(root), 'missing-engine']:
            run({'LELEKA_ENGINE_EXE': executable}, success=False, expected_error='engine executable')
        run({'LELEKA_ENGINE_EXE': '@embedded'}, success=False, expected_error='embedded')
        run({'LELEKA_TOKENIZER_DIR': str(root / 'missing')}, success=False, expected_error='tokenizer')
        key.chmod(0o644)
        run(success=False, expected_error='configuration or API key')
        key.chmod(0o600)
        run({'LELEKA_ENGINE_ARGS_JSON': key_text}, success=False, expected_error='configuration or API key')
        config.write_text(json.dumps({key_text: 'invalid field'}))
        run(success=False, expected_error='configuration or API key')
        config.write_text(json.dumps(base))
        (root / 'tokenizer.json').write_text(json.dumps({'model': key_text}))
        run(success=False, expected_error='tokenizer')
        config.write_text('{}')
        result = run()
        assert result['engine'] == 'unconfigured'
        assert not result['inference_configured'] and not result['tokenizer_validated']
        assert not result['authentication_enabled']
        assert result['max_in_flight_requests'] == 17
        config.write_text(json.dumps({'engine': {'executable': str(engine)}}))
        result = run()
        assert result['engine'] == 'external' and not result['inference_configured']
        print(f'config preflight: {count} checks passed; no worker launch, occupied port unchanged')


if __name__ == '__main__':
    main()
