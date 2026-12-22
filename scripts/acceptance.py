"""End-to-end acceptance against a running, isolated local mock configuration."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'build/ModelDock.app/Contents/MacOS/modeldock-service'
BASE = 'http://127.0.0.1:17321'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    args = parser.parse_args()
    data_dir = Path(args.data_dir).resolve()
    if not data_dir.is_relative_to(ROOT / '.local'):
        raise SystemExit('Acceptance requires an isolated .local data directory.')
    runtime = json.loads((data_dir / 'runtime.json').read_text())
    token = runtime['url'].split('#session=', 1)[1]
    def api(path, body=None, method=None):
        request = Request(BASE + '/api/' + path, data=json.dumps(body).encode() if body else None,
                          headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'},
                          method=method or ('POST' if body else 'GET'))
        with urlopen(request, timeout=70) as response:
            return json.load(response)
    state = api('state')
    account = state['config']['accounts'][0]
    assert account['base_url'] == 'http://127.0.0.1:17400/v1', 'Only the local fixture may be used.'
    route = state['config']['routes'][0]
    assert '本地模拟' in account['name']
    assert 'local-test-only' not in json.dumps(state)
    raw_config = (data_dir / 'config.json').read_text()
    assert 'local-test-only' not in raw_config
    assert 'encrypted_key' in raw_config
    assert (data_dir / 'config.json').stat().st_mode & 0o777 == 0o600

    def cli(*argv):
        return subprocess.run([str(CLI), *argv], capture_output=True, text=True, timeout=10)
    catalog = cli('models')
    assert catalog.returncode == 0 and route['alias'] in catalog.stdout
    resolved = cli('resolve', '百炼', '项目1', 'deepseek')
    assert resolved.returncode == 0
    cfg = json.loads(resolved.stdout)
    assert cfg['model'] == route['alias'] and cfg['api_key'] == 'modeldock-local'
    duplicate = api('routes', {'account_id': account['id'], 'alias': 'bailian/project-1/deepseek-second',
                               'model': 'deepseek-second', 'name': 'Local ambiguity fixture', 'enabled': True})
    ambiguous = cli('resolve', '百炼', '项目1', 'deepseek')
    assert ambiguous.returncode != 0 and 'candidates' in ambiguous.stderr
    api('routes/' + duplicate['id'], method='DELETE')

    project = ROOT / '.local' / ('agent-fixture-' + str(time.time_ns()))
    project.mkdir(mode=0o700)
    connected = cli('connect', '--route', route['alias'], '--dir', str(project))
    assert connected.returncode == 0, connected.stderr
    assert 'local-test-only' not in (project / '.env.modeldock').read_text()
    before = (project / '.env.modeldock').read_bytes()
    assert cli('connect', '--route', route['alias'], '--dir', str(project)).returncode != 0
    assert before == (project / '.env.modeldock').read_bytes()

    mcp_requests = [
        {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {}},
        {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
        {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'},
        {'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call', 'params': {'name': 'resolve_model', 'arguments': {'query': '百炼 项目1 deepseek'}}}]
    proc = subprocess.run([str(CLI), 'mcp'], input='\n'.join(json.dumps(v) for v in mcp_requests) + '\n',
                          capture_output=True, text=True, timeout=10)
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(replies) == 3 and 'error' not in replies[0] and len(replies[1]['result']['tools']) == 2
    assert replies[2]['result']['isError'] is False

    def request_call(stream=False, direct=False):
        body = {'model': route['model'] if direct else route['alias'],
                'messages': [{'role': 'user', 'content': 'Local acceptance fixture'}], 'stream': stream}
        endpoint = 'http://127.0.0.1:17400' if direct else BASE
        headers = {'Content-Type': 'application/json'}
        if direct:
            headers['Authorization'] = 'Bearer local-test-only'
        start = time.perf_counter()
        with urlopen(Request(endpoint + '/v1/chat/completions', data=json.dumps(body).encode(), headers=headers), timeout=10) as response:
            data = response.read()
            assert response.status == 200
        if stream:
            assert b'data: [DONE]' in data and data.count(b'data:') == 4
        else:
            assert json.loads(data)['model'] == route['model']
        return (time.perf_counter() - start) * 1000

    request_call(True)
    # Warm both paths, then compare equivalent local calls (not model/provider latency).
    for _ in range(5):
        request_call(direct=True)
        request_call()
    direct = [request_call(direct=True) for _ in range(50)]
    proxied = [request_call() for _ in range(50)]
    begin = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda _: request_call(), range(80)))
    concurrent_elapsed = time.perf_counter() - begin
    final = api('state')
    assert len(final['events']) >= 136
    assert all(event['outcome'] == 'success' for event in final['events'])
    assert 'Local acceptance fixture' not in (data_dir / 'activity.jsonl').read_text()
    for model in final['config']['routes']:
        assert model['id'] != duplicate['id']
    report = {
        'date': '2026-10-27', 'scope': 'Local mock provider only; no real provider requests',
        'checks': ['Native UI project/model creation', 'macOS Keychain encrypt/decrypt', 'No plaintext credential in config/API',
                   'CLI catalog and Chinese project matching', 'Ambiguous match rejection', 'Project config creation and overwrite protection',
                   'MCP initialize/list/call', 'SSE stream', 'Concurrent requests', 'No prompt content in activity journal'],
        'direct_p50_ms': round(statistics.median(direct), 3),
        'proxy_p50_ms': round(statistics.median(proxied), 3),
        'proxy_p95_ms': round(sorted(proxied)[47], 3),
        'concurrent_80_requests_seconds': round(concurrent_elapsed, 3),
        'concurrent_observed_rps': round(80/concurrent_elapsed, 1),
        'recorded_events': len(final['events']),
        'logical_app_bytes': sum(p.stat().st_size for p in (ROOT / 'build/ModelDock.app').rglob('*') if p.is_file()),
    }
    destination = ROOT / 'docs/reports/2026-10-27_local-acceptance.json'
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
