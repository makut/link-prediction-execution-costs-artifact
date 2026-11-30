"""Verify the E27 package and recompute its timing summaries in standard Python."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATASETS = ('friendster', 'citation2')
ARMS = ('reference_union_compiled', 'reference_union_native_reuse', 'reference_union_native_mixed')
MODEL = 'f88254079fe6c152b4c0153c857a63516348353d578f918622e7f6719559618e'


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run_audit(name, *args):
    env = dict(os.environ)
    env.pop('PYTHONOPTIMIZE', None)
    result = subprocess.run([sys.executable, '-B', str(ROOT / name), *map(str, args)],
                            check=True, capture_output=True, text=True, env=env)
    return json.loads(result.stdout)


def check():
    manifest = read(ROOT / 'MANIFEST.json')['files']
    for path, identity in manifest.items():
        item = ROOT / path
        require(item.resolve().is_relative_to(ROOT) and item.is_file() and not item.is_symlink(), path)
        data = item.read_bytes()
        require(len(data) == identity['bytes'] and hashlib.sha256(data).hexdigest() == identity['sha256'],
                f'File identity differs: {path}')
    results = {}
    placements = [read(ROOT / 'results' / f'allocation_{b}.json') for b in (1, 2, 3)]
    require([p['block'] for p in placements] == [1, 2, 3] and len({p['allocation'] for p in placements}) == 3,
            'Expected three distinct allocation identities')
    for dataset in DATASETS:
        cpu_path = ROOT / 'results' / f'cpu_{dataset}.json'
        raw_cpu = read(cpu_path)
        require(raw_cpu['dataset'] == dataset and raw_cpu['graph_hashes_recomputed_here'] and
                all(f['expected_sha256'] == f['observed_sha256'] for f in raw_cpu['graph_files'].values()),
                f'{dataset}: full CPU input hashes missing or mismatched')
        for filename, source in [('mixed_native.py', 'operator/mixed_native.py'),
                                 ('native_adapter_v1.py', 'app/packet_final/native_core/native_adapter_v1.py'),
                                 ('benchmark.py', 'cpu/benchmark.py')]:
            require(raw_cpu['kernel_and_adapter_files'][filename] == manifest[source]['sha256'],
                    f'{dataset}: CPU source differs from observed {filename}')
        cpu = run_audit('cpu/audit.py', cpu_path)[0]
        dirs = [ROOT / 'results' / f'block{b}' / dataset for b in (1, 2, 3)]
        for b, directory in enumerate(dirs, 1):
            for receipt, source in [('build_receipt_v1','native_assoc_v1.cpp'),
                                    ('build_receipt_mixed','native_assoc_mixed.cpp')]:
                built = read(directory / 'build' / (receipt + '.json'))
                require(built['source_sha256'] == manifest['app/packet_final/native_core/'+source]['sha256'],
                        f'{directory}: compiled source differs')
            complete = read(directory / 'COMPLETE.json')
            require(complete['input_identity_verified'] and complete['e26_historical_typed_stream_verified'] and
                    complete['e26_initial_model_verified'] and not complete['fixture'], str(directory))
            for row in complete['results']:
                require(row['block'] == b and row['device']['type'] == 'cuda' and
                        'H100' in row['device']['name'] and row['num_workers'] == 8 and row['initial_model'] == MODEL,
                        f'{directory}: workload/device profile')
            require({(r['horizon'],r['arm']) for r in complete['results']} ==
                    {(h,a) for h in ('short320','long6400') for a in ARMS}
                    and len(complete['results']) == 6, f'{directory}: incomplete matched grid')
        app = run_audit('app/audit_apps.py', *dirs)
        require(len(app['raw']) == 18 and app['genuine_scientific_horizons'] and
                app['initial_model_sha256'] == MODEL, f'{dataset}: unexpected raw application set')
        # Cross-check archived summaries against clocks reconstructed from exit records.
        for row in app['raw']:
            saved = read(dirs[row['block'] - 1] / 'COMPLETE.json')['results']
            matched = [r for r in saved if (r['horizon'],r['arm']) == (row['horizon'],row['arm'])]
            require(len(matched) == 1 and matched[0]['seconds'] == row['seconds'] and
                    matched[0]['measured_window_s'] == row['checkpointed_measured_seconds'] and
                    matched[0]['position'] == row['position'], 'Raw and summarized application differ')
        results[dataset] = {'cpu':cpu['summaries'], 'applications':app['cells']}
    return {'status':'PASS', 'cpu_cases_per_dataset':128, 'timed_applications':36,
            'excluded_qualification_applications':18, 'allocations':placements, 'results':results}


if __name__ == '__main__':
    print(json.dumps(check(), indent=2, allow_nan=False))
