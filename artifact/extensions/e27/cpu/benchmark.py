"""Paired warm-query replay on the 128 frozen E20 or E22 ordered sets."""
import argparse
import contextlib
import hashlib
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
PINS = {'friendster': 'b36bc55b897c5aaaa1270de097b410164591d587d1357b94686cc6e6c2be7fa8',
        'citation2': '635db563a925a8e80fdbd3075b9341829c0b50be803185cd798f397dacee76b3'}
ARMS = ('native64', 'native_compact')
NS_PER_SEC = 1_000_000_000
ORDER_SEED = 20261130


def check(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def file_metadata(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns, inode=stat.st_ino)


def graph_input(path, dtype, spec, verify_full, offset=0):
    check(path.stat().st_size == spec['bytes'], f'Unexpected file size {path}')
    identity = dict(file_metadata(path), expected_sha256=spec['sha256'])
    if verify_full:
        identity['observed_sha256'] = file_sha(path)
        check(identity['observed_sha256'] == spec['sha256'], f'Whole-file SHA256 differs: {path}')
    return np.memmap(path, dtype=dtype, mode='r', offset=offset), identity


def open_graph(args, protocol):
    narrow = protocol['graph']['files']
    native = protocol['native']
    maps = {}
    metadata = {}
    for key, path, dtype, spec in (
        ('starts', args.graph_root/'edge_starts.bin', '<i8', narrow['edge_starts.bin']),
        ('neighbors', args.graph_root/'edge_ends.bin', '<i4', narrow['edge_ends.bin']),
        ('rowptr', args.native_root/'rowptr.i8', '<i8', {'bytes': native['rowptr_bytes'], 'sha256': native['rowptr_sha256']}),
        ('col', args.native_root/'col.i8', '<i8', {'bytes': native['col_bytes'], 'sha256': native['col_sha256']}),
    ):
        # The compact neighbor file starts with its signed int64 entry count.
        # Both frozen E20/E22 graph loaders skip that header when mapping int32 IDs.
        offset = 8 if key == 'neighbors' else 0
        if offset:
            with path.open('rb') as stream:
                count = int.from_bytes(stream.read(8), byteorder='little', signed=True)
            check(count == protocol['graph']['stored_entries'], 'Compact neighbor header differs')
        maps[key], metadata[key] = graph_input(path, dtype, spec, args.hash_all_inputs, offset)
    n = protocol['graph']['num_nodes']
    m = protocol['graph']['stored_entries']
    check(len(maps['starts']) == n and len(maps['rowptr']) == n + 1 and
          len(maps['neighbors']) == len(maps['col']) == int(maps['rowptr'][-1]) == m,
          'graph dimensions differ')
    return maps, metadata


def validate_rows(cases, graph):
    """Warm and check every accessed CSR row outside all measurement intervals."""
    starts, neighbors = graph['starts'], graph['neighbors']
    ptr, col = graph['rowptr'], graph['col']
    selected = np.unique(np.concatenate([np.asarray(c['nodes'], dtype=np.int64) for c in cases]))
    entries = 0
    for vertex in selected:
        lo = int(starts[vertex])
        hi = int(starts[vertex+1]) if vertex+1 < len(starts) else len(neighbors)
        check(lo == int(ptr[vertex]) and hi == int(ptr[vertex+1]) and 0 <= lo <= hi <= len(neighbors),
              f'CSR range mismatch at vertex {vertex}')
        check(np.array_equal(neighbors[lo:hi], col[lo:hi]), f'CSR neighbors differ at vertex {vertex}')
        entries += hi-lo
    return dict(vertices=len(selected), entries=entries)


def observations(state, nodes, case, common):
    before = time.perf_counter_ns()
    result = state.induce(nodes)
    try:
        arrays = (result.rows, result.cols, result.edge_ids)
        local = common.pack_local(arrays[0], arrays[1], len(nodes), case['root_positions'])
        built = time.perf_counter_ns()
        labels = common.drnl(local, case['root_positions'])
        end = time.perf_counter_ns()
        key = case['archive_record_index']
        check([common.digest(v) for v in arrays] == case['ordered_sha256'], f'Ordered rows/cols/edge IDs mismatch in {key}')
        check(common.digest(common.canonical_edges(local)) == case['canonical_edges_sha256'] and
              common.digest(labels) == case['drnl_sha256'], f'Graph or DRNL mismatch in {key}')
        check(local.nnz == case['induced_directed_entries'] and state.live_touched == 0,
              f'Wrong edge count or residual lookup state in {key}')
        return {'call_seconds': float(result.native_seconds), 'edge_seconds': (built-before)/NS_PER_SEC,
                'edge_drnl_seconds': (end-before)/NS_PER_SEC}
    finally:
        result.close()


def benchmark(args):
    cases_path = HERE/(args.dataset+'_cases.json')
    check(file_sha(cases_path) == PINS[args.dataset], 'Frozen cohort file hash mismatch')
    data = json.loads(cases_path.read_text())
    cases = data['cases']
    check(len(cases) == 128, 'Expected 128 fixed sets')
    sys.path[:0] = [str(args.mixed_adapter_dir.resolve()), str(args.legacy_adapter_dir.resolve())]
    import native_adapter_v1 as legacy
    import mixed_native as mixed
    graph, files = open_graph(args, data)
    warm_rows = validate_rows(cases, graph)
    nodes = [np.asarray(r['nodes'], dtype=np.int64) for r in cases]
    check(all(legacy.digest(a) == c['node_set_sha256'] for a,c in zip(nodes,cases)), 'Selected set fingerprint mismatch')
    records = [dict(archive_record_index=c['archive_record_index'],node_set_sha256=c['node_set_sha256'],
                    order=[], native_compact=[], native64=[]) for c in cases]
    libraries = [args.legacy_lib.resolve(), args.mixed_lib.resolve()]
    clock = time.perf_counter()
    with contextlib.ExitStack() as handles:
        states = {
            'native64': handles.enter_context(legacy.NativeCSR(graph['rowptr'], graph['col'], libraries[0])),
            'native_compact': handles.enter_context(mixed.NativeCSR(graph['starts'], graph['neighbors'], libraries[1])),
        }
        init = {arm: state.initialization for arm,state in states.items()}
        # One full warmup and four measured sweeps. Every case sees AB and BA twice.
        for sweep in range(5):
            order = list(range(len(cases)))
            random.Random(ORDER_SEED+sweep).shuffle(order)
            for index in order:
                arms = ARMS if (index+sweep)%2 == 0 else ARMS[::-1]
                for arm in arms:
                    values = observations(states[arm], nodes[index], cases[index], legacy)
                    if sweep:
                        records[index][arm].append(values)
                if sweep:
                    records[index]['order'].append(list(arms))
    seconds = time.perf_counter()-clock
    for info in files.values():
        check(all(info[key] == value for key,value in file_metadata(Path(info['path'])).items()), 'Input files changed')
    metrics = ('call_seconds','edge_seconds','edge_drnl_seconds')
    summary = {}
    for name in metrics:
        by_arm = {arm:sum(statistics.median(row[name] for row in record[arm]) for record in records) for arm in ARMS}
        by_arm['ratio_compact_over_native64'] = by_arm['native_compact']/by_arm['native64']
        by_arm['sweep_sum_seconds'] = {arm:[sum(rec[arm][i][name] for rec in records) for i in range(4)] for arm in ARMS}
        summary[name] = by_arm
    return {
        'status':'PASS','dataset':args.dataset,'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
        'host':platform.uname()._asdict(),'affinity':sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        'kernel_and_adapter_files':{str(p):file_sha(p) for p in [*libraries, Path(mixed.__file__), Path(legacy.__file__), Path(__file__)]},
        'graph_files':files,'graph_hashes_recomputed_here':args.hash_all_inputs,'selected_rows_exactly_compared':warm_rows,
        'cohort_file_sha256':file_sha(cases_path),'archived_native_output_source_sha256':data['archived_native_outputs_sha256'],
        'warmup_sweeps':1,'measured_sweeps':4,'seed':ORDER_SEED,'ordered_sets':len(cases),'processes':1,'numerical_threads':1,
        'timing':'Warm operator in one process with two separate preinitialized native association maps. Inputs and selected rows checked before timing. Four counterbalanced interleaved sweeps. edge includes invocation, output clone/view, target removal and local CSR. edge_drnl adds labeling. Checks, freeing results, initialization and file preparation excluded. Ratios divide sums of case medians.',
        'validation':'All 128 per-sweep outputs match archived E20/E22 ordered row/column/original edge-ID hashes, canonical target-removed graph and DRNL labels, and have empty touched state after each call.',
        'initialization':init,'all_sweeps_including_checks_seconds':seconds,'summary':summary,'records':records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=PINS)
    for name in ('graph-root','native-root','legacy-adapter-dir','mixed-adapter-dir','legacy-lib','mixed-lib','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--hash-all-inputs', action='store_true', help='Read and verify whole files from both graph representations; selected rows are always fully compared.')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output path')
    report = benchmark(args)
    # Exclusive write prevents another benchmark being overwritten even on concurrent completion.
    with args.output.open('x') as output:
        json.dump(report, output, separators=(',',':'))
        output.write('\n')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
