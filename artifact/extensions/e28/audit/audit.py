"""Reconstruct the Friendster worker-count experiment from raw, per-process receipts.

Ordinary usage: python3 audit.py --output result.json. To validate a partial
collection of completed blocks pass, for example, --blocks 1. No graph is loaded.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import tarfile
import uuid


HOME_DIR = Path(__file__).resolve().parents[1]
E26_RAW = HOME_DIR.parent / 'vldb_publication_candidate_v0_5/repository/artifact/extensions/e26/recorded/friendster/block1/block_raw.tgz'
E26_SHA = 'ba8b964795abd1f79c75f0a1a47be03bd4a0dcbe538ca50251d1eafbd717c5ae'
REFERENCE_SHA = 'b2db20462d4d7d768ef43389138022e9ff9daf005a6c37c35b26c0fe1dad49a4'
MODEL_SHA = 'f88254079fe6c152b4c0153c857a63516348353d578f918622e7f6719559618e'
MIXED_SOURCE_SHA = 'e7d1434c1a71df2c3068144c9d33c2e8710dbd74f074a176db509df1b14c8eb0'
VERTICES = 65_608_366
ENTRIES = 3_612_134_270
ARMS = {'reference_union_compiled': 'compiled', 'reference_union_native_mixed': 'mixed'}
HORIZONS = {'short320': (320, [32, 256, 576]), 'long6400': (6400, [32, 256, 1280, 3456, 6656])}
THREADS = {'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'}
MIXED_BYTES = 8 * VERTICES
CLOCK_KEYS = ('launch_monotonic_ns', 'entry_monotonic_ns', 'imports_ready_ns', 'model_setup_begin_ns',
              'model_setup_end_ns', 'iterator_begin_ns', 'iterator_created_ns', 'first_batch_ready_ns',
              'steady_start_ns', 'training_end_ns', 'shutdown_begin_ns', 'shutdown_end_ns')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def subset(actual, expected, scope):
    for key, value in expected.items():
        need(key in actual and actual[key] == value, f'{scope}: {key} differs')


def describe(values):
    return {'values': values, 'min': min(values), 'median': median(values), 'max': max(values)}


def reference(path):
    need(sha(path) == E26_SHA, 'Unexpected E26 reference archive')
    by_horizon = {}
    with tarfile.open(path, 'r:gz') as bundle:
        for entry in bundle:
            if entry.isfile() and '/jobs/' in entry.name and entry.name.endswith('/report.json'):
                r = json.load(bundle.extractfile(entry))
                h = r['config']['horizon']
                model = {k:v for k,v in r['model'].items() if k != 'final_state_sha256_descriptive_only'}
                need(model['initial_state_sha256'] == MODEL_SHA, 'E26 initial model mismatch')
                locked = (model, r['semantic_input_prefixes'], r['excluded_warmup_prefix_audits'])
                need(by_horizon.setdefault(h, locked) == locked, 'E26 reference differs across arms')
    need(set(by_horizon) == set(HORIZONS), 'Incomplete E26 reference')
    return by_horizon


def consumer_reference(raw_path, reference_json):
    if reference_json is None:
        raw = reference(raw_path)
        obj = {'schema':1, 'dataset':'friendster', 'source_e26_archive_sha256':E26_SHA,
               'horizons':{h:{'model':m, 'semantic_input_prefixes':p, 'excluded_warmup_prefix_audits':a}
                           for h,(m,p,a) in raw.items()}}
    else:
        obj = read(reference_json)
    encoded = json.dumps(obj, sort_keys=True, separators=(',',':'), allow_nan=False).encode()
    need(hashlib.sha256(encoded).hexdigest() == REFERENCE_SHA, 'E26 consumer projection differs')
    return {h:(v['model'],v['semantic_input_prefixes'],v['excluded_warmup_prefix_audits'])
            for h,v in obj['horizons'].items()}


def check_workers(job, report, build):
    c = report['config']
    workers = c['num_workers']
    native = ARMS[c['arm']] == 'mixed'
    receipts = {w['worker_id']:w for w in report['worker_receipts']}
    need(len(report['worker_receipts']) == workers and set(receipts) == set(range(workers)), 'Worker subset')
    files = {f.name for f in (job/'workers').glob('worker*.json')}
    need(files == {f'worker{i}.json' for i in range(workers)}, 'Individual worker files differ')
    need(len({w['pid'] for w in receipts.values()}) == workers, 'Worker PIDs reused within application')
    initializers = []
    begin_times, end_times = [], []
    fetched = 0
    for i in range(workers):
        w = receipts[i]
        need(read(job/'workers'/f'worker{i}.json') == w, 'Individual worker record differs')
        subset(w, {'arm':c['arm'], 'initialization_count':int(native), 'worker_id':i,
                   'torch_cpu_threads':1, 'native_closed':True, 'status':'closed',
                   'thread_environment':dict.fromkeys(THREADS, '1')}, 'worker')
        need(w['pid'] > 0 and w['completed_graphs'] > 0, 'Worker PID/work count')
        fetched += w['completed_graphs']
        for key in ('environment_start', 'environment_end'):
            subset(w[key], c['environment_contract'], 'worker host/affinity')
        times = [report['iterator_begin_ns'], w['setup_begin_ns'], w['original_graph_mmap_end_ns']]
        if native:
            b, e = w['native_state_begin_ns'], w['native_state_end_ns']
            begin_times.append(b)
            end_times.append(e)
            times.extend([b,e])
            init = w['native_initialization']
            subset(init, {'mode':'persistent_touched_reset', 'initialization_policy':'once per worker',
                          'owner_pid':w['pid'], 'nodes':VERTICES, 'stored_entries':ENTRIES,
                          'persistent_assoc_bytes_per_worker':MIXED_BYTES, 'assoc_bytes_during_each_call':MIXED_BYTES,
                          'version':'mixed_csr_persistent_assoc_v1', 'library':c['native_library'],
                          'library_sha256':build['library_sha256']}, 'native lookup')
            subset(w['native_arrays'], {'rowptr_bytes':8*VERTICES, 'col_bytes':4*ENTRIES, 'readonly':True}, 'mixed CSR')
            native_s, adapter_s = init['initialization_seconds'], (e-b)/1e9
            need(0 < native_s <= adapter_s + 1e-6, 'Native setup interval exceeds adapter time')
            initializers.append({'worker':i, 'native_s':native_s, 'adapter_s':adapter_s})
        else:
            need('native_initialization' not in w and 'native_arrays' not in w, 'Compiled worker unexpectedly initialized lookup')
            signatures = w['compiled_induction_signatures_at_close']
            need(any(signatures.get(k) for k in ('_build_induced_edges_neighbor_scan','_build_induced_edges_pairwise')),
                 'Compiled worker missing actual induction signature')
        times.extend([w['setup_end_ns'], w['first_query_begin_ns'], w['first_query_end_ns'],
                      w['close_begin_ns'], w['close_end_ns'], w['observed_ns'], report['shutdown_end_ns']])
        need(times == sorted(times), 'Worker lifecycle unordered')
    extra = fetched - report['consumed_graphs']
    need(fetched == report['completed_extractions_including_unconsumed_prefetch'], 'Worker graph sum mismatch')
    need(0 <= extra <= workers*c['prefetch_factor']*c['batch_size'], 'Extra extracted graphs exceed configured prefetch window')
    initialization = None
    if native:
        initialization = {'by_worker':initializers, 'allocation_call_s':describe([i['native_s'] for i in initializers]),
                          'adapter_constructor_s':describe([i['adapter_s'] for i in initializers]),
                          'earliest_begin_to_latest_end_s':(max(end_times)-min(begin_times))/1e9}
    return fetched, extra, initialization


def raw_job(job, cfg_expected, host, build, references):
    c = read(job/'config.json')
    r = read(job/'report.json')
    exit_row = read(job/'exit.json')
    horizon = cfg_expected['horizon']
    count, checkpoints = HORIZONS[horizon]
    total = count+256
    model, prefixes, warm_audits = references[horizon]
    subset(c, dict(cfg_expected, dataset_id='friendster', fixture=False, vertices=VERTICES, edges=ENTRIES,
                   device='cuda', hops=2, cap=200, seed=20261124, batch_size=32, torch_threads=1,
                   prefetch_factor=1, warmup_pairs=256, steps=count//32, checkpoints=checkpoints,
                   require_e26_model=True, environment_contract=host, semantic_input_prefixes=sorted(map(int,prefixes)),
                   oversample=1.5, auto_ratio=1.0, max_neighbors=20000000, file_endian='little', audit_pairs=32,
                   stock_index_dtype='auto', gpu_memory_budget_gib=24.0), 'config')
    subset(r, dict(config=c, status='complete', consumed_graphs=total, measured_graphs=count,
                   input_stream_sha256=prefixes[str(total)], semantic_input_prefixes=prefixes,
                   excluded_warmup_prefix_audits=warm_audits, native_reuse=None, native_promotion=None), 'report')
    subset(r['model'], model, 'model')
    need(r['device']['type'] == 'cuda' and 'H100' in r['device']['name'], 'Missing H100')
    for k in ('environment_start','environment_end'):
        subset(r[k], host, 'application host/affinity')
    start, end = exit_row['start_ns'], exit_row['returned_wait_ns']
    clock = [r[k] for k in CLOCK_KEYS] + [end]
    need(clock[0] == start and start > 0 and end > start and clock == sorted(clock), 'Application clock ordering')
    wall, window = (end-start)/1e9, (r['training_end_ns']-r['steady_start_ns'])/1e9
    subset(exit_row, dict(returncode=0, seconds=wall), 'exit')
    subset(r, dict(checkpointed_measured_seconds=window,
                   worker_shutdown_seconds=(r['shutdown_end_ns']-r['shutdown_begin_ns'])/1e9,
                   launch_to_first_batch_ready_seconds=(r['first_batch_ready_ns']-start)/1e9,
                   iterator_to_first_batch_ready_seconds=(r['first_batch_ready_ns']-r['iterator_begin_ns'])/1e9), 'phase durations')
    need(0 < window < wall and len(r['losses']) == count//32 and all(map(math.isfinite,r['losses'])), 'Measured steps')
    need([k['total_trained_graphs'] for k in r['checkpoints']] == checkpoints, 'Training checkpoints')
    ticks = [r['first_batch_ready_ns']]
    for k in r['checkpoints']:
        t = k['total_trained_graphs']
        ticks.append(k['monotonic_ns'])
        subset(k, {'launch_to_complete_seconds':(ticks[-1]-start)/1e9, 'input_stream_sha256':prefixes[str(t)],
                   'measured_graphs':max(0,t-256)}, 'checkpoint')
        if t == 256:
            ticks.append(r['steady_start_ns'])
    need(ticks == sorted(ticks) and ticks[-1] == r['training_end_ns'], 'Measured boundary')
    fetched, extra, init = check_workers(job,r,build)
    record = {'arm':ARMS[c['arm']], 'workers':c['num_workers'], 'horizon':horizon, 'position':c['position'],
              'allocation_block':c['block'], 'start_ns':start, 'returned_wait_ns':end, 'wall_s':wall, 'window_s':window,
              'before_window_s':(r['steady_start_ns']-start)/1e9, 'after_window_s':(end-r['training_end_ns'])/1e9,
              'lookup_bytes':MIXED_BYTES*c['num_workers'] if init else 0,
              'native_initialization':init, 'consumed':total, 'measured':count, 'completed_extractions':fetched,
              'unconsumed_prefetch':extra, 'digest':prefixes[str(total)], 'initial_model':model['initial_state_sha256'],
              'gpu':r['device']['name'], 'raw_report_sha256':sha(job/'report.json'), 'raw_exit_sha256':sha(job/'exit.json')}
    producer = dict(arm=c['arm'], block=c['block'], horizon=horizon, position=c['position'], seconds=wall,
                    measured_window_s=window, consumed=total, digest=prefixes[str(total)], prefixes=prefixes,
                    initial_model=model['initial_state_sha256'], device=r['device'], num_workers=c['num_workers'],
                    report=job.name+'/report.json')
    return record, producer


def check_plan(plan, block):
    # Independent order specification; cells denote worker count and implementation.
    orders = [
        ((1,'compiled'), (8,'compiled'), (8,'mixed'), (1,'mixed')),
        ((8,'compiled'), (1,'mixed'), (1,'compiled'), (8,'mixed')),
        ((1,'mixed'), (8,'mixed'), (8,'compiled'), (1,'compiled')),
        ((8,'mixed'), (1,'compiled'), (1,'mixed'), (8,'compiled')),
    ]
    hs = ('long6400','short320') if block == 2 else ('short320','long6400')
    phases = [('qualification','short320',orders[block])]
    phases += [('timed',h,orders[block-1] if h=='short320' else orders[block-1][::-1]) for h in hs]
    expected = []
    for stage, horizon, cells in phases:
        for i,(w,arm) in enumerate(cells,1):
            job = f'{"q" if stage == "qualification" else "t"}_{horizon}_w{w}_{arm}'
            raw_arm = next(a for a,n in ARMS.items() if n == arm)
            expected.append(dict(job=job, stage=stage, horizon=horizon, workers=w, arm=raw_arm, position=i, index=len(expected)+1))
    need(plan == expected, f'Block {block} realized plan differs from specified crossover')


def audit_block(directory, block, allocation, plan, source, references):
    actual_plan = read(directory/'plan.json')
    need(actual_plan == plan, 'Realized plan differs from frozen plan')
    check_plan(plan, block)
    plan_sha = sha(directory/'plan.json')
    need(plan_sha == source['per_block_plan_sha256'][str(block)], 'Realized plan bytes differ from frozen plan')
    subset(read(directory/'planned_source.json'), dict(block=block, plan_sha256=plan_sha, runner_sha256=source['runner_sha256'],
                                                      packet_manifest_sha256=source['packet_manifest_sha256']), 'planned source')
    graph_files = {
        'edge_ends.bin':{'bytes':4*ENTRIES+8, 'sha256':'0f74897efa3172252a8371bb0d2c8e0129602475ebb84a863ec1210f9c5e5973'},
        'edge_starts.bin':{'bytes':8*VERTICES, 'sha256':'b6ebf026fa54498f241af834b96b5496b2a1bcbf8be3edea2f4b3a1cf0a674e9'},
        'num_nodes.txt':{'bytes':9, 'sha256':'8551541f6f2ef955481af83ef5e6f92c5f206c968d5d9db6a4437efecf767753'},
    }
    terminal_hashes = {str(n+256):references[h][1][str(n+256)] for h,(n,_) in HORIZONS.items()}
    subset(read(directory/'input_identity.json'), dict(graph_files=graph_files,
           workload_sha256='340e61cdd1eb8d329d52be164f919480e6a41feb4c620852df0393c2e9a192f0',
           typed_input_digests=terminal_hashes, model_sha256=MODEL_SHA, packet_manifest_sha256=source['packet_manifest_sha256'],
           runner_sha256=source['runner_sha256']), 'input identity')
    platform = read(directory/'platform.json')
    subset(platform, dict(block=block, pss_sampler=False, threads=dict.fromkeys(THREADS,'1')), 'platform')
    need(platform['host']['hostname'] == allocation['name'], 'Hostname differs from external allocation')
    need(len(platform['gpu']) == 1 and 'H100' in platform['gpu'][0], 'Expected exactly one visible H100')
    gpu_fields = [k.strip() for k in platform['gpu'][0].split(',')]
    external_fields = [k.strip() for k in allocation['gpu'].split(',')]
    need(len(external_fields) >= 3 and gpu_fields[:3] == external_fields[:3], 'GPU identity differs from external receipt')
    terminal = read(directory/'COMPLETE.json')
    subset(terminal, dict(block=block,status='PASS',platform=platform,plan=plan), 'terminal')
    need(len(terminal['results']) == 8 and len(terminal['qualifications']) == 4, 'Terminal measurement grid')
    expected_names = {spec['job'] for spec in plan}
    found_names = {p.name for p in directory.iterdir() if p.is_dir() and (p.name.startswith('q_') or p.name.startswith('t_'))}
    need(found_names == expected_names, 'Missing or unaccounted application folder')
    build = read(directory/'build/build_receipt_mixed.json')
    subset(build, dict(source_sha256=MIXED_SOURCE_SHA), 'native source')
    need(len(bytes.fromhex(build['library_sha256'])) == 32, 'Native library SHA')
    data = []
    for spec, observed in zip(plan,terminal['qualifications']+terminal['results']):
        d = directory/spec['job']
        expected = dict(arm=spec['arm'], block=block, num_workers=spec['workers'], horizon=spec['horizon'],
                        position=spec['position'], e28_stage=spec['stage'], e28_job_index=spec['index'])
        try:
            r, summary = raw_job(d, expected, platform['host'], build, references)
            subset(observed, dict(summary, job=spec['job'], stage=spec['stage'], index=spec['index']), 'block row')
            child = read(d/'report.json')
            first_ready = (child['first_batch_ready_ns']-r['start_ns'])/1e9
            first_trained = (child['checkpoints'][0]['monotonic_ns']-r['start_ns'])/1e9
            subset(observed['phases'], dict(launch_to_first_batch_ready_s=first_ready, launch_to_first_trained_batch_s=first_trained,
                   launch_to_steady_start_s=r['before_window_s'], measured_window_s=r['window_s'],
                   measured_end_to_returned_wait_s=r['after_window_s'], launch_to_returned_wait_s=r['wall_s']), 'phase summary')
            r.update(stage=spec['stage'],job_index=spec['index'],first_ready_s=first_ready,first_trained_s=first_trained)
        except (ValueError, KeyError, OSError) as exc:
            raise ValueError(f'Block {block} {spec["job"]}: {exc}') from exc
        data.append(r)
    need(all(a['returned_wait_ns'] <= b['start_ns'] for a,b in zip(data,data[1:])), 'Overlapping application lifetimes')
    return data


def summarize(rows, blocks):
    key = {(r['allocation_block'], r['horizon'], r['workers'], r['arm']):r for r in rows}
    need(len(key) == len(rows) == len(blocks)*8, 'Duplicated measured cell')
    output = {}
    order = {}
    for horizon in HORIZONS:
        cells = {}
        order[horizon] = {}
        for w in (1,8):
            values = {a:[key[(b,horizon,w,a)] for b in blocks] for a in ARMS.values()}
            cells[f'w{w}'] = {}
            for a,v in values.items():
                cells[f'w{w}'][a] = {k:describe([r[k] for r in v]) for k in ('wall_s','window_s','before_window_s','after_window_s',
                                                                                'first_ready_s','first_trained_s','unconsumed_prefetch')}
                cells[f'w{w}'][a]['positions'] = [r['position'] for r in v]
            comps = values['compiled']
            mixes = values['mixed']
            order[horizon][f'w{w}_first_in_pair'] = dict(Counter(
                'compiled' if c['position'] < m['position'] else 'mixed' for c,m in zip(comps,mixes)))
            cells[f'w{w}']['compiled_over_mixed'] = {
                k:describe([c[k]/m[k] for c,m in zip(comps,mixes)]) for k in ('wall_s','window_s')
            }
        cells['w8_over_w1'] = {
            a:{k:describe([key[(b,horizon,8,a)][k]/key[(b,horizon,1,a)][k] for b in blocks]) for k in ('wall_s','window_s')}
            for a in ARMS.values()
        }
        cells['interaction_ratio'] = {
            k:describe([v8/v1 for v8,v1 in zip(cells['w8']['compiled_over_mixed'][k]['values'],
                                               cells['w1']['compiled_over_mixed'][k]['values'])])
            for k in ('wall_s','window_s')
        }
        output[horizon] = cells
    return output, order


def run(args):
    blocks = sorted(args.blocks)
    need(len(set(blocks)) == len(blocks) and set(blocks) <= {1,2,3}, 'Invalid blocks')
    references = consumer_reference(args.e26_raw, args.reference_json)
    src = read(args.runner/'SOURCE_READY.json')
    subset(src, dict(packet_manifest_sha256='4d22203195b3c70f23086ad449722ca3b56d848a7f233f52af0a4c3176f26750',
                     runner_sha256=sha(args.runner/'run_block.py'),
                     prospective_combined_plan_sha256=sha(args.runner/'FROZEN_PLAN.json')), 'frozen source')
    plans = read(args.runner/'FROZEN_PLAN.json')
    allocations = {}
    primary, excluded = [], []
    for b in blocks:
        allocation = read(args.allocations/f'allocation_{b}.json')
        uuid.UUID(allocation['uid'])
        need(all(allocation.get(k) for k in ('node','images','start','name','gpu')), 'Incomplete external receipt')
        if 'allocation' in allocation:
            need(allocation['allocation'] == b, 'Allocation index differs')
        allocations[b] = allocation
        rows = audit_block(args.results/f'block{b}', b, allocation, plans[str(b)], src, references)
        primary.extend(r for r in rows if r['stage'] == 'timed')
        excluded.extend(r for r in rows if r['stage'] == 'qualification')
    need(len({a['uid'] for a in allocations.values()}) == len(blocks), 'Allocation UID repeated')
    cells, order = summarize(primary,blocks)
    placement = {}
    for field in ('node','gpu'):
        aliases = {}
        ids = []
        for b in blocks:
            ident = allocations[b][field]
            if field == 'gpu':
                ident = ident.split(',')[1].strip()
            ids.append(aliases.setdefault(ident, len(aliases)+1))
        placement[field+'_identity_by_block'] = ids
        placement[field+'_distinct_count'] = len(aliases)
    return dict(status='PASS_COMPLETE_24' if len(blocks)==3 else 'PASS_PARTIAL_BLOCKS', blocks=blocks,
                primary_count=len(primary), excluded_qualification_count=len(excluded), placement=placement,
                source=src, e26_reference_archive_sha256=E26_SHA, e26_reference_projection_sha256=REFERENCE_SHA,
                initial_model_sha256=MODEL_SHA,
                dataset='friendster', nodes=VERTICES, stored_entries=ENTRIES,
                private_lookup_bytes_by_mixed_worker_count={'1':MIXED_BYTES,'8':8*MIXED_BYTES},
                primary=primary, excluded_qualifications=excluded, cells=cells, order=order,
                aggregation='Paired per allocation. All ratios divide elapsed times. C/M > 1 favors mixed. W8/W1 < 1 favors eight workers. Interaction = (C/M at W8)/(C/M at W1). Descriptive medians and ranges only.',
                limits='Per-worker native allocator and adapter durations overlap across processes; their span is elapsed from first adapter start to last finish. Logical lookup bytes are not measured RSS/PSS. Worker count changes lookups, prefetch concurrency and effective CPU parallelism. Three blocks leave residual order imbalance; positions are recorded. Independent monotonic epochs are never subtracted.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=HOME_DIR/'results')
    p.add_argument('--allocations',type=Path,default=HOME_DIR/'ops')
    p.add_argument('--runner',type=Path,default=HOME_DIR/'runner')
    ref = p.add_mutually_exclusive_group()
    ref.add_argument('--e26-raw',type=Path,default=E26_RAW)
    ref.add_argument('--reference-json',type=Path,help='Hash-pinned, path-free projection of the E26 consumer inputs')
    p.add_argument('--blocks',nargs='+',type=int,choices=(1,2,3),default=[1,2,3])
    p.add_argument('--out','--output',dest='output',required=True,type=Path)
    a = p.parse_args()
    result = run(a)
    with a.output.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write('\n')
    print(result['status'], result['primary_count'], 'measured,', result['excluded_qualification_count'], 'qualification')
