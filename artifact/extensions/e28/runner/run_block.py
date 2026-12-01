"""One paired Friendster allocation comparing compiled and mixed-native with W1 and W8."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


PACKET_SHA = "4d22203195b3c70f23086ad449722ca3b56d848a7f233f52af0a4c3176f26750"
COMPILED = "reference_union_compiled"
MIXED = "reference_union_native_mixed"
TREATMENTS = ((1, COMPILED), (8, COMPILED), (1, MIXED), (8, MIXED))
WILLIAMS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def plan(block):
    schedule = []
    order = WILLIAMS[block - 1]
    horizons = ("long6400", "short320") if block == 2 else ("short320", "long6400")
    phases = [("qualification", "short320", WILLIAMS[block])]
    phases.extend(("timed", h, order if h == "short320" else order[::-1]) for h in horizons)
    for stage, horizon, treatments in phases:
        for pos, treatment in enumerate(treatments, 1):
            w, arm = TREATMENTS[treatment]
            short_arm = "compiled" if arm == COMPILED else "mixed"
            name = f"{'q' if stage == 'qualification' else 't'}_{horizon}_w{w}_{short_arm}"
            schedule.append(dict(job=name, stage=stage, horizon=horizon, workers=w, arm=arm,
                                 position=pos, index=len(schedule)+1))
    return schedule


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def configuration(spec, block, graph, binding, out, library, site, horizons):
    h = spec["horizon"]
    job = out / spec["job"]
    # This parent is a regular file. Accidental reads/writes below it necessarily fail.
    blocked = out/"native64_unavailable"/"unused"
    return dict(dataset_id="friendster", horizon=h, block=block, position=spec["position"],
                e28_stage=spec["stage"], e28_job_index=spec["index"], fixture=False,
                graph_path=str(graph), file_endian="little", pairs_path=binding["workload_path"],
                seed=20261124, hops=2, cap=200, oversample=1.5, auto_ratio=1.0, max_neighbors=20000000,
                warmup_pairs=256, steps=horizons[h]["steps"], prefetch_factor=1, audit_pairs=32,
                device="cuda", torch_threads=1, gpu_memory_budget_gib=24.0, stock_index_dtype="auto",
                batch_size=32, num_workers=spec["workers"], arm=spec["arm"], out=str(job),
                worker_receipts=str(job/"workers"), native_root=str(blocked), native_library=str(library),
                environment_contract=site, checkpoints=horizons[h]["checkpoints"],
                semantic_input_prefixes=sorted(set(horizons[h]["checkpoints"]) | {576}), require_e26_model=True,
                vertices=binding["graph"]["num_nodes"], edges=binding["graph"]["stored_entries"])


def phase_times(report, exit_record):
    launch = exit_record["start_ns"]
    first = report["first_batch_ready_ns"]
    trained = report["checkpoints"][0]["monotonic_ns"]
    steady = report["steady_start_ns"]
    end = report["training_end_ns"]
    returned = exit_record["returned_wait_ns"]
    check(launch == report["launch_monotonic_ns"] and launch < first < trained < steady < end < returned,
          "Invalid launch, first-batch, warmup, measured or returned-wait timestamp")
    return dict(launch_to_first_batch_ready_s=(first-launch)/1e9,
                launch_to_first_trained_batch_s=(trained-launch)/1e9,
                launch_to_steady_start_s=(steady-launch)/1e9, measured_window_s=(end-steady)/1e9,
                measured_end_to_returned_wait_s=(returned-end)/1e9, launch_to_returned_wait_s=(returned-launch)/1e9)


def run(a):
    packet, graph, out = (p.resolve() for p in (a.packet, a.graph_root, a.out))
    check(not out.is_relative_to(packet) and not out.is_relative_to(graph), "Use a fresh separate output directory")
    check(sha(packet/"SOURCE_MANIFEST.json") == PACKET_SHA, "Expected frozen E27 packet_final source manifest")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(packet))
    from bindings import binding
    from common import HORIZONS, MODEL_SHA, pin, read, save, verify_sources
    from portable_environment import current
    from run_apps import THREADS, launch

    verify_sources()
    out.mkdir(parents=True, exist_ok=False)
    schedule = plan(a.block)
    save(out/"plan.json", schedule)
    save(out/"planned_source.json", dict(block=a.block, plan_sha256=sha(out/"plan.json"),
                                         runner_sha256=sha(Path(__file__)), packet_manifest_sha256=PACKET_SHA))
    (out/"native64_unavailable").write_text("No int64 staging in this comparison.\n")
    cache = out/"numba_cache"
    cache.mkdir()
    os.environ.update({k: "1" for k in THREADS}, PYTHONDONTWRITEBYTECODE="1", NUMBA_CACHE_DIR=str(cache))
    env = dict(os.environ)
    b = binding("friendster")
    print("Checking compact graph files", flush=True)
    ids = {name: pin(graph/name) for name in b["graph"]["files"]}
    check(ids == b["graph"]["files"], "Compact graph identity differs from E27")
    historical = read(packet/"e26_input_digests.json")["friendster"]
    save(out/"input_identity.json", dict(graph_files=ids, workload_sha256=b["workload_sha256"],
                                        typed_input_digests=historical, model_sha256=MODEL_SHA,
                                        packet_manifest_sha256=PACKET_SHA, runner_sha256=sha(Path(__file__))))
    build = out/"build"
    subprocess.run([sys.executable, "-B", str(packet/"native_core/build_mixed.py"), "--output-dir", str(build)],
                   env=env, check=True)
    receipt = read(build/"build_receipt_mixed.json")
    library = Path(receipt["library"])
    check(sha(library) == receipt["library_sha256"], "Unexpected mixed operator binary")
    site = current()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version",
                                   "--format=csv,noheader"], text=True, timeout=30).splitlines()
    cgroup = Path("/sys/fs/cgroup")
    system = dict(host=site, block=a.block, gpu=gpu, platform=platform.platform(), python=sys.version,
                  versions={k: importlib.metadata.version(k) for k in ("torch","torch-geometric","numpy","scipy","numba")},
                  cgroup_v2={k: (cgroup/k).read_text().strip() for k in ("cpu.max","memory.max","cpuset.cpus.effective")
                             if (cgroup/k).is_file()}, numba_cache="new shared directory per allocation; four short qualifications before timed jobs",
                  threads={k: env[k] for k in THREADS}, pss_sampler=False)
    save(out/"platform.json", system)
    results, qualifications, baselines = [], [], {}
    for spec in schedule:
        job = out/spec["job"]
        cfg = configuration(spec, a.block, graph, b, out, library, site, HORIZONS)
        print("Starting", spec["job"], flush=True)
        row = launch(cfg, job, env, a.application_timeout)
        report, exit_record = read(job/"report.json"), read(job/"exit.json")
        phases = phase_times(report, exit_record)
        total = HORIZONS[spec["horizon"]]["consumed_graphs"]
        check(row["consumed"] == total and row["digest"] == historical[str(total)]
              and row["prefixes"]["576"] == historical["576"] and row["initial_model"] == MODEL_SHA,
              "Consumed graph stream or initial DGCNN differs from E26")
        check(row["device"]["type"] == "cuda" and "H100" in row["device"]["name"], "Expected NVIDIA H100")
        check(row["seconds"] == phases["launch_to_returned_wait_s"] and row["measured_window_s"] == phases["measured_window_s"],
              "Inconsistent paired clock accounting")
        check(report["native_reuse"] is None and report["native_promotion"] is None, "Unexpected wide adjacency")
        key = spec["horizon"]
        check(baselines.setdefault(key, row["prefixes"]) == row["prefixes"], "Intermediate fingerprint mismatch")
        row.update(job=spec["job"], stage=spec["stage"], index=spec["index"], phases=phases)
        (qualifications if spec["stage"] == "qualification" else results).append(row)
        save(out/"progress.json", dict(completed=len(qualifications)+len(results), qualifications=qualifications, results=results))
        print("Finished", spec["job"], round(row["seconds"], 3), flush=True)
    check(len(results) == 8 and len(qualifications) == 4, "Incomplete measurement block")
    save(out/"COMPLETE.json", dict(status="PASS", block=a.block, plan=schedule, results=results,
                                   qualifications=qualifications, platform=system))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print all three allocations without graph files or dependencies")
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--graph-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--block", type=int, choices=(1,2,3))
    parser.add_argument("--application-timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.plan:
        print(json.dumps({b: plan(b) for b in (1,2,3)}, indent=2))
    else:
        if not all((args.packet, args.graph_root, args.out, args.block)) or args.application_timeout <= 0:
            parser.error("provide --packet, --graph-root, --out, --block and a positive per-application timeout")
        run(args)


if __name__ == "__main__":
    main()
