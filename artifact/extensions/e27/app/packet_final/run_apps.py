"""Run same-block comparisons of three implementations on an explicit SEAL consumer."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import platform
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time

from bindings import binding
from common import HERE, HORIZONS, MODEL_SHA, pin, read, require, save, verify_sources
from portable_environment import current

ARMS = ["reference_union_compiled", "reference_union_native_reuse", "reference_union_native_mixed"]
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")


def launch(config, job, env, timeout):
    job.mkdir()
    save(job / "config.json", config)
    command = [sys.executable, "-B", "-u", str(HERE / "lifecycle_child.py"), "--config", str(job / "config.json")]
    child_env = dict(env)
    with (job / "process.log").open("xb") as log:
        began = time.monotonic_ns()
        child_env["E25_LAUNCH_MONOTONIC_NS"] = str(began)
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                env=child_env, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass
            raise
        end = time.monotonic_ns()
    wall = (end - began) / 1e9
    save(job / "exit.json", {"returncode": code, "start_ns": began, "returned_wait_ns": end, "seconds": wall})
    require(code == 0, "Application failed. See " + str(job / "process.log"))
    r = read(job / "report.json")
    require(r["launch_monotonic_ns"] == began and r["status"] == "complete", "Child clock or outcome differs")
    require(len(r["worker_receipts"]) == config["num_workers"], "Worker count differs")
    native = config["arm"] in ARMS[1:]
    require(all(x["initialization_count"] == int(native) and x["status"] == "closed" for x in r["worker_receipts"]),
            "Worker lookup lifetime or close failed")
    if native and not config["fixture"]:
        m, n = config["edges"], config["vertices"]
        expected = (8*(n+1), 8*m) if config["arm"] == ARMS[1] else (8*n, 4*m)
        for worker in r["worker_receipts"]:
            a = worker["native_arrays"]
            require(a["readonly"] and (a["rowptr_bytes"], a["col_bytes"]) == expected, "Array layout differs")
    return {"arm": config["arm"], "block": config["block"], "horizon": config["horizon"],
            "position": config["position"], "seconds": wall, "measured_window_s": r["checkpointed_measured_seconds"],
            "consumed": r["consumed_graphs"], "digest": r["input_stream_sha256"],
            "prefixes": r["semantic_input_prefixes"], "initial_model": r["model"]["initial_state_sha256"],
            "device": r["device"], "num_workers": config["num_workers"], "report": job.name+"/report.json"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["fixture", "citation2", "friendster"])
    p.add_argument("--graph-root", type=Path)
    p.add_argument("--native-root", type=Path, help="Existing raw rowptr.i8 and col.i8, verified against E26")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--workers", type=int, default=8, choices=[1,8])
    p.add_argument("--blocks", nargs="+", type=int, default=[1,2,3], choices=[1,2,3])
    p.add_argument("--horizons", nargs="+", default=["short320","long6400"], choices=list(HORIZONS))
    p.add_argument("--application-timeout", type=int, default=1200)
    a = p.parse_args()
    out = a.out.resolve()
    require(not out.is_relative_to(HERE), "Keep data, logs and caches outside the source packet")
    require(len(set(a.blocks)) == len(a.blocks) and len(set(a.horizons)) == len(a.horizons), "Repeated block/horizon")
    require(a.application_timeout > 0, "Timeout must be positive")
    verify_sources()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env.update({k:"1" for k in THREADS}, PYTHONDONTWRITEBYTECODE="1", NUMBA_CACHE_DIR=str(out/"numba_cache"))
    os.environ.update({k:env[k] for k in (*THREADS, "NUMBA_CACHE_DIR", "PYTHONDONTWRITEBYTECODE")})
    sys.dont_write_bytecode = True
    fixture = a.dataset == "fixture"
    native = a.native_root.resolve() if a.native_root else out/"prepared_i64"
    if not fixture:
        require(a.graph_root is not None, "An existing compact graph is required")
        graph = a.graph_root.resolve()
        b = binding(a.dataset)
        for name, ident in b["graph"]["files"].items():
            require(pin(graph/name) == ident, "Frozen compact graph differs: "+name)
        pairs = Path(b["workload_path"])
        expected = b["native"]
        historical = read(HERE/"e26_input_digests.json")[a.dataset]
    else:
        graph = None
        expected = None
        historical = {}
        pairs = out/"pairs.npy"
    import native_storage as storage
    if a.native_root is None:
        if expected:
            capacity = expected["col_bytes"] + expected["rowptr_bytes"] + (1<<30)
            require(shutil.disk_usage(out).free >= capacity, "Insufficient scratch for prepared representation")
        promotion = storage.promote_native({"fixture":fixture,"graph_path":str(graph),"file_endian":"little",
                                            "native_root":str(native), "native_preparation_scope":"once_before_all_jobs"})
        save(out/"staging.json", promotion)
    if expected:
        storage.verify_native_files(native, expected)
    sizes = {name:(native/name).stat().st_size for name in ("rowptr.i8","col.i8")}
    if fixture:
        from dataset import v4
        v4.prepare_manifest(pairs, {"fixture":True, "seed":20261124, "file_endian":"little"},
                            64, 64, None, "uniform")
    build = out/"build"
    for script in ("build_native_v1.py","build_mixed.py"):
        subprocess.run([sys.executable, "-B", str(HERE/"native_core"/script), "--output-dir", str(build)],
                       env=env, check=True)
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    results = []
    site = current()
    versions = {}
    for name in ("torch","torch-geometric","numpy","scipy","numba"):
        versions[name] = importlib.metadata.version(name)
    system={"host":site,"platform":platform.platform(),"python":sys.version,"versions":versions,
            "device_requested":a.device,"hashes_outside_timers":True,"pss_sampler":False,
            "numba_cache":"fresh per invocation; a short run of each arm qualifies it before timed rounds",
            "same_host_rounds":list(a.blocks),
            "cgroup_v2":{key: path.read_text().strip() for key in ("cpu.max","memory.max","cpuset.cpus.effective")
                         if (path:=Path("/sys/fs/cgroup")/key).is_file()},
            "scope":"New head-to-head, launch to returned process wait; never pool with historical area. Each round is on the current allocation."}
    save(out/"platform.json",system)
    baseline = {}
    qualification_rows = []
    for block in ([0]+a.blocks if not fixture else a.blocks):
        qualification = block == 0
        horizons = ["fixture"] if fixture else (["short320"] if qualification else
                                                (a.horizons if block % 2 else a.horizons[::-1]))
        for horizon in horizons:
            order = list(ARMS)
            random.Random("mixed-v1/"+a.dataset+"/"+horizon).shuffle(order)
            rotate = (block-1) % len(order)
            order = order[rotate:] + order[:rotate]
            warmup = 2*a.workers if fixture else 256
            batch = 2 if fixture else 32
            steps = 2 if fixture else HORIZONS[horizon]["steps"]
            total = warmup+batch*steps
            checkpoints = sorted({batch,warmup,total}) if fixture else HORIZONS[horizon]["checkpoints"]
            for position, arm in enumerate(order, 1):
                job = out/f"r{block}_{horizon}_{arm}"
                config={"dataset_id":a.dataset,"horizon":horizon,"block":block,"position":position,"fixture":fixture,
                        "graph_path":str(graph),"file_endian":"little","pairs_path":str(pairs),"seed":20261124,
                        "hops":2,"cap":3 if fixture else 200,"oversample":1.5,"auto_ratio":1.0,
                        "max_neighbors":10000 if fixture else 20000000,"warmup_pairs":warmup,"steps":steps,
                        "prefetch_factor":1,"audit_pairs":2 if fixture else 32,"device":a.device,"torch_threads":1,
                        "gpu_memory_budget_gib":24.0,"stock_index_dtype":"auto","batch_size":batch,"num_workers":a.workers,
                        "arm":arm,"out":str(job),"worker_receipts":str(job/"workers"),"native_root":str(native),
                        "native_library":str(build/(("native_assoc_mixed" if arm==ARMS[2] else "native_assoc_v1")+suffix)),
                        "verified_native_sizes":sizes,"environment_contract":site,"checkpoints":checkpoints,
                        "semantic_input_prefixes":checkpoints if fixture else sorted(set(checkpoints+[576])),
                        "require_e26_model":not fixture and a.device=="cuda",
                        "vertices":None if fixture else expected["nodes"], "edges":None if fixture else expected["stored_entries"]}
                print("Starting", job.name, flush=True)
                row = launch(config, job, env, a.application_timeout)
                require(row["consumed"] == total, "Wrong number of consumed graphs")
                if historical:
                    require(row["prefixes"]["576"] == historical["576"] and row["digest"] == historical[str(total)],
                            "Input stream disagrees with the released E26 workload")
                identity = (row["digest"],row["prefixes"],row["initial_model"])
                require(baseline.setdefault(horizon,identity) == identity, "Paired input stream/model mismatch")
                if qualification:
                    qualification_rows.append(row)
                    save(out/"qualification.json", {"excluded_from_timed_rounds":True,"results":qualification_rows})
                    print("Qualified", job.name, round(row["seconds"],3), row["digest"][:12], flush=True)
                    continue
                results.append(row)
                save(out/"progress.json",{"completed":len(results),"results":results})
                print(job.name,round(row["seconds"],3),row["digest"][:12],flush=True)
    stats = {}
    for horizon in dict.fromkeys(row["horizon"] for row in results):
        stats[horizon] = {}
        for comparator in ARMS[:2]:
            ratios = []
            for block in a.blocks:
                pair = {r["arm"]:r["seconds"] for r in results if (r["block"],r["horizon"]) == (block,horizon)}
                ratios.append(pair[comparator]/pair[ARMS[2]])
            stats[horizon][comparator+"_over_mixed"] = {"paired_ratios":ratios,"median":statistics.median(ratios)}
    save(out/"COMPLETE.json",{"results":results,"summary":stats,"fixture":fixture,"input_identity_verified":True,
                              "e26_historical_typed_stream_verified":not fixture,"platform":system,
                              "e26_initial_model_verified":all(r["initial_model"]==MODEL_SHA for r in results)})


if __name__ == "__main__":
    main()
