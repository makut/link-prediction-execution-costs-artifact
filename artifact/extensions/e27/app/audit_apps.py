"""Independently verify complete matched triplets using their actual exit clocks and child reports."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

ARMS = ("reference_union_compiled", "reference_union_native_reuse", "reference_union_native_mixed")


def load(p):
    return json.loads(p.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Downloaded full run directories from one graph")
    parser.add_argument("--digests", type=Path, default=Path(__file__).resolve().parent/"packet_final/e26_input_digests.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    raw = []
    cell_keys = set()
    common_model = set()
    for root in args.runs:
        complete = load(root/"COMPLETE.json")
        include = {Path(row["report"]).parent.name for row in complete["results"]}
        candidates = {p.parent.name for p in root.glob("r*/report.json")}
        require(include == {name for name in candidates if not name.startswith("r0_")}, "Declared timed launches differ from raw jobs")
        real = not complete["fixture"]
        if real:
            qualifying = {Path(r["report"]).parent.name for r in load(root/"qualification.json")["results"]}
            require(len(qualifying)==3 and qualifying==candidates-include,"Missing or unexpected prequalification launch")
        for report in sorted(root.glob("r*/report.json")):
            directory = report.parent
            row = load(report)
            cfg = load(directory/"config.json")
            exit_record = load(directory/"exit.json")
            ds, arm = cfg["dataset_id"], cfg["arm"]
            require(cfg==row["config"] and row["status"]=="complete" and exit_record["returncode"]==0, "Incomplete child")
            require(row["launch_monotonic_ns"]==exit_record["start_ns"] and
                    row["shutdown_end_ns"]<=exit_record["returned_wait_ns"], "Clock ordering failed")
            elapsed = (exit_record["returned_wait_ns"]-exit_record["start_ns"])/1e9
            require(elapsed>0 and elapsed==exit_record["seconds"], "Exit interval mismatch")
            require(row["device"]["type"]==cfg["device"], "Device mismatch")
            workers = row["worker_receipts"]
            require(len(workers)==cfg["num_workers"]==len({w["pid"] for w in workers}) and
                    all(w["status"]=="closed" and w["arm"]==arm and
                        w["initialization_count"]==int(arm!=ARMS[0]) for w in workers), "Worker or lookup lifecycle mismatch")
            if real:
                original=load(args.digests)[ds]
                require(row["input_stream_sha256"]==original[str(row["consumed_graphs"])]
                        and row["semantic_input_prefixes"]["576"]==original["576"], "Historical stream mismatch")
            if cfg["block"] == 0:
                continue
            key=(cfg["block"],cfg["horizon"],arm)
            require(key not in cell_keys,"Duplicate measurement key")
            cell_keys.add(key)
            common_model.add(row["model"]["initial_state_sha256"])
            raw.append({"dataset":ds,"block":key[0],"horizon":key[1],"arm":key[2],"position":cfg["position"],
                        "seconds":elapsed,"checkpointed_measured_seconds":row["checkpointed_measured_seconds"],
                        "digest":row["input_stream_sha256"],"device":row["device"],"workers":cfg["num_workers"],
                        "site":cfg["environment_contract"],"report_sha256":hashlib.sha256(report.read_bytes()).hexdigest()})
    require(len(common_model)==1 and len({(r["dataset"],r["workers"],r["device"]["type"]) for r in raw})==1,
            "Different datasets, workers, device types or initial models")
    cells={}
    for horizon in sorted({r["horizon"] for r in raw}):
        selected=[r for r in raw if r["horizon"]==horizon]
        blocks=sorted({r["block"] for r in selected})
        check=[]
        for block in blocks:
            triplet=[r for r in selected if r["block"]==block]
            require(len(triplet)==3 and {r["arm"] for r in triplet}==set(ARMS) and
                    {r["position"] for r in triplet}=={1,2,3} and len({r["digest"] for r in triplet})==1
                    and len({json.dumps(r["site"],sort_keys=True) for r in triplet})==1, "Unmatched triplet")
            times={r["arm"]:r["seconds"] for r in triplet}
            check.append({"block":block,"native64_over_mixed":times[ARMS[1]]/times[ARMS[2]],
                          "compiled_over_mixed":times[ARMS[0]]/times[ARMS[2]]})
        if len(blocks)==3:
            require(all({r["position"] for r in selected if r["arm"]==a}=={1,2,3} for a in ARMS), "Order not counterbalanced")
        cells[horizon]={"within_round_ratios":check,"median_seconds_by_arm":{
            arm:statistics.median(r["seconds"] for r in selected if r["arm"]==arm) for arm in ARMS},
                        "median_native64_over_mixed":statistics.median(c["native64_over_mixed"] for c in check),
                        "median_compiled_over_mixed":statistics.median(c["compiled_over_mixed"] for c in check)}
    result={"status":"AUDITED_NEW_MATCHED_APPLICATIONS","raw":raw,"cells":cells,
            "initial_model_sha256":next(iter(common_model)), "genuine_scientific_horizons":raw[0]["dataset"]!="fixture"}
    body=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.out:
        with args.out.open("x") as f: f.write(body)
    else:
        print(body,end="")


if __name__=="__main__":
    main()
