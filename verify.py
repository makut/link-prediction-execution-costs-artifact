#!/usr/bin/env python3
"""Verify the recorded E22--E28 evidence with Python's standard library.

Run ``python3 -B verify.py`` for every recorded check, or ``--only E24 E28``.
This command does not download full graphs, import ML packages or run new
experiments. E24 reconstructs its small historical E20 archive from assets.py.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "artifact"
EXPERIMENTS = tuple(f"E{i}" for i in range(22, 29))
SCRIPT_PINS = {
    "E22": (
        "verify_e22.py",
        "16bddd2f13d3d3963478f015c71f264030e00be995a69a1bc45dbe680c9381d1",
    ),
    "E23": (
        "verify_e23.py",
        "5b87d392dbe91349b5114021e26bfac4cb2b5b5f4f1b25f1d350f1dc3a684556",
    ),
    "E24": (
        "publicanalyze_cost_regimes.py",
        "17d52e7e79dd5474571f0e4d11acef0bd8cccb2cc0410ebf2f8d20bf07274125",
    ),
    "E25": (
        "verify_recorded_v6.py",
        "655f6db01b91b05c8507c9215646c72abac44e6ec598d79da86b131218895928",
    ),
    "E26": (
        "offline_verify_closure.py",
        "a0f50ef78f3cfec644a81a953bbb741370dadbe95dd08792bab4930c64bd1d11",
    ),
    "E27": (
        "verify_extension.py",
        "dafffa7d1466b41aee97b0fe7bd9309c1b1ca131eb84c8dff243aa65ad46b764",
    ),
    "E28": (
        "verify_extension.py",
        "cc41b2dc4cd674a48700f531b79860da306857ece4a9362c3d20cdaa9ab82e6a",
    ),
}
E20_NAME = "lpp_public_friendster_cpu_matched_v2_raw.tgz"
E20_PIN = {
    "bytes": 2121570,
    "sha256": "546cad6f6b14c9f56844dc3414804e97f0dd303028532910dd74bee9d10f9374",
}
E24_DERIVED_SHA = "b1b11f37c34ed138058ff9a8f6903a8882e7e23d79c96b0991c72a9e1f888087"
E26_INDEX_SHA = "9218f6fcee5cf59c1c5a492c2d7d655a4e6fc35b315916bb451929b32c0ec903"
E27_MANIFEST_SHA = "032bdbfee948641c6c9f9ff40f3672b6bc681cfb4dae5867bffa668b99f92130"
E28_MANIFEST_SHA = "6eb0285cb036f5e6edb58cfe2c6ed6a3722468d6027bbb619cc99f3da6d17bf1"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def identity(path):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), f"Missing regular file: {path}")
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            size += len(data)
            h.update(data)
    return {"bytes": size, "sha256": h.hexdigest()}


def read(path):
    need(Path(path).stat().st_size <= 32 * (1 << 20), "Oversized verification report")
    return json.loads(Path(path).read_bytes())


def run(command, work, name):
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSAFEPATH"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    stdout, stderr = work / (name + ".stdout"), work / (name + ".stderr")
    with stdout.open("xb") as out, stderr.open("xb") as err:
        completed = subprocess.run(
            [sys.executable, "-B", "-S", *map(str, command)],
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            timeout=900,
        )
    if completed.returncode:
        details = (
            stderr.read_text(errors="replace")[-5000:]
            or stdout.read_text(errors="replace")[-5000:]
        )
        raise ValueError(f"{name} exited {completed.returncode}: {details.strip()}")
    return stdout


def check_e22(ext, script, work):
    report = work / "E22.json"
    run([script, "--output", report], work, "E22")
    obj = read(report)
    need(
        obj["status"] == "PASS" and obj["cohort_cases"] == 128,
        "E22 recorded cohort did not pass",
    )
    need(
        obj["fresh_Linux_execution_performed_by_verifier"] is False,
        "Unexpected E22 fresh execution",
    )
    return {"status": obj["status"], "matched_cases": 128, "datasets": ["citation2"]}


def check_e23(ext, script, work):
    report = work / "E23.json"
    run(
        [
            script,
            "--archive",
            ext / "recorded/pipeline_repeats_e23_20261126_final_v1.tgz",
            "--archive-sha256",
            "41def9a2735829c741fc9ddc490bda56dcd0780bf37cd9759bd0104e42f05073",
            "--outer-source-sha256",
            "e8df35bb6ebacf5bc9c9f5b4ea4c2337e6fabb93b5e10fb3c2818c03eb025f5e",
            "--outer-complete",
            ext / "recorded/outer_COMPLETE.json",
            "--archive-pointer",
            ext / "recorded/archive_pointer.json",
            "--output",
            report,
        ],
        work,
        "E23",
    )
    obj = read(report)
    need(
        obj["status"] == "PASS"
        and obj["timing_jobs"] == 36
        and obj["final_outer_completion_and_YT_persistence_checked"] is True,
        "Complete recorded E23 did not pass",
    )
    return {
        "status": obj["status"],
        "timed_applications": 36,
        "datasets": ["friendster", "citation2"],
        "recorded_outer_and_persistence_receipts_checked": True,
    }


def check_e24(ext, script, work):
    # Import only for this experiment; every other check works independently.
    from assets import materialize

    dest = work / "E24-assets"
    dest.mkdir()
    archive = Path(materialize(E20_NAME, dest)).resolve()
    need(
        archive.is_relative_to(dest.resolve()),
        "E24 asset must be materialized in its requested destination",
    )
    need(
        identity(archive) == E20_PIN,
        "Materialized E20 archive differs from the historical whole-file pin",
    )
    report = work / "E24.json"
    run(
        [
            script,
            "--friendster-archive",
            archive,
            "--citation2-archive",
            ARTIFACT / "extensions/e22/recorded/citation2_cpu_matched_v1_20261126.tgz",
            "--output",
            report,
        ],
        work,
        "E24",
    )
    archived = ext / "recorded/derived_cost_regimes.json"
    need(
        identity(archived)["sha256"] == E24_DERIVED_SHA,
        "Published E24 derived result differs",
    )
    obj = read(report)
    need(
        obj["status"] == "DERIVED_FROM_EXISTING_ACTUAL_RAW_TIMINGS"
        and obj["new_experiments"] == 0
        and len(obj["datasets"]) == 2
        and all(d["matched_cases"] == 128 for d in obj["datasets"]),
        "E24 must be a two-cohort recorded reanalysis",
    )
    # The packaged result predates two provenance-only additions to this script:
    # its source identity and the explicit whole E22 archive pin. Check both
    # differences precisely, then require every other field to match exactly.
    recorded = read(archived)
    need(
        recorded.pop("script_identity")
        == {
            "bytes": 13371,
            "sha256": "8ee0c52d8214fd969999f768edc652fe099b2eefd0073df31f241c71dad3d855",
        },
        "Unexpected historical E24 script identity",
    )
    need(
        obj.pop("script_identity") == identity(script),
        "Unexpected current E24 script identity",
    )
    need(
        "archive" not in recorded["datasets"][1]["sources"],
        "Historical E24 source metadata changed",
    )
    need(
        obj["datasets"][1]["sources"].pop("archive")
        == {
            "bytes": 570654,
            "sha256": "363e25fe48e11792e53b00f37eef567c9da7f766cb1af7175c89fe69f973a61f",
        },
        "Unexpected E24 Citation2 archive provenance",
    )
    need(
        obj == recorded,
        "Recomputed E24 scientific values differ from the published data",
    )
    return {
        "status": "PASS_EXACT_SCIENTIFIC_REANALYSIS",
        "matched_cases_per_dataset": 128,
        "datasets": ["friendster", "citation2"],
        "materialized_e20_archive": E20_PIN,
        "recorded_derived_sha256": E24_DERIVED_SHA,
        "recomputed_derived_sha256": identity(report)["sha256"],
        "comparison": "All fields match exactly after explicitly validating only the historical/current script identity and the newly explicit Citation2 whole-archive pin.",
    }


def check_e25(ext, script, work):
    out = work / "E25"
    run([script, "--artifact", ARTIFACT, "--out", out], work, "E25")
    obj = read(out / "VERIFICATION_RECEIPT.json")
    need(
        obj["status"] == "PASS_RECORDED_E25_V6_OFFLINE_ROUNDTRIP"
        and obj["jobs"] == 24
        and obj["blocks"] == 3
        and obj["all_audits_byte_identical"] is True,
        "Complete recorded E25 did not pass",
    )
    return {
        "status": obj["status"],
        "timed_applications": 24,
        "datasets": ["friendster"],
    }


def check_e26(ext, script, work):
    out = work / "E26"
    run(
        [
            script,
            "--index",
            ext / "evidence_index.json",
            "--index-sha256",
            E26_INDEX_SHA,
            "--out",
            out,
        ],
        work,
        "E26",
    )
    obj = read(out / "OFFLINE_VERIFIED.json")
    need(
        obj["status"] == "PASS_COMPLETE_36_APPLICATIONS"
        and obj["all_eight_byte_identical_to_recorded"] is True,
        "Complete recorded E26 did not pass",
    )
    return {
        "status": obj["status"],
        "timed_applications": 36,
        "byte_identical_replays": 8,
        "datasets": ["friendster", "citation2"],
    }


def check_e27(ext, script, work):
    need(
        identity(ext / "MANIFEST.json")["sha256"] == E27_MANIFEST_SHA,
        "E27 manifest differs from the published pin",
    )
    obj = read(run([script], work, "E27"))
    need(
        obj["status"] == "PASS"
        and obj["cpu_cases_per_dataset"] == 128
        and obj["timed_applications"] == 36
        and obj["excluded_qualification_applications"] == 18,
        "Complete recorded E27 did not pass",
    )
    return {
        "status": obj["status"],
        "timed_applications": 36,
        "excluded_qualification_applications": 18,
        "cpu_cases_per_dataset": 128,
        "datasets": ["friendster", "citation2"],
    }


def check_e28(ext, script, work):
    obj = read(run([script, "--manifest-sha256", E28_MANIFEST_SHA], work, "E28"))
    need(
        obj
        == {"status": "PASS_COMPLETE_24", "primary": 24, "excluded_qualifications": 12},
        "Complete recorded E28 did not pass",
    )
    return {
        "status": obj["status"],
        "timed_applications": 24,
        "excluded_qualification_applications": 12,
        "datasets": ["friendster"],
    }


CHECKS = {
    "E22": check_e22,
    "E23": check_e23,
    "E24": check_e24,
    "E25": check_e25,
    "E26": check_e26,
    "E27": check_e27,
    "E28": check_e28,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="+",
        type=str.upper,
        choices=EXPERIMENTS,
        help="Run selected recorded checks",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Parent for a small temporary working directory; default: system temporary directory",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="Keep temporary reports and logs for inspection",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write a new JSON receipt; existing files are not overwritten",
    )
    args = parser.parse_args(argv)
    need(
        sys.version_info >= (3, 10),
        "Python 3.10 or newer is required; no additional packages are needed",
    )
    selected = list(EXPERIMENTS if args.only is None else dict.fromkeys(args.only))
    if args.output:
        need(
            not args.output.exists() and not args.output.is_symlink(),
            "Use a new --output receipt path",
        )
        need(args.output.parent.is_dir(), "The --output parent directory must exist")
    parent = (args.work_dir or Path(tempfile.gettempdir())).resolve()
    need(parent.is_dir(), "The --work-dir parent directory must exist")
    work = Path(tempfile.mkdtemp(prefix=".verify-recorded-", dir=parent)).resolve()
    receipt = {
        "schema": 1,
        "kind": "UNIFIED_RECORDED_EVIDENCE_VERIFICATION",
        "selected": selected,
        "python": sys.version.split()[0],
        "checks": {},
        "scope": "Recorded E22--E28 checks, including E24 reanalysis of the fixed-set CPU timings.",
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        for name in selected:
            ext = ARTIFACT / "extensions" / name.lower()
            filename, pin = SCRIPT_PINS[name]
            script = ext / filename
            need(
                identity(script)["sha256"] == pin,
                f"{name} verifier source differs from the frozen pin",
            )
            started = time.monotonic()
            result = CHECKS[name](ext, script, work)
            result.update(verifier_sha256=pin, seconds=time.monotonic() - started)
            receipt["checks"][name] = result
            print(f"{name}: PASS", flush=True)
        receipt["status"] = (
            "PASS_RECORDED_E22_E28"
            if selected == list(EXPERIMENTS)
            else "PASS_SELECTED_RECORDED"
        )
    except Exception as error:
        receipt.update(status="FAIL", error_type=type(error).__name__, error=str(error))
        print(f"FAIL: {error}", file=sys.stderr, flush=True)
    finally:
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if args.keep_work:
            receipt["retained_work_directory"] = str(work)
        else:
            shutil.rmtree(work)
        if args.output:
            with args.output.open("x") as stream:
                json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
    print(receipt["status"], flush=True)
    return 0 if receipt["status"].startswith("PASS_") else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        raise SystemExit(1)
