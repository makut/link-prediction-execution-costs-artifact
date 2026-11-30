"""Record the host and verify affinity for each new application and worker."""
import os
import platform


def current():
    return {
        "hostname": platform.node(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    }


def guard(contract, label, failure_path=None):
    actual = current()
    if contract != actual:
        raise RuntimeError("Host or process affinity changed during " + label)
    return dict(actual, label=label, status="PASS_LOCAL_OBSERVATION")
