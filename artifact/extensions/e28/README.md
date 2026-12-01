# Friendster worker-count and application-lifetime control (E28)

This extension compares one and eight extraction workers for the compiled and mixed-width native SEAL implementations on full Friendster. It extends the frozen [E27 v0.9.0 artifact](https://github.com/makut/link-prediction-execution-costs-artifact/releases/tag/v0.9.0). Consult `BUILD_STATUS.json` for the collection state. Only a package with `PASS_COMPLETE_24` contains all 24 timed and 12 separate qualification applications.

## Verify recorded observations offline

Use Python 3.10 or newer. No GPU, graph, model, ML framework, compiler or network access is required. Obtain the expected manifest SHA-256 from the independent release receipt, then run:

```sh
python3 -B verify_extension.py --manifest-sha256 "$expected_manifest_sha256"
```

`--sources-only` validates a source stage without claiming that experimental records are complete. `--allow-partial` permits an explicitly partial collection for inspection, while preserving its partial status. Complete verification recomputes the aggregate from all records and compares its exact content with `results/aggregate.json`.

`dependencies/e27_mixed_native_v0.9.0.tgz` is the exact small published E27 archive. `audit/friendster_reference.json` contains only the initial model and typed input-prefix expectations. The verifier cross-checks this projection against every Friendster report in that E27 archive. E26 raw infrastructure records are not copied into this extension.

## Records and meaning

`results/blockN/` retains configuration, reports, return timestamps and all individual worker receipts for every application. `allocations/` contains consistent aliases for allocation UUIDs, hostnames, physical nodes, GPU UUIDs and image registries. Absolute locations are replaced by basename labels. All numerical observations, hardware model names, image digests, worker/model/input/library hashes and equality relationships are preserved. Records do not contain graph data, weights or caches.

The primary comparison is paired within each allocation, horizon and worker count. All ratios divide elapsed times; compiled/mixed above one favors mixed. The aggregate uses descriptive medians and ranges. Three allocation blocks leave residual order imbalance. Qualification runs populate the shared per-allocation compilation cache and are excluded from the primary comparisons. File-system cache state persists. Each timed application uses a fresh child and fresh workers.

Native lookup initialization is once per worker. Per-worker initialization intervals can overlap. The first-start to last-finish envelope reports elapsed time; summing worker intervals does not. Logical lookup allocation is 8N bytes per mixed worker and is not RSS or PSS. Changing worker count also changes prefetch concurrency and effective CPU parallelism.

## Execute a new experiment

See `runner/README.md` and the frozen `runner/FROZEN_PLAN.json`. The E28 runner calls the exact application sources in `e27/app/packet_final/` within the supplied dependency archive. Extract that source packet to a separate directory, preserving its layout and source manifest.

Fresh execution needs Linux x86_64, the pinned E27 stack (Python 3.10.12, NumPy 1.24.4, SciPy 1.10.1, Numba 0.58.0, Torch 2.5.0+cu121, PyG 2.7.0), a C++17 compiler, one visible H100 and the exact compact full Friendster graph. The graph occupies about 14.97 GB. No native64 graph staging is used. See E27's source and data notices for third-party terms.

The E28 experiment has 3 allocations, each with four short qualification applications and eight timed applications. The two timed horizons consume 256 warmup plus 320 or 6,400 measured graphs. Batch size is 32, prefetch factor is one and numerical threads per process are one. The prospective orders use three rows of a four-treatment Williams design, reversed for the second horizon. The package does not claim complete four-position counterbalancing.

Own source additions use MIT; inherited source and dataset terms remain those recorded in E27. This package is an execution-cost control and does not establish link-prediction accuracy improvements.
