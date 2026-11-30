# Warm induction on the E20 and E22 selected sets

The runner compares the original E26 persistent int64 C++ operator with the new persistent operator that reads the sampler’s int64 row starts and int32 neighbors. It uses the 128 ordered sets from each original fixed-set cohort, including their archived target-removed edge, DRNL, ordered output, and original edge-ID fingerprints.

Build each native library from its respective source on the benchmark host with the same compiler and optimization flags. On Linux, set the paths below to the frozen E26 native core, new mixed operator, compact CSR graph, and existing prepared native files. Run one benchmark process at a time.

```sh
python "$e26_core/build_native_v1.py" --output-dir build64
python "$mixed_core/build_mixed.py" --output-dir build32
python benchmark.py --dataset citation2 --graph-root "$compact_graph" \
    --native-root "$prepared_graph" --legacy-adapter-dir "$e26_core" \
    --mixed-adapter-dir "$mixed_core" --legacy-lib build64/native_assoc_v1.so \
    --mixed-lib build32/native_assoc_mixed.so --hash-all-inputs \
    --output citation2_cpu.json
python audit.py citation2_cpu.json
```

For Friendster use its own graph roots and `--dataset friendster`. The compact directory contains `edge_starts.bin` and `edge_ends.bin` with an eight-byte entry-count header in the latter. The prepared directory contains `rowptr.i8` and `col.i8`. The `--hash-all-inputs` option streams both entire representations and compares SHA-256 with the published pins. Without that option the runner checks file sizes and compares row bounds and every stored neighbor for every selected vertex across both representations, and marks whole-file identities as expected.

A single process retains one independently initialized lookup per arm. The runner warms the selected rows of both representations, then performs one untimed sweep and four timed sweeps. Each sweep visits a deterministic permutation of the 128 cases and measures both arms on each case. Each case occurs twice in each order over the four measured sweeps. The `call_seconds` measurement covers the ctypes call and C++ execution, `edge_seconds` includes target removal and construction of local CSR, and `edge_drnl_seconds` adds labeling. Validation and result release take place after these timers. The main ratios compare sums of within-case medians. The audit recomputes them from original observations and also reports separate sweep ratios. These conditional measurements share graph data, one process, a host and caches. They do not measure startup or uncertainty over machines or retrained models.

The two supplied `*_cases.json` files comprise the exact ordered sets, archived output hashes and published graph pins. Reconstruct them with `prepare_cohorts.py --friendster-records ... --citation2-records ... --e26-pins ... --output-dir ...` from the extracted E20 and E22 bundles and E26 pins in the public v0.8.0 artifact.
