# SEAL-style link prediction: artifact v0.10.0

Research artifact for **The Cost of a Small Subgraph: Execution and Sampling in SEAL-Style Link Prediction**.

Maksim Utushkin, Renat Aminov and Alexander D’yakonov — AI VK, Moscow, Russia. Corresponding author: Maksim Utushkin.

This study separates the cost of executing a fixed local-graph query from the effect of changing its sampler. It examines global versus local lookup work, state lifetime, representation memory, and sampled-ranking sensitivity on public Friendster and strict-clean Citation2. The PENCIL bridge checks a richer graph-input contract with a frozen random model.

## Worker count and complete application lifetime (E28)

The v0.10.0 supplement compares one and eight extraction workers on full Friendster using the same compiled local and direct compact native implementations as E27. Each of three fresh H100 allocations runs four qualification applications and eight timed applications. The 12 qualification launches remain separate from the 24 primary observations. Every application checks its initial DGCNN weights, full typed consumed input stream, excluded warmup and individual worker lifecycle receipts.

The table gives median launch-through-returned-wait seconds over three allocation blocks. The two ratio columns are medians of allocation-paired compiled/mixed ratios for the complete application and continuous post-warmup window; above one favors mixed. Each horizon also consumes 256 excluded warmup graphs.

| Measured graphs | Workers | Compiled local (s) | Direct compact (s) | Paired C/M full | Paired C/M window |
|---:|---:|---:|---:|---:|---:|
| 320 | 1 | 33.657 | 30.202 | 1.114 | 1.149 |
| 320 | 8 | 15.133 | 14.033 | 1.069 | 1.213 |
| 6,400 | 1 | 277.878 | 245.786 | 1.131 | 1.133 |
| 6,400 | 8 | 49.727 | 45.262 | 1.099 | 1.108 |

The auditor additionally reconstructs measured-window, startup, first-batch and shutdown intervals, worker-count ratios and their implementation interaction. Per-worker native initialization overlaps across processes; the first-start to last-finish envelope is elapsed time. Logical private lookup allocation is 524,866,928 bytes at one worker and 4,198,935,424 bytes at eight workers. These are not RSS or PSS measurements. Worker count also changes prefetch concurrency and effective CPU parallelism. Three rows of a four-treatment Williams design leave residual order imbalance. All three allocations reused one physical node and one GPU. Only within-allocation intervals are subtracted.

Download the [E28 source and all recorded applications](https://github.com/makut/link-prediction-execution-costs-artifact/releases/download/v0.10.0/e28_worker_lifetime_v0.10.0.tgz) (1,745,343 bytes), SHA256 `c68a1984d69cc3a22d43fbebdff1cc34e606ca479ee78ab8310162311fa2ce88`. Verify from a fresh directory with Python 3.10 or later:

```sh
tar -xzf e28_worker_lifetime_v0.10.0.tgz
python3 -B e28/verify_extension.py --manifest-sha256 6eb0285cb036f5e6edb58cfe2c6ed6a3722468d6027bbb619cc99f3da6d17bf1
```

Recorded verification uses only the standard library, the supplied observations and the included 1.29 MB pinned E27 archive. No graph, model, GPU or network is needed. [E28 replay instructions](artifact/extensions/e28/README.md) describe fresh execution, which additionally needs the pinned Linux/CUDA stack, an H100 and the exact compact full Friendster graph. Infrastructure identities are replaced by stable aliases; all numeric observations and worker receipts remain intact. This is an execution-cost control and does not establish a link-prediction accuracy improvement.

## Reading the sampler’s compact graph directly

The v0.9.0 supplement compares our persistent C++ operator on two graph layouts. One opens a prepared 64-bit adjacency. The other reads 32-bit neighbor identifiers and 64-bit row starts directly from the sampler’s files. Both retain the same worker-private lookup. The release contains 128 fixed ordered vertex sets per graph, 36 timed DGCNN applications and 18 separately recorded qualification launches.

Application wall time is measured from process launch through returned wait. Each column below gives the median elapsed seconds over three allocations. All paths run the same DGCNN input stream with eight newly spawned workers.

| Graph | Measured graphs | Compiled local (s) | Prepared native64 (s) | Direct compact (s) |
|---|---:|---:|---:|---:|
| Friendster | 320 | 15.03 | 14.93 | 14.63 |
| Friendster | 6,400 | 50.48 | 46.41 | 46.02 |
| Citation2 | 320 | 11.43 | 10.93 | 10.83 |
| Citation2 | 6,400 | 19.14 | 17.79 | 17.39 |

Direct compact induction finished sooner than compiled local in 12 of 12 allocation-paired applications and sooner than prepared native64 in 10 of 12. The direct path uses the sampler’s existing graph arrays, avoiding 29.42 GB of additional adjacency on Friendster and 509.05 MB on Citation2. Both native paths retain the same private lookup per worker. These are logical array sizes. The three allocations used 2 physical nodes and 2 distinct GPUs.

In the separate warm CPU comparison on 128 fixed vertex sets per graph, direct compact took 6.5% longer for edge construction on Friendster and 2.2% longer on Citation2. These percentages compare sums of case-wise median times over four repetitions. Full-application rankings include sampling, model execution, worker startup and shutdown.

Download the [E27 source and recorded measurements](https://github.com/makut/link-prediction-execution-costs-artifact/releases/download/v0.9.0/e27_mixed_native_v0.9.0.tgz). SHA256 `08f2d1f3a8251f23233c0106357b809a4a5da401a29ca49a3dee29845409bae0`. To verify the package in a fresh directory, run the following commands with Python 3.10 or later. The recorded-data check uses the standard library and requires no graph downloads or GPU.

```sh
tar -xzf e27_mixed_native_v0.9.0.tgz
python3 -B e27/verify_extension.py
```

The [E27 source and instructions](artifact/extensions/e27/README.md) also describe how to generate fresh measurements. Earlier graph-preparation recipes, ranking experiments and lifecycle comparisons remain available in the [v0.8.0 base release](https://github.com/makut/link-prediction-execution-costs-artifact/releases/tag/v0.8.0).

## Base release through v0.8.0

The v0.8.0 release reports 36 matched eight-worker application lifetimes on full Friendster and strict-clean Citation2 (E26). Compiled beats native with fresh file-backed conversion in all twelve paired comparisons; native reusing an externally prepared read-only CSR beats compiled in all twelve. The paired-median compiled/native-reuse ratios range from 1.073 to 1.106 across graph/horizon cells. These are fixed-workload, retained-cache measurements, with separate cross-host CPU staging and no native memory-peak claim. Six raw block audits and two separate aggregates reproduce byte for byte using the Python standard library, tested on 3.12.10 and 3.13.12. E25's earlier 24 Friendster W1/W8 applications remain separate; all prior evidence and the six v0.5.0 companion assets retain their bytes and URLs.

## Download the code

The [v0.8.0 source archive](https://github.com/makut/link-prediction-execution-costs-artifact/releases/download/v0.8.0/lpp_vldb_artifact_v0.8.0.tgz) is 100,349,888 bytes; SHA256:

`92bab6a91a2523eb6f5e1d35485ea0634a2234d601cbb93620462b65be9a716e`

It contains the `artifact/` tree. To unpack it into a new directory, remove that one archive prefix:

```sh
mkdir seal-artifact-v0.8
# After downloading and checking the full SHA256 above:
tar -xzf lpp_vldb_artifact_v0.8.0.tgz --strip-components=1 -C seal-artifact-v0.8
export ARTIFACT="$PWD/seal-artifact-v0.8"
```

The source archive includes E22, E23, E25 and E26 evidence plus E24 analysis. The six optional companions below retain their v0.5.0 URLs.

## Start here

Choose the operation you need:

| Goal | Entry point | Compute |
|---|---|---|
| Verify the 36 E26 applications | [Two-graph prepared-reuse audit](artifact/extensions/e26/README.txt) | Python standard library; no full graphs or GPU |
| Verify the 24 E25 applications | [One-command recorded audit](artifact/extensions/e25/README.md#one-command-recorded-verification) | Python standard library; no full graphs or GPU |
| Check recorded results | [Offline verification](artifact/README.md#verify-recorded-results) | No full graphs or GPU |
| Acquire public graph inputs | [Public data](artifact/README.md#prepare-public-data) | Linux host with the stated disk/RAM |
| Produce new measurements | [Fresh replay](artifact/README.md#run-a-fresh-replay) | CPU stack or one whole H100, by experiment |
| Inspect paper-object commands | [Paper object commands](artifact/PUBLIC_OBJECT_COMMANDS.json), [E22](artifact/extensions/e22/README.md), [E24 analysis/plot](artifact/README.md#matched-cost-regimes-e24), [E23 recorded results and replay](artifact/extensions/e23/README.md) | Depends on the selected operation |

Set `ARTIFACT` to the absolute path of `artifact/` after cloning. Recorded verification recomputes saved observations. A fresh replay generates new observations on your machine; matching input hashes does not promise identical latency.

## Companion assets

These six archives are reused from their immutable **v0.5.0 download URLs**. They are not uploaded again for this revision. Download only those needed for the operation you choose and check the complete SHA256 before use. Sizes and identities are also recorded in [ASSET_CATALOG.json](ASSET_CATALOG.json). Full graph datasets are acquired separately from their public providers.

| Asset | Purpose | SHA256 |
|---|---|---|
| [lpp_public_quality_evidence_v1.tgz](https://github.com/makut/link-prediction-execution-costs-artifact/releases/download/v0.5.0/lpp_public_quality_evidence_v1.tgz) | Frozen quality checkpoints and candidate scores | `e17cdc9678d00a3f372fc8083741a200a63662226f730f47eeda79f89b4ad3b2` |
| [lpp_public_systems_evidence_v1.tgz](https://github.com/makut/link-prediction-execution-costs-artifact/releases/download/v0.5.0/lpp_public_systems_evidence_v1.tgz) | Physical execution, memory and sampling evidence | `48232549089f3295c893bb33f6cea0d1aac4a0ee45b91a2669392c90ae1bfe40` |
| [lpp_public_friendster_cpu_matched_v2_raw.tgz](https://github.com/makut/link-prediction-execution-costs-artifact/releases/download/v0.5.0/lpp_public_friendster_cpu_matched_v2_raw.tgz) | Matched Friendster CPU results (E20) | `546cad6f6b14c9f56844dc3414804e97f0dd303028532910dd74bee9d10f9374` |
| [pt22_native_wheels_v1.tgz](https://github.com/makut/link-prediction-execution-costs-artifact/releases/download/v0.5.0/pt22_native_wheels_v1.tgz) | Exact Torch 2.2 native CPU wheel packet | `5e9edbdc067325cd0b41b5fb292e2cc7343cc535da87ff3bef720cbf85da38cf` |
| [lpp_public_pencil_instrumented48_raw.tgz](https://github.com/makut/link-prediction-execution-costs-artifact/releases/download/v0.5.0/lpp_public_pencil_instrumented48_raw.tgz) | Instrumented consumer diagnostic (E19) | `7ab909e987af900f8ad5f9ea9a559e17e650f78891cb0bc99200a0fdb97fa36c` |
| [lpp_public_pencil_clean44_raw.tgz](https://github.com/makut/link-prediction-execution-costs-artifact/releases/download/v0.5.0/lpp_public_pencil_clean44_raw.tgz) | Clean PENCIL consumer results (E21) | `708b6f32081d187dbe5e092b6782a36002333c3f8b0c5ff7dcbf20ec48c156b0` |

The E22, E23, E25 and E26 raw archives are included under their `artifact/extensions/*/recorded/` directories. E23 also includes its independently checked final outer-completion and persistence receipts, generated after the raw archive. E25 includes its original post-exit root collection records, all three independently reconstructed audits and the verified aggregate; its fresh-execution admission remains author-bound, while recorded verification is portable. E24 reuses the included E22 archive and the existing 2.1 MB E20 companion; its analysis and plot commands need no full graphs. Set `ARTIFACT` to `artifact/` in a clone or to the root of an unpacked code archive. Whole code-archive checksums are supplied externally by the release catalog.

The in-archive metadata preserves the actual prepublication creation state. The external catalog, release assets and Git tag identify the published package; no in-archive file claims to authenticate its own containing archive. E26's first source-only notes and pending example are historical. Its current index/catalog, complete raw records, real offline receipts and visual-QA result describe the recorded result. Full fresh lifecycle execution requires a site-specific admission/deployment/collection adapter; offline verification is portable and does not contact the authors' cluster.

## Interpretation and license

Fixed-set edge/label equality, short training windows, terminated applications, inference sweeps, representation memory and ranking quality answer different questions. The study does not combine them into measured time-to-quality or a universal predictor ranking. Source-only checks and tiny fixtures establish their stated source/portability gates.

Own project code uses the [MIT license](LICENSE). Third-party code, wheel and public-data notices retain their respective terms. Use [CITATION.cff](CITATION.cff) for attribution; this artifact does not imply conference acceptance.
