# The Cost of a Small Subgraph

**Execution and Sampling in SEAL-Style Link Prediction**

Maksim Utushkin, Renat Aminov and Alexander D’yakonov · AI VK

This repository contains the code and measurements behind the paper. The execution experiments hold the vertices of a SEAL subgraph fixed and vary how its edges are retrieved. The ranking experiments change how those vertices are sampled and compare predictions on the same candidates. Both use public Friendster and Citation2 data.

## Start here

Download the `main` branch using **Code → Download ZIP** or run:

```sh
git clone --depth 1 https://github.com/makut/link-prediction-execution-costs-artifact.git
cd link-prediction-execution-costs-artifact
python3 -B verify.py
```

From the checkout, `verify.py` recomputes the recorded E22–E28 checks with Python 3.10 or later and its standard library. These cover fixed-set CPU timings, training windows, the change in elapsed time when graph preparation is reused, direct execution on compact arrays, and the Friendster worker-count comparison. To check just Table 7, run `python3 -B verify.py --only E27 E28`. The checks run locally without network access, full graphs or a GPU. The artifact links in the paper open the exact commit used for the submission.

### Find a result in the paper

| Paper item | What to look for | Files and instructions |
|---|---|---|
| Figure 1, Tables 1–2 | Worked SEAL example, graph dimensions and execution environments | [Graph and split preparation](artifact/DATA_ACCESS.md) and [experimental metadata](artifact/metadata/) |
| Figure 2 | Analytic first-hop example with disjoint degrees 1 and 999. A union cap of 200 retains the sole neighbor with probability 200/1,000. With a per-vertex budget of 150, all of at most 151 distinct proposals fit. | Equation (5) and Section 5.2 of the paper |
| Table 3 | SEAL training windows under stock, local and compiled induction | [E23 recorded runs](artifact/extensions/e23/recorded/) |
| Figure 3, Table 4, Figure 4 | Global lookup cost and fixed-set induction on the two graphs | [Systems checks and Friendster CPU audit](artifact/PUBLIC_COMMANDS.txt), [Citation2 timings](artifact/extensions/e22/recorded/), [matched-case analysis](artifact/extensions/e24/) |
| Table 5 | PENCIL inference with identical model inputs | [PENCIL recorded checks](artifact/PUBLIC_COMMANDS.txt) and [fresh runs](artifact/reproduction/public_pencil_clean_v1/README.txt) |
| Figure 5, Table 6 | Whole applications with fresh and reused native adjacency | [E26 instructions and raw measurements](artifact/extensions/e26/README.txt) |
| Table 7A | Compiled, prepared native and direct compact implementations | [E27 CPU and application records](artifact/extensions/e27/results/) |
| Table 7B | One versus eight workers on Friendster | [E28 application records](artifact/extensions/e28/results/) |
| Table 8 | Process-tree memory under read-only sharing | [Systems evidence and verification commands](artifact/PUBLIC_COMMANDS.txt) |
| Figure 6, Tables 9–11 | Per-query ranks, degree imbalance, structural controls and MRR | [Ranking and heuristic verification commands](artifact/PUBLIC_COMMANDS.txt) and the examples below |
| Table 12 | Starting conditions for the applications | [Prepared adjacency](artifact/extensions/e26/) and [compact adjacency](artifact/extensions/e27/) |

Earlier manifests label the four measured plots as Figures 2–5. They correspond to Figures 3–6 in the paper, in the same order.

### Recompute rankings from saved scores

From the repository root, use Python 3.12 with NumPy (tested with 1.26.4) for the following checks. The first command reconstructs the archived quality evidence from the checkout and verifies its SHA-256. The Friendster audit reranks the six stored score arrays in blocks and compares all per-query reciprocal ranks with the originals. The Citation2 audit reads its six stored candidate arrays and recomputes the sampled MRR.

```sh
mkdir -p ../seal-results
python3 assets.py lpp_public_quality_evidence_v1.tgz --dest ../seal-results
python3 artifact/tools/recorded_friendster_scores_v1/verify_friendster_scores.py \
  --quality-asset ../seal-results/lpp_public_quality_evidence_v1.tgz \
  --manifest artifact/work/vldb_public_fresh_adapters_v1/QUALITY_MANIFEST.json \
  --output ../seal-results/friendster-ranks.json
python3 artifact/tools/public_evidence/reaggregate_quality_v1.py \
  --dataset citation2 --quality-asset ../seal-results/lpp_public_quality_evidence_v1.tgz \
  --manifest artifact/work/vldb_public_fresh_adapters_v1/QUALITY_MANIFEST.json
```

The six companion archives (525 MB in total) are included under [`evidence/`](evidence/). `python3 assets.py --list` shows their names and sizes. `python3 assets.py --check` verifies all six in place. For the commands in the [base reproduction guide](artifact/README.md), set `ARTIFACT` to the absolute path of `artifact/` and `ASSETS` to a directory of your choice. Run `python3 assets.py --dest "$ASSETS"` to prepare all six there, or pass one archive name to prepare only that file. The original names and checksums are preserved. A checkout contains the historical release materials needed for every recorded check.

### Run new measurements

The full graph inputs come from the dataset providers. [Data access and licenses](artifact/DATA_ACCESS.md) and [preparation commands](artifact/PUBLIC_COMMANDS.txt) describe the Friendster and Citation2 splits, hardware and disk requirements. The CPU operator and GPU consumers use different pinned Torch environments. See the [base replay guide](artifact/README.md#run-a-fresh-replay), [E26 application protocol](artifact/extensions/e26/README.txt), [E27 CPU and GPU instructions](artifact/extensions/e27/README.md) and [E28 application instructions](artifact/extensions/e28/README.md). Some historical application runs require an adapter for the local scheduler. Elapsed times depend on the machine and process configuration.

Authors’ code is available under the [MIT license](LICENSE). See [third-party notices](artifact/THIRD_PARTY.md) and [citation information](CITATION.cff).
