# Mixed-width versus prepared native and compiled local induction

The self-contained application source is in `packet_final`. It extends the E26 v0.8.0 archive with a zero-conversion mixed-width C++ arm. The worker holds the same private int64 lookup as the prepared-native arm. It passes the existing sampler's memory-mapped signed 32-bit neighbors and N signed 64-bit row starts to the operator. Both native arms preserve traversal, original edge positions, output types, local CSR packing, DRNL and the input stream consumed by DGCNN.

The application source manifest in `packet_final/SOURCE_MANIFEST.json` pins the complete measured packet, including workload files, the mixed-width operator and its frozen int64 comparator. The driver verifies this manifest before each run.

A full application comparison needs the E26 Python/torch/PyG dependencies, a C++17 compiler and the compact graph. Compilers run outside the application clocks. For the original CUDA environment use the same H100, CPU allocation and software image as the E26 applications. The runner verifies the graph hashes, the workload file, the initial CUDA model and the batched, typed input digests from E26. For example, on one reserved allocation:

```sh
python -B packet_final/run_apps.py --dataset citation2 \
  --graph-root /path/to/citation2/trainCSR --native-root /path/to/prepared/citation2 \
  --device cuda --workers 8 --blocks 1 2 3 --out /path/to/new-run
```

`--dataset friendster` uses full Friendster. Existing native files are `rowptr.i8` and `col.i8` with release-pinned hashes. Omitting `--native-root` builds them once, outside all application clocks, preserving them under the requested output. The extra files require 29.42 decimal GB on Friendster and 0.51 GB on Citation2. The mixed arm does not open those files. It still allocates 8 bytes per graph vertex per worker. The original full production horizon consumes 256 warmup plus 6,400 additional graphs, the short horizon 256 plus 320. Select only the latter with `--horizons short320`.

Before timed rounds the driver runs the three arms over the short real workload using the same fresh Numba cache that the timed applications will use. These three launches and their hashes are stored in `qualification.json`; they are excluded from results. NumPy, Torch, and sampler seed are fixed. Each arm runs in a fresh process with spawn workers, one numerical thread per process, batch size 32 and prefetch factor one. The clock starts immediately before spawning and ends on returned wait after shutdown. The driver records launch time, measured-window time, model/input identity and worker receipts. Distinct long and short launches actually terminate. A fresh process rereads the graph via OS mappings, so this is a retained-cache test. Inputs are read in preflight. The controller does not sample tree PSS, and does not enforce the historic E26 site-specific allocation policy. Use within-round timing contrasts and report placement/stack. Historical E26 times are a separate experiment.

The three rounds rotate each arm through each order position. `--blocks 1 2 3` on one machine produces three process repetitions on the same allocation. To compare three independent allocations, run the corresponding `--blocks 1`, `--blocks 2`, and `--blocks 3` invocations there and aggregate only complete matched triplets. `COMPLETE.json` contains raw times and baseline/mixed ratios, with values above 1 favoring mixed. The policy verifies identical original typed input streams for both measured horizons and the 576-input prefix of long runs. CPU runs record the observed model hash. The fixture exercises all three actual DGCNN consumer paths and checks pairwise identity, but does not test a full-graph timing claim.

```sh
python -B packet_final/run_apps.py --dataset fixture --device cpu --workers 1 \
  --blocks 1 --out /path/to/new-fixture
```
