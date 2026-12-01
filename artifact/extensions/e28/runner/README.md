# Friendster worker-count comparison

Run one block on each of three fresh GPU allocations. Each allocation uses one H100 and the same compact full Friendster graph used in E27. The runner imports the frozen application controller and launches the original child, dataset, sampler, DGCNN and input-stream checks from `e27/app/packet_final`. Use the copy in the [v0.9.0 release](https://github.com/makut/link-prediction-execution-costs-artifact/releases/tag/v0.9.0). The SHA-256 of its source manifest is recorded in `SOURCE_READY.json`.

Show the full design on a machine with Python 3.10 or newer.

```sh
python3 -B run_block.py --plan
```

Set `block` to 1, 2 or 3 for the current allocation. Use a new output directory for every invocation. The directory must be writable, with space for logs, a Numba cache, the small mixed-width operator binary and per-application reports. The runtime needs the E27 Linux/CUDA software stack, an NVIDIA H100 visible to Torch and nvidia-smi, and a C++17 compiler.

```sh
python3 -B -u run_block.py \
  --packet "$package/e27/app/packet_final" \
  --graph-root "$friendster_full_csr" \
  --out "$results_root/block$block" \
  --block "$block"
```

The controller hashes the three pinned compact graph files once per allocation before timing. It obtains the frozen positive/negative pairs from the source packet. Both implementations read the same immutable graph and the same workload. The controller builds one mixed-width native library and gives every child one fresh process, one numerical thread per process, batch size 32 and prefetch factor one. It places the unused native64 path below a regular file. A mixed-width worker initializes its own int64 lookup. Eight workers therefore allocate eight lookups.

Each allocation first qualifies all four combinations of worker count and implementation at the short horizon. The qualification jobs use the same fresh per-allocation Numba cache as the eight following timing jobs. File-system caches persist. The measured applications terminate after 256 warmup graphs plus either 320 or 6,400 measured graphs. A run checks the initial DGCNN weights and full typed input hash against E26. The long run also checks the 576-graph prefix. The controller verifies intermediate hashes across the four treatments and the qualification jobs where their horizons agree.

For the short horizon, blocks use three rows of a four-treatment Williams design. The long horizon reverses the order within each block. Blocks 1 and 3 run the short group first. Block 2 starts with the long group. Across both horizons every pair of treatments occurs in both orders three times. At each horizon the split is two to one, and each treatment visits three distinct positions. The qualification order rotates separately. `FROZEN_PLAN.json` and `SOURCE_READY.json` identify the prospective design. Each allocation writes its own plan and checksums before the first application launch.

Each child records its configuration, reports, worker receipts and parent return timestamp in its own directory. `COMPLETE.json` has eight timed jobs and four separate qualification jobs. Launch-through-wait includes child imports, worker initialization, warmup, measured training, shutdown and return. For each job, `phases` reports the elapsed times to first ready batch, first trained batch and start of measured training. The continuous measured window ends with the final synchronized training batch. Prefetching continues until shutdown. Compare the two worker counts within a block, implementation and horizon. For allocation identity, retain the scheduler's placement receipt together with the output.
