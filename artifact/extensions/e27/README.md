# Direct native induction on compact graph arrays

The v0.9.0 E27 extension provides the fixed-set CPU and matched DGCNN application controls for reading int32 neighbor identifiers and int64 row starts directly from the sampler's compact CSR. The reference implementation reads separate int64 adjacency files. Both native implementations retain one int64 lookup per worker and return the same ordered int64 local coordinates and original edge positions. The application comparison adds the compiled local scan/probe selector.

## Verify recorded evidence

This source directory defines the protocol and the complete workload. To verify recorded measurements, extract the evidence-bearing extension archive from the associated release and run the following command from its `e27` directory using Python 3.10 or later. The verifier requires `results/` and `MANIFEST.json` from that archive.

```sh
python3 -B verify_extension.py
```

The verifier checks the SHA-256 and byte count of each listed file. From the CPU observations it recomputes the ratio of summed within-case medians for all four interleaved repetitions over 128 ordered cases per graph. The CPU ratio is compact/native64; lower favors compact. From the application exit clocks, child reports and configurations it reconstructs 36 timed applications and checks the three-arm triplets, startup model, consumed-input stream and rotated order. Another 18 qualification launches establish the warm-cache starting conditions; they are outside the timing summaries. Application ratios are compiled/compact or native64/compact; higher favors compact. The 320- and 6,400-graph horizons each follow 256 warmup graphs and terminate separately. Recorded verification uses the Python standard library.

The launch-through-wait clock includes setup and worker-private lookup initialization. The prepared int64 files already exist when the three arms are compared. Conversion at launch was measured separately in E26. The three allocations are fresh pod lifetimes; the placement records identify when the same physical node was used again. No training-quality experiment is part of this supplement.

## Repeat the measurements

The release v0.8.0 supplies the public graph recipes, source-data terms, pinned datasets and E26 input streams. Use full Friendster and strict-clean Citation2. CPU and application instructions, including a small actual consumer test, are in [cpu/README.md](cpu/README.md) and [app/README.md](app/README.md). The application packet in [app/packet_final](app/packet_final) already includes the original native control at `native_core`; the corresponding compact adapter is also supplied in [operator](operator). The CPU and GPU jobs should run sequentially under the conditions specified in [PROTOCOL.md](PROTOCOL.md). Record each new input digest, time and placement on the replay host. [Base release and data-access instructions](https://github.com/makut/link-prediction-execution-costs-artifact/releases/tag/v0.8.0)

## Evidence and attribution

In the evidence archive, the `results` directory contains the per-case CPU timing vectors, parent exit clocks, child reports with worker receipts, qualification records, platform records and compact allocation descriptors. Site-specific absolute paths, process host names, node identifiers, pod identifiers and internal image registry names have been replaced with portable descriptions or stable aliases. Timing values, allocation relationships, model and stream digests, and stored-array sizes are preserved. The private raw receipts remain with the authors. Manifest hashes authenticate the exported bytes relative to this manifest. The external archive checksum identifies the frozen package.

Authors' code is released under [MIT](LICENSE). The native traversal adapts pytorch_sparse 0.6.18, licensed under MIT. SEAL-OGB and VK-GNN provenance and their notices are included in [app/packet_final/THIRD_PARTY.md](app/packet_final/THIRD_PARTY.md) and its `third_party` directory. That inventory originates with v0.8.0; paths for other experiments refer to the base release. Graph acquisitions and third-party dependencies retain their own terms.
