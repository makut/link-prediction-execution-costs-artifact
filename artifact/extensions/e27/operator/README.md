# Native induction on the sampler's compact CSR

This control adapts the standalone C++ operator shipped in the public [v0.8.0 artifact](https://github.com/makut/link-prediction-execution-costs-artifact/tree/v0.8.0/artifact/extensions/e26/packet/native_core). The comparison implementation is that unmodified release's C++ source and NumPy adapter, built independently with the same compiler and flags.

The compact interface accepts the sampler's contiguous, native-endian int64 row starts of length N and its contiguous int32 neighbors of length M. A row ends at the next start, and the last row ends at M. Callers must qualify the graph's shape, identity and CSR invariants outside the timed code. The adapter retains the supplied arrays directly. Query IDs, association-map entries and all three result arrays (local rows, local columns and original edge positions) remain int64. The change preserves the source traversal, selected-ID validation, query order, result cloning and per-call reset. In persistent mode each worker retains 8N bytes of mutable lookup. Shared compact graph storage does not include this per-worker allocation.

Build in a fresh directory using the system C++17 compiler.

```sh
python build_mixed.py --output-dir build
```

The build writes a library and a receipt containing the exact compiler, flags and hashes. On Linux the library is `build/native_assoc_mixed.so`; on macOS it is `build/native_assoc_mixed.dylib`.

```python
from mixed_native import NativeCSR

with NativeCSR(starts, neighbors, library_path, max_assoc_bytes=1 << 30) as worker:
    with worker.induce(ordered_selected_int64) as result:
        rows, cols, original_edge_positions = result.copy_arrays()
```

For the differential tests, set `E26_NATIVE_CORE` to the path of the original `packet/native_core` directory. The tests compile both implementations, compare every ordered nonempty subset of a five-vertex fixture against a scalar oracle and test independent failure/retry and row-bound conditions. They require Python, NumPy, SciPy and pytest.

```sh
E26_NATIVE_CORE=/path/to/packet/native_core python -m pytest -q test_mixed_native.py
```
