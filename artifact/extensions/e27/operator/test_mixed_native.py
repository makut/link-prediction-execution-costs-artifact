"""Differential tests against the frozen E26 C++ control and a scalar oracle."""
from pathlib import Path
import importlib.util
import itertools
import os

import numpy as np
import pytest

from build_mixed import build
from mixed_native import NativeCSR, pack_local, drnl


def load_original(name):
    bundled = Path(__file__).resolve().parents[1] / 'app/packet_final/native_core'
    packet = Path(os.environ.get('E26_NATIVE_CORE', bundled))
    spec = importlib.util.spec_from_file_location(name, packet / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='session')
def implementations(tmp_path_factory):
    mixed, _ = build(tmp_path_factory.mktemp('compact'))
    original, _ = load_original('build_native_v1').build(tmp_path_factory.mktemp('int64'))
    adapter = load_original('native_adapter_v1')
    return mixed, original, adapter


def test_every_order_and_subset(implementations):
    mixed, original, adapter = implementations
    # Loops, repeated slots, an empty interior row, and a nonempty final row
    # exercise edge identity even beyond the binary graph pipeline's contract.
    ptr = np.array([0, 2, 2, 5, 7, 10], dtype=np.int64)
    cols = np.array([2, 4, 0, 3, 4, 2, 4, 0, 0, 4], dtype=np.int32)
    starts = ptr[:-1]
    starts.flags.writeable = cols.flags.writeable = False
    count = 0
    with NativeCSR(starts, cols, mixed) as direct, adapter.NativeCSR(ptr, cols.astype(np.int64), original) as reference:
        assert direct.rowptr is starts and direct.col is cols
        assert direct.initialization['persistent_assoc_bytes_per_worker'] == 40
        for size in range(1, 6):
            for perm in itertools.permutations(range(5), size):
                ids = np.array(perm, dtype=np.int64)
                oracle = adapter.ordered_oracle(ptr, cols, ids)
                with direct.induce(ids) as actual, reference.induce(ids) as expected:
                    for left, right, known in zip(actual.copy_arrays(), expected.copy_arrays(), oracle):
                        np.testing.assert_array_equal(left, right, strict=True)
                        np.testing.assert_array_equal(left, known, strict=True)
                    if size == 5:
                        graph = pack_local(actual.rows, actual.cols, size, (1, 3))
                        ref = adapter.pack_local(expected.rows, expected.cols, size, (1, 3))
                        np.testing.assert_array_equal(drnl(graph, (1, 3)), adapter.drnl(ref, (1, 3)))
                assert direct.live_touched == reference.live_touched == 0
                count += 1
    assert count == 325


@pytest.mark.parametrize('n,ptr,cols', [
    (1, [0, 0], []), (1, [0, 1], [0]), (4, [0, 0, 0, 0, 0], []),
    (3, [0, 1, 1, 1], [1]),
])
def test_last_and_empty_rows(implementations, n, ptr, cols):
    mixed, original, adapter = implementations
    ptr = np.array(ptr, dtype=np.int64)
    cols = np.array(cols, dtype=np.int32)
    with NativeCSR(ptr[:-1], cols, mixed) as direct, adapter.NativeCSR(ptr, cols.astype(np.int64), original) as ref:
        for ids in ([n-1], list(reversed(range(n)))):
            query = np.array(ids, dtype=np.int64)
            with direct.induce(query) as actual, ref.induce(query) as expected:
                for a, e in zip(actual.copy_arrays(), expected.copy_arrays()):
                    np.testing.assert_array_equal(a, e, strict=True)
        with pytest.raises(ValueError, match='empty selected set'):
            direct.induce(np.array([], dtype=np.int64))
        assert direct.live_touched == 0


def test_failure_and_reuse(implementations):
    mixed, _, adapter = implementations
    ptr = np.array([0, 1, 2, 4], dtype=np.int64)
    cols = np.array([2, 2, 0, 1], dtype=np.int32)
    all_nodes = np.array([2, 1, 0], dtype=np.int64)
    with NativeCSR(ptr[:-1], cols, mixed) as direct:
        for ntouched in range(1, 4):
            with pytest.raises(RuntimeError, match='injected'):
                direct.induce(all_nodes, fixture_fail_after_touches=ntouched)
            assert direct.live_touched == 0
        for invalid in ([0, 0], [-1, 1], [99, 0]):
            with pytest.raises(RuntimeError):
                direct.induce(np.array(invalid, dtype=np.int64))
            assert direct.live_touched == 0
        cols[-1] = 3
        with pytest.raises(RuntimeError, match='neighbor outside'):
            direct.induce(all_nodes)
        assert direct.live_touched == 0
        cols[-1] = 1
        for query in ([0, 1], [2], [2, 0, 1]):
            ids = np.array(query, dtype=np.int64)
            with direct.induce(ids) as out:
                for a, e in zip(out.copy_arrays(), adapter.ordered_oracle(ptr, cols, ids)):
                    np.testing.assert_array_equal(a, e, strict=True)
        assert direct.live_touched == 0


def test_no_implicit_graph_cast_and_lookup_budget(implementations):
    mixed, _, _ = implementations
    ptr = np.array([0, 1], dtype=np.int64)
    cols = np.array([1, 0], dtype=np.int32)
    for starts, neighbors in [(ptr.astype(np.int32), cols), (ptr, cols.astype(np.int64)),
                              (ptr[::-1], cols), (ptr, cols[::-1])]:
        with pytest.raises(ValueError, match='already'):
            NativeCSR(starts, neighbors, mixed)
    with pytest.raises(RuntimeError, match='budget'):
        NativeCSR(ptr, cols, mixed, max_assoc_bytes=15)
    with NativeCSR(ptr, cols, mixed, max_assoc_bytes=16) as direct:
        assert direct.initialization['persistent_assoc_bytes_per_worker'] == 16


@pytest.mark.parametrize('starts,selection', [([1, 1], [0]), ([0, 3], [1]),
                                             ([0, -1], [1]), ([0, 2, 1], [1])])
def test_corrupt_row_bounds(implementations, starts, selection):
    mixed, _, _ = implementations
    with NativeCSR(np.array(starts, dtype=np.int64), np.array([0, 1], dtype=np.int32), mixed) as direct:
        with pytest.raises(RuntimeError):
            direct.induce(np.array(selection, dtype=np.int64))
        assert direct.live_touched == 0
