"""Read sparse ridge inputs and manage checkpoints and memory."""

import ctypes
from functools import wraps
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
from zipfile import BadZipFile

import numpy as np
import scipy
from scipy import sparse

from .prepare_sp_delta16 import identity


def save_npz_atomic(path, *, compressed=False, **arrays):
    """Publish a complete checkpoint without damaging an earlier one on interruption."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix="." + path.name, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            save = np.savez_compressed if compressed else np.savez
            save(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def statistics_key(source_paths, columns, rows, training_truth):
    """Bind cached statistics to the same scratch input, selected columns, rows and targets."""
    digest = hashlib.sha256()
    record = dict(
        schema="notebook04-ridge-statistics-v1",
        numpy=np.__version__,
        scipy=scipy.__version__,
        sources={k: identity(v) for k, v in source_paths.items()},
    )
    digest.update(json.dumps(record, sort_keys=True).encode())
    for array in (columns, rows, training_truth):
        array = np.ascontiguousarray(array)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def load_statistics(path, key):
    """Reuse only complete, matching normalization statistics."""
    try:
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["key"].item()) != key:
                return None
            return {
                name: saved[name]
                for name in ("norm", "feature_mean", "target_mean", "target_sd", "rhs", "diagonal")
            }
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return None


def release_ridge_memory(function):
    """Release solver frames even when a notebook retains an interrupted traceback."""

    @wraps(function)
    def run(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except BaseException as error:
            traceback.clear_frames(error.__traceback__)
            raise
        finally:
            gc.collect()
            # Return unused allocator pages after large B_chi blocks are freed.
            # This never releases arrays that are still in use.
            if sys.platform == "darwin":
                library = ctypes.CDLL(None)
                relief = getattr(library, "malloc_zone_pressure_relief", None)
                if relief is not None:
                    relief.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                    relief.restype = ctypes.c_size_t
                    relief(None, 0)

    return run


class SparseFeatureBlocks:
    """Expose selected PI columns as ordered, disk-backed CSR blocks for ridge fitting."""

    def __init__(
        self, features, columns, directory, cache_bytes=6 * 1024**3, *, name, progress=None
    ):
        """Materialize selected CSR columns and open bounded-cache memory maps."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.rows, self.n_columns = len(features), len(columns)
        meta_path = directory / f"{name}_matrix.json"
        if not meta_path.exists():
            capacity = sum(r["nnz"] for r in features.manifest["shards"])
            # A zero matrix is allowed; reserve one slot until final truncation.
            values = np.memmap(
                directory / f"{name}_values.bin",
                mode="w+",
                dtype=np.float32,
                shape=(max(1, capacity),),
            )
            indices = np.memmap(
                directory / f"{name}_indices.bin",
                mode="w+",
                dtype=np.int32,
                shape=(max(1, capacity),),
            )
            pointers = np.memmap(
                directory / f"{name}_indptr.bin", mode="w+", dtype=np.int64, shape=(self.rows + 1,)
            )
            pointers[0], used = 0, 0
            for record in features.manifest["shards"]:
                feature_block = sparse.load_npz(features.path / record["path"])[:, columns].tocsr()
                stop = used + feature_block.nnz
                values[used:stop], indices[used:stop] = feature_block.data, feature_block.indices
                pointers[record["start"] + 1 : record["stop"] + 1] = (
                    feature_block.indptr.astype(np.int64)[1:] + used
                )
                used = stop
                if progress is not None:
                    progress()
            for array in (values, indices, pointers):
                array.flush()
                array._mmap.close()
            for filename in (f"{name}_values.bin", f"{name}_indices.bin"):
                with (directory / filename).open("r+b") as stream:
                    stream.truncate(used * 4)
            meta_path.write_text(json.dumps(dict(rows=self.rows, columns=self.n_columns, nnz=used)))
        meta = json.loads(meta_path.read_text())
        if meta["rows"] != self.rows or meta["columns"] != self.n_columns:
            raise ValueError("Ridge scratch dimensions differ from the selected features")
        self.directory, self.name, self.meta = directory, name, meta
        self.source_paths = {
            key: directory / f"{name}_{key}"
            for key in ("matrix.json", "values.bin", "indices.bin", "indptr.bin")
        }
        self.arrays = []
        for field, dtype, count in [
            ("values", np.float32, meta["nnz"]),
            ("indices", np.int32, meta["nnz"]),
            ("indptr", np.int64, self.rows + 1),
        ]:
            path = directory / f"{name}_{field}.bin"
            self.arrays.append(
                np.memmap(path, mode="r", dtype=dtype, shape=(count,))
                if count
                else np.empty(0, dtype)
            )
        self.values, self.indices, self.pointers = self.arrays
        self.cache, self.cache_bytes, self.used_bytes = {}, int(cache_bytes), 0

    def chunks(self, rows, *, retain=False):
        """Yield ordered 512-row CSR blocks, retaining training blocks within the cache budget."""
        rows = np.asarray(rows)
        if rows.ndim != 1 or (
            len(rows)
            and (rows[0] < 0 or rows[-1] >= self.rows or np.any(np.diff(rows) != 1))
        ):
            raise ValueError("Ridge rows must be contiguous and ordered")
        for i in range(0, len(rows), 512):
            first, stop = int(rows[i]), int(rows[min(i + 512, len(rows)) - 1]) + 1
            key = (first, stop)
            feature_block = self.cache.get(key)
            if feature_block is None:
                lo, hi = int(self.pointers[first]), int(self.pointers[stop])
                feature_block = sparse.csr_matrix(
                    (
                        self.values[lo:hi],
                        self.indices[lo:hi],
                        (self.pointers[first : stop + 1] - lo).astype(np.int32),
                    ),
                    shape=(stop - first, self.n_columns),
                    copy=False,
                ).astype(np.float64)
                size = (
                    feature_block.data.nbytes
                    + feature_block.indices.nbytes
                    + feature_block.indptr.nbytes
                )
                if retain and self.used_bytes + size <= self.cache_bytes:
                    self.cache[key] = feature_block
                    self.used_bytes += size
            yield i, feature_block

    def __enter__(self):
        """Return the block reader for use in a context manager."""
        return self

    def __exit__(self, *exc):
        """Release cached blocks and close memory maps when leaving the context."""
        self.cache.clear()
        self.used_bytes = 0
        for array in self.arrays:
            mapping = getattr(array, "_mmap", None)
            if mapping is not None:
                mapping.close()
        self.arrays.clear()
        self.values = self.indices = self.pointers = None
