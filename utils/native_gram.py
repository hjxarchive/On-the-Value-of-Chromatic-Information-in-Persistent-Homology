"""Ordered sparse Gram products from lossless, compact on-disk CSR storage.

The original float32 values are read by large positional reads and promoted
inside the native kernel. Only the compact row pointers and first columns stay
resident. Each caller still owns the original 512-row partition and reduction.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import scipy
from scipy import sparse

from .prepare_sp_delta16 import BLOCK_ROWS, identity, load_receipt, prepare


FLAGS = ["-O3", "-std=c11", "-fno-fast-math", "-ffp-contract=on", "-fPIC"]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_exact(fd, count, offset):
    if not count:
        return b""
    parts = []
    while count:
        part = os.pread(fd, count, offset)
        if not part:
            raise EOFError("Truncated immutable CSR input")
        parts.append(part)
        count -= len(part)
        offset += len(part)
    return parts[0] if len(parts) == 1 else b"".join(parts)


class NativeArithmeticMismatch(RuntimeError):
    """The local compiler does not reproduce installed SciPy arithmetic."""


class _NativeKernel:
    """Build immutable, source-keyed libraries and check installed SciPy parity."""

    def __init__(self, directory):
        source = Path(__file__).with_suffix(".c")
        compiler = os.environ.get("CC", "clang")
        compiler_version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
        specification = dict(source_sha256=_sha(source), flags=FLAGS,
                             compiler=compiler_version, system=platform.system(),
                             machine=platform.machine())
        key = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
        directory = Path(directory) / key
        directory.mkdir(parents=True, exist_ok=True)
        library = directory / ("gram.dylib" if sys.platform == "darwin" else "gram.so")
        receipt_path = directory / "build.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["specification"] != specification or receipt["library_sha256"] != _sha(library):
                raise ValueError("Native Gram library differs from its build receipt")
        else:
            # A new source/compiler identity gets a new path, so no loaded
            # library is overwritten when another experiment is running.
            with tempfile.TemporaryDirectory(dir=directory, prefix="build.") as temporary:
                output = Path(temporary) / library.name
                command = [compiler, *FLAGS,
                           "-dynamiclib" if sys.platform == "darwin" else "-shared",
                           str(source), "-o", str(output)]
                subprocess.run(command, check=True, capture_output=True, text=True)
                receipt = dict(specification=specification, library_sha256=_sha(output), command=command)
                output.replace(library)
                record = Path(temporary) / "build.json"
                record.write_text(json.dumps(receipt, indent=2) + "\n")
                record.replace(receipt_path)
        self.receipt_path = receipt_path
        self.receipt_sha256 = _sha(receipt_path)
        self.library = ctypes.CDLL(str(library))  # CDLL releases the GIL.
        f32, i32, u16, f64 = [ctypes.POINTER(t) for t in
                              (ctypes.c_float, ctypes.c_int32, ctypes.c_uint16, ctypes.c_double)]
        self.raw = self.library.urp_fused_csr_gram
        self.raw.argtypes = [f32, i32, i32, ctypes.c_int64, ctypes.c_int32, f64, f64]
        self.raw.restype = ctypes.c_int
        self.delta = self.library.urp_fused_csr_gram_delta16
        self.delta.argtypes = [f32, u16, i32, i32, ctypes.c_int64, ctypes.c_int32, f64, f64]
        self.delta.restype = ctypes.c_int
        self._verify_arithmetic()

    def gram(self, values, indices, pointers, shape, v, first_columns=None):
        out = np.zeros((shape[1], v.shape[1]), dtype=np.float64)
        def pointer(array, dtype):
            return array.ctypes.data_as(ctypes.POINTER(dtype))
        args = [pointer(values, ctypes.c_float)]
        if first_columns is None:
            function = self.raw
            args += [pointer(indices, ctypes.c_int32)]
        else:
            function = self.delta
            args += [pointer(indices, ctypes.c_uint16), pointer(first_columns, ctypes.c_int32)]
        args += [pointer(pointers, ctypes.c_int32), shape[0], v.shape[1],
                 pointer(v, ctypes.c_double), pointer(out, ctypes.c_double)]
        status = function(*args)
        if status:
            raise RuntimeError(f"Native Gram failed with status {status}")
        return out

    def _verify_arithmetic(self):
        # Compilation flags and CPU instructions can differ across platforms.
        # Refuse unvalidated arithmetic rather than weakening the comparison.
        rng = np.random.default_rng(761204)
        dense = rng.normal(size=(17, 29)).astype(np.float32)
        dense[rng.random(dense.shape) < .6] = 0
        x = sparse.csr_matrix(dense)
        delta = np.empty(x.nnz, dtype=np.uint16)
        first = np.full(x.shape[0], -1, dtype=np.int32)
        for row in range(x.shape[0]):
            lo, hi = x.indptr[row:row + 2]
            if lo < hi:
                first[row] = x.indices[lo]
                delta[lo] = 0
                delta[lo + 1:hi] = np.diff(x.indices[lo:hi])
        for targets in (1, 5, 12):
            v = rng.normal(size=(x.shape[1], targets))
            a = x.astype(np.float64)
            expected = a.T @ (a @ v)
            for first_columns, indices in ((None, x.indices), (first, delta)):
                actual = self.gram(x.data, indices, x.indptr, x.shape, v, first_columns)
                if not np.array_equal(actual.view(np.uint64), expected.view(np.uint64)):
                    raise NativeArithmeticMismatch("Native Gram does not match installed SciPy bitwise")


class NativeGramReader:
    """Read original values and lossless indices without retaining float64 CSR.

    ``metadata_path`` is only needed to prepare a missing cache. Existing caches
    verify their original split metadata and every recorded file identity.
    Noncanonical fallback blocks use the original SciPy reconstruction.
    """

    def __init__(
        self, work, meta, *, metadata_path=None, source_prefix="", verbose=False, progress=None
    ):
        self._fds = {}
        self._closed = False
        self.work = Path(work).resolve()
        self.meta = {key: int(meta[key]) for key in ("rows", "columns", "nnz")}
        self.source_paths = {name: self.work / (source_prefix + name) for name in
                             ("matrix.json", "values.bin", "indices.bin", "indptr.bin")}
        self.destination = self.work / (source_prefix + "delta16")
        self._native_blocks = 0
        self._scipy_blocks = 0
        self.kernel = _NativeKernel(self.work / "native_build")
        if not self.destination.exists():
            if metadata_path is None:
                raise ValueError("Split metadata is required to prepare missing delta16 input")
            prepare(
                self.work, metadata_path, self.destination,
                build_dir=self.work / "native_build" / "codec", source_prefix=source_prefix,
                verbose=verbose, progress=progress,
            )
        expected_sources = {name: identity(self.source_paths[name]) for name in
                            ("matrix.json", "values.bin", "indices.bin", "indptr.bin")}
        if metadata_path is not None:
            expected_sources["split_metadata"] = identity(metadata_path)
            receipt = load_receipt(self.destination, expected_sources=expected_sources)
        else:
            receipt = load_receipt(self.destination)
            if any(receipt["sources"].get(k) != v for k, v in expected_sources.items()):
                raise ValueError("Delta16 receipt refers to different scratch inputs")
        self.receipt = receipt
        if receipt["matrix"] != self.meta or receipt["block_rows"] != BLOCK_ROWS:
            raise ValueError("Delta16 matrix metadata or partition differs")
        if receipt.get("every_block_roundtrip_exact") is not True:
            raise ValueError("Delta16 preparation lacks exact round-trip verification")
        manifest_path = self.destination / "manifest.json"
        if _sha(manifest_path) != receipt["outputs"]["manifest.json"]["sha256"]:
            raise ValueError("Delta16 manifest checksum differs")
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest["matrix"] != self.meta or self.manifest["block_rows"] != BLOCK_ROWS:
            raise ValueError("Delta16 manifest matrix or partition differs")
        self.pointers = np.fromfile(self.source_paths["indptr.bin"], dtype=np.int64)
        self.first_columns = np.fromfile(self.destination / "row_first_i32.bin", dtype=np.int32)
        if (self.pointers.shape != (self.meta["rows"] + 1,)
                or self.first_columns.shape != (self.meta["rows"],)
                or self.pointers[0] != 0 or self.pointers[-1] != self.meta["nnz"]
                or np.any(np.diff(self.pointers) < 0)):
            raise ValueError("Delta16 row metadata differs from the source matrix")
        self.blocks = self.manifest["blocks"]
        expected_count = (self.meta["rows"] + BLOCK_ROWS - 1) // BLOCK_ROWS
        if len(self.blocks) != expected_count:
            raise ValueError("Delta16 block count differs")
        for number, block in enumerate(self.blocks):
            first, stop = number * BLOCK_ROWS, min((number + 1) * BLOCK_ROWS, self.meta["rows"])
            if (block["block"] != number or block["first"] != first or block["stop"] != stop
                    or block["lo"] != int(self.pointers[first])
                    or block["hi"] != int(self.pointers[stop])
                    or block["mode"] not in ("delta16", "int32")
                    or block.get("roundtrip_exact") is not True):
                raise ValueError("Invalid delta16 block manifest")
        self.pointers.flags.writeable = False
        self.first_columns.flags.writeable = False
        try:
            for label, path in (("values", self.source_paths["values.bin"]),
                                ("indices", self.source_paths["indices.bin"]),
                                ("delta", self.destination / "delta16.bin")):
                self._fds[label] = os.open(path, os.O_RDONLY)
        except BaseException:
            self.close()
            raise

    def gram(self, rows, v):
        if self._closed:
            raise ValueError("Native Gram reader is closed")
        rows = np.asarray(rows)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or len(rows) == 0
                or rows[0] < 0 or rows[-1] >= self.meta["rows"]
                or np.any(np.diff(rows.astype(np.int64, copy=False)) != 1)):
            raise ValueError("Gram rows must be nonempty, contiguous, and ordered")
        if (not isinstance(v, np.ndarray) or v.dtype != np.float64 or v.ndim != 2
                or not v.flags.c_contiguous or v.shape[0] != self.meta["columns"]
                or not 1 <= v.shape[1] <= np.iinfo(np.int32).max):
            raise ValueError("Gram vectors must be C-contiguous float64 with the original columns")
        first, stop = int(rows[0]), int(rows[-1]) + 1
        lo, hi = int(self.pointers[first]), int(self.pointers[stop])
        if hi - lo > np.iinfo(np.int32).max:
            raise ValueError("Gram block exceeds original local int32 pointer capacity")
        pointers = (self.pointers[first:stop + 1] - lo).astype(np.int32)
        values = np.frombuffer(_read_exact(self._fds["values"], (hi - lo) * 4, lo * 4), dtype=np.float32)
        records = self.blocks[first // BLOCK_ROWS:(stop - 1) // BLOCK_ROWS + 1]
        shape = (stop - first, self.meta["columns"])
        if all(block["mode"] == "delta16" for block in records):
            deltas = np.frombuffer(_read_exact(self._fds["delta"], (hi - lo) * 2, lo * 2), dtype=np.uint16)
            result = self.kernel.gram(values, deltas, pointers, shape, v, self.first_columns[first:stop])
            self._native_blocks += 1
            return result
        indices = np.frombuffer(_read_exact(self._fds["indices"], (hi - lo) * 4, lo * 4), dtype=np.int32)
        if all(block.get("source_canonical") is True for block in records):
            self._native_blocks += 1
            return self.kernel.gram(values, indices, pointers, shape, v)
        a = sparse.csr_matrix((values, indices, pointers), shape=shape, copy=False).astype(np.float64)
        self._scipy_blocks += 1
        return a.T @ (a @ v)

    def report(self):
        return dict(strategy="lossless delta16; large pread; float32 storage and double arithmetic",
                    block_rows=BLOCK_ROWS, retained_float64_bytes=0,
                    directory=str(self.destination), native_blocks=self._native_blocks,
                    scipy_fallback_blocks=self._scipy_blocks,
                    train_working_bytes=self.receipt["train"]["expected_working_bytes"],
                    fallback_blocks=self.receipt["fallback_blocks"],
                    completion_sha256=_sha(self.destination / "complete.json"),
                    build_receipt=str(self.kernel.receipt_path),
                    build_receipt_sha256=self.kernel.receipt_sha256,
                    scipy=scipy.__version__)

    def close(self):
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        self._closed = True

    def __del__(self):
        self.close()


def prepare_native_gram(
    work, meta, *, metadata_path, source_prefix="", verbose=False, progress=None
):
    """Prepare missing compact inputs, then open them if exact native arithmetic is available."""
    compiler = os.environ.get("CC", "clang")
    if not hasattr(os, "pread") or shutil.which(compiler) is None:
        print("SP_chi ridge: using standard computation", flush=True)
        if verbose:
            print("Native acceleration requires POSIX and a C compiler.", flush=True)
        return None
    try:
        return NativeGramReader(
            work, meta, metadata_path=metadata_path, source_prefix=source_prefix,
            verbose=verbose, progress=progress,
        )
    except (subprocess.CalledProcessError, NativeArithmeticMismatch) as error:
        print("SP_chi ridge: using standard computation", flush=True)
        if verbose:
            print(f"Native acceleration unavailable: {type(error).__name__}", flush=True)
        return None
