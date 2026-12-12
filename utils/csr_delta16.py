"""Lossless index codec, with local native compilation.

The codec leaves all
float32 feature values and CSR row/entry order unchanged. A native consumer can
walk compressed indices directly: column=first[row], then add delta[j].
"""
from dataclasses import dataclass
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np


def build_library(directory=None):
    """Compile only this small codec, not any experiment or input conversion."""
    source = Path(__file__).with_suffix('.c')
    compiler = os.environ.get('CC', 'clang')
    flags = ['-O3', '-std=c11', '-fPIC']
    specification = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                         flags=flags, system=platform.system(), machine=platform.machine(),
                         compiler=subprocess.check_output([compiler, '--version'], text=True).splitlines()[0])
    digest = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    folder = Path(directory) if directory else source.parent / 'native_build'
    folder.mkdir(parents=True, exist_ok=True)
    suffix = '.dylib' if sys.platform == 'darwin' else '.so'
    library = folder / f'csr_delta16_{digest}{suffix}'
    receipt_path = library.with_suffix('.json')
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if (receipt['specification'] != specification or receipt['library_sha256'] !=
                hashlib.sha256(library.read_bytes()).hexdigest()):
            raise ValueError('Delta16 codec differs from its build receipt')
    else:
        with tempfile.TemporaryDirectory(dir=folder, prefix='build.') as temporary:
            output = Path(temporary) / library.name
            command = [compiler, *flags, '-dynamiclib' if sys.platform == 'darwin' else '-shared',
                       str(source), '-o', str(output)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            receipt = dict(specification=specification,
                           library_sha256=hashlib.sha256(output.read_bytes()).hexdigest(), command=command)
            output.replace(library)
            record = Path(temporary) / 'build.json'
            record.write_text(json.dumps(receipt, indent=2) + '\n')
            record.replace(receipt_path)
    return library


@dataclass(frozen=True)
class EncodedBlock:
    columns: int
    pointers: np.ndarray
    mode: str
    payload: np.ndarray
    first_columns: np.ndarray | None

    @property
    def rows(self):
        return len(self.pointers) - 1

    @property
    def nnz(self):
        return len(self.payload)

    @property
    def storage_bytes(self):
        return (self.pointers.nbytes + self.payload.nbytes +
                (0 if self.first_columns is None else self.first_columns.nbytes))


class Delta16Codec:
    def __init__(self, library):
        self.library_path = Path(library)
        self.library = ctypes.CDLL(str(self.library_path.resolve()))
        signature = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                     ctypes.c_void_p]
        for name in ('csr_delta16_encode', 'csr_delta16_decode'):
            fn = getattr(self.library, name)
            fn.argtypes = signature
            fn.restype = ctypes.c_int

    @staticmethod
    def _array(value, dtype, name):
        result = np.asarray(value)
        if result.ndim != 1 or result.dtype != np.dtype(dtype):
            raise ValueError(f'{name} must be a one-dimensional {np.dtype(dtype)} array')
        return np.ascontiguousarray(result)

    def encode(self, pointers, indices, columns):
        pointers = self._array(pointers, np.int64, 'pointers')
        indices = self._array(indices, np.int32, 'indices')
        if len(pointers) < 1 or int(columns) != columns or not 0 <= columns <= np.iinfo(np.int32).max:
            raise ValueError('Invalid CSR dimensions')
        delta = np.empty(len(indices), dtype=np.uint16)
        first = np.empty(len(pointers) - 1, dtype=np.int32)
        status = self.library.csr_delta16_encode(len(first), len(indices), int(columns),
            pointers.ctypes.data, indices.ctypes.data, delta.ctypes.data, first.ctypes.data)
        if status < 0:
            raise ValueError(f'Invalid CSR input (native codec status {status})')
        pointers = pointers.copy()
        if status == 1:
            payload, mode = delta, 'delta16'
        else:
            payload, first, mode = indices.copy(), None, 'int32'
        for array in (pointers, payload, first):
            if array is not None:
                array.flags.writeable = False
        return EncodedBlock(int(columns), pointers, mode, payload, first)

    def decode(self, block):
        if block.mode == 'int32':
            return block.payload.copy()
        if block.mode != 'delta16' or block.first_columns is None:
            raise ValueError('Unknown or incomplete index encoding')
        pointers = self._array(block.pointers, np.int64, 'pointers')
        delta = self._array(block.payload, np.uint16, 'payload')
        first = self._array(block.first_columns, np.int32, 'first_columns')
        if len(pointers) != len(first) + 1:
            raise ValueError('Row pointer / first column count mismatch')
        result = np.empty(len(delta), dtype=np.int32)
        status = self.library.csr_delta16_decode(len(first), len(delta), block.columns,
            pointers.ctypes.data, delta.ctypes.data, first.ctypes.data, result.ctypes.data)
        if status != 1:
            raise ValueError(f'Corrupt compressed CSR block (native codec status {status})')
        return result
