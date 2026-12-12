"""Explicit, atomic, single-worker preparation of lossless SP index storage.

Float32 values are never read, copied, rounded, or rewritten. Incomplete output
is rejected on later invocations and left for deliberate inspection/removal.
"""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from .csr_delta16 import Delta16Codec, build_library

SCHEMA = 'urp-csr-delta16-v1'
BLOCK_ROWS = 512


def identity(path, *, include_path=True):
    path = Path(path)
    st = path.stat()
    result = dict(bytes=st.st_size, mtime_ns=st.st_mtime_ns,
                  ctime_ns=st.st_ctime_ns, device=st.st_dev, inode=st.st_ino)
    if include_path:
        result['path'] = str(path.resolve())
    return result


def _json(path, record):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _read_exact(fd, count, offset):
    parts = []
    while count:
        part = os.pread(fd, count, offset)
        if not part:
            raise EOFError(f'Unexpected end of indices file at offset {offset}')
        parts.append(part)
        count -= len(part)
        offset += len(part)
    return b''.join(parts) if len(parts) != 1 else parts[0]


def _write_array(stream, array, digest):
    view = memoryview(np.ascontiguousarray(array)).cast('B')
    digest.update(view)
    while len(view):
        written = stream.write(view)
        if written is None or written <= 0:
            raise OSError('Unable to write encoded block')
        view = view[written:]


def _is_canonical(pointers, indices):
    if len(indices) < 2:
        return True
    invalid = indices[1:] <= indices[:-1]
    boundaries = pointers[1:-1]
    boundaries = boundaries[(boundaries > 0) & (boundaries < len(indices))]
    invalid[boundaries - 1] = False
    return not bool(np.any(invalid))


def load_receipt(destination, expected_sources=None):
    """Fast immutable-file checks only; no scan of the large encoded payload."""
    destination = Path(destination)
    receipt = json.loads((destination / 'complete.json').read_text())
    if receipt.get('schema') != SCHEMA or receipt.get('complete') is not True:
        raise ValueError('Missing or incompatible complete delta16 receipt')
    for record in receipt['sources'].values():
        if identity(record['path']) != record:
            raise ValueError(f'Source changed: {record["path"]}')
    if expected_sources is not None and receipt['sources'] != expected_sources:
        raise ValueError('Existing delta16 cache belongs to different source files')
    for name, record in receipt['outputs'].items():
        if identity(destination / name, include_path=False) != record['identity']:
            raise ValueError(f'Encoded output changed: {name}')
    return receipt


def prepare(
    work, metadata, destination=None, *, progress_every=16, build_dir=None,
    source_prefix="", verbose=False, progress=None,
):
    started = time.perf_counter()
    work, metadata = Path(work).resolve(), Path(metadata).resolve()
    destination = Path(destination).resolve() if destination else work / 'delta16'
    staging = destination.with_name('.' + destination.name + '.partial')
    source_paths = {name: work / (source_prefix + name) for name in
                    ('matrix.json', 'values.bin', 'indices.bin', 'indptr.bin')}
    source_paths['split_metadata'] = metadata
    sources = {name: identity(path) for name, path in source_paths.items()}
    if staging.exists():
        raise FileExistsError(f'Incomplete preparation exists; refusing reuse: {staging}')
    if destination.exists():
        return load_receipt(destination, expected_sources=sources)
    matrix = json.loads((source_paths['matrix.json']).read_text())
    matrix = {key: int(matrix[key]) for key in ('rows', 'columns', 'nnz')}
    rows, columns, nnz = matrix['rows'], matrix['columns'], matrix['nnz']
    if min(matrix.values()) < 0 or columns > np.iinfo(np.int32).max:
        raise ValueError('Invalid matrix dimensions')
    for name, expected in [('values.bin', nnz * 4), ('indices.bin', nnz * 4),
                           ('indptr.bin', (rows + 1) * 8)]:
        if sources[name]['bytes'] != expected:
            raise ValueError(f'Unexpected source file length: {name}')
    ptr = np.fromfile(source_paths['indptr.bin'], dtype=np.int64)
    if ptr[0] != 0 or ptr[-1] != nnz or np.any(ptr[1:] < ptr[:-1]):
        raise ValueError('Invalid global CSR pointers')
    with np.load(metadata, allow_pickle=False) as archive:
        split = archive['split']
    if split.ndim != 1 or len(split) != rows:
        raise ValueError('Split metadata does not match matrix rows')
    train = np.flatnonzero(split == 'train')
    if not np.array_equal(train, np.arange(len(train))):
        raise ValueError('Expected the unchanged contiguous training prefix')
    train_stop = len(train)
    counts = {str(name): int(count) for name, count in
              zip(*np.unique(split, return_counts=True))}
    codec = Delta16Codec(build_library(build_dir))
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir()  # Exclusive preparation lock; deliberately left on failure.
    _json(staging / 'preparation.json', dict(schema=SCHEMA, sources=sources,
          matrix=matrix, process=os.getpid(), complete=False))
    outputs = {}
    blocks = []
    source_index_digest = hashlib.sha256()
    delta_digest, first_digest = hashlib.sha256(), hashlib.sha256()
    fallback_train_nnz = 0
    fd = None
    try:
        fd = os.open(source_paths['indices.bin'], os.O_RDONLY)
        with (staging / 'delta16.bin').open('wb', buffering=0) as delta_file, \
             (staging / 'row_first_i32.bin').open('wb', buffering=0) as first_file:
            for number, first in enumerate(range(0, rows, BLOCK_ROWS)):
                stop = min(first + BLOCK_ROWS, rows)
                lo, hi = int(ptr[first]), int(ptr[stop])
                raw = _read_exact(fd, (hi - lo) * 4, lo * 4)
                source_index_digest.update(raw)
                original = np.frombuffer(raw, dtype=np.int32)
                local_ptr = ptr[first:stop + 1] - lo
                block_started = time.perf_counter()
                encoded = codec.encode(local_ptr, original, columns)
                decoded = codec.decode(encoded)
                if not np.array_equal(decoded, original):
                    raise ValueError(f'Lossless round-trip failed for block {number}')
                if encoded.mode == 'delta16':
                    delta = encoded.payload
                    first_columns = encoded.first_columns
                    canonical = True
                else:
                    # These slots are explicitly ignored by readers. The
                    # original int32 file remains the source for this block.
                    delta = np.zeros(hi - lo, dtype=np.uint16)
                    first_columns = np.full(stop - first, -1, dtype=np.int32)
                    canonical = _is_canonical(local_ptr, original)
                    if first < train_stop:
                        fallback_train_nnz += int(ptr[min(stop, train_stop)]) - lo
                _write_array(delta_file, delta, delta_digest)
                _write_array(first_file, first_columns, first_digest)
                blocks.append(dict(block=number, first=first, stop=stop, lo=lo, hi=hi,
                    mode=encoded.mode, roundtrip_exact=True,
                    source_canonical=canonical,
                    fallback_reason=(None if encoded.mode == 'delta16' else
                                     'gap_exceeds_uint16' if canonical else 'noncanonical'),
                    seconds=time.perf_counter() - block_started))
                # Release every large temporary before the next block read.
                del raw, original, encoded, decoded, delta, first_columns
                if progress is not None:
                    progress()
                if verbose and progress_every and (
                    (number + 1) % progress_every == 0 or stop == rows
                ):
                    print(json.dumps(dict(event='delta16_preparation', blocks=number + 1,
                        total_blocks=(rows + BLOCK_ROWS - 1) // BLOCK_ROWS,
                        rows=stop, nnz=hi, seconds=time.perf_counter() - started)), flush=True)
            for stream in (delta_file, first_file):
                stream.flush()
                os.fsync(stream.fileno())
        if {name: identity(path) for name, path in source_paths.items()} != sources:
            raise ValueError('Source files changed during delta16 preparation')
        train_nnz = int(ptr[train_stop])
        train_bytes = train_nnz * 6 + fallback_train_nnz * 2 + train_stop * 4 + (train_stop + 1) * 8
        manifest = dict(schema=SCHEMA, matrix=matrix, block_rows=BLOCK_ROWS,
            values_reference=str(source_paths['values.bin']), values_dtype='float32',
            indices_fallback_reference=str(source_paths['indices.bin']),
            pointers_reference=str(source_paths['indptr.bin']), pointers_dtype='int64',
            delta_dtype='uint16', first_column_dtype='int32',
            blocks=blocks, fallback_blocks=[b['block'] for b in blocks if b['mode'] == 'int32'],
            all_source_blocks_canonical=all(b['source_canonical'] for b in blocks),
            train=dict(first=0, stop=train_stop, nnz=train_nnz,
                fallback_nnz=fallback_train_nnz, split_counts=counts,
                expected_working_bytes=train_bytes,
                expected_working_gib=train_bytes / 1024**3,
                footprint_scope='float32 values + used index ranges + first columns + row pointers; excludes solver, ignored delta fallback slots, and OS overhead'),
            roundtrip_verified_blocks=len(blocks), values_copied=False)
        _json(staging / 'manifest.json', manifest)
        expected_sizes = {'delta16.bin': nnz * 2, 'row_first_i32.bin': rows * 4}
        for name, digest in [('delta16.bin', delta_digest), ('row_first_i32.bin', first_digest)]:
            if (staging / name).stat().st_size != expected_sizes[name]:
                raise ValueError(f'Incomplete encoded output: {name}')
            outputs[name] = dict(identity=identity(staging / name, include_path=False),
                                 sha256=digest.hexdigest())
        manifest_path = staging / 'manifest.json'
        outputs['manifest.json'] = dict(identity=identity(manifest_path, include_path=False),
            sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
        record = dict(schema=SCHEMA, complete=True, sources=sources, outputs=outputs,
            matrix=matrix, train=manifest['train'], block_rows=BLOCK_ROWS,
            blocks=len(blocks), fallback_blocks=manifest['fallback_blocks'],
            all_source_blocks_canonical=manifest['all_source_blocks_canonical'],
            original_indices_sha256=source_index_digest.hexdigest(),
            every_block_roundtrip_exact=True, float_values_read_or_copied=False,
            seconds=time.perf_counter() - started,
            code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                (Path(__file__), Path(__file__).with_name('csr_delta16.py'),
                 Path(__file__).with_name('csr_delta16.c'))})
        _json(staging / 'complete.json', record)  # Completeness is published last.
        if destination.exists():
            raise FileExistsError('Output appeared during preparation; refusing overwrite')
        staging.rename(destination)
        return load_receipt(destination, expected_sources=sources)
    except BaseException as exc:
        if staging.exists():
            _json(staging / 'failure.json', dict(error=repr(exc), blocks_completed=len(blocks),
                  seconds=time.perf_counter() - started, complete=False))
        raise
    finally:
        if fd is not None:
            os.close(fd)
