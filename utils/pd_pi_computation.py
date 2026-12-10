"""Compute six-packs and persistence images; read the resulting feature matrices."""

from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.special import ndtr
from .experiment_tools import load_npz, load_json
import chalc
import phimaker


INTERVAL_FILTER_RULE = "finite death-birth > where(abs(death)>0.01,1e-8,1e-12) + 1e-5*abs(death); essential intervals retained"


def filter_intervals(intervals):
    """Remove short finite intervals while retaining essential intervals."""
    diagram = np.asarray(intervals, dtype=np.float64).reshape(-1, 2)
    finite = np.isfinite(diagram[:, 1])
    birth, death = diagram[finite].T
    tolerance = np.where(np.abs(death) > 0.01, 1e-8, 1e-12) + 1e-5 * np.abs(death)
    retained = ~finite
    retained[finite] = death - birth > tolerance
    return diagram[retained]


PI_PIXEL_SIZE = 0.1
PI_VARIANCE = 0.05
PI_PADDING_STD = 6
PI_BATCH_SIZE = 256
PI_STD = np.sqrt(PI_VARIANCE)


def encode_pi_component(key, intervals, grid, dtype=np.float32):
    """Encode a diagram as a persistence image using persistence-weighted Gaussian kernels."""
    average_birth_axis = key.endswith("H0") and key.split("__")[-2] != "kernel"
    degree_grid = grid["degrees"][key.split("__H")[-1]]
    n_birth_bins = 1 if average_birth_axis else degree_grid["birth_bins"]
    n_persistence_bins = degree_grid["persistence_bins"]
    finite_intervals = intervals[np.isfinite(intervals[:, 1])]
    birth_edges = np.arange(n_birth_bins, dtype=np.float64) * PI_PIXEL_SIZE
    persistence_edges = np.arange(n_persistence_bins, dtype=np.float64) * PI_PIXEL_SIZE
    image = np.zeros((n_birth_bins, n_persistence_bins), dtype=np.float64)
    for start in range(0, len(finite_intervals), PI_BATCH_SIZE):
        birth = finite_intervals[start : start + PI_BATCH_SIZE, 0, None]
        persistence = finite_intervals[start : start + PI_BATCH_SIZE, 1, None] - birth
        birth_integrals = (
            (ndtr((1 - birth) / PI_STD) - ndtr(-birth / PI_STD)) / (1 / PI_PIXEL_SIZE)
            if average_birth_axis
            else ndtr((birth_edges[None, :] + PI_PIXEL_SIZE - birth) / PI_STD)
            - ndtr((birth_edges[None, :] - birth) / PI_STD)
        )
        persistence_integrals = ndtr(
            (persistence_edges[None, :] + PI_PIXEL_SIZE - persistence) / PI_STD
        ) - ndtr((persistence_edges[None, :] - persistence) / PI_STD)
        image += (birth_integrals * persistence).T @ persistence_integrals
    return image.ravel().astype(dtype)


class FeatureMatrix:
    """Read selected rows and columns from the stored PI matrix."""

    def __init__(self, path, cache_shards=2, *, validate=False):
        self.path = Path(path)
        self.manifest = load_json(self.path / "manifest.json")
        if validate and not self.manifest.get("complete"):
            raise ValueError("Not a complete lossless feature package")
        self.shape = tuple(self.manifest["shape"])
        self.dtype = np.dtype(self.manifest["dtype"])
        self.ndim = 2

        def read_shard(i, folder=self.path, shards=self.manifest["shards"]):
            record = shards[i]
            value = sparse.load_npz(folder / record["path"])
            if validate and value.shape != (record["stop"] - record["start"], self.shape[1]):
                raise ValueError("Feature shard has unexpected shape")
            return value

        self._shard = lru_cache(maxsize=cache_shards)(read_shard)
        self._stops = np.array([r["stop"] for r in self.manifest["shards"]])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        """Return the Cartesian product of the selected rows and columns."""
        rows, cols = key if isinstance(key, tuple) else (key, slice(None))
        row_scalar = np.isscalar(rows)
        col_scalar = np.isscalar(cols)
        rows = np.atleast_1d(np.arange(self.shape[0])[rows])
        cols = np.atleast_1d(np.arange(self.shape[1])[cols])
        result = np.empty((len(rows), len(cols)), self.dtype)
        shard_ids = np.searchsorted(self._stops, rows, side="right")
        for i in np.unique(shard_ids):
            positions = np.flatnonzero(shard_ids == i)
            first = self.manifest["shards"][int(i)]["start"]
            result[positions] = self._shard(int(i))[rows[positions] - first][:, cols].toarray()
        if row_scalar:
            result = result[0]
        if col_scalar:
            result = result[..., 0]
        return result


def load_training_grid(name, tag, *, grid_root):
    return load_npz(Path(grid_root) / name / f"{tag}.npz")


SIX_PACK_ENTRIES = ("domain", "kernel", "image", "cokernel", "relative")


def configure_phimaker_threads():
    if not hasattr(phimaker, "_notebook_native_sixpack"):
        phimaker._notebook_native_sixpack = phimaker.sixpack_from_inclusion

        def one_thread(*args, **kwargs):
            kwargs["num_threads"] = 1
            return phimaker._notebook_native_sixpack(*args, **kwargs)

        phimaker.sixpack_from_inclusion = one_thread


def six_pack_keys(n_colors, dimension):
    return [f"codomain__H{q}" for q in range(dimension)] + [
        f"sub{c}__{group}__H{q}"
        for c in range(n_colors)
        for group in SIX_PACK_ENTRIES
        for q in range(dimension + (group == "relative"))
    ]


def compute_six_pack(points, color_labels, n_colors, dimension=None):
    """Compute color-versus-rest six-packs over F2 in radius units."""
    configure_phimaker_threads()

    coordinates = np.asarray(points, dtype=np.float64)
    point_colors = np.asarray(color_labels, dtype=np.uint16)
    dimension = coordinates.shape[1] if dimension is None else dimension

    if len(coordinates) == 0:
        keys = six_pack_keys(n_colors, dimension)
        return {key: np.empty((0, 2), dtype=np.float64) for key in keys}

    coordinates = coordinates - coordinates.mean(axis=0)
    result = {}

    for color in range(n_colors):
        binary = np.where(point_colors == color, 0, 1).astype(np.uint16)
        filtration = chalc.chromatic.delaunay_cech(
            np.asfortranarray(coordinates.T),
            binary,
            max_num_threads=1,
        )
        inclusion = chalc.morphisms.SubChromaticInclusion(
            filtration,
            [0] if np.any(point_colors == color) else [],
        )
        pack = inclusion.sixpack(
            max_homological_degree=dimension,
            get_representatives=False,
        )

        groups = (("codomain",) if color == 0 else ()) + SIX_PACK_ENTRIES
        for group in groups:
            prefix = "codomain" if group == "codomain" else f"sub{color}__{group}"
            for q in range(dimension + (group == "relative")):
                bars = np.asarray(
                    getattr(pack, group).intervals(q),
                    dtype=np.float64,
                ).reshape(-1, 2)
                result[f"{prefix}__H{q}"] = bars[bars[:, 1] > bars[:, 0]]

    return result
