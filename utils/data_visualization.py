"""Plot and validate the prepared chromatic point clouds."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .experiment_tools import load_json, load_npz

DATASET_COLORS = {
    "Bi512": ("Red cells", "Green cells"),
    "SMP_QM9": ("H", "C", "N", "O", "F"),
    "PDBbind_v2020": ("Protein pocket", "Ligand"),
    "DOCKGROUND": ("Receptor interface", "Ligand interface"),
    "SBU": ("Actor 0", "Actor 1"),
    "NTU60_Mutual": ("Actor 0", "Actor 1"),
    "ACDC": ("RV cavity", "LV myocardium", "LV cavity"),
}
DATASET_UNITS = {
    "Bi512": "simulation units",
    "SMP_QM9": "Å",
    "PDBbind_v2020": "Å",
    "DOCKGROUND": "Å",
    "SBU": "m",
    "NTU60_Mutual": "m",
    "ACDC": "cm",
}
PALETTE = ("#D74740", "#178654", "#377EB8", "#984EA3", "#E69F00")


def validate_coordinates(coordinates, n_colors):
    """Check coordinate arrays, colors, and frame offsets; return a summary."""
    required = {"points", "colors", "offsets"}
    if not required <= coordinates.keys():
        raise ValueError(f"Missing coordinate arrays: {sorted(required - coordinates.keys())}")
    points, colors, offsets = (
        np.asarray(coordinates[key]) for key in ("points", "colors", "offsets")
    )
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("points must have shape (N, 2) or (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError("points contain nonfinite coordinates")
    if colors.shape != (len(points),) or not np.issubdtype(colors.dtype, np.integer):
        raise ValueError("colors must be an integer vector with one entry per point")
    if np.any((colors < 0) | (colors >= n_colors)):
        raise ValueError(f"colors must lie in [0, {n_colors})")
    if offsets.ndim != 1 or len(offsets) < 2 or not np.issubdtype(offsets.dtype, np.integer):
        raise ValueError("offsets must be an integer vector with at least two boundaries")
    if offsets[0] != 0 or offsets[-1] != len(points) or np.any(np.diff(offsets) < 0):
        raise ValueError("offsets must be nondecreasing and span all points")
    return {
        "points": len(points),
        "dimension": points.shape[1],
        "frames": len(offsets) - 1,
        "frame_sizes": np.diff(offsets).tolist(),
        "color_counts": np.bincount(colors, minlength=n_colors).tolist(),
    }


def load_prepared_sample(data_root, dataset, sample_index=0, context_index=0):
    if dataset not in DATASET_COLORS:
        raise ValueError(f"Unknown dataset: {dataset}")
    folder = Path(data_root) / dataset
    rows = load_json(folder / "encoding_manifest.json")["rows"]
    if not 0 <= sample_index < len(rows):
        raise IndexError(f"sample_index must be in [0, {len(rows)})")
    row = rows[sample_index]
    if not 0 <= context_index < len(row["diagrams"]):
        raise IndexError(f"context_index must be in [0, {len(row['diagrams'])})")
    entry = row["diagrams"][context_index]
    coordinates = load_npz(folder / "Coordinates" / entry["path"])
    summary = validate_coordinates(coordinates, len(DATASET_COLORS[dataset]))
    frame = entry.get("frame", 0)
    if not 0 <= frame < summary["frames"]:
        raise ValueError(f"Manifest references unavailable frame {frame}")
    start, stop = coordinates["offsets"][frame : frame + 2]
    points, colors = coordinates["points"][start:stop], coordinates["colors"][start:stop]
    summary.update(
        dataset=dataset,
        sample_id=row["id"],
        sample_index=sample_index,
        context_index=context_index,
        contexts=len(row["diagrams"]),
        selected_points=len(points),
        selected_color_counts=np.bincount(colors, minlength=len(DATASET_COLORS[dataset])).tolist(),
    )
    if "source_frames" in coordinates:
        summary["source_frame"] = int(coordinates["source_frames"][frame])
    return points, colors, summary


def plot_prepared_sample(
    data_root,
    dataset,
    sample_index=0,
    context_index=0,
    *,
    as_3d=True,
    elevation=25,
    azimuth=45,
    ax=None,
):
    """Plot one prepared sample and return its figure, axes, and validation summary."""
    points, colors, summary = load_prepared_sample(data_root, dataset, sample_index, context_index)
    if ax is None:
        figure = plt.figure(figsize=(7, 6), layout="constrained")
        ax = figure.add_subplot(111, projection="3d" if as_3d else None)
    else:
        figure = ax.figure
        if hasattr(ax, "zaxis") != as_3d:
            raise ValueError("ax projection must match as_3d")
    displayed = (
        np.column_stack([points, np.zeros(len(points))])
        if points.shape[1] == 2 and as_3d
        else points
    )
    for color, label in enumerate(DATASET_COLORS[dataset]):
        selected = displayed[colors == color]
        components = [selected[:, axis] for axis in range(3 if as_3d else 2)]
        ax.scatter(
            *components,
            s=12,
            color=PALETTE[color],
            alpha=0.8,
            label=f"{label} (n={len(selected)})",
            linewidths=0,
        )
    units = DATASET_UNITS[dataset]
    ax.set_xlabel(f"x ({units})")
    ax.set_ylabel(f"y ({units})")
    if as_3d:
        ax.set_zlabel(f"z ({units})")
        ax.view_init(elev=elevation, azim=azimuth)
        ax.set_box_aspect((1, 1, 1))
    else:
        ax.set_aspect("equal", adjustable="box")
    if len(displayed):
        visible = displayed[:, : 3 if as_3d else 2]
        center = (visible.min(0) + visible.max(0)) / 2
        radius = max(float(np.ptp(visible, axis=0).max()) * 0.55, 1e-6)
        for axis, setter in enumerate(
            [ax.set_xlim, ax.set_ylim] + ([ax.set_zlim] if as_3d else [])
        ):
            setter(center[axis] - radius, center[axis] + radius)
    else:
        ax.text2D(
            0.5, 0.5, "Empty frame (retained)", transform=ax.transAxes, ha="center"
        ) if as_3d else ax.text(
            0.5, 0.5, "Empty frame (retained)", transform=ax.transAxes, ha="center"
        )
    suffix = " · 2D cloud at z=0" if as_3d and points.shape[1] == 2 else ""
    ax.set_title(
        f"{dataset} · {summary['sample_id']}\nContext {context_index + 1}/{summary['contexts']}{suffix}"
    )
    ax.legend(loc="upper left", fontsize=8)
    return figure, ax, summary


def plot_prepared_overview(data_root, datasets=None):
    """Plot one sample per benchmark and return the figure and validation summaries."""
    if datasets is None:
        datasets = [
            name
            for name in DATASET_COLORS
            if (Path(data_root) / name / "encoding_manifest.json").is_file()
        ]
    datasets = list(datasets)
    if not datasets:
        raise FileNotFoundError(f"No prepared benchmarks in {data_root}; run preprocessing first")
    figure = plt.figure(figsize=(14, 6 * ((len(datasets) + 1) // 2)), layout="constrained")
    summaries = []
    for index, dataset in enumerate(datasets):
        ax = figure.add_subplot((len(datasets) + 1) // 2, 2, index + 1, projection="3d")
        _, _, summary = plot_prepared_sample(data_root, dataset, ax=ax)
        summaries.append(summary)
    return figure, summaries
