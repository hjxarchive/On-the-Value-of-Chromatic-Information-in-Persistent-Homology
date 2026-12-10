"""Run paths, file reading and writing, and output naming for the reproduction notebooks."""

import os
from pathlib import Path
from types import SimpleNamespace
from threadpoolctl import threadpool_limits
import csv
import gzip
import json
import numpy as np
import shutil

DEFAULT_RUN_NAME = "reproduction"
DEFAULT_WORKERS = 4
RUN_DIRECTORIES = {
    "data_root": "preprocessed_data/datasets",
    "pd_root": "preprocessed_data/persistence_diagrams",
    "pi_root": "preprocessed_data/persistence_images",
    "training_grids": "preprocessed_data/training_grids",
    "bi512_predictions": "main/predictions/bi512",
    "benchmark_predictions": "main/predictions/real_world_benchmarks",
    "pca_predictions": "appendix/pca_sensitivity/predictions",
    "analysis": "main/statistical_analysis",
    "bi512_analysis": "main/statistical_analysis/bi512",
    "benchmark_analysis": "main/statistical_analysis/real_world_benchmarks",
    "geometry": "main/statistical_analysis/class_separability",
    "distances": "main/statistical_analysis/class_separability/distances",
    "pca_analysis": "appendix/pca_sensitivity/statistical_analysis",
    "topology_analysis": "appendix/implementation_comparison",
    "cost_analysis": "appendix/computational_cost",
    "tables": "main/tables",
    "figures": "main/figures",
    "appendix_tables": "appendix/tables",
    "appendix_figures": "appendix/figures",
    "feature_cache": "main/cache/training_features",
    "plot_cache": "main/cache/matplotlib",
    "simulator_build": "preprocessed_data/cache/simulator_build",
    "simulations": "preprocessed_data/agent_based_simulations",
}


def resolve_workspace(root=None, workspace=None):
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parent.parent
    location = (
        workspace
        if workspace is not None
        else os.environ.get("EXPERIMENT_WORKSPACE_ROOT", root.parent / f"{root.name}_workspace")
    )
    return Path(location).expanduser().resolve()


def setup_run(run_name=None, *, workers=None, data_root=None, root=None, workspace=None):
    """Set up run directories and thread limits, with an optional prepared-data override."""
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parent.parent
    workspace = resolve_workspace(root, workspace)
    name = run_name if run_name is not None else os.environ.get("EXPERIMENT_RUN_NAME", DEFAULT_RUN_NAME)
    workers = int(
        workers if workers is not None else os.environ.get("EXPERIMENT_WORKERS", DEFAULT_WORKERS)
    )
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("RUN_NAME must be a single directory name")
    if workers < 1:
        raise ValueError("WORKERS must be positive")
    folder = root / "runs" / name
    paths = {key: folder / relative for key, relative in RUN_DIRECTORIES.items()}
    paths["data_root"] = Path(
        data_root if data_root is not None else os.environ.get("EXPERIMENT_DATA_ROOT", paths["data_root"])
    ).expanduser().resolve()
    run = SimpleNamespace(
        root=root,
        workspace=workspace,
        name=name,
        workers=workers,
        folder=folder,
        **paths,
    )
    for path in (
        folder,
        run.data_root,
        run.pd_root,
        run.pi_root,
        run.training_grids,
        run.analysis,
        run.bi512_analysis,
        run.benchmark_analysis,
        run.geometry,
        run.pca_analysis,
        run.topology_analysis,
        run.cost_analysis,
        run.tables,
        run.figures,
        run.appendix_tables,
        run.appendix_figures,
    ):
        path.mkdir(parents=True, exist_ok=True)
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    os.environ["MPLCONFIGDIR"] = str(run.plot_cache)
    run.thread_limit = threadpool_limits(limits=1)
    return run


def require_prepared(names, *, pd_root, pi_root, training_grids):
    """Check that PDs, PIs, and training domains are ready for the requested benchmarks."""
    names = [names] if isinstance(names, str) else names

    for name in names:
        pd_status = Path(pd_root) / name / "generation.json"
        pi_status = Path(pi_root) / name / "manifest.json"
        required = [
            pd_status,
            Path(pd_root) / name / "output_diagrams.json",
            pi_status,
        ]
        if name != "SMP_QM9":
            required.append(Path(training_grids) / name / "manifest.json")

        ready = (
            all(path.is_file() for path in required)
            and load_json(pd_status)["complete"]
            and load_json(pi_status)["complete"]
        )
        if not ready:
            missing = [str(path) for path in required if not path.is_file()]
            detail = (
                f"Missing files: {', '.join(missing)}"
                if missing
                else "PD or PI completion flag is false."
            )
            raise RuntimeError(
                f"{name}: prepared features are incomplete. {detail} "
                "Run Notebook 00 with the same RUN_NAME and DATA_ROOT."
            )

        print(f"{name}: ready")


def load_json(path):
    path = Path(path)
    with (
        gzip.open(path, "rt", encoding="utf-8")
        if path.suffix == ".gz"
        else path.open(encoding="utf-8") as stream
    ):
        return json.load(stream)


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def save_npz(path, **array_data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **array_data)


def display_table(rows):
    if not rows:
        return

    headers = list(rows[0])

    def escape_cell(value):
        return str(value).replace("|", r"\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines += [
        "| " + " | ".join(escape_cell(row.get(k, "")) for k in headers) + " |" for row in rows
    ]
    from IPython.display import Markdown, display

    display(Markdown("\n".join(lines)))


def make_artifact_name(dataset, descriptor, partition, seed, purpose):
    """Build a filename stem from dataset, descriptor, partition, seed, and purpose."""
    dataset = {"SMP": "SMP_QM9", "PDBbind": "PDBbind_v2020", "NTU": "NTU60_Mutual"}.get(
        dataset, dataset
    )
    if isinstance(partition, (int, np.integer)):
        partition = f"fold{int(partition):02d}"
    elif str(partition).startswith("fold") and str(partition)[4:].isdigit():
        partition = f"fold{int(str(partition)[4:]):02d}"
    seed_tag = (
        f"seed{int(seed):02d}"
        if isinstance(seed, (int, np.integer))
        else f"seed_{'none' if seed is None else seed}"
    )
    return f"{dataset}__{descriptor}__{partition}__{seed_tag}__{purpose}"


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_table(stem, headers, rows, *, folder):
    """Save a table as CSV and display it in the notebook."""
    records = [dict(zip(headers, row)) for row in rows]
    write_csv(Path(folder) / (stem + ".csv"), records)
    display_table(records)


def prepare_bundled_bi512(repository_root, data_root):
    """Copy the bundled Bi-512 inputs to the run without changing their contents."""
    source = Path(repository_root) / "Benchmarks/Bi512"
    destination = Path(data_root) / "Bi512"
    if not (source / "encoding_manifest.json").is_file():
        raise FileNotFoundError(f"Bundled Bi-512 data are missing: {source}")
    if source.resolve() != destination.resolve():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    return destination


DESCRIPTORS = ("B_chi", "SP_chi")
DESCRIPTOR_LABELS = {"B_chi": "Bχ", "SP_chi": "SPχ"}
DESCRIPTOR_LATEX = {"B_chi": r"$B_\chi$", "SP_chi": r"$SP_\chi$"}
METHOD_LABELS = {"RF": "RF", "HC": "HC-based"}
