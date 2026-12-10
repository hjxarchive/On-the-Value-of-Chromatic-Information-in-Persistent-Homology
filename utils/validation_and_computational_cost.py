"""Validate six-pack computation and measure running time and memory usage (Appendix B)."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .experiment_tools import load_json, load_npz, save_json, write_csv


def load_cloud(path, frame=0):
    data = load_npz(path)
    lo, hi = data["offsets"][frame : frame + 2]
    return data["points"][lo:hi], data["colors"][lo:hi]


def _run_worker(python, mode, request):
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        env[name] = "1"
    result = subprocess.run(
        [str(python), "-m", "utils.validation_and_computational_cost", mode],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return json.loads(result.stdout)


def compare_topology(
    data_root, pd_root, output, reference_python, *, per_class=3, seed=20261130, tolerance=1e-7
):
    """Compare saved Chalc diagrams with chromatic-tda on the sampled Bi-512 patterns."""
    import gudhi
    from .pd_pi_computation import filter_intervals
    from .pd_pi_computation import six_pack_keys

    cohort = load_npz(Path(data_root) / "Bi512/cohort.npz")
    rng, rows = np.random.default_rng(seed), []
    keys = six_pack_keys(2, 2)
    for label in range(12):
        candidates = np.sort(cohort["ids"][cohort["truth"] == label])
        selected = sorted(rng.choice(candidates, min(per_class, len(candidates)), replace=False))
        for pid in selected:
            reference = _run_worker(
                reference_python,
                "reference",
                dict(
                    path=str((Path(data_root) / f"Bi512/Coordinates/{pid}.npz").resolve()),
                    seed=seed + len(rows) // len(keys),
                ),
            )
            stored = load_npz(Path(pd_root) / f"Bi512/{pid}.npz")
            for key in keys:
                a = filter_intervals(stored[key])
                b = filter_intervals(reference.get(key, []))
                distance = float(gudhi.bottleneck_distance(a, b, e=0.0))
                rows.append(
                    dict(
                        id=str(pid),
                        class_index=label,
                        component=key,
                        bottleneck=distance if np.isfinite(distance) else None,
                        passed=distance <= tolerance,
                    )
                )
            extras = [
                key
                for key in reference
                if key not in keys and len(filter_intervals(reference[key]))
            ]
            if extras:
                raise ValueError(f"{pid}: unexpected nonempty reference components: {extras}")
            print(f"Bi512 {pid}: compared {len(keys)} PDs", flush=True)
    finite = [r["bottleneck"] for r in rows if r["bottleneck"] is not None]
    summary = dict(
        patterns=len(rows) // len(keys),
        diagrams=len(rows),
        maximum_bottleneck=max(finite) if len(finite) == len(rows) else None,
        failed_pairs=sum(not r["passed"] for r in rows),
        tolerance=tolerance,
    )
    report = dict(
        summary=summary,
        seed=seed,
        per_class=per_class,
        reference="chromatic-tda 1.1.8; lift perturbation 1e-9",
        results=rows,
    )
    save_json(output, report)
    write_csv(Path(output).with_suffix(".csv"), rows)
    return summary


def resolve_cost_cases(cases, data_root):
    names = dict(SMP="SMP_QM9", PDBbind="PDBbind_v2020", NTU="NTU60_Mutual")
    manifests, resolved = {}, []
    for case in cases:
        name, key = case["dataset"], case["key"]
        dataset = names.get(name, name)
        if dataset not in manifests:
            manifests[dataset] = {
                r["id"]: r
                for r in load_json(Path(data_root) / dataset / "encoding_manifest.json")["rows"]
            }
        context = 0
        if name == "SMP":
            split, index = key.rsplit("_", 1)
            sample_id = f"SMP:{split}:{index}"
        elif name == "DOCKGROUND":
            target, rank = key.rsplit("_r-l_", 1)
            sample_id = f"{target}/r-l_{rank}"
        elif name == "NTU":
            sample_id = key.rsplit("_", 1)[0]
            context = case["frame"]
        elif name == "ACDC":
            sample_id, phase = key.rsplit("_", 1)
            context = {"ED": 0, "ES": 1}[phase]
        else:
            sample_id, context = key, 1 if name == "SBU" else 0
        entry = manifests[dataset][sample_id]["diagrams"][context]
        resolved.append(
            dict(
                dataset=name,
                key=key,
                colors=case["colors"],
                degree=case["dim"],
                path=str((Path(data_root) / dataset / "Coordinates" / entry["path"]).resolve()),
                frame=entry.get("frame", 0),
            )
        )
    return resolved


def compute_ordinary_ph(points, labels, n_colors, max_degree):
    """Compute the union and per-color persistence diagrams with GUDHI."""
    import gudhi
    from .pd_pi_computation import filter_intervals

    result = {}
    for color in (None, *range(n_colors)):
        selected = points if color is None else points[labels == color]
        prefix = "codomain" if color is None else f"sub{color}__domain"
        tree = None
        if len(selected):
            tree = gudhi.AlphaComplex(points=selected, precision="safe").create_simplex_tree()
            tree.compute_persistence(
                homology_coeff_field=2, min_persistence=0.0, persistence_dim_max=True
            )
        for degree in range(max_degree + 1):
            bars = (
                np.sqrt(np.maximum(tree.persistence_intervals_in_dimension(degree), 0.0))
                if tree is not None
                else []
            )
            result[f"{prefix}__H{degree}"] = filter_intervals(bars)
    return result


def measure_costs(cases, data_root, output):
    """Measure running time and peak memory in a fresh process for each method and pattern."""
    records = []
    for index, case in enumerate(resolve_cost_cases(cases, data_root)):
        methods = ("B_chi", "SP_chi") if index % 2 == 0 else ("SP_chi", "B_chi")
        for method in methods:
            record = _run_worker(sys.executable, "cost", dict(case, method=method))
            records.append(dict(dataset=case["dataset"], key=case["key"], method=method, **record))
            print(
                f"{len(records)}/{2 * len(cases)} {case['dataset']} {case['key']} {method}: "
                f"{record['seconds']:.3f} s, {record['peak_rss_mib']:.1f} MiB",
                flush=True,
            )
    summary = []
    for name in dict.fromkeys(case["dataset"] for case in cases):
        current = [r for r in records if r["dataset"] == name]
        row = dict(
            benchmark=name,
            samples=len(current) // 2,
            mean_points=float(np.mean([r["points"] for r in current])),
        )
        for method in ("B_chi", "SP_chi"):
            values = [r for r in current if r["method"] == method]
            row[method + "_seconds"] = float(np.median([r["seconds"] for r in values]))
            row[method + "_peak_rss_mib"] = max(r["peak_rss_mib"] for r in values)
        summary.append(row)
    summary.sort(key=lambda row: row["mean_points"])
    save_json(
        output,
        dict(
            results=summary,
            measurements=records,
            timing="Construction, persistence and interval filtering; excludes imports and I/O",
            memory="Fresh-process peak RSS, including imports and loaded inputs",
            native_threads=1,
        ),
    )
    return summary


def _worker(mode, request):
    points, labels = load_cloud(request["path"], request.get("frame", 0))
    if mode == "reference":
        import importlib.metadata
        import random
        import chromatic_tda as ct

        if importlib.metadata.version("chromatic-tda") != "1.1.8":
            raise RuntimeError(
                "Install chromatic-tda==1.1.8 from requirements.txt in the notebook environment"
            )
        np.random.seed(request["seed"])
        random.seed(request["seed"])
        complex_ = ct.ChromaticAlphaComplex(points - points.mean(0), labels, lift_perturbation=1e-9)
        result = {}
        for color in range(2):
            pack = complex_.get_simplicial_complex(
                sub_complex=str(color), full_complex="all"
            ).bars_six_pack()
            for group, degrees in pack.items():
                group = {"complex": "codomain", "sub_complex": "domain"}.get(group, group)
                if color == 1 and group == "codomain":
                    continue
                prefix = "codomain" if group == "codomain" else f"sub{color}__{group}"
                for degree, bars in degrees.items():
                    result[f"{prefix}__H{degree}"] = np.asarray(bars).reshape(-1, 2).tolist()
        return result

    import resource
    import time
    from .pd_pi_computation import filter_intervals

    # Load each method's native dependencies before starting its timer.
    if request["method"] == "B_chi":
        import gudhi  # noqa: F401 -- import before starting the measurement timer.

        def compute():
            return compute_ordinary_ph(points, labels, request["colors"], request["degree"])
    else:
        from .pd_pi_computation import compute_six_pack, configure_phimaker_threads

        configure_phimaker_threads()

        def compute():
            return {
                key: filter_intervals(intervals)
                for key, intervals in compute_six_pack(
                    points, labels, request["colors"], request["degree"] + 1
                ).items()
            }

    start = time.perf_counter()
    diagrams = compute()
    seconds = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        seconds=seconds,
        peak_rss_mib=peak / (2**20 if sys.platform == "darwin" else 1024),
        points=len(points),
        diagrams=len(diagrams),
    )


if __name__ == "__main__":
    from contextlib import redirect_stdout

    with redirect_stdout(sys.stderr):
        result = _worker(sys.argv[1], json.load(sys.stdin))
    print(json.dumps(result))
