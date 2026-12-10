"""Evaluate the real-world benchmarks in Section 3.4 and produce Table 5."""

from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

from .experiment_tools import DESCRIPTORS
from .experiment_tools import load_json, load_npz, make_artifact_name, save_json, write_csv, write_table
from .statistics import bootstrap_inference, holm_adjust, normalize_zero_ties


def _bootstrap_group_scores(
    baseline_values,
    six_pack_values,
    clusters,
    strata=None,
    equal_strata=False,
    samples=10000,
    seed=0,
):
    baseline_values, six_pack_values, clusters = (
        np.asarray(baseline_values, float),
        np.asarray(six_pack_values, float),
        np.asarray(clusters),
    )
    strata = np.zeros(len(baseline_values), int) if strata is None else np.asarray(strata)
    rng = np.random.default_rng(seed)
    totals, means = np.zeros((samples, 3)), np.zeros(samples)
    for st in np.unique(strata):
        sample_indices = np.flatnonzero(strata == st)
        groups = np.unique(clusters[sample_indices])
        rows = np.array(
            [
                [
                    baseline_values[sample_indices[clusters[sample_indices] == g]].sum(),
                    six_pack_values[sample_indices[clusters[sample_indices] == g]].sum(),
                    np.sum(clusters[sample_indices] == g),
                ]
                for g in groups
            ]
        )
        draws = rows[rng.integers(0, len(groups), (samples, len(groups)))].sum(1)
        totals += draws
        means += (draws[:, 1] - draws[:, 0]) / draws[:, 2]
    return (
        means / len(np.unique(strata))
        if equal_strata
        else (totals[:, 1] - totals[:, 0]) / totals[:, 2]
    )


def _bootstrap_affinity_correlation(
    y, baseline_values, six_pack_values, groups, samples=10000, seed=0
):
    y, baseline_values, six_pack_values, groups = map(
        np.asarray, (y, baseline_values, six_pack_values, groups)
    )
    rows = []
    for group in np.unique(groups):
        sample_indices = groups == group
        group_truth = y[sample_indices]
        row = [len(group_truth), group_truth.sum(), group_truth @ group_truth]
        for p in (baseline_values[sample_indices], six_pack_values[sample_indices]):
            row += [p.sum(), p @ p, group_truth @ p]
        rows.append(row)
    rows = np.array(rows, float)
    totals = rows[np.random.default_rng(seed).integers(0, len(rows), (samples, len(rows)))].sum(1)
    n, sy, sy2 = totals[:, :3].T
    correlations = []
    for j in range(2):
        sp, sp2, syp = totals[:, 3 + j * 3 : 6 + j * 3].T
        denominator = (n * sy2 - sy**2) * (n * sp2 - sp**2)
        correlations.append((n * syp - sy * sp) / np.sqrt(denominator))
    return correlations[1] - correlations[0]


def _cluster_scores(
    baseline_values, six_pack_values, clusters, strata, samples=10000, bootstrap_seed=0
):
    draws = np.column_stack(
        [
            _bootstrap_group_scores(
                baseline_scores,
                six_pack_scores,
                clusters,
                strata,
                samples=samples,
                seed=bootstrap_seed,
            )
            for baseline_scores, six_pack_scores in zip(baseline_values, six_pack_values)
        ]
    )
    return baseline_values.mean(1), six_pack_values.mean(1), draws


def _pearson_scores(
    y, baseline_values, six_pack_values, groups, *, samples=10000, bootstrap_seed=0
):
    y, groups = np.asarray(y, float), np.asarray(groups)
    draws = np.column_stack(
        [
            _bootstrap_affinity_correlation(
                y, baseline_scores, six_pack_scores, groups, samples=samples, seed=bootstrap_seed
            )
            for baseline_scores, six_pack_scores in zip(baseline_values, six_pack_values)
        ]
    )
    estimates = [
        np.array([pearsonr(y, pred).statistic for pred in predictions])
        for predictions in (baseline_values, six_pack_values)
    ]
    return *estimates, draws


def _accuracy_seed_average(
    baseline_values,
    six_pack_values,
    clusters,
    selected_seeds,
    *,
    strata=None,
    equal_strata=False,
    bootstrap_seed=0,
):
    baseline_values, six_pack_values = (
        np.asarray(baseline_values, np.int64),
        np.asarray(six_pack_values, np.int64),
    )
    clusters = np.asarray(clusters)
    strata = np.zeros(baseline_values.shape[1], int) if strata is None else np.asarray(strata)
    samples, n_seeds = selected_seeds.shape
    rng = np.random.default_rng(bootstrap_seed)
    numerator = np.zeros((samples, n_seeds), dtype=np.int64)
    denominator = np.zeros(samples, dtype=np.int64)
    fold_counts = []
    for stratum in np.unique(strata):
        included = np.flatnonzero(strata == stratum)
        groups = np.unique(clusters[included])
        rows = []
        for group in groups:
            indices = included[clusters[included] == group]
            rows.append(
                np.r_[
                    (six_pack_values[:, indices] - baseline_values[:, indices]).sum(1), len(indices)
                ]
            )
        selected = np.asarray(rows, np.int64)[
            rng.integers(0, len(groups), (samples, len(groups)))
        ].sum(1)
        numerator += selected[:, :-1]
        denominator += selected[:, -1]
        if equal_strata:
            counts = np.take_along_axis(selected[:, :-1], selected_seeds, axis=1).sum(1)
            fold_counts.append((counts, selected[:, -1] * n_seeds))
    if not equal_strata:
        counts = np.take_along_axis(numerator, selected_seeds, axis=1).sum(1)
        return counts / (denominator * n_seeds)
    fold_values = np.column_stack([num / den for num, den in fold_counts])
    values = fold_values.mean(1)
    threshold = 8 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(fold_values).mean(1))
    candidates = np.flatnonzero(np.abs(values) <= threshold)
    for i in candidates:
        exact = sum(
            (Fraction(int(num[i]), int(den[i])) for num, den in fold_counts), Fraction(0)
        ) / len(fold_counts)
        values[i] = float(exact)
    return values


def _dockground_scores(metadata, baseline_values, six_pack_values, target_groups):
    lookup = {row["complex"]: row for row in target_groups}
    b_scores, s_scores, groups, folds = [], [], [], []
    for target in sorted(lookup):
        indices = np.flatnonzero(metadata["target"] == target)
        groups.append(lookup[target]["group"])
        folds.append(metadata["fold"][indices[0]])
        vectors = []
        for predictions in (baseline_values, six_pack_values):
            scores = []
            for prediction in predictions:
                ranked = sorted(indices, key=lambda i: (-prediction[i], metadata["pose"][i]))
                hits = [rank + 1 for rank, i in enumerate(ranked) if metadata["truth"][i]]
                scores.append(1 / hits[0] if hits else 0.0)
            vectors.append(scores)
        b_scores.append(vectors[0])
        s_scores.append(vectors[1])
    return np.array(b_scores).T, np.array(s_scores).T, np.array(groups), np.array(folds)


def _evaluate_rf_benchmark(
    name, predictions, seeds, target_groups, samples=10000, bootstrap_seed=0
):
    metadata = predictions[0]
    baseline_values, six_pack_values = (
        np.stack([row[d] for row in predictions]) for d in ("B_chi", "SP_chi")
    )
    n_seeds = len(seeds)
    options = dict(samples=samples, bootstrap_seed=bootstrap_seed)
    seed_rng = np.random.default_rng(np.random.SeedSequence([int(bootstrap_seed), 1]))
    selected_seeds = seed_rng.integers(0, n_seeds, (samples, n_seeds))
    accuracy_options = None
    if name in ("SBU", "ACDC", "NTU60_Mutual"):
        correct_b, correct_s = (
            baseline_values == metadata["truth"],
            six_pack_values == metadata["truth"],
        )
        if name == "SBU":
            accuracy_options = dict(
                clusters=metadata["pair"], strata=metadata["fold"], equal_strata=True
            )
            metric = "mean_fold_accuracy"
        elif name == "ACDC":
            accuracy_options = dict(clusters=metadata["patient"], strata=metadata["truth"])
            metric = "accuracy"
        else:
            accuracy_options = dict(clusters=metadata["subject"])
            metric = "accuracy"
        strata = metadata["fold"] if name == "SBU" else np.zeros(len(metadata["truth"]))
        baseline_scores, six_pack_scores = [
            np.mean([correct[:, strata == st].mean(1) for st in np.unique(strata)], axis=0)
            for correct in (correct_b, correct_s)
        ]
        draws = _accuracy_seed_average(
            correct_b,
            correct_s,
            selected_seeds=selected_seeds,
            bootstrap_seed=bootstrap_seed,
            **accuracy_options,
        )
    elif name == "PDBbind_v2020":
        scored = _pearson_scores(
            metadata["truth"], baseline_values, six_pack_values, metadata["group"], **options
        )
        metric = "Pearson_r"
    else:
        rr_b, rr_s, groups, folds = _dockground_scores(
            metadata, baseline_values, six_pack_values, target_groups
        )
        scored = _cluster_scores(rr_b, rr_s, groups, strata=folds, **options)
        metric = "MRR"
    if accuracy_options is None:
        baseline_scores, six_pack_scores, data_draws = scored
        draws = normalize_zero_ties(np.take_along_axis(data_draws, selected_seeds, axis=1).mean(1))
    delta = float((six_pack_scores - baseline_scores).mean())
    if accuracy_options is not None:
        counts = correct_s.astype(np.int64) - correct_b.astype(np.int64)
        if accuracy_options.get("equal_strata", False):
            strata = np.asarray(accuracy_options["strata"])
            exact = sum(
                (
                    Fraction(
                        int(counts[:, strata == st].sum()), n_seeds * int(np.sum(strata == st))
                    )
                    for st in np.unique(strata)
                ),
                Fraction(0),
            ) / len(np.unique(strata))
            delta = float(exact)
        else:
            delta = float(counts.sum() / counts.size)
    summary = dict(
        benchmark=name,
        metric=metric,
        B_chi=float(baseline_scores.mean()),
        SP_chi=float(six_pack_scores.mean()),
        **bootstrap_inference(delta, draws),
        per_seed=[
            dict(seed=int(seed), B_chi=float(x), SP_chi=float(z), delta=float(z - x))
            for seed, x, z in zip(seeds, baseline_scores, six_pack_scores)
        ],
    )
    return summary, draws


def _evaluate_ridge(fits, features, smp_protocol, *, samples, bootstrap_seed):
    property_rows = []
    smp_folder = fits / "SMP_QM9"
    fitted = {
        d: load_npz(smp_folder / f"SMP_QM9__{d}__test__seed_none__ridge_predictions.npz")
        for d in DESCRIPTORS
    }
    selections = {
        d: load_json(smp_folder / f"SMP_QM9__{d}__val__seed_none__ridge_selection.json")
        for d in DESCRIPTORS
    }
    official = load_npz(features / "SMP_QM9/metadata.npz")
    targets = smp_protocol["targets"]
    training_targets = official["truth"][official["split"] == "train"]
    scales = np.mean(np.abs(training_targets - training_targets.mean(axis=0)), axis=0)
    factors = np.array([smp_protocol["factors"][key] for key in targets])
    errors = {d: [] for d in DESCRIPTORS}
    for i, key in enumerate(targets):
        row = dict(
            property=key, unit=smp_protocol["units"][key], training_MAD=scales[i] * factors[i]
        )
        for descriptor in DESCRIPTORS:
            error = abs(fitted[descriptor]["prediction"][:, i] - fitted[descriptor]["truth"][:, i])
            errors[descriptor].append(error)
            row[descriptor] = float(error.mean() * factors[i])
            row[descriptor + "_validation"] = float(
                np.mean(
                    abs(
                        fitted[descriptor]["val_prediction"][:, i]
                        - fitted[descriptor]["val_truth"][:, i]
                    )
                )
                * factors[i]
            )
            row[descriptor + "_lambda"] = selections[descriptor]["lambdas"][i]
        row["delta"] = row["B_chi"] - row["SP_chi"]
        property_rows.append(row)
    baseline_values, six_pack_values = [np.column_stack(errors[d]) for d in DESCRIPTORS]
    aggregate = ((baseline_values - six_pack_values) / scales).mean(1)
    joint = np.column_stack([aggregate, (baseline_values - six_pack_values) * factors])
    rng = np.random.default_rng(bootstrap_seed)
    chunks = []
    for start in range(0, samples, 32):
        indices = rng.integers(0, len(joint), (min(32, samples - start), len(joint)))
        chunks.append(joint[indices].mean(1))
    smp_draws = np.concatenate(chunks)
    for i, row in enumerate(property_rows):
        row["CI_low"], row["CI_high"] = np.quantile(smp_draws[:, i + 1], [0.025, 0.975])
    smp_primary_draws = smp_draws[:, 0]
    smp_summary = dict(
        benchmark="SMP_QM9",
        metric="train_MAD_normalized_mean12_MAE",
        B_chi=float((baseline_values / scales).mean()),
        SP_chi=float((six_pack_values / scales).mean()),
        **bootstrap_inference(aggregate.mean(), smp_primary_draws),
    )
    return smp_summary, smp_draws, property_rows


def analyze_realworld(
    fits, data_root, feature_root, parameters, *, seeds, benchmarks, samples=10000, bootstrap_seed=0
):
    """Evaluate saved predictions with paired bootstrap comparisons and Holm adjustment."""
    fits, data_root, feature_root, parameters = map(
        Path, (fits, data_root, feature_root, parameters)
    )
    target_groups = load_json(parameters / "DOCKGROUND_targets.json")
    smp_protocol = load_json(parameters / "smp.json")
    protocol = load_json(parameters / "realworld_execution.json")
    comparisons, draws, properties = [], {}, []
    for name in (*benchmarks, "SMP_QM9"):
        if name == "SMP_QM9":
            summary, sampled, properties = _evaluate_ridge(
                fits,
                feature_root,
                smp_protocol,
                samples=protocol["statistics"]["property_interval_resamples"],
                bootstrap_seed=bootstrap_seed,
            )
        else:
            evaluation = load_npz(data_root / name / "evaluation.npz")
            predictions = []
            for seed in seeds:
                folder = fits / f"seed_{seed:02d}" / name
                aligned = dict(evaluation)
                for descriptor in DESCRIPTORS:
                    filename = (
                        make_artifact_name(name, descriptor, "all", seed, "rf_predictions") + ".npz"
                    )
                    source = load_npz(folder / filename)
                    lookup = {
                        identifier: i for i, identifier in enumerate(source["id"].astype(str))
                    }
                    order = np.array(
                        [lookup[identifier] for identifier in evaluation["id"].astype(str)]
                    )
                    aligned[descriptor] = source["prediction"][order]
                predictions.append(aligned)
            summary, sampled = _evaluate_rf_benchmark(
                name,
                predictions,
                seeds,
                target_groups,
                samples=samples,
                bootstrap_seed=bootstrap_seed,
            )
        comparisons.append(summary)
        draws[name] = sampled
        print(name, "analysis complete", flush=True)
    for summary, p in zip(comparisons, holm_adjust([row["p"] for row in comparisons])):
        summary["Holm_p"] = float(p)
    return dict(
        comparisons=comparisons,
        properties=properties,
        draws=draws,
        bootstrap_seed=int(bootstrap_seed),
    )


def write_realworld_results(result, folder, *, table_folder=None):
    """Save benchmark statistics and display Table 5."""
    folder = Path(folder)
    table_folder = folder / "tables" if table_folder is None else Path(table_folder)
    folder.mkdir(parents=True, exist_ok=True)
    seed = result["bootstrap_seed"]
    report = {key: result[key] for key in ("comparisons", "properties")}
    save_json(folder / "AllBenchmarks__B_chi-SP_chi__all__seed_all__realworld.json", report)
    seed_rows = []
    for summary in result["comparisons"]:
        name = summary["benchmark"]
        if name == "SMP_QM9":
            continue
        statistics = {key: value for key, value in summary.items() if key != "Holm_p"}
        filename = make_artifact_name(name, "B_chi-SP_chi", "all", "all", "rf_statistics")
        save_json(folder / (filename + ".json"), statistics)
        filename = make_artifact_name(name, "B_chi-SP_chi", "all", seed, "bootstrap_draws")
        np.savez_compressed(folder / (filename + ".npz"), delta=result["draws"][name])
        seed_rows.extend(dict(benchmark=name, **row) for row in summary["per_seed"])
    smp_draws = result["draws"]["SMP_QM9"]
    np.savez_compressed(
        folder / f"SMP_QM9__B_chi-SP_chi__all__seed{seed:02d}__bootstrap_draws.npz", draws=smp_draws
    )
    np.save(
        folder / f"SMP_QM9__B_chi-SP_chi__all__seed{seed:02d}__primary_bootstrap_draws.npy",
        smp_draws[:, 0],
    )
    write_csv(folder / "AllBenchmarks__B_chi-SP_chi__all__seed_all__rf_seed_scores.csv", seed_rows)

    def format_p_value(value):
        return f"{value:.3g}" if 0 < value < 0.0001 else f"{value:.4f}"

    paper_order = ("SMP_QM9", "PDBbind_v2020", "DOCKGROUND", "SBU", "NTU60_Mutual", "ACDC")
    display_names = {
        "SMP_QM9": "SMP/QM9",
        "PDBbind_v2020": "PDBbind v2020",
        "DOCKGROUND": "DOCKGROUND",
        "SBU": "SBU",
        "NTU60_Mutual": "NTU60-Mutual",
        "ACDC": "ACDC",
    }
    metric_names = {
        "SMP_QM9": "Mean MAD-norm. MAE",
        "PDBbind_v2020": "Affinity Pearson r",
        "DOCKGROUND": "MRR",
        "SBU": "Mean fold accuracy (%)",
        "NTU60_Mutual": "Clip accuracy (%)",
        "ACDC": "Patient accuracy (%)",
    }
    by_benchmark = {row["benchmark"]: row for row in report["comparisons"]}
    table5_headers = ["Benchmark", "Metric", "Bχ", "SPχ", "Improvement", "95% CI", "Holm p"]
    table5_rows = []
    for name in paper_order:
        row = by_benchmark[name]
        percent = name in ("SBU", "NTU60_Mutual", "ACDC")
        factor, digits = (100, 2) if percent else (1, 4)
        ci_digits = 5 if name == "PDBbind_v2020" else digits
        formatted = [
            display_names[name],
            metric_names[name],
            f"{factor * row['B_chi']:.{digits}f}",
            f"{factor * row['SP_chi']:.{digits}f}",
            f"{factor * row['delta']:+.{digits}f}",
            f"[{factor * row['CI95'][0]:.{ci_digits}f}, {factor * row['CI95'][1]:.{ci_digits}f}]",
        ]
        formatted.append(format_p_value(row["Holm_p"]))
        table5_rows.append(formatted)
    write_table(
        "AllBenchmarks__B_chi-SP_chi__all__seed_all__table_5_realworld",
        table5_headers,
        table5_rows,
        folder=table_folder,
    )
