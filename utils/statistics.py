"""Paired bootstrap inference and Holm adjustment."""

import numpy as np


def bootstrap_inference(delta, draws):
    """Return a percentile 95% interval and a two-sided paired bootstrap p-value."""
    draws = np.asarray(draws, float)
    n = len(draws)
    p = min(1, 2 * min((1 + np.sum(draws <= 0)) / (n + 1), (1 + np.sum(draws >= 0)) / (n + 1)))
    return dict(delta=float(delta), CI95=np.quantile(draws, [0.025, 0.975]).tolist(), p=float(p))


def normalize_zero_ties(values):
    """Treat differences within eight float64 epsilons of zero as ties."""
    values = np.asarray(values, float).copy()
    values[np.abs(values) <= 8 * np.finfo(np.float64).eps] = 0.0
    return values


def holm_adjust(p):
    """Apply Holm adjustment and return p-values in the original order."""
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result


def bootstrap_rf_f1(oof_predictions, samples=10000, seed=0, *, classwise=False):
    """Compute paired bootstrap comparisons for macro F1 or per-class F1 scores."""
    baseline_predictions, six_pack_predictions = oof_predictions["B_chi"], oof_predictions["SP_chi"]
    truth, groups, folds, seeds = (
        baseline_predictions[key] for key in ("truth", "groups", "fold", "seeds")
    )
    n_seeds = len(seeds)
    rng = np.random.default_rng(seed)
    class_axis = (12,) if classwise else ()
    estimates = np.zeros((n_seeds, 2) + class_axis)
    data_draws = np.zeros((samples, n_seeds) + class_axis)

    def score(counts):
        denominator = counts[..., 0, :] + counts[..., 1, :]
        values = np.divide(
            2 * counts[..., 2, :],
            denominator,
            out=np.zeros_like(denominator, dtype=float),
            where=denominator > 0,
        )
        return values if classwise else values.mean(-1)

    for fold in range(5):
        sample_indices = np.flatnonzero(folds == fold)
        unique, group_indices = np.unique(groups[sample_indices], return_inverse=True)
        n_groups = len(unique)
        moments = np.zeros((n_groups, n_seeds, 2, 3, 12), dtype=np.int64)
        for seed_index in range(n_seeds):
            for descriptor_index, data in enumerate((baseline_predictions, six_pack_predictions)):
                predictions = data["prediction"][seed_index, sample_indices]
                np.add.at(
                    moments[:, seed_index, descriptor_index, 0],
                    (group_indices, truth[sample_indices]),
                    1,
                )
                np.add.at(
                    moments[:, seed_index, descriptor_index, 1], (group_indices, predictions), 1
                )
                hit = truth[sample_indices] == predictions
                np.add.at(
                    moments[:, seed_index, descriptor_index, 2],
                    (group_indices[hit], truth[sample_indices][hit]),
                    1,
                )
        estimates += score(moments.sum(0)) / 5
        selected = rng.integers(0, n_groups, (samples, n_groups))
        weights = np.array([np.bincount(row, minlength=n_groups) for row in selected])
        flat = moments.reshape(n_groups, -1).astype(float)
        for start in range(0, samples, 200):
            weighted = (weights[start : start + 200] @ flat).reshape(-1, n_seeds, 2, 3, 12)
            scores = score(weighted)
            data_draws[start : start + len(scores)] += (scores[:, :, 1] - scores[:, :, 0]) / 5

    selected_seeds = np.random.default_rng(np.random.SeedSequence([int(seed), 1])).integers(
        0, n_seeds, (samples, n_seeds)
    )
    indices = selected_seeds[:, :, None] if classwise else selected_seeds
    draws = np.take_along_axis(data_draws, indices, axis=1).mean(1)
    draws = normalize_zero_ties(draws)
    if classwise:
        return estimates.mean(0), draws
    baseline_scores, six_pack_scores = estimates.T
    summary = dict(
        B_chi=float(baseline_scores.mean()),
        SP_chi=float(six_pack_scores.mean()),
        B_chi_SD=float(baseline_scores.std(ddof=1)),
        SP_chi_SD=float(six_pack_scores.std(ddof=1)),
        **bootstrap_inference((six_pack_scores - baseline_scores).mean(), draws),
        per_seed=[
            dict(seed=int(seed_id), B_chi=float(x), SP_chi=float(z), delta=float(z - x))
            for seed_id, x, z in zip(seeds, baseline_scores, six_pack_scores)
        ],
    )
    return summary, draws
