"""Bi-512 classification and paired inference for Section 3.1 and Appendix B."""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from .statistics import bootstrap_inference
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from sklearn.cluster import AgglomerativeClustering
from .experiment_tools import DESCRIPTORS
from .pd_pi_computation import FeatureMatrix, load_training_grid
from .experiment_tools import load_json, load_npz, make_artifact_name, save_npz
from .rf_training_and_prediction import fit_rf_classifier
from .statistics import bootstrap_rf_f1


CLASS_LABELS = "I II III IV V VI VII VIII IX X XI XII".split()
POINT_COLORS = np.array(["#D74740", "#178654"])


def canonicalize_cluster_labels(cluster_labels, sample_ids):
    order = sorted(np.unique(cluster_labels), key=lambda k: min(sample_ids[cluster_labels == k]))
    lookup = {int(k): i for i, k in enumerate(order)}
    return np.array([lookup[int(k)] for k in cluster_labels], dtype=np.int64)


def match_clusters_lexicographically(counts):
    """Maximize cluster-label agreement, breaking ties lexicographically."""
    counts = np.asarray(counts, dtype=np.int64)

    def optimum(matrix):
        if not matrix.size:
            return 0
        rows, cols = linear_sum_assignment(matrix, maximize=True)
        return int(matrix[rows, cols].sum())

    remaining = list(range(len(counts)))
    target = optimum(counts)
    mapping = []
    for row in range(len(counts)):
        for col in remaining:
            rest = [c for c in remaining if c != col]
            if int(counts[row, col]) + optimum(counts[row + 1 :, rest]) == target:
                mapping.append(col)
                remaining.remove(col)
                target -= int(counts[row, col])
                break
        else:
            raise AssertionError("No optimal assignment extension")
    return np.array(mapping, dtype=np.int64)


def match_clusters_to_classes(cluster_labels, sample_ids, truth):
    canonical = canonicalize_cluster_labels(cluster_labels, sample_ids)
    counts = np.bincount(canonical * 12 + truth, minlength=144).reshape(12, 12)
    mapping = match_clusters_lexicographically(counts)
    prediction = mapping[canonical]
    return canonical, counts, mapping, prediction


def preprocess_bi512_features(source, train_indices, test_indices, is_rf, *, return_details=False):
    """Prepare Bi-512 features using statistics from the training rows."""
    source = np.asarray(source, dtype=np.float64)
    training_features = source[train_indices]
    feature_mean = training_features.mean(0)
    if is_rf:
        feature_std = training_features.std(0)
        feature_mask = feature_std > 1e-12
        X_train = np.clip(
            (training_features[:, feature_mask] - feature_mean[feature_mask])
            / feature_std[feature_mask],
            -8,
            8,
        )
        X_test = np.clip(
            (source[test_indices][:, feature_mask] - feature_mean[feature_mask])
            / feature_std[feature_mask],
            -8,
            8,
        )
        clipped_mean = X_train.mean(0)
        X_train -= clipped_mean
        X_test -= clipped_mean
    else:
        feature_std = np.ones(training_features.shape[1])
        feature_mask = np.ones(training_features.shape[1], dtype=bool)
        clipped_mean = np.zeros(training_features.shape[1])
        X_train, X_test = training_features - feature_mean, None
    if not return_details:
        return X_train, X_test
    return (
        X_train,
        X_test,
        dict(
            raw_mean=feature_mean, raw_sd=feature_std, keep=feature_mask, clip_center=clipped_mean
        ),
    )


def project_pca(X_train, X_test, n_components, *, return_details=False):
    """Project centered features onto principal components without whitening."""
    n, p = X_train.shape
    gram_matrix = X_train @ X_train.T
    count = min(n_components, n, p)
    eigenvalues, eigenvectors = eigh(
        gram_matrix, subset_by_index=[n - count, n - 1], driver="evr", check_finite=False
    )
    eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]
    cutoff = np.finfo(float).eps * max(n, p) * max(float(eigenvalues[0]), 1.0)
    retained = eigenvalues > cutoff
    eigenvalues, eigenvectors = eigenvalues[retained], eigenvectors[:, retained]
    effective = len(eigenvalues)
    dual = eigenvectors / np.sqrt(eigenvalues)
    loadings = X_train.T @ dual
    anchors = np.argmax(np.abs(loadings), axis=0)
    signs = np.sign(loadings[anchors, np.arange(effective)])
    loadings *= signs
    train_scores, test_scores = (
        np.zeros((n, n_components)),
        np.zeros((0 if X_test is None else len(X_test), n_components)),
    )
    train_scores[:, :effective] = X_train @ loadings
    if X_test is not None:
        test_scores[:, :effective] = X_test @ loadings
    if not return_details:
        return train_scores, test_scores
    dual *= signs
    orth_error = float(np.max(np.abs(loadings.T @ loadings - np.eye(effective))))
    assert orth_error < 1e-5, orth_error
    dual_error = float(
        np.linalg.norm(gram_matrix @ dual - train_scores[:, :effective])
        / max(np.linalg.norm(train_scores), 1.0)
    )
    assert dual_error < 1e-8
    covariance_error = float(
        np.linalg.norm(
            train_scores.T @ train_scores
            - np.diag(np.pad(eigenvalues, (0, n_components - effective)))
        )
        / max(np.linalg.norm(eigenvalues), 1.0)
    )
    assert covariance_error < 1e-8
    output_dual = np.zeros((n, n_components))
    output_dual[:, :effective] = dual
    trace = float(np.sum(X_train * X_train))
    meta = dict(
        input_features=p,
        effective_components=effective,
        output_components=n_components,
        retained_variance=float(eigenvalues.sum() / trace),
        trace=trace,
        eigen_cutoff=cutoff,
        orthogonality_error=orth_error,
        score_covariance_relative_error=covariance_error,
        dual_projection_relative_error=dual_error,
        global_PCA_fits=1,
    )
    return (
        train_scores,
        test_scores,
        output_dual,
        np.pad(eigenvalues, (0, n_components - effective)),
        meta,
    )


def macro_f1_from_counts(table, mapping):
    confusion = np.zeros((12, 12), dtype=np.int64)
    confusion[:, mapping] = table.T
    denominator = confusion.sum(0) + confusion.sum(1)
    return float(
        np.divide(
            2 * np.diag(confusion), denominator, out=np.zeros(12), where=denominator > 0
        ).mean()
    )


def bootstrap_hc_f1(hc_results, samples=10000, seed=0):
    """Resample adhesion parameter settings and rematch clusters for HC-based inference."""
    baseline_results, six_pack_results = hc_results["B_chi"], hc_results["SP_chi"]
    truth = baseline_results["truth"]
    groups, group_indices = np.unique(baseline_results["groups"], return_inverse=True)
    n_groups = len(groups)
    weights = np.random.default_rng(seed).multinomial(
        n_groups, np.full(n_groups, 1 / n_groups), size=samples
    )
    tables = np.zeros((n_groups, 2, 12, 12), dtype=np.int64)
    for descriptor, data in enumerate((baseline_results, six_pack_results)):
        np.add.at(tables[:, descriptor], (group_indices, data["canonical_cluster"], truth), 1)
    observed = [
        f1_score(truth, data["prediction"], average="macro", labels=np.arange(12))
        for data in (baseline_results, six_pack_results)
    ]
    draws = np.empty((samples, 2))
    for start in range(0, samples, 200):
        batch = (weights[start : start + 200] @ tables.reshape(n_groups, -1)).reshape(-1, 2, 12, 12)
        for offset, pair in enumerate(batch):
            for descriptor, table in enumerate(pair):
                draws[start + offset, descriptor] = macro_f1_from_counts(
                    table, match_clusters_lexicographically(table)
                )
    summary = dict(
        B_chi=float(observed[0]),
        SP_chi=float(observed[1]),
        **bootstrap_inference(observed[1] - observed[0], draws[:, 1] - draws[:, 0]),
    )
    return summary, draws, weights


class Bi512Experiment:
    """Share Bi-512 fitting and predictions across the main and PCA experiments."""

    def __init__(self, root, data_root, feature_root, grid_root, fit_root):
        config = Path(root) / "configuration/parameters"
        self.protocol = load_json(config / "bi512.json")
        self.bootstrap = load_json(config / "bi512_bootstrap.json")
        self.grid = load_json(config / "grids/bi512.json")
        self.layout = load_json(config / "bi512_layout.json")["layouts"]
        self.features = Path(feature_root) / "Bi512"
        self.grid_root, self.fit_root = Path(grid_root), Path(fit_root)
        self.cohort = load_npz(Path(data_root) / "Bi512/cohort.npz")
        self.ids, self.y, self.groups = (self.cohort[k] for k in ("ids", "truth", "groups"))
        self.seeds = self.protocol["rf_seeds"]
        self.splits = {
            fold: load_npz(Path(data_root) / f"Bi512/folds/{fold:02d}.npz")
            for fold in self.protocol["evaluation"]["fold_ids"]
        }
        self.fold_assignment = np.full(len(self.y), -1, dtype=int)
        for fold, split in self.splits.items():
            self.fold_assignment[split["test_indices"]] = fold
        self.dimensions = {
            d: self.protocol["PCA"]["components_per_block"] * len(self.layout[d]["blocks"])
            for d in DESCRIPTORS
        }

    def checkpoint(self, task, descriptor, target, seed=None, additional_root=None):
        if target == self.dimensions[descriptor]:
            if task == "hc":
                folder, partition, purpose = self.fit_root / "hc", "all", "hc_predictions"
            else:
                folder = self.fit_root / f"seed_{seed:02d}/folds"
                partition, purpose = task, "rf_predictions"
        else:
            suffix = "no_pca" if target is None else f"pca{target}"
            if task == "hc":
                folder = Path(additional_root) / "HC"
                partition, purpose = "all", "hc_" + suffix
            else:
                folder = Path(additional_root) / f"RF/fold{task}"
                partition, purpose = task, "rf_" + suffix
        return folder / (make_artifact_name("Bi512", descriptor, partition, seed, purpose) + ".npz")

    def _fit_partition(self, task, specifications, additional_root):
        is_rf = task != "hc"
        jobs = []
        for descriptor in DESCRIPTORS:
            targets = dict.fromkeys(spec[descriptor] for spec in specifications.values())
            for target in targets:
                for seed in self.seeds if is_rf else [None]:
                    path = self.checkpoint(task, descriptor, target, seed, additional_root)
                    ready = path.is_file()
                    # Notebook 02 needs leaf assignments from the primary RF fits.
                    if ready and is_rf and target == self.dimensions[descriptor]:
                        with np.load(path, allow_pickle=False) as saved:
                            ready = {"leaves", "leaf_ids"} <= set(saved.files)
                    if not ready:
                        jobs.append((descriptor, target, seed, path))
        if not jobs:
            print(
                f"Bi512 {'RF fold ' + str(task) if is_rf else 'HC-based'}: using saved results",
                flush=True,
            )
            return

        train, test = (
            (self.splits[task]["train_indices"], self.splits[task]["test_indices"])
            if is_rf
            else (np.arange(len(self.y)), np.array([], dtype=int))
        )
        training_columns = (
            load_training_grid("Bi512", f"fold{task}", grid_root=self.grid_root)["columns"]
            if is_rf
            else None
        )
        features = FeatureMatrix(self.features)
        preprocessed_blocks = {}
        for key in self.grid["keys"]:
            lo, hi = self.grid["blocks"][key]
            columns = (
                np.arange(lo, hi)
                if training_columns is None
                else training_columns[(training_columns >= lo) & (training_columns < hi)]
            )
            preprocessed_blocks[key] = preprocess_bi512_features(
                features[:, columns], train, test, is_rf
            )

        for descriptor in DESCRIPTORS:
            current = [job for job in jobs if job[0] == descriptor]
            if not current:
                continue
            keys = [block["source_key"] for block in self.layout[descriptor]["blocks"]]
            train_features = np.concatenate([preprocessed_blocks[k][0] for k in keys], axis=1)
            test_features = (
                np.concatenate([preprocessed_blocks[k][1] for k in keys], axis=1) if is_rf else None
            )
            for target in dict.fromkeys(job[1] for job in current):
                X_train, X_test = (
                    (train_features, test_features)
                    if target is None
                    else project_pca(train_features, test_features, target)
                )
                for _, _, seed, path in (job for job in current if job[1] == target):
                    if is_rf:
                        model, prediction, probability = fit_rf_classifier(
                            X_train,
                            self.y[train],
                            X_test,
                            dict(self.protocol["RF"], random_state=int(seed)),
                        )
                        output = dict(
                            truth=self.y[test],
                            prediction=prediction,
                            ids=self.ids[test],
                            probability=probability,
                            classes=model.classes_,
                            train_indices=train,
                            test_indices=test,
                            seed=np.array(seed),
                        )
                        if target == self.dimensions[descriptor]:
                            leaves = np.empty(
                                (len(self.ids), len(model.estimators_)), dtype=np.int32
                            )
                            leaves[train], leaves[test] = model.apply(X_train), model.apply(X_test)
                            output.update(leaf_ids=self.ids, leaves=leaves)
                    else:
                        model = AgglomerativeClustering(
                            **self.protocol["HC"], compute_distances=True, compute_full_tree=True
                        ).fit(X_train)
                        canonical, counts, mapping, prediction = match_clusters_to_classes(
                            model.labels_, self.ids, self.y
                        )
                        output = dict(
                            truth=self.y,
                            prediction=prediction,
                            ids=self.ids,
                            groups=self.groups,
                            canonical_cluster=canonical,
                            contingency=counts,
                            mapping=mapping,
                            hc_children=model.children_,
                            hc_distances=model.distances_,
                        )
                        if target == self.dimensions[descriptor]:
                            output["embedding"] = X_train
                    temporary = path.with_suffix(".partial.npz")
                    save_npz(temporary, **output)
                    temporary.replace(path)
                    print(
                        f"Bi512 {task} {descriptor}: PCA={target}, seed={seed} complete", flush=True
                    )

    def fit_rf(self, specifications=None, *, additional_root=None, workers=1):
        """Fit missing RF models for the requested PCA settings, folds, and seeds."""
        specifications = specifications or {"original": self.dimensions}
        with ThreadPoolExecutor(max_workers=min(workers, len(self.splits))) as pool:
            list(
                pool.map(
                    lambda fold: self._fit_partition(fold, specifications, additional_root),
                    self.splits,
                )
            )

    def fit_hc(self, specifications=None, *, additional_root=None):
        """Fit missing HC-based models for the requested PCA settings."""
        self._fit_partition("hc", specifications or {"original": self.dimensions}, additional_root)

    def load_predictions(self, dimensions=None, *, additional_root=None, save_oof=False):
        """Assemble saved predictions in the Bi-512 cohort order."""
        dimensions = self.dimensions if dimensions is None else dimensions
        oof, hc = {}, {}
        for descriptor, target in dimensions.items():
            prediction = np.full((len(self.seeds), len(self.y)), -1, dtype=int)
            for si, seed in enumerate(self.seeds):
                for fold, split in self.splits.items():
                    path = self.checkpoint(fold, descriptor, target, seed, additional_root)
                    with np.load(path, allow_pickle=False) as saved:
                        prediction[si, split["test_indices"]] = saved["prediction"]
            oof[descriptor] = dict(
                ids=self.ids,
                truth=self.y,
                groups=self.groups,
                prediction=prediction,
                seeds=np.array(self.seeds),
                fold=self.fold_assignment,
            )
            hc[descriptor] = load_npz(
                self.checkpoint("hc", descriptor, target, additional_root=additional_root)
            )
            if save_oof:
                save_npz(
                    self.fit_root
                    / (
                        make_artifact_name("Bi512", descriptor, "allfolds", "all", "rf_oof")
                        + ".npz"
                    ),
                    **oof[descriptor],
                )
        return oof, hc


def analyze_bi512(oof, hc, *, samples=10000, seed=0):
    """Compute macro F1 scores and paired bootstrap comparisons for RF and HC-based methods."""
    rf_result, rf_draws = bootstrap_rf_f1(oof, samples=samples, seed=seed)
    hc_result, hc_draws, weights = bootstrap_hc_f1(hc, samples=samples, seed=seed)
    return dict(RF=rf_result, HC=hc_result), dict(
        RF_delta=rf_draws, HC_rematched=hc_draws, HC_condition_counts=weights
    )
