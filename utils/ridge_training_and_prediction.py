"""Fit ridge regression and select target-specific penalties for SMP/QM9."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import batched
import time

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from .experiment_tools import make_artifact_name, save_json
from .native_gram import prepare_native_gram
from .ridge_storage import (
    SparseFeatureBlocks,
    load_statistics,
    release_ridge_memory,
    save_npz_atomic,
    statistics_key,
)


@release_ridge_memory
def fit_ridge_regression(
    feature_matrix,
    y,
    train_indices,
    validation_indices,
    test_indices,
    columns,
    out,
    descriptor,
    workers=1,
    *,
    cache_bytes=6 * 1024**3,
    verbose=False,
):
    """Minimize mean squared error + lambda*||beta||², with an unpenalized intercept.

    SP uses compact storage and native block products when available, checked
    against SciPy arithmetic. Both descriptors retain the same normalization,
    ordered 512-row reductions and CG criteria; validation selects each penalty.
    Set verbose=True for block and solver diagnostics.
    """
    n, p = len(train_indices), len(columns)
    input_started = input_last_report = time.perf_counter()
    print(f"{descriptor} ridge: preparing inputs", flush=True)

    def input_progress():
        """Report elapsed preparation time at most once every 30 seconds."""
        nonlocal input_last_report
        now = time.perf_counter()
        if now - input_last_report >= 30:
            print(f"{descriptor} ridge: preparing inputs ({now - input_started:.0f}s)", flush=True)
            input_last_report = now

    with ExitStack() as stack:
        blocks = stack.enter_context(
            SparseFeatureBlocks(
                feature_matrix,
                columns,
                out / "work" / descriptor,
                cache_bytes=0 if descriptor == "SP_chi" else cache_bytes,
                name=make_artifact_name("SMP_QM9", descriptor, "all", "shared", "ridge_inputs"),
                progress=input_progress,
            )
        )
        native_reader = None
        if descriptor == "SP_chi":
            # First run: build and verify lossless indices under work/SP_chi.
            # Later runs reuse that cache; the original PI files are unchanged.
            native_reader = prepare_native_gram(
                blocks.directory,
                blocks.meta,
                metadata_path=feature_matrix.path / "metadata.npz",
                source_prefix=blocks.name + "_",
                verbose=verbose,
                progress=input_progress,
            )
            if native_reader is not None:
                stack.callback(native_reader.close)
                if verbose:
                    print(
                        "SP_chi ridge: compact indices, float64 arithmetic, no float64 block cache",
                        flush=True,
                    )

        def chunks(rows):
            """Yield ordered CSR blocks within the training cache budget."""
            return blocks.chunks(rows, retain=np.array_equal(rows, train_indices))

        # Reuse exactly the same training-only statistics when resuming.
        key = statistics_key(blocks.source_paths, columns, train_indices, y[train_indices])
        stats_path = blocks.directory / f"{blocks.name}_statistics.npz"
        statistics = load_statistics(stats_path, key)
        if statistics is None:
            if verbose:
                print(descriptor, "ridge: computing training normalization (first run)", flush=True)
            # Training data alone determine feature and target normalization.
            total = np.zeros(p)
            square_total = np.zeros(p)
            norm = 0.0
            for _, feature_block in chunks(train_indices):
                total += np.asarray(feature_block.sum(0)).ravel()
                squared = feature_block.multiply(feature_block)
                square_total += np.asarray(squared.sum(0)).ravel()
                norm += np.sqrt(np.asarray(squared.sum(1)).ravel()).sum()
                input_progress()
            norm /= n
            feature_mean = total / n / norm
            target_mean = y[train_indices].mean(0)
            target_sd = y[train_indices].std(0)
            target_sd = np.where(target_sd > 0, target_sd, 1.0)
            target = (y[train_indices] - target_mean) / target_sd
            if verbose:
                print(descriptor, "ridge: computing training right-hand side", flush=True)
            rhs = np.zeros((p, y.shape[1]))
            for i, feature_block in chunks(train_indices):
                rhs += feature_block.T @ target[i : i + feature_block.shape[0]]
                input_progress()
            rhs = rhs / (n * norm) - feature_mean[:, None] * target.mean(0)
            diagonal = square_total / (n * norm**2) - feature_mean**2
            save_npz_atomic(
                stats_path,
                key=key,
                norm=norm,
                feature_mean=feature_mean,
                target_mean=target_mean,
                target_sd=target_sd,
                rhs=rhs,
                diagonal=diagonal,
            )
            del total, square_total, target, squared, feature_block
            if verbose:
                print(descriptor, "ridge: training statistics saved", flush=True)
        else:
            norm = statistics["norm"][()]
            feature_mean, target_mean, target_sd, rhs, diagonal = (
                statistics[name]
                for name in ("feature_mean", "target_mean", "target_sd", "rhs", "diagonal")
            )
            if verbose:
                print(descriptor, "ridge: reusing training normalization statistics", flush=True)
        print(
            f"{descriptor} ridge: inputs ready ({time.perf_counter() - input_started:.0f}s)",
            flush=True,
        )
        training_blocks = tuple(train_indices[i : i + 512] for i in range(0, n, 512))

        lambdas = np.logspace(-6, 0, 7)
        scores = np.empty((7, y.shape[1]))
        paths = {}
        beta = np.zeros_like(rhs)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for index in range(6, -1, -1):
                penalty = lambdas[index]
                last_saved = time.perf_counter()
                started, iterations = last_saved, 0

                def progress(current):
                    """Periodically save CG coefficients for resuming."""
                    nonlocal last_saved, iterations
                    iterations += 1
                    if time.perf_counter() - last_saved >= 30:
                        save_npz_atomic(partial, coefficients=current.reshape(rhs.shape))
                        last_saved = time.perf_counter()
                        message = (
                            f"{descriptor} ridge lambda={penalty:g}: training "
                            f"({last_saved - started:.0f}s)"
                        )
                        if verbose:
                            message += f"; iteration {iterations}; checkpoint saved"
                        print(message, flush=True)

                def ridge_matvec(flat):
                    """Apply the centered ridge operator without a dense Gram matrix."""
                    v = flat.reshape(p, -1)
                    result = penalty * v - feature_mean[:, None] * (feature_mean @ v)[None, :]

                    if descriptor == "SP_chi":

                        def gram(rows):
                            if native_reader is not None:
                                return native_reader.gram(rows, v)
                            # Prepare each uncached block in its own worker.
                            feature_block = next(blocks.chunks(rows))[1]
                            return feature_block.T @ (feature_block @ v)

                        batches = batched(training_blocks, workers)
                    else:

                        def gram(feature_block):
                            return feature_block.T @ (feature_block @ v)

                        batches = batched(
                            (feature_block for _, feature_block in chunks(train_indices)), workers
                        )
                    # Reduce 512-row products in their original order, independent of workers.
                    for batch in batches:
                        products = map(gram, batch) if workers == 1 else executor.map(gram, batch)
                        for product in products:
                            result += product / (n * norm**2)
                    return result.ravel()

                operator = LinearOperator(
                    (rhs.size, rhs.size), matvec=ridge_matvec, dtype=np.float64
                )
                preconditioner = LinearOperator(
                    operator.shape,
                    matvec=lambda v: (v.reshape(p, -1) / (diagonal + penalty)[:, None]).ravel(),
                    dtype=np.float64,
                )
                checkpoint = (
                    out / f"SMP_QM9__{descriptor}__train__seed_none__ridge_lambda{index:02d}.npz"
                )
                partial = out / (
                    f"SMP_QM9__{descriptor}__train__seed_none__ridge_lambda{index:02d}.partial.npz"
                )
                if checkpoint.exists():
                    with np.load(checkpoint) as saved:
                        beta = saved["coefficients"]
                    info = 0
                    print(f"{descriptor} ridge lambda={penalty:g}: using saved result", flush=True)
                else:
                    if partial.exists():
                        with np.load(partial) as saved:
                            beta = saved["coefficients"]
                        print(f"{descriptor} ridge lambda={penalty:g}: resuming", flush=True)
                    else:
                        print(f"{descriptor} ridge lambda={penalty:g}: training", flush=True)
                    flat, info = cg(
                        operator,
                        rhs.ravel(),
                        x0=beta.ravel(),
                        M=preconditioner,
                        rtol=1e-8,
                        atol=0,
                        maxiter=5000,
                        callback=progress,
                    )
                    beta = flat.reshape(rhs.shape)
                    save_npz_atomic(partial, coefficients=beta)
                residual = np.linalg.norm(
                    ridge_matvec(beta.ravel()).reshape(rhs.shape) - rhs, axis=0
                ) / np.maximum(np.linalg.norm(rhs, axis=0), np.finfo(float).tiny)
                if info or np.any(residual > 1e-6):
                    raise RuntimeError(
                        f"Ridge convergence failed: lambda={penalty}, residual={residual}"
                    )
                save_npz_atomic(checkpoint, compressed=True, coefficients=beta, residual=residual)
                partial.unlink(missing_ok=True)
                paths[index] = beta.copy()
                prediction = np.concatenate(
                    [
                        (feature_block @ beta / norm - feature_mean @ beta) * target_sd
                        + target_mean
                        for _, feature_block in chunks(validation_indices)
                    ]
                )
                scores[index] = np.mean(abs(prediction - y[validation_indices]), axis=0)
                print(f"{descriptor} ridge lambda={penalty:g}: complete", flush=True)
        best = np.array(
            [min(range(7), key=lambda k: (scores[k, j], -lambdas[k])) for j in range(y.shape[1])]
        )
        beta = np.column_stack([paths[best[j]][:, j] for j in range(y.shape[1])])
        prediction = np.concatenate(
            [
                (feature_block @ beta / norm - feature_mean @ beta) * target_sd + target_mean
                for _, feature_block in chunks(test_indices)
            ]
        )
        validation_prediction = np.concatenate(
            [
                (feature_block @ beta / norm - feature_mean @ beta) * target_sd + target_mean
                for _, feature_block in chunks(validation_indices)
            ]
        )
        save_npz_atomic(
            out / f"SMP_QM9__{descriptor}__test__seed_none__ridge_predictions.npz",
            compressed=True,
            prediction=prediction,
            truth=y[test_indices],
            test_rows=test_indices,
            val_prediction=validation_prediction,
            val_truth=y[validation_indices],
            coefficients=beta,
            columns=columns,
            feature_mean=feature_mean,
            feature_scale=norm,
            target_mean=target_mean,
            target_sd=target_sd,
        )
        save_json(
            out / f"SMP_QM9__{descriptor}__val__seed_none__ridge_selection.json",
            dict(lambdas=lambdas[best].tolist(), validation_MAE=scores.tolist()),
        )
        print(f"{descriptor} ridge: complete", flush=True)
