/* Exact row-ordered X^T(XV), with float32 storage and float64 arithmetic.
 * Compile without reassociation. Standard multiply-add contraction matches
 * the installed SciPy sparse kernels and is covered by bitwise checks.
 * Input CSR must contain canonical entries (no duplicate columns per row).
 * The caller owns validation of index bounds and starts output at zero.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void gram12(const float *restrict data, const int32_t *restrict indices,
                   const int32_t *restrict indptr, int64_t rows,
                   const double *restrict v, double *restrict out) {
    for (int64_t i = 0; i < rows; ++i) {
        double row[12] = {0.0};
        const int32_t first = indptr[i], stop = indptr[i + 1];
        for (int32_t at = first; at < stop; ++at) {
            const double a = (double)data[at];
            const double *restrict x = v + (int64_t)indices[at] * 12;
            for (int j = 0; j < 12; ++j)
                row[j] += a * x[j];
        }
        for (int32_t at = first; at < stop; ++at) {
            const double a = (double)data[at];
            double *restrict y = out + (int64_t)indices[at] * 12;
            for (int j = 0; j < 12; ++j)
                y[j] += a * row[j];
        }
    }
}

int urp_fused_csr_gram(const float *restrict data,
                       const int32_t *restrict indices,
                       const int32_t *restrict indptr,
                       int64_t rows, int32_t targets,
                       const double *restrict v, double *restrict out) {
    if (rows < 0 || targets < 1) return -1;
    if (targets == 12) {
        gram12(data, indices, indptr, rows, v, out);
        return 0;
    }
    double *row = calloc((size_t)targets, sizeof(double));
    if (row == NULL) return -2;
    for (int64_t i = 0; i < rows; ++i) {
        memset(row, 0, (size_t)targets * sizeof(double));
        const int32_t first = indptr[i], stop = indptr[i + 1];
        for (int32_t at = first; at < stop; ++at) {
            const double a = (double)data[at];
            const double *restrict x = v + (int64_t)indices[at] * targets;
            for (int32_t j = 0; j < targets; ++j)
                row[j] += a * x[j];
        }
        for (int32_t at = first; at < stop; ++at) {
            const double a = (double)data[at];
            double *restrict y = out + (int64_t)indices[at] * targets;
            for (int32_t j = 0; j < targets; ++j)
                y[j] += a * row[j];
        }
    }
    free(row);
    return 0;
}

static void gram_delta16_12(const float *restrict data,
                            const uint16_t *restrict deltas,
                            const int32_t *restrict first_columns,
                            const int32_t *restrict indptr, int64_t rows,
                            const double *restrict v, double *restrict out) {
    for (int64_t i = 0; i < rows; ++i) {
        double row[12] = {0.0};
        const int32_t first = indptr[i], stop = indptr[i + 1];
        int32_t column = first_columns[i];
        for (int32_t at = first; at < stop; ++at) {
            column += (int32_t)deltas[at];
            const double a = (double)data[at];
            const double *restrict x = v + (int64_t)column * 12;
            for (int j = 0; j < 12; ++j)
                row[j] += a * x[j];
        }
        column = first_columns[i];
        for (int32_t at = first; at < stop; ++at) {
            column += (int32_t)deltas[at];
            const double a = (double)data[at];
            double *restrict y = out + (int64_t)column * 12;
            for (int j = 0; j < 12; ++j)
                y[j] += a * row[j];
        }
    }
}

int urp_fused_csr_gram_delta16(const float *restrict data,
                              const uint16_t *restrict deltas,
                              const int32_t *restrict first_columns,
                              const int32_t *restrict indptr,
                              int64_t rows, int32_t targets,
                              const double *restrict v, double *restrict out) {
    if (rows < 0 || targets < 1) return -1;
    if (targets == 12) {
        gram_delta16_12(data, deltas, first_columns, indptr, rows, v, out);
        return 0;
    }
    double *row = calloc((size_t)targets, sizeof(double));
    if (row == NULL) return -2;
    for (int64_t i = 0; i < rows; ++i) {
        memset(row, 0, (size_t)targets * sizeof(double));
        const int32_t first = indptr[i], stop = indptr[i + 1];
        int32_t column = first_columns[i];
        for (int32_t at = first; at < stop; ++at) {
            column += (int32_t)deltas[at];
            const double a = (double)data[at];
            const double *restrict x = v + (int64_t)column * targets;
            for (int32_t j = 0; j < targets; ++j)
                row[j] += a * x[j];
        }
        column = first_columns[i];
        for (int32_t at = first; at < stop; ++at) {
            column += (int32_t)deltas[at];
            const double a = (double)data[at];
            double *restrict y = out + (int64_t)column * targets;
            for (int32_t j = 0; j < targets; ++j)
                y[j] += a * row[j];
        }
    }
    free(row);
    return 0;
}
