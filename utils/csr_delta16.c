/* Lossless CSR index codec. No floating-point operations.
 * Returns 1=compressed, 0=use original int32 block, negative=invalid input.
 * Every row stores first_column[r], deltas[ptr[r]]=0, then positive deltas.
 * Empty rows store first_column[r]=-1. Deltas >65535 fall back losslessly.
 */
#include <stdint.h>
#include <limits.h>

int csr_delta16_encode(int64_t rows, int64_t nnz, int32_t columns,
                       const int64_t *ptr, const int32_t *index,
                       uint16_t *delta, int32_t *first_column) {
    if (rows < 0 || nnz < 0 || columns < 0 || ptr[0] != 0 || ptr[rows] != nnz)
        return -1;
    int compressed = 1;
    for (int64_t row = 0; row < rows; ++row) {
        int64_t start = ptr[row], stop = ptr[row + 1];
        if (start < 0 || stop < start || stop > nnz) return -2;
        first_column[row] = -1;
        for (int64_t j = start; j < stop; ++j) {
            int32_t current = index[j];
            if (current < 0 || current >= columns) return -3;
            if (j == start) {
                first_column[row] = current;
                delta[j] = 0;
            } else {
                int64_t gap = (int64_t)current - (int64_t)index[j - 1];
                if (gap <= 0 || gap > UINT16_MAX) {
                    compressed = 0;
                    delta[j] = 0;
                } else {
                    delta[j] = (uint16_t)gap;
                }
            }
        }
    }
    return compressed;
}

int csr_delta16_decode(int64_t rows, int64_t nnz, int32_t columns,
                       const int64_t *ptr, const uint16_t *delta,
                       const int32_t *first_column, int32_t *index) {
    if (rows < 0 || nnz < 0 || columns < 0 || ptr[0] != 0 || ptr[rows] != nnz)
        return -1;
    for (int64_t row = 0; row < rows; ++row) {
        int64_t start = ptr[row], stop = ptr[row + 1];
        if (start < 0 || stop < start || stop > nnz) return -2;
        if (start == stop) {
            if (first_column[row] != -1) return -3;
            continue;
        }
        int64_t current = first_column[row];
        if (current < 0 || current >= columns || delta[start] != 0) return -3;
        index[start] = (int32_t)current;
        for (int64_t j = start + 1; j < stop; ++j) {
            if (delta[j] == 0) return -4;
            current += delta[j];
            if (current >= columns || current > INT32_MAX) return -4;
            index[j] = (int32_t)current;
        }
    }
    return 1;
}
