#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

// =========================================================
// FUNCTION PROTOTYPE
// =========================================================
void sparse__multiply(
    int rows,
    int cols,
    const double* A,
    const double* x,
    int* out_nnz,
    double* values,
    int* col_indices,
    int* row_ptrs,
    double* y
);


static inline double is_significant(double x) {
    union { double d; unsigned long u; } converter;
    converter.d = x;
    converter.u &= 0x7FFFFFFFFFFFFFFFULL;
    return converter.u >= (1023ULL - 23) << 52;
}

// =========================================================
// TODO: USER IMPLEMENTATION
// =========================================================
void sparse_multiply(
    int rows, int cols, const double* A, const double* x,
    int* out_nnz, double* values, int* col_indices, int* row_ptrs,
    double* y
) {
  int nnz = 0;
  row_ptrs[0] = 0;
  int row, col;
  for (row = 0; row < rows; row++) {
    col = 0;
    const double* A_row = &A[row * cols];
    for (; col + 7 < cols; col += 8) {
      double val0 = A_row[col];
      double val1 = A_row[col + 1];
      double val2 = A_row[col + 2];
      double val3 = A_row[col + 3];
      double val4 = A_row[col + 4];
      double val5 = A_row[col + 5];
      double val6 = A_row[col + 6];
      double val7 = A_row[col + 7];
      if (is_significant(val0)) { values[nnz] = val0; col_indices[nnz++] = col; }
      if (is_significant(val1)) { values[nnz] = val1; col_indices[nnz++] = col + 1; }
      if (is_significant(val2)) { values[nnz] = val2; col_indices[nnz++] = col + 2; }
      if (is_significant(val3)) { values[nnz] = val3; col_indices[nnz++] = col + 3; }
      if (is_significant(val4)) { values[nnz] = val4; col_indices[nnz++] = col + 4; }
      if (is_significant(val5)) { values[nnz] = val5; col_indices[nnz++] = col + 5; }
      if (is_significant(val6)) { values[nnz] = val6; col_indices[nnz++] = col + 6; }
      if (is_significant(val7)) { values[nnz] = val7; col_indices[nnz++] = col + 7; }
    }
    for (; col + 3 < cols; col += 4) {
      double val0 = A_row[col];
      double val1 = A_row[col + 1];
      double val2 = A_row[col + 2];
      double val3 = A_row[col + 3];
      if (is_significant(val0)) { values[nnz] = val0; col_indices[nnz++] = col; }
      if (is_significant(val1)) { values[nnz] = val1; col_indices[nnz++] = col + 1; }
      if (is_significant(val2)) { values[nnz] = val2; col_indices[nnz++] = col + 2; }
      if (is_significant(val3)) { values[nnz] = val3; col_indices[nnz++] = col + 3; }
    }
    for (; col < cols; col++) {
      double val0 = A_row[col];
      if (is_significant(val0)) { values[nnz] = val0; col_indices[nnz++] = col;}
    }
    row_ptrs[row + 1] =  nnz;
  }
  *out_nnz = nnz;

  for (row = 0; row < rows; row++) {
    int start = row_ptrs[row];
    int end = row_ptrs[row + 1];
    const double* v_ptr = values + start;
    const int*    c_ptr = col_indices + start;
    int n = end - start;

    double sum = 0;
//    double sum1 = 0;
    int i = 0;
    for (; i + 7 < n; i += 8) {
      sum += v_ptr[0] * x[c_ptr[0]];
      sum += v_ptr[1] * x[c_ptr[1]];
      sum += v_ptr[2] * x[c_ptr[2]];
      sum += v_ptr[3] * x[c_ptr[3]];
      sum += v_ptr[4] * x[c_ptr[4]];
      sum += v_ptr[5] * x[c_ptr[5]];
      sum += v_ptr[6] * x[c_ptr[6]];
      sum += v_ptr[7] * x[c_ptr[7]];
      v_ptr += 8; c_ptr += 8;
    }
    for (; i + 3 < n; i += 4) {
      sum += v_ptr[0] * x[c_ptr[0]];
      sum += v_ptr[1] * x[c_ptr[1]];
      sum += v_ptr[2] * x[c_ptr[2]];
      sum += v_ptr[3] * x[c_ptr[3]];
      v_ptr += 4; c_ptr += 4;
    }
    for (; i < n; i++) {
      sum += *v_ptr * x[*c_ptr];
      v_ptr++; c_ptr++;
    }
    y[row] = sum;
  }
}

// =========================================================
// TEST HARNESS
// =========================================================
int main(void) {
    srand(time(NULL));
    
    const int num_iterations = 100000;
    int passed_count = 0;

    for (int iter = 0; iter < num_iterations; ++iter) {
        int rows = rand() % 41 + 5;
        int cols = rand() % 41 + 5;
        double density = 0.05 + (rand() / (double) RAND_MAX) * 0.35;
        
        size_t mat_sz = (size_t) rows * cols;

        double* A = calloc(mat_sz, sizeof(double));
        for (size_t i = 0; i < mat_sz; ++i) {
            if (((double) rand() / RAND_MAX) < density) {
                A[i] = ((double) rand() / RAND_MAX) * 20.0 - 10.0;
            }
        }

        double* values = malloc(mat_sz * sizeof(double));
        int* col_indices = malloc(mat_sz * sizeof(int));
        int* row_ptrs = malloc((rows + 1) * sizeof(int));
        double* x = malloc(cols * sizeof(double));
        double* y_user = malloc(rows * sizeof(double));
        double* y_ref = calloc(rows, sizeof(double));
        int out_nnz = 0;

        for (int i = 0; i < cols; ++i) {
            x[i] = ((double) rand() / RAND_MAX) * 20.0 - 10.0;
        }

        for (int i = 0; i < rows; ++i) {
            double sum = 0.0;
            for (int j = 0; j < cols; ++j) {
                sum += A[i * cols + j] * x[j];
            }
            y_ref[i] = sum;
        }

        sparse_multiply(rows, cols, A, x, &out_nnz, values, col_indices, row_ptrs, y_user);

        double max_err = 0.0;
        int passed = 1;
        for (int i = 0; i < rows; ++i) {
            double diff = fabs(y_user[i] - y_ref[i]);
            double tol = 1e-7 + 1e-7 * fabs(y_ref[i]); // Mixed absolute/relative tolerance
            if (diff > tol) {
                max_err = fmax(max_err, diff);
                passed = 0;
            }
        }

        if (passed) {
            passed_count++;
        }

        printf(
            "Iter %2d [%3dx%3d, density=%.2f, nnz=%4d]: %s (Max error: %.2e)\n",
            iter, rows, cols, density, out_nnz, passed ? "PASS" : "FAIL", max_err
        );

        free(A);
        free(values);
        free(col_indices);
        free(row_ptrs);
        free(x);
        free(y_user);
        free(y_ref);
    }

    printf(
        "\n%s (%d/%d iterations passed)\n",
        passed_count == num_iterations ? "All tests passed!" : "Some tests failed.",
        passed_count, num_iterations
    );
           
    return passed_count == num_iterations ? 0 : 1;
}
