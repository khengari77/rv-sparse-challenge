#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

static inline int is_significant(double x) {
    union { double d; unsigned long u; } conv;
    conv.d = x;
    conv.u &= 0x7FFFFFFFFFFFFFFFULL;
    // 
    return conv.u >= (1023ULL - 23) << 52;
}

static inline unsigned long long get_cycles() {
    unsigned long long cycles;
#if defined(__riscv)
    asm volatile ("rdcycle %0" : "=r" (cycles));
#else
    cycles = 0;
#endif
    return cycles;
}

void sparse_multiply_v1(
    int rows, int cols, const double* A, const double* x,
    int* out_nnz, double* values, int* col_indices, int* row_ptrs,
    double* y
) {
  *out_nnz = 0;
  row_ptrs[0] = 0;
  int row, col;
  for (row = 0; row < rows; row++) {
    for (col = 0; col < cols; col++) {
      if (fabs(A[row * cols + col]) > 1e-7) {
        values[*out_nnz] = A[row * cols + col];
        col_indices[*out_nnz] = col;
        *out_nnz = *out_nnz + 1;
      }
    }
    row_ptrs[row + 1] = *out_nnz;
  }
  
  double row_sum = 0;
  for (row = 0; row < rows; row++) {
    row_sum = 0;
    for (col = row_ptrs[row]; col < row_ptrs[row + 1]; col++) {
      row_sum += values[col] * x[col_indices[col]];
    }
    y[row] = row_sum;
  }
}

void sparse_multiply_v2(
    int rows, int cols, const double* A, const double* x,
    int* out_nnz, double* values, int* col_indices, int* row_ptrs,
    double* y
) {
  const double EPSILON = 1e-7;
  int nnz = 0;
  row_ptrs[0] = 0;
  int row, col;
  for (row = 0; row < rows; row++) {
    for (col = 0; col < cols; col++) {
      double val = A[row * cols + col];
      if (fabs(val) > EPSILON) {
        values[nnz] = val;
        col_indices[nnz++] = col;
      }
    }
    row_ptrs[row + 1] =  nnz;
    *out_nnz = nnz;
  }
  
  int start = 0;
  for (row = 0; row < rows; row++) {
    int end = row_ptrs[row + 1];
    const double *val_ptr = &values[start];
    const int    *col_ptr = &col_indices[start];
    const double *val_end = &values[end];
    double row_sum = 0.0;
    while (val_ptr < val_end) {
      row_sum += *val_ptr++ * x[*col_ptr++];
    }
    y[row] = row_sum;
    start = end;
  }
}


void sparse_multiply_v3(
    int rows, int cols, const double* A, const double* x,
    int* out_nnz, double* values, int* col_indices, int* row_ptrs,
    double* y
) {
  const double EPSILON = 1e-7;
  int nnz = 0;
  row_ptrs[0] = 0;
  int row, col;
  for (row = 0; row < rows; row++) {
    col = 0;
    const double* A_row = &A[row * cols];
    for (; col + 3 < cols; col += 4) {
      double val0 = A_row[col];
      double val1 = A_row[col + 1];
      double val2 = A_row[col + 2];
      double val3 = A_row[col + 3];
      if (fabs(val0) > EPSILON) { values[nnz] = val0; col_indices[nnz++] = col; }
      if (fabs(val1) > EPSILON) { values[nnz] = val1; col_indices[nnz++] = col + 1; }
      if (fabs(val2) > EPSILON) { values[nnz] = val2; col_indices[nnz++] = col + 2; }
      if (fabs(val3) > EPSILON) { values[nnz] = val3; col_indices[nnz++] = col + 3; }
    }
    for (; col < cols; col++) {
      double val = A[row * cols + col];
      if (fabs(val) > EPSILON) { values[nnz] = val; col_indices[nnz++] = col;}
    }
    row_ptrs[row + 1] =  nnz;
    *out_nnz = nnz;
  }
  
  int start = 0;
  for (row = 0; row < rows; row++) {
    int end = row_ptrs[row + 1];
    const double *val_ptr = &values[start];
    const int    *col_ptr = &col_indices[start];
    const double *val_end = &values[end];
    double row_sum = 0.0;
    while (val_ptr < val_end) {
      row_sum += *val_ptr++ * x[*col_ptr++];
    }
    y[row] = row_sum;
    start = end;
  }
}

void sparse_multiply_v4(
    int rows, int cols, const double* A, const double* x,
    int* out_nnz, double* values, int* col_indices, int* row_ptrs,
    double* y
) {
  const double EPSILON = 1e-7;
  int nnz = 0;
  row_ptrs[0] = 0;
  int row, col;
  for (row = 0; row < rows; row++) {
    col = 0;
    const double* A_row = &A[row * cols];
    for (; col + 3 < cols; col += 4) {
      double val0 = A_row[col];
      double val1 = A_row[col + 1];
      double val2 = A_row[col + 2];
      double val3 = A_row[col + 3];
      if (fabs(val0) > EPSILON) { values[nnz] = val0; col_indices[nnz++] = col; }
      if (fabs(val1) > EPSILON) { values[nnz] = val1; col_indices[nnz++] = col + 1; }
      if (fabs(val2) > EPSILON) { values[nnz] = val2; col_indices[nnz++] = col + 2; }
      if (fabs(val3) > EPSILON) { values[nnz] = val3; col_indices[nnz++] = col + 3; }
    }
    for (; col < cols; col++) {
      double val = A[row * cols + col];
      if (fabs(val) > EPSILON) { values[nnz] = val; col_indices[nnz++] = col;}
    }
    row_ptrs[row + 1] =  nnz;
    *out_nnz = nnz;
  }

  double row_sum = 0;
  for (row = 0; row < rows; row++) {
    row_sum = 0;
    for (col = row_ptrs[row]; col < row_ptrs[row + 1]; col++) {
      row_sum += values[col] * x[col_indices[col]];
    }
    y[row] = row_sum;
  }
}

void sparse_multiply_v5(
    int rows, int cols, const double* A, const double* x,
    int* out_nnz, double* values, int* col_indices, int* row_ptrs,
    double* y
) {
  const double EPSILON = 1e-7;
  int nnz = 0;
  row_ptrs[0] = 0;
  int row, col;
  for (row = 0; row < rows; row++) {
    col = 0;
    const double* A_row = &A[row * cols];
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
      double val = A_row[col];
      if (is_significant(val)) { values[nnz] = val; col_indices[nnz++] = col;}
    }
    row_ptrs[row + 1] =  nnz;
    *out_nnz = nnz;
  }

  double row_sum = 0;
  for (row = 0; row < rows; row++) {
    row_sum = 0;
    for (col = row_ptrs[row]; col < row_ptrs[row + 1]; col++) {
      row_sum += values[col] * x[col_indices[col]];
    }
    y[row] = row_sum;
  }
}

void sparse_multiply_v6(
    int rows, int cols, const double* A, const double* x,
    int* out_nnz, double* values, int* col_indices, int* row_ptrs,
    double* y
) {
  const double EPSILON = 1e-7;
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
    *out_nnz = nnz;
  }

  double row_sum = 0;
  for (row = 0; row < rows; row++) {
    row_sum = 0;
    for (col = row_ptrs[row]; col < row_ptrs[row + 1]; col++) {
      row_sum += values[col] * x[col_indices[col]];
    }
    y[row] = row_sum;
  }
}

typedef void (*spmv_func_t)(int, int, const double*, const double*, int*, double*, int*, int*, double*);

typedef struct {
    const char* name;
    spmv_func_t func;
} spmv_version_t;


int main(void) {
    const int RUNS = 10000;
    const int rows = 128;
    const int cols = 128;
    size_t mat_sz = (size_t) rows * cols;

    double* A = calloc(mat_sz, sizeof(double));
    double* x = malloc(cols * sizeof(double));
    double* y_ref = calloc(rows, sizeof(double));

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            if ((i + j * 3) % 7 == 0) { 
                A[i * cols + j] = (double)((i * 17 + j * 31) % 20) - 10.0;
            }
        }
    }
    for (int i = 0; i < cols; ++i) {
        x[i] = (double)((i * 13) % 20) - 10.0;
    }

    // Reference Calculation
    for (int i = 0; i < rows; ++i) {
        double sum = 0.0;
        for (int j = 0; j < cols; ++j) {
            sum += A[i * cols + j] * x[j];
        }
        y_ref[i] = sum;
    }

    spmv_version_t versions[] = {
        {"Version 1 (Base)", sparse_multiply_v1},
        {"Version 2 (Ptr walk)", sparse_multiply_v2},
        {"Version 3 (4x Unroll + ptr walk)", sparse_multiply_v3}, 
        {"Version 4 (4x Unroll )", sparse_multiply_v4},
        {"Version 5 (4x Unroll + bitshift)", sparse_multiply_v5},
        {"Version 6 (8x Unroll + bitshift)", sparse_multiply_v6}
    };
    int num_versions = sizeof(versions) / sizeof(versions[0]);

    double* values = malloc(mat_sz * sizeof(double));
    int* col_indices = malloc(mat_sz * sizeof(int));
    int* row_ptrs = malloc((rows + 1) * sizeof(int));
    double* y_test = malloc(rows * sizeof(double));
    int out_nnz = 0;

    printf("=== RISC-V Sparse Multiply Benchmark (%d Runs) ===\n", RUNS);
    printf("Matrix size: %dx%d\n\n", rows, cols);
    printf("%-40s | %-12s | %-8s | %s\n", "Version", "Avg Cycles", "Speedup", "Status");
    printf("------------------------------------------------------------------------------\n");

    unsigned long long baseline_avg_cycles = 0;

    for (int v = 0; v < num_versions; v++) {
        unsigned long long total_cycles = 0;
        int all_runs_passed = 1;
        double overall_max_err = 0.0;

        versions[v].func(rows, cols, A, x, &out_nnz, values, col_indices, row_ptrs, y_test);

        for (int run = 0; run < RUNS; run++) {
            memset(values, 0, mat_sz * sizeof(double));
            memset(col_indices, 0, mat_sz * sizeof(int));
            memset(row_ptrs, 0, (rows + 1) * sizeof(int));
            memset(y_test, 0, rows * sizeof(double));
            out_nnz = 0;
            
            unsigned long long start_cycles = get_cycles();
            versions[v].func(rows, cols, A, x, &out_nnz, values, col_indices, row_ptrs, y_test);
            unsigned long long end_cycles = get_cycles();
            
            total_cycles += (end_cycles - start_cycles);

            for (int r = 0; r < rows; ++r) {
                double diff = fabs(y_test[r] - y_ref[r]);
                if (diff > 1e-7) {
                    all_runs_passed = 0;
                    if (diff > overall_max_err) overall_max_err = diff;
                }
            }
        }

        unsigned long long avg_cycles = total_cycles / RUNS;
        
        if (v == 0) baseline_avg_cycles = avg_cycles;
        double speedup = (double)baseline_avg_cycles / (double)(avg_cycles == 0 ? 1 : avg_cycles);

#if defined(__riscv)
        printf("%-40s | %-12llu | %-7.2fx | %s (err: %.1e)\n", 
               versions[v].name, avg_cycles, speedup, all_runs_passed ? "PASS" : "FAIL", overall_max_err);
#else
        printf("%-40s | %-12s | %-7s | %s (err: %.1e)\n", 
               versions[v].name, "N/A", "N/A", all_runs_passed ? "PASS" : "FAIL", overall_max_err);
#endif
    }
    
    printf("------------------------------------------------------------------------------\n");

    free(A); free(x); free(y_ref);
    free(values); free(col_indices); free(row_ptrs); free(y_test);

    return 0;
}
