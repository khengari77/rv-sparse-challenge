# RV-Sparse Challenge: From Naive Code to a 2.68× Speedup 

## The Origin Story
This project started with a late-night deep dive into the [RISC-V Mentorship website](https://riscv.org/job/rv-sparse-open-source-risc-v-vector-accelerated-sparse-linear-algebra-library-risc-v-mentorship/). I stumbled upon an internship posting for an open-source RISC-V vector-accelerated sparse linear algebra library. 

I had always been fascinated by RISC-V architecture and vector operations, but I had never built anything in that domain. In fact, when I first read the coding challenge, **I didn't know a single thing about CSR (Compressed Sparse Row) format.** 

Instead of backing down, I spent an entire evening researching. I read up on how CSR works, drew out matrices, and traced the compression algorithm by hand on paper until it clicked. Only then did I write the first naive implementation. 

Over a two-day sprint, I refined that initial code through 8 distinct versions, squeezing out a **2.68× speedup** over the baseline on a soft-float RISC-V core. 

I admit I did use AI in this challenge but not for writing code but rather I brought AI into the loop strictly as an auditing tool. I used it to analyze the generated assembly, verify what the compiler was actually doing (or failing to do, like loop unrolling), and identify optimization blind spots I might have overlooked. The major algorithmic leaps—specifically the unrolling strategies and the mathematical bit-operation trick—were derived from my own research and prior knowledge.


---

## The Challenge

The objective was to implement a `sparse_multiply` function that performs the following:
1. **Scan** a dense row-major matrix $A$ and identify non-zero elements.
2. **Extract** them into CSR format.
3. **Compute** the product $y = A \times x$ using the CSR data.
4. **Write** the result directly into a caller-provided output buffer.

**The Critical Constraint:** Zero dynamic memory allocation. All memory is pre-allocated by the caller.

---

## The Optimization Journey

I benchmarked each of the 8 versions on a RISC-V core via QEMU (128×128 matrix, ~14% density, 1,000,000 runs). Here is how the performance evolved.

### Act I: The Naive Start & The Illusion of Cleverness (v1 & v2)
After my evening of hand-calculating CSR layouts, I wrote **v1**. It used `fabs(val) > 1e-7` to skip zeros and standard array indexing to compute the math. It was correct, but slow. 

I thought I could outsmart the compiler in **v2** by swapping array indexing (`values[col] * x[col_indices[col]]`) for raw pointer walking (`*val_ptr++ * x[*col_ptr++]`). 
* **The Result:** Practically zero speedup. 
* **The Lesson:** By auditing the assembly, I realized modern compilers like GCC are already incredibly good at optimizing sequential array access into pointer arithmetic. I needed to look elsewhere.

### Act II: Breaking the Chains Manually (v3 & v4)
If the compiler was so smart, why was the code still slow? The bottleneck was the dense-to-CSR scan. Because extracting non-zeros involves a data-dependent branch and a running counter (`nnz`), the generated assembly showed that the compiler couldn't safely auto-vectorize or unroll the loop. 

In **v3** and **v4**, I manually unrolled the scan loop by a factor of 4. This heavily reduced loop condition overhead and exposed instruction-level parallelism that the compiler was legally barred from assuming.
* **The Result:** A solid **1.40× speedup**. We were getting somewhere.

### Act III: Channeling John Carmack (v5) — *The Breakthrough*
Reviewing the execution, I noticed a massive bottleneck that had nothing to do with memory: `fabs()`. 

On a standard RISC-V core without a hardware Floating Point Unit (FPU), every call to `fabs()` (or any `<math.h>` function) triggers a slow, expensive soft-float library call. I needed a way to check if a double-precision float was practically zero without doing any actual floating-point math.

I remembered the legendary **Fast Inverse Square Root (`Q_rsqrt`)** algorithm from the *Quake III Arena* source code. It bypassed expensive float math by treating the bits of a float as an integer to perform rough logarithmic estimates. I applied a similar "evil floating point bit hack" via type-punning to solve my problem:

```c
static inline int is_significant(double x) {
    // Type-pun the double to a 64-bit unsigned integer
    // Bitwise AND with 0x7FFFFFFFFFFFFFFF clears the sign bit (absolute value)
    // Compare against the integer representation of our 1e-7 threshold
    return (((*(const unsigned long*)&(x)) & 0x7FFFFFFFFFFFFFFFULL) >= ((1023ULL - 23) << 52)); 
}
```
By doing this, I completely eliminated the soft-float function call. The CPU just masks a bit and does an integer comparison. 
* **The Result:** CPU cycles plummeted. This single trick brought the performance to a **1.91× speedup**.

### Act IV: Finding the Sweet Spot (v6, v7, & v8)
With the FP overhead gone, I went back to loop unrolling. 
* **v6** unrolled the scan loop 8× (jumped to a **2.52× speedup**).
* **v7** pushed it to 16×, but hit diminishing returns due to register pressure and instruction cache limits (**2.58×**).
* **v8 (The Final Form)** found the perfect harmony: I kept the dense scan at 8× unrolling, and applied 8× unrolling to the CSR matrix-vector multiplication loop as well, paired with pointer walking. 

* **Final Result:** A **2.68× speedup** over the baseline.

---

## The Data

```text
=== RISC-V Sparse Multiply Benchmark (10000 Runs) ===
Matrix size: 128x128

Version                                  | Avg Cycles   | Speedup  | Status
------------------------------------------------------------------------------
Version 1 (Base)                         | 450608       | 1.00   x | PASS (err: 0.0e+00)
Version 2 (Ptr walk)                     | 449878       | 1.00   x | PASS (err: 0.0e+00)
Version 3 (4x Unroll + ptr walk)         | 322740       | 1.40   x | PASS (err: 0.0e+00)
Version 4 (4x Unroll )                   | 326724       | 1.38   x | PASS (err: 0.0e+00)
Version 5 (4x Unroll + bitshift)         | 236260       | 1.91   x | PASS (err: 0.0e+00)
Version 6 (8x Unroll + bitshift)         | 179096       | 2.52   x | PASS (err: 0.0e+00)
Version 7 (16x Unroll + bitshift)        | 174434       | 2.58   x | PASS (err: 0.0e+00)
Version 8 (8x Unroll (Both) + bitshift)  | 167917       | 2.68   x | PASS (err: 0.0e+00)
------------------------------------------------------------------------------
```

## Key Takeaways
1. **Sometimes the compiler needs help.** The compiler couldn't safely auto-vectorize or unroll because of the data-dependent store pattern in the CSR scan. Manually unrolling exposed the parallelism.
2. **Measure, don't guess.** Pointer walking (v2) was expected to be faster but barely moved the needle vs. indexed access. On the other hand, the compiler was expected to unroll the loop by itself, but it didn't. Always benchmark and audit the assembly.
3. **Micro-optimizations do make a difference.** In high-level web or backend code, micro-optimizing is often considered bad practice. But down at the hardware level—especially in a soft-float embedded environment—replacing a single `fabs()` call with a bitwise mask yielded a staggering 1.91× speedup. Every instruction counts.
4. **Never underestimate prior knowledge.** The breakthrough in Version 5 didn't come from a textbook on sparse matrices. It came from remembering a hack from a 1999 3D game engine (*Quake III*). Drawing connections between seemingly unrelated domains can unlock unorthodox but highly effective engineering solutions.

---

## Build & Run

A `Makefile` is provided to streamline the build process.

### Prerequisites
- **RISC-V GCC toolchain** (`riscv64-unknown-linux-gnu-gcc`)
- **QEMU user-mode** (`qemu-riscv64`) for running the benchmark locally
- Standard `gcc` for the basic challenge test harness

### Run the Correctness Test
To verify the correctness of the final implementation using your host's native `gcc`:
```sh
make challenge
./challenge
```

### Run the Benchmark (RISC-V cycle-accurate)
To cross-compile the full suite of 8 versions and generate the cycle/speedup table via QEMU:
```sh
make benchmark
qemu-riscv64 ./benchmark
```

### Clean Up
To remove the compiled binaries:
```sh
make clean
```
