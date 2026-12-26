> **AI disclosure:** AI agents wrote this patch, its tests and this description, working under my direction.

Users building `run.c` with the default `make run` target (`gcc -O3` or `clang -O3`) see 1.69x to 2.32x higher end-to-end token throughput on CPU inference (257.6 vs 110.9 tok/s on a 15M-parameter Llama 2 model, 12,438 vs 7,370 tok/s on `stories260K`) with pure portable C and zero extra dependencies.

## What users get

Under strict IEEE-754 `-O3` builds (`make run`), the inner loop of `matmul` (`val += w[i * n + j] * x[j]`) has a loop-carried floating-point addition dependency and reloads `x[j]` on every output row. Processing 8 output rows in lockstep exposes 8 independent accumulation chains and shares each `x[j]` load across all 8 rows while keeping the exact per-row evaluation order.

Measured on an AMD Ryzen 9 7900X3D (x86-64 Linux), pinned to CPU 0 (`taskset -c 0`) for single-threaded builds and 4 OpenMP threads for `make runomp` (5-run interleaved medians):

| Build / Workload | Before | After | Change |
|---|---:|---:|---:|
| `make run` (`gcc -O3`), 15M model (`dim=288, hidden=768, 6L, vocab=32k`) | 110.9 tok/s | 257.6 tok/s | **2.32x** |
| `make run` (`gcc -O3`), `stories260K.bin` (`-t 0.0 -n 200`) | 7,370 tok/s | 12,438 tok/s | **1.69x** |
| `make run CC=clang` (`clang -O3`), 15M model | 109.1 tok/s | 240.8 tok/s | **2.21x** |
| `make runfast` (`gcc -Ofast`), 15M model | 337.1 tok/s | 371.1 tok/s | **1.10x** |
| `make runomp` (`gcc -Ofast -fopenmp -march=native`, `OMP_NUM_THREADS=4`), 15M model | 508.6 tok/s | 483.6 tok/s | **0.95x** |

On `make runomp` with 4 threads on the 60 MB 15M model, throughput is memory-bandwidth limited and slightly lower (-5% median, within run-to-run variance) because 8 concurrent row streams per thread split the hardware prefetcher across the 32,000-row classifier matrix. Users who only run `runq.c` see no change.

Cost: +30 lines of plain C in `run.c`, zero new headers, zero runtime helpers, and no stack-frame growth (stack usage stays flat at `matmul`).

## What changed

- `run.c` (`matmul`): tile the outer row loop in blocks of 8 (`d8 = d & ~7`), hoist row pointers `w0..w7` using `size_t` offsets, reuse `float xj = x[j]` across 8 scalar accumulators `v0..v7`, and run a scalar tail loop for remaining rows `d8..d`. Reached by every projection in `forward()` (`wq`, `wk`, `wv`, `wo`, `w1`, `w2`, `w3`, and `wcls`).

## Testing

> **Parity scope:** "bit-exact", "0 ULP", "0 LSB" and similar wording here means our tests found no differences on x86-64 Linux (AMD Ryzen 9 7900X3D), with GCC 14 (`-O3`, `-O3 -ffp-contract=off`) and Clang (`-O3`). We have not tested other architectures.

- `make testcc` (`gcc -O3 -o testc test.c -lm && ./testc`): `ALL OK` (run).
- `stories260K.bin` greedy decoding (`./run stories260K.bin -z tok512.bin -t 0.0 -n 200`): exact byte-for-byte stdout match (`sha256: f5a0e67db742...`) against unmodified `master` (run).
- Standalone `matmul` bit-exact parity across 13 edge and Transformer shapes (`0x0` through `768x288`) at `-O3 -ffp-contract=off`: `0 ULP` differences (run).
- `gcc -O3 -Wall -Wextra -fsanitize=address,undefined` on `run.c` and `test.c`: clean pass (run).
- ARM64 / Windows MSVC: not tested.

## Proof

> **Proof scope:** the proofs cover our separate Rattle kernels, not this patch.

We proved our separate standalone Rattle baseline (`llama2c_base::matmul_base`) and 8-row tiled (`llama2c_opt::matmul_opt`) kernels equivalent at 0 ULP (exact canonical IEEE-754 binary32 output for every row `r < d` given `d * n <= w.len()`) with 0 axioms via `bazel test //base:llama2c_base_test //opt:llama2c_opt_test`. The separate `rattle-opt` branch is local only and not published here.
