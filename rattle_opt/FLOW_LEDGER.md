# Flow Ledger: `karpathy/llama2.c`

## 1. Target & Policy Audit
- **Upstream:** `karpathy/llama2.c` (`master` @ `350e04fe35433e6d2941dce5a1f53308f87058eb`)
- **Effective license:** MIT (`LICENSE`, `run.c`, `test.c`). Non-copyleft (`rattle-opt` allowed, kept local per batch2 rule).
- **AI policy:** None stated. `README.md` (`## contributing`) asks for minimal, readable pure C without external dependencies.
- **Issue-first rule:** None.
- **Open PR conflicts:** `#556` adds `#pragma omp simd reduction(+:val)` to `matmul` (OpenMP-only); `#572` replaces `matmul`/`rmsnorm` with unguarded x86 AVX2 + Q8_0 intrinsics (breaks portability and fp32 format). Neither implements portable pure-C row tiling for default `make run`.
- **Target kernel:** `matmul(float* xout, float* x, float* w, int n, int d)` in `run.c:217-229`.

## 2. Numerical Contract
- **Regime B (Bit-Exact IEEE-754 binary32, 0 ULP)** under `-ffp-contract=off` (and default `gcc -O3` / `clang -O3` on x86-64 without FMA).
- Every row `i in 0..d` executes the exact sequential `val += w[i*n + j] * x[j]` order for `j = 0..n-1`.

## 3. Rattle Formal Verification (0 Axioms)
- `//base:llama2c_base_test`: **PASSED** (0 axioms) — proves `row_dot_base` and `matmul_base` match `specs.row_dot32` for every output row `r < d` using `@rattle_dsp_proofs//dsp_core::fir_mac32`.
- `//opt:llama2c_opt_test`: **PASSED** (0 axioms) — proves 8-row tiled `matmul_tile8` + `matmul_opt` produce the exact same canonical IEEE-754 binary32 output as `llama2c_base::matmul_base` (`0 ULP`) for all `n, d` with `d * n <= length w`.
- `//:llama2c_bridge` + `//:libllama2c_rattle.so`: **BUILT & VERIFIED** (0 axioms).
- `dup_scan.py --min 2 --extra rattle_opt`: 0 duplicates of `dsp_core`.
- **Planted-bug check:** Swapping `xout[i + 1] = v1` to `v0` in `opt/src/lib.rt` rejected by `bazel test //opt:llama2c_opt_test`.

## 4. Direct C FFI Parity & Pinned CPU-0 Measurements
Host: AMD Ryzen 9 7900X3D (x86-64 Linux), pinned `taskset -c 0`, GCC `14` (`-O3 -ffp-contract=off` for parity harness; default Makefile flags for end-to-end).

### Direct FFI Parity (`gcc -O3 -ffp-contract=off`)
- `PARITY_OK: 0 ULP bit-exact across 13 shapes (shipped == native_opt == rattle_base == rattle_opt)` including edge shapes `(0x0), (0x7), (5x0), (1x1), (7x3), (8x8), (13x15)` and Transformer shapes `(64x64), (64x172), (64x512), (288x288), (288x768), (768x288)`.

### Microbenchmark (`matmul` per call, `gcc -O3 -ffp-contract=off`, pinned CPU-0)
| Shape `(d x n)` | Shipped | Native 8-row | Speedup | Rattle Base FFI | Rattle Opt FFI | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `64 x 64` | 1.8 us | 0.8 us | **2.28x** | 1.9 us | 0.7 us | **2.50x** |
| `288 x 288` | 45.8 us | 19.7 us | **2.33x** | 51.4 us | 22.7 us | **2.02x** |
| `768 x 288` | 127.6 us | 48.6 us | **2.62x** | 127.5 us | 55.5 us | **2.30x** |
| `768 x 768` | 386.9 us | 128.1 us | **3.02x** | 398.3 us | 178.7 us | **2.16x** |
| `2048 x 768` | 1304.4 us | 321.7 us | **4.05x** | 1140.6 us | 403.8 us | **3.23x** |

### End-to-End Inference (`run.c`, interleaved 5-run median, pinned CPU-0 except OpenMP)
| Build / Model | Shipped | Native 8-row | Speedup |
|---|---:|---:|---:|
| `make run` (`gcc -O3`) / `stories260K` (`-t 0.0 -n 200`) | 7370 tok/s | 12438 tok/s | **1.69x** (identical SHA-256 `f5a0e67db742`) |
| `make run` (`gcc -O3`) / 15M synthetic (`-t 1.0 -s 42 -n 60`) | 110.9 tok/s | 257.6 tok/s | **2.32x** |
| `make run CC=clang` (`clang -O3`) / 15M synthetic | 109.1 tok/s | 240.8 tok/s | **2.21x** |
| `make runfast` (`gcc -Ofast`) / 15M synthetic | 337.1 tok/s | 371.1 tok/s | **1.10x** |
| `make runomp` (`gcc -Ofast -fopenmp -march=native`, 4t) / 15M synthetic | 508.6 tok/s | 483.6 tok/s | 0.95x (DRAM-bandwidth bound on 60 MB model) |
