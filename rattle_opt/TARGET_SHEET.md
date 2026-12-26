# Target Sheet: `karpathy/llama2.c`

## 1. Repository & Policy Rules
- **Upstream:** `karpathy/llama2.c` (base branch `master`, pinned HEAD `350e04fe35433e6d2941dce5a1f53308f87058eb`)
- **License:** MIT (`LICENSE` at repo root; `run.c`, `runq.c`, `test.c` all MIT). Non-copyleft (`copyleft_flag: false`).
- **AI Policy:** None stated. `README.md` (`## contributing`) prioritizes minimalism, hackability, and pure C with zero external dependencies.
- **Issue-first rule:** None.
- **Open PR conflicts:**
  - `#556` adds `#pragma omp simd reduction(+:val)` inside `matmul` (OpenMP-only, no effect on default `make run`).
  - `#572` rewrites `run.c` with unguarded `<immintrin.h>` AVX2+Q8_0 intrinsics (breaks portability and float32 checkpoint format).
  - `#586`, `#582` touch chat/tokenizer buffers, not `matmul`.

## 2. Execution Targets & Build Matrix
- **Default build (`make run`):** `gcc -O3 -o run run.c -lm` (strict IEEE-754 float order, no `-ffast-math`, no `-march=native`).
- **Fast build (`make runfast`):** `gcc -Ofast -o run run.c -lm`.
- **OpenMP build (`make runomp`):** `gcc -Ofast -fopenmp -march=native run.c -lm -o run`.
- **Clang (`make run CC=clang`):** `clang -O3 -o run run.c -lm`.
- **C unit tests (`make testcc`):** `gcc -DVERBOSITY=0 -O3 -o testc test.c -lm && ./testc`.
- **End-to-end test (`pytest -k runc` / `test_all.py`):** `./run stories260K.bin -z tok512.bin -t 0.0 -n 200` asserted against exact golden story string.

## 3. Target Kernel & Shipped Impact
- **Target:** `matmul(float* xout, float* x, float* w, int n, int d)` in `run.c:217-229`.
- **Callers:** Every layer of `forward()` (`wq`, `wk`, `wv`, `wo`, `w1`, `w2`, `w3`) plus final classifier `wcls` — accounts for >90% of inference time.
- **Bottleneck on default `-O3`:** Under strict IEEE-754 (`-O3`), the inner accumulation `val += w[i * n + j] * x[j]` has a 4-cycle loop-carried `addss` dependency and reloads `x[j]` on every row `i`.
- **Optimization:** 8-row output tiling (`d8 = d & ~7`) with hoisted row pointers `w0..w7` and shared `float xj = x[j]`, plus scalar tail loop for `d8..d`. 100% pure portable C99, zero intrinsics, zero extra stack allocations.

## 4. Numerical Contract
- **Regime B (Bit-Exact IEEE-754 binary32, 0 ULP)** under `-ffp-contract=off` (and `gcc -O3` / `clang -O3` on x86-64 without FMA): each output row `i` executes the exact same left-to-right `val += w[i*n + j] * x[j]` sequence as upstream.
- Under `-Ofast` / `-ffp-contract=on`, compilers may reassociate or contract FMA independently.
