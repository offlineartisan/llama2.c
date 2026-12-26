#ifndef LLAMA2C_RATTLE_H
#define LLAMA2C_RATTLE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Verified Rattle C ABI for llama2.c `matmul` (xout[0..d] = W(d, n) @ x[0..n]).
 * Preconditions:
 *   xout_len >= d, x_len >= n, w_len >= d * n.
 * Both `base` and `opt` prove exact sequential IEEE-754 binary32 order (0 ULP).
 */
void llama2c_rattle_matmul_base(
    float* xout_ptr, size_t xout_len,
    const float* x_ptr, size_t x_len,
    const float* w_ptr, size_t w_len,
    size_t n, size_t d);

void llama2c_rattle_matmul_opt(
    float* xout_ptr, size_t xout_len,
    const float* x_ptr, size_t x_len,
    const float* w_ptr, size_t w_len,
    size_t n, size_t d);

#ifdef __cplusplus
}
#endif

#endif /* LLAMA2C_RATTLE_H */
