/* The KDA step (Kimi Delta Attention, Ling 3.0's linear layers), in plain C,
 * shared by every backend until one measures a reason to have its own.
 *
 * It is the gated delta rule of pn_k_delta_chunk with one change: the decay
 * is per key channel rather than one number per head. Row i of the [dk][dv]
 * state is the key lane i, so the decay is applied a row at a time:
 *
 *     S[i][:] <- decay[i] * S[i][:]
 *     u        = (v - k^T S) * beta
 *     S       <- S + k (x) u
 *     out      = (qscale * q)^T S
 *
 * In the same two passes and the same orders as delta_step in backend/ref,
 * so a backend that later specializes it can be held to these bits. The
 * three multiply-adds are written as fmaf() because the SIMD chunks (avx2,
 * neon-dp) fuse them: left as `a += b * c`, they fused only where the build
 * lets the compiler contract, so on neon-dp (-ffp-contract=off) this C and
 * the chunk kernel rounded apart and tests/kcheck's kda chunk failed 3 of 5
 * on a Pi 5. */
#ifndef PN_BACKEND_KDA_H
#define PN_BACKEND_KDA_H

#include <stddef.h>
#include <stdint.h>
#include <math.h>

static void pn_kda_step_c(float *S, uint32_t dk, uint32_t dv,
                          const float *q, const float *k, const float *v,
                          const float *decay, float beta, float qscale,
                          float *out, float *kv) {
    for (uint32_t d = 0; d < dv; d++) kv[d] = 0.0f;
    for (uint32_t i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv, ki = k[i], di = decay[i];
        for (uint32_t d = 0; d < dv; d++) {
            row[d] *= di;
            kv[d] = fmaf(ki, row[d], kv[d]);
        }
    }
    for (uint32_t d = 0; d < dv; d++) kv[d] = (v[d] - kv[d]) * beta;
    for (uint32_t d = 0; d < dv; d++) out[d] = 0.0f;
    for (uint32_t i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        float ki = k[i], qi = q[i] * qscale;
        for (uint32_t d = 0; d < dv; d++) {
            row[d] = fmaf(ki, kv[d], row[d]);
            out[d] = fmaf(qi, row[d], out[d]);
        }
    }
}

static void pn_kda_chunk_c(float *S, uint32_t dk, uint32_t dv, uint32_t T,
                           const float *q, const float *k, uint32_t qk_stride,
                           const float *v, uint32_t v_stride,
                           const float *decay, uint32_t decay_stride,
                           const float *beta, float qscale,
                           float *out, uint32_t out_stride, float *scratch) {
    for (uint32_t t = 0; t < T; t++)
        pn_kda_step_c(S, dk, dv, q + (size_t)t * qk_stride, k + (size_t)t * qk_stride,
                      v + (size_t)t * v_stride, decay + (size_t)t * decay_stride,
                      beta[t], qscale, out + (size_t)t * out_stride, scratch);
}

#endif
