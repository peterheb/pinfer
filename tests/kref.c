/* backend/ref, compiled a second time into tests/kcheck under other names.
 *
 * kcheck holds a tuned backend's int8 gemm to ref's bit for bit, and that is
 * only a claim about one build: the order the blocks are summed in is the
 * source's, but whether `acc + p*s` becomes one fused multiply-add is the
 * compiler's, under this build's -ffp-contract and -mcpu. So the ref that
 * kcheck compares against is built here with exactly the flags the backend
 * is, and linked beside it. Every external symbol of backend/ref/kernels.c is
 * renamed; one added there and not here fails the link, which is the point. */
#define pn_k_f16_to_f32        kref_f16_to_f32
#define pn_k_f32_to_f16        kref_f32_to_f16
#define pn_k_store_f16         kref_store_f16
#define pn_k_act_deinterleave  kref_act_deinterleave
#define pn_k_scratch_bytes     kref_scratch_bytes
#define pn_k_gemv_threads      kref_gemv_threads
#define pn_k_panel_rows        kref_panel_rows
#define pn_k_chunk             kref_chunk
#define pn_k_spin_ms           kref_spin_ms
#define pn_k_batch_experts     kref_batch_experts
#define pn_k_sketch            kref_sketch
#define pn_k_sketch_threads    kref_sketch_threads
#define pn_k_verify_by_row     kref_verify_by_row
#define pn_k_quantize_row_i8   kref_quantize_row_i8
#define pn_k_dequant_row       kref_dequant_row
#define pn_k_gemm_i8           kref_gemm_i8
#define pn_k_gemv_rows         kref_gemv_rows
#define pn_k_gemm_i8_panel     kref_gemm_i8_panel
#define pn_k_dot               kref_dot
#define pn_k_gemm_f32          kref_gemm_f32
#define pn_k_swiglu            kref_swiglu
#define pn_k_geglu             kref_geglu
#define pn_k_geglu_tanh        kref_geglu_tanh
#define pn_k_softcap           kref_softcap
#define pn_k_conv_silu         kref_conv_silu
#define pn_k_delta_chunk       kref_delta_chunk
#define pn_k_kda_chunk         kref_kda_chunk
#define pn_k_attn_scores       kref_attn_scores
#define pn_k_attn_accum        kref_attn_accum
#define pn_k_attn_scores_n     kref_attn_scores_n
#define pn_k_attn_accum_n      kref_attn_accum_n
#define pn_k_softmax_row       kref_softmax_row
#define pn_k_attn_bidir        kref_attn_bidir
#define pn_k_attn_bidir_hd     kref_attn_bidir_hd
#define pn_k_load_f16          kref_load_f16
#include "../backend/ref/kernels.c"
