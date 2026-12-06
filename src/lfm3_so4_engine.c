// Unified Pure-C Zen 5 AVX-512 + 32-Core XDNA2 HTR-XDNA SO4-3.00 Engine (v4 CPU-Pipelined INT8 Turbo Prefill)!
// Supports LFM3-1.7B, LFM3-Omni-2B, d1-Omni-2B dynamically!
// v4 Optimizations:
//  1. CPU-Pipelined SO4->INT8 AVX-512 Dequant (L1D-resident 8KiB cb_u32 + _mm512_mask_sub_epi8) overlapped 100%
//     on a dedicated pthread while the NPU runs pure INT8xINT8 2x2 register-tiled i8_pf512 (ZERO vldb.4x32 cycles!)
//  2. Ping-pong 2 x 32 MiB W_i8 DMA buffers + LUT-free x_i8_k1 / x_i8_k2 buffers -> 100% bit-exact parity with 618 MiB weights_so4.bin!
//  3. 16-Core collapse(2) (r, mb) PrepX & UnpY + Zero-buf_I Mega-Fused FFN (w13 -> SiLU -> w2)
//  4. Register-resident AVX-512 ShortConv + 4-Query GQA-Group Tiled AVX-512 Flash-GQA
//  5. Fused lm_head register-argmax for M=1..8 decode + zero-replay conv_step_hist rollback for lossless M=8 speculative decoding!

#include "platform_compat.h"
#include "win_compat.h"

#define SO4_MAX_LAYERS 64
#define SO4_LUT_BYTES 16384
#define SO4_PF_MAX 2048
#define SO4_CHUNK_MAX 512
#define SO4_MAX_K 12288
#define SO4_DEQ_THREADS 4
#define SO4_KV_BLOCK_SIZE 16

typedef struct {
  int pos;
  int n_blocks;
  int cap_blocks;
  int* block_table;        // [cap_blocks] logical blk -> physical block id in kv pool
  float* conv_states;      // [n_layers, ck1, H]
  float* saved_conv_states;// [n_layers, ck1, H]
  float* conv_step_hist;   // [n_layers, 8, ck1, H]
} so4_slot_t;

typedef struct {
  void* dec_exec;
  void* dec_split_exec; // Concurrent Split-N decode kernel (NPU runs [0..dec_split_n), Zen 5 VNNI runs [dec_split_n..N)!)
  int   dec_split_n;
  void* pf256_exec;
  void* pf512_exec;
  void* i8_pf512_exec;     // Pure INT8xINT8 2x2 register-tiled M=512 kernel (N_pass=512, ZERO LUT!)
  void* i8_pf512_128_exec; // Phase 4 100%-Peak 128x128x64 vlda.ups+vst.srs M=512 kernel (N_pass=1024!)
  void* i8_pf_split_exec;  // Phase 4 Concurrent Split-N Prefill NPU kernel for [0..pf_split_n) (NPU + Zen 5 6x4 VNNI!)
  int   pf_split_n;        // Multiple of 1024 (0 = pure NPU)
  size_t w_off;
  size_t w_len;
  int N;
  int K;
  int pf_shift;       // 5 for K<=2560, 6 for K>2560
  const float* su;    // [K]
  const float* sv;    // [N]
  const float* rs;    // [N] (raw RMS scale; actual factor is rs[n] / 32.0f)
  int32_t* w_sum;     // [N] precomputed sum_k W_i8[n,k] for exact Zen 5 AVX-512 VNNI decode (NULL if NPU-only)
} so4_lin_t;

typedef struct {
  int layer_type; // 0 = conv, 1 = sliding_attention, 2 = full_attention
  const float* op_norm;
  const float* post_op_norm;
  const float* ffn_norm;
  const float* post_ffn_norm;
  float* conv_w_T;         // [conv_k, H] transposed for unit-stride AVX-512!
  const float* q_norm;     // [head_dim]
  const float* k_norm;     // [head_dim]
  const float* gate_proj;  // [n_heads, H] (NULL for LFM2/LFM2.5)
  so4_lin_t op_in;         // conv: in_proj (3H x H); attn: qkv ((H+2*KV) x H)
  so4_lin_t op_out;        // conv: out_proj (H x H); attn: o_proj (H x H)
  so4_lin_t w13;           // 2I x H
  so4_lin_t w2;            // H x I
} so4_layer_t;

// Zero-spin 4-thread pthread pool for SO4->INT8 dequant (ZERO libgomp 2nd pool, 0% idle CPU, ZERO NPU cTDP theft!)
typedef struct so4_deq_pool_s so4_deq_pool_t;
typedef struct {
  so4_deq_pool_t* pool;
  int tid;
} so4_deq_targ_t;

struct so4_deq_pool_s {
  pthread_t thrs[SO4_DEQ_THREADS];
  so4_deq_targ_t targs[SO4_DEQ_THREADS];
  pthread_mutex_t mu;
  pthread_cond_t cv_go;
  pthread_cond_t cv_done;
  int running;
  int stop;
  uint64_t job_gen;
  int remaining;
  int active_thr;
  const uint8_t* so4_src;
  void* dst_dma_buf;
  int8_t* w_vnni_dst;
  size_t n_pairs;
  int n_passes_512;
  int k_tiles;
  int interleave_128;
  int pf_split_n;
  const uint32_t* cb_u32;
};

typedef struct {
  void* ctx;
  void* w_slab;
  // Pre-populated LX DMA buffers (4 rows x [16KiB LUT + X])
  void* lx_dec_k1;    // K = H
  void* lx_dec_k2;    // K = I
  void* y_dec;        // max(N_lm/512) * 32768
  void* lx_pf256_k1;  // 4 x (16K + H/64*4K)
  void* lx_pf256_k2;  // 4 x (16K + I/64*4K)
  void* lx_pf512_k1;  // 4 x (16K + H/64*8K)
  void* lx_pf512_k2;  // 4 x w2_pf512_passes x (16K + I/64*8K) (1x pf512 dispatch for w2!)
  void* y_pf;         // max(512 * 2I * 2)
  void* y_pf_w2;      // 512 * H * 2 (2 MiB dedicated w2 output -> enables zero-buf_I at M=512!)

  // v4/v5 CPU-Pipelined Pure-INT8 Turbo M=512 DMA buffers (2x Ping-Pong slots for 100% Async NPU/CPU Overlap!)
  SO4_ALIGNED(64) uint32_t cb_u32[2048] ; // 8 KiB L1D-resident codebook (4 int8s per state!)
  void* w_i8_buf[2];          // 2 x max(N*K) ping-pong INT8 weight DMA buffers (~2 x 30 MiB)
  void* x_i8_k1[2];           // 2 x (4 x (H/64)*8K) (~2 x 1.0 MiB, ZERO LUT!)
  void* x_i8_k2[2];           // 2 x (4 x w2_pf512_passes x (I/64)*8K) (~2 x 15.0 MiB, ZERO LUT!)
  void* y_pf_slot[2];         // 2 x (512 * max(2I, 3H) * 2) (~2 x 15.0 MiB; y_pf == y_pf_slot[0]!)
  int8_t*  w_vnni_cpu[2];     // 2 x (6144 * H) L3-hot Zen 5 6x4 VNNI weight tail buffers
  uint8_t* x_u8_pf[2];        // 2 x (512 * H) L2/L3-hot u8 X activations in kt_map order (2 MiB total!)
  int32_t* y_cpu_slot[2];     // 2 x (512 * 6144) exact int32 Zen 5 6x4 VNNI tail outputs
  int8_t*  w_vnni_opout;      // H * H (4 MiB) L3-hot Zen 5 6x4 VNNI buffer for full-CPU op_out!
  uint8_t* x_u8_opout;        // 512 * H (1 MiB) L3-hot u8 X activations for full-CPU op_out!
  int32_t* y_i32_opout;       // 512 * H * 4 (4 MiB) L3-hot int32 output for full-CPU op_out!
  size_t x_i8_k1_row_bytes;
  size_t x_i8_k2_pass_bytes;
  size_t x_i8_k2_row_bytes;
  int has_i8_pf512;
  int has_i8_128;
  int use_i8_128;             // 1 = use 100%-Peak 128x128x64 UPS+SRS kernel (N_pass=1024) when available
  int pf_chain_enabled;       // 1 = hardware-chain async NPU prefill dispatches via timeline wait_sem
  int pf_opout_cpu;           // 1 = Phase 5: run op_out (2048x2048) on Zen 5 6x4 VNNI + hide GQA/Conv(1) behind w13(0)!
  int turbo_i8_enabled;       // 1 = use CPU-pipelined i8_pf512 when M > 256, 0 = use on-NPU so4_pf512
  int hybrid_dec_enabled;     // 1 = route small M=1..8 decode linears to Zen 5 AVX-512 VNNI (bit-exact, 0us dispatch!)
  int w13_cpu_m1;             // 1 = route w13 100% to V8b Zen 5 VNNI at M=1 (0 NPU dispatches/layer!), 0 = Split-N
  int lm_cpu_m1;              // 1 = route lm_head 100% to V8b Zen 5 VNNI at M=1, 0 = Concurrent Split-N
  so4_deq_pool_t deq;

  int n_layers, H, I, n_heads, n_kv, head_dim, vocab_size, vocab_pad;
  int conv_k, sliding_window, use_sandwich, max_seq, pos;
  int dec_dirty_k1, dec_dirty_k2, w2_stream_passes, w2_pf512_passes, w2_i8_128_passes;
  int mlp_act, rope_style, rope_rot_sliding, rope_rot_full;
  float eps;
  size_t lx_dec_k1_row_bytes, lx_dec_k2_row_bytes;
  size_t lx_pf256_k1_row_bytes, lx_pf256_k2_pass_bytes, lx_pf256_k2_row_bytes;
  size_t lx_pf512_k1_row_bytes, lx_pf512_k2_pass_bytes, lx_pf512_k2_row_bytes;

  const float* emb_norm;
  const float* rope_cos_sliding;
  const float* rope_sin_sliding;
  const float* rope_cos_full;
  const float* rope_sin_full;
  so4_lin_t lm_head;
  so4_layer_t layers[SO4_MAX_LAYERS];

  // Runtime state (shared seamlessly between Prefill, Decode, and Speculative Verify!)
  float* conv_states;      // [n_layers, ck1, H] (transposed for unit-stride AVX-512!)
  float* saved_conv_states;// [n_layers, ck1, H] (for lossless M=8 speculative rollback!)
  float* conv_step_hist;   // [n_layers, 8, ck1, H] (zero-replay exact conv rollback!)
  float* k_cache[SO4_MAX_LAYERS]; // [max_seq, n_kv, head_dim] (fallback when Dh != 128)
  float* v_cache[SO4_MAX_LAYERS]; // [max_seq, n_kv, head_dim]
  uint32_t* k_pack_bf16[SO4_MAX_LAYERS]; // [n_kv, max_seq/16, 64, 16] packed BF16 pairs for 4.6 TFLOP/s AVX512-BF16 GQA!
  uint32_t* v_pack_bf16[SO4_MAX_LAYERS]; // [n_kv, max_seq/16, 8, 8, 16] packed BF16 key-pairs!

  // Phase 6: Paged BF16 KV Pool & Multi-Sequence Continuous Batching (Zero-Copy Prefix Sharing!)
  int paged_enabled;
  int max_slots;
  int num_kv_blocks;
  int n_attn_layers;
  int attn_layer_idx[SO4_MAX_LAYERS];
  uint32_t* kv_k_pool;     // [num_kv_blocks, n_attn_layers, n_kv, 1024] uint32_t BF16 pairs
  uint32_t* kv_v_pool;     // [num_kv_blocks, n_attn_layers, n_kv, 1024] uint32_t BF16 key-pairs
  so4_slot_t* slots;       // [max_slots] independent sequence slots
  const int* active_bt;    // non-NULL during paged prefill_slot / step_slot_m8
  int kv_int8;             // 0 = BF16 paged KV, 1 = Symmetric Per-Token/Head INT8 paged KV (1.91x smaller!)
  uint32_t* kv_k_i8_pool;  // [num_kv_blocks, n_attn_layers, n_kv, 32*16] packed int8 K (2048 B)
  uint32_t* kv_v_i8_pool;  // [num_kv_blocks, n_attn_layers, n_kv, 4*8*16] packed int8 V (2048 B)
  float*    kv_k_scale_pool; // [num_kv_blocks, n_attn_layers, n_kv, 16]
  int32_t*  kv_k_bias_pool;  // [num_kv_blocks, n_attn_layers, n_kv, 16] (128 * sum_d k_i8[j,d])
  float*    kv_v_scale_pool; // [num_kv_blocks, n_attn_layers, n_kv, 16]

  // Scratch buffers
  float* h_cur;      // [2048, H]
  float* h_norm;     // [512, H] (slot 0)
  float* h_norm_b;   // [512, H] (slot 1 for ping-pong async GQA gate_proj!)
  float* buf_op_in;  // [512, max(3H, H+2KV)]
  float* buf_H;      // [512, H]
  float* buf_I;      // [8, I]   (ONLY for M=1..8 decode! Prefill uses ZERO buf_I!)
  float* buf_2I;     // [8, 2I]  (ONLY for M=1..8 decode!)
  float* q_rot;      // [512, n_heads, head_dim]
  float* gate_buf;   // [512, n_heads] (slot 0)
  float* gate_buf_b; // [512, n_heads] (slot 1 for fused PrepX+gate_proj!)

  // Profiling timers
  uint64_t npu_dispatches;
  double t_prep_x;
  double t_npu;
  double t_unpack_y;
  double t_conv_gqa;
  double t_norm_act;
  double t_deq_wait;
  double t_w13_x2;
  double t_conv;
  double t_gqa;
  double t_z5_gemm;
} so4_engine_t;

static inline double so4_now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint32_t* so4_kv_k_blk(const so4_engine_t* e, int l, int kv_h, int blk) {
  if (e->active_bt) {
    int pb = e->active_bt[blk];
    int ai = e->attn_layer_idx[l];
    return e->kv_k_pool + (((size_t)pb * (size_t)e->n_attn_layers + (size_t)ai) * (size_t)e->n_kv + (size_t)kv_h) * 1024;
  }
  int n_blks = (e->max_seq + 15) / 16;
  return e->k_pack_bf16[l] + ((size_t)kv_h * (size_t)n_blks + (size_t)blk) * 1024;
}

static inline uint32_t* so4_kv_v_blk(const so4_engine_t* e, int l, int kv_h, int blk) {
  if (e->active_bt) {
    int pb = e->active_bt[blk];
    int ai = e->attn_layer_idx[l];
    return e->kv_v_pool + (((size_t)pb * (size_t)e->n_attn_layers + (size_t)ai) * (size_t)e->n_kv + (size_t)kv_h) * 1024;
  }
  int n_blks = (e->max_seq + 15) / 16;
  return e->v_pack_bf16[l] + ((size_t)kv_h * (size_t)n_blks + (size_t)blk) * 1024;
}

static inline size_t so4_kv_i8_slot(const so4_engine_t* e, int pb, int ai, int kv_h) {
  return ((size_t)pb * (size_t)e->n_attn_layers + (size_t)ai) * (size_t)e->n_kv + (size_t)kv_h;
}

// Quantize float[128] query to uint8[128] (offset +128) packed as 32 uint32 quads + scale!
static inline void so4_kv_i8_quant_q(const float* q_f32, uint32_t q_u8_quad[32], float* q_scale_out) {
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  __m512 vmax = _mm512_setzero_ps();
  __m512 r[8];
  for (int i = 0; i < 8; ++i) {
    r[i] = _mm512_loadu_ps(q_f32 + i * 16);
    vmax = _mm512_max_ps(vmax, _mm512_and_ps(r[i], absm));
  }
  float amax = _mm512_reduce_max_ps(vmax);
  float qs = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
  *q_scale_out = qs;
  __m512 vinv = _mm512_set1_ps(1.0f / qs);
  __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  const __m128i v128 = _mm_set1_epi8((char)128);
  uint8_t* qdst = (uint8_t*)q_u8_quad;
  for (int i = 0; i < 8; ++i) {
    __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(r[i], vinv), vlo), vhi);
    __m128i qi = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf));
    _mm_storeu_si128((__m128i*)(qdst + i * 16), _mm_add_epi8(qi, v128));
  }
}

// Write 1 token (lane j in 0..15) of K[128] & V[128] into Symmetric Per-Token/Head INT8 KV block!
static inline void so4_kv_i8_write_kv(so4_engine_t* e, int pb, int ai, int kv_h, int j,
                                      const float* k_f32, const float* v_f32) {
  size_t idx = so4_kv_i8_slot(e, pb, ai, kv_h);
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);

  // K quantize + sum_d bias + pack [32 d-quads][16 tokens]
  __m512 kmax = _mm512_setzero_ps();
  __m512 kr[8];
  for (int i = 0; i < 8; ++i) {
    kr[i] = _mm512_loadu_ps(k_f32 + i * 16);
    kmax = _mm512_max_ps(kmax, _mm512_and_ps(kr[i], absm));
  }
  float kamax = _mm512_reduce_max_ps(kmax);
  float ks = (kamax > 1e-12f) ? (kamax / 127.0f) : 1.0f;
  __m512 kinv = _mm512_set1_ps(1.0f / ks);
  SO4_ALIGNED(64) int8_t kq[128] ;
  int32_t ksum = 0;
  for (int i = 0; i < 8; ++i) {
    __m512i ki32 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(kr[i], kinv), vlo), vhi));
    ksum += _mm512_reduce_add_epi32(ki32);
    _mm_storeu_si128((__m128i*)(kq + i * 16), _mm512_cvtepi32_epi8(ki32));
  }
  e->kv_k_scale_pool[idx * 16 + j] = ks;
  e->kv_k_bias_pool[idx * 16 + j]  = 128 * ksum;
  uint32_t* kp = e->kv_k_i8_pool + idx * 512;
  const uint32_t* kq32 = (const uint32_t*)kq;
  for (int dq = 0; dq < 32; ++dq) kp[dq * 16 + j] = kq32[dq];

  // V quantize + pack [4 kquads][8 d16][16 lanes x 4 bytes]
  __m512 vmax = _mm512_setzero_ps();
  __m512 vr[8];
  for (int i = 0; i < 8; ++i) {
    vr[i] = _mm512_loadu_ps(v_f32 + i * 16);
    vmax = _mm512_max_ps(vmax, _mm512_and_ps(vr[i], absm));
  }
  float vamax = _mm512_reduce_max_ps(vmax);
  float vs = (vamax > 1e-12f) ? (vamax / 127.0f) : 1.0f;
  __m512 vinv = _mm512_set1_ps(1.0f / vs);
  SO4_ALIGNED(64) int8_t vq[128] ;
  for (int i = 0; i < 8; ++i) {
    __m512i vi32 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(vr[i], vinv), vlo), vhi));
    _mm_storeu_si128((__m128i*)(vq + i * 16), _mm512_cvtepi32_epi8(vi32));
  }
  e->kv_v_scale_pool[idx * 16 + j] = vs;
  uint32_t* vp = e->kv_v_i8_pool + idx * 512;
  int kquad = j >> 2, ksub = j & 3;
  for (int d16 = 0; d16 < 8; ++d16) {
    uint8_t* dst = (uint8_t*)(vp + (kquad * 8 + d16) * 16);
    for (int lane = 0; lane < 16; ++lane) dst[lane * 4 + ksub] = (uint8_t)vq[d16 * 16 + lane];
  }
}

// Compute 16 attention scores for 1 query against 1 INT8 K block via 32 AVX512-VNNI vpdpbusd instructions!
static inline __m512 so4_kv_i8_qk_block(const uint32_t* q_u8_quad, float q_scale_invsqrt,
                                        const uint32_t* kp_i8, const float* k_scale, const int32_t* k_bias) {
  __m512i acc = _mm512_setzero_si512();
  for (int dq = 0; dq < 32; ++dq)
    acc = _mm512_dpbusd_epi32(acc, _mm512_set1_epi32((int)q_u8_quad[dq]),
                              _mm512_load_si512((const void*)(kp_i8 + dq * 16)));
  __m512i unb = _mm512_sub_epi32(acc, _mm512_load_si512((const void*)k_bias));
  return _mm512_mul_ps(_mm512_cvtepi32_ps(unb),
                       _mm512_mul_ps(_mm512_set1_ps(q_scale_invsqrt), _mm512_load_ps(k_scale)));
}

// Accumulate P @ V for 1 query against 1 INT8 V block via 32 unsigned*signed vpdpbusd instructions (0 bias)!
static inline void so4_kv_i8_pv_block(__m512 vw, const uint32_t* vp_i8, const float* v_scale,
                                      __m512* a0, __m512* a1, __m512* a2, __m512* a3,
                                      __m512* a4, __m512* a5, __m512* a6, __m512* a7) {
  __m512 vws = _mm512_mul_ps(vw, _mm512_load_ps(v_scale));
  float wmax = _mm512_reduce_max_ps(vws);
  if (wmax <= 1e-30f) return;
  float wsc = wmax * (1.0f / 255.0f);
  __m512i wi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_mul_ps(vws, _mm512_set1_ps(255.0f / wmax)), _mm512_set1_ps(255.0f)));
  uint32_t w_quad[4];
  _mm_storeu_si128((__m128i*)w_quad, _mm512_cvtusepi32_epi8(wi));
  __m512i i0=_mm512_setzero_si512(), i1=_mm512_setzero_si512(), i2=_mm512_setzero_si512(), i3=_mm512_setzero_si512();
  __m512i i4=_mm512_setzero_si512(), i5=_mm512_setzero_si512(), i6=_mm512_setzero_si512(), i7=_mm512_setzero_si512();
  for (int kq = 0; kq < 4; ++kq) {
    __m512i vwq = _mm512_set1_epi32((int)w_quad[kq]);
    const uint32_t* vpk = vp_i8 + (size_t)kq * 8 * 16;
    i0 = _mm512_dpbusd_epi32(i0, vwq, _mm512_load_si512((const void*)(vpk + 0 * 16)));
    i1 = _mm512_dpbusd_epi32(i1, vwq, _mm512_load_si512((const void*)(vpk + 1 * 16)));
    i2 = _mm512_dpbusd_epi32(i2, vwq, _mm512_load_si512((const void*)(vpk + 2 * 16)));
    i3 = _mm512_dpbusd_epi32(i3, vwq, _mm512_load_si512((const void*)(vpk + 3 * 16)));
    i4 = _mm512_dpbusd_epi32(i4, vwq, _mm512_load_si512((const void*)(vpk + 4 * 16)));
    i5 = _mm512_dpbusd_epi32(i5, vwq, _mm512_load_si512((const void*)(vpk + 5 * 16)));
    i6 = _mm512_dpbusd_epi32(i6, vwq, _mm512_load_si512((const void*)(vpk + 6 * 16)));
    i7 = _mm512_dpbusd_epi32(i7, vwq, _mm512_load_si512((const void*)(vpk + 7 * 16)));
  }
  __m512 vwsc = _mm512_set1_ps(wsc);
  *a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i0), vwsc, *a0);
  *a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i1), vwsc, *a1);
  *a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i2), vwsc, *a2);
  *a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i3), vwsc, *a3);
  *a4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i4), vwsc, *a4);
  *a5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i5), vwsc, *a5);
  *a6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i6), vwsc, *a6);
  *a7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i7), vwsc, *a7);
}

// 16-Core Parallel User-Space _mm_clflushopt + _mm_sfence (115.7 GB/s vs libiree 6.6 GB/s = 17.5x faster, verified max_err=0.0!)
static inline void so4_clflush_range_mt(const void* ptr, size_t len, int allow_omp) {
  if (!ptr || len == 0) return;
  uint8_t* p = (uint8_t*)((uintptr_t)ptr & ~(uintptr_t)63u);
  size_t n_lines = (len + ((uintptr_t)ptr & 63u) + 63u) >> 6;
  if (allow_omp && n_lines >= 2048) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_lines; ++i) _mm_clflushopt((void*)(p + (i << 6)));
  } else {
    for (size_t i = 0; i < n_lines; ++i) _mm_clflushopt((void*)(p + (i << 6)));
  }
  _mm_sfence();
}

static inline void so4_flush(void* buf, size_t off, size_t len) {
  xdna_buf_t* b = (xdna_buf_t*)buf;
  if (!b || !b->mapped || len == 0) return;
  so4_clflush_range_mt((const uint8_t*)b->host_ptr + off, len, 1);
}

static inline void so4_flush_st(void* buf, size_t off, size_t len) {
  xdna_buf_t* b = (xdna_buf_t*)buf;
  if (!b || !b->mapped || len == 0) return;
  so4_clflush_range_mt((const uint8_t*)b->host_ptr + off, len, 0);
}

static inline void so4_inval(void* buf, size_t off, size_t len) {
  xdna_buf_t* b = (xdna_buf_t*)buf;
  if (!b || !b->mapped || len == 0) return;
  so4_clflush_range_mt((const uint8_t*)b->host_ptr + off, len, 1);
}

static inline void* so4_map_ptr(void* buf) {
  return xdna_buf_ptr(buf);
}

// Register-resident AVX-512 128-point unscaled FWHT (FMA + 1-cycle vshuff32x4 -> 2x fewer ops!)
static inline void so4_fwht128_unscaled_regs(__m512 v[8]) {
  const __m512 s1 = _mm512_setr_ps(1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1);
  const __m512 s2 = _mm512_setr_ps(1,1,-1,-1,1,1,-1,-1,1,1,-1,-1,1,1,-1,-1);
  const __m512 s4 = _mm512_setr_ps(1,1,1,1,-1,-1,-1,-1,1,1,1,1,-1,-1,-1,-1);
  const __m512 s8 = _mm512_setr_ps(1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1);
  for (int i = 0; i < 8; ++i) {
    __m512 x = v[i];
    x = _mm512_fmadd_ps(x, s1, _mm512_permute_ps(x, 0xB1));
    x = _mm512_fmadd_ps(x, s2, _mm512_permute_ps(x, 0x4E));
    x = _mm512_fmadd_ps(x, s4, _mm512_shuffle_f32x4(x, x, 0xB1));
    x = _mm512_fmadd_ps(x, s8, _mm512_shuffle_f32x4(x, x, 0x4E));
    v[i] = x;
  }
  for (int i = 0; i < 8; i += 2) {
    __m512 a = v[i], b = v[i+1];
    v[i] = _mm512_add_ps(a, b); v[i+1] = _mm512_sub_ps(a, b);
  }
  for (int i = 0; i < 8; i += 4) {
    for (int j = 0; j < 2; ++j) {
      __m512 a = v[i+j], b = v[i+j+2];
      v[i+j] = _mm512_add_ps(a, b); v[i+j+2] = _mm512_sub_ps(a, b);
    }
  }
  for (int j = 0; j < 4; ++j) {
    __m512 a = v[j], b = v[j+4];
    v[j]   = _mm512_add_ps(a, b);
    v[j+4] = _mm512_sub_ps(a, b);
  }
}

// Register-resident AVX-512 128-point orthonormal FWHT (exact 1/sqrt(128) = 0.088388347648f)
static inline void so4_fwht128_regs(__m512 v[8]) {
  so4_fwht128_unscaled_regs(v);
  const __m512 inv = _mm512_set1_ps(0.08838834764831845f);
  for (int i = 0; i < 8; ++i) v[i] = _mm512_mul_ps(v[i], inv);
}

// 16-wide AVX-512 fast exp(x) for x in [-80, 80] (degree-4 minimax -> < 2e-5 rel err!)
static inline __m512 so4_fast_exp_avx512(__m512 x) {
  __m512 xc = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-80.0f)), _mm512_set1_ps(80.0f));
  __m512 z = _mm512_mul_ps(xc, _mm512_set1_ps(1.4426950408889634f));
  __m512 kf = _mm512_roundscale_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 f = _mm512_sub_ps(z, kf);
  __m512 p = _mm512_fmadd_ps(f, _mm512_set1_ps(0.0096181291f), _mm512_set1_ps(0.05550410866f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.24022650695f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.69314718056f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
  __m512i ki = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(ki));
}

static inline __m512 so4_fast_silu_avx512(__m512 x) {
  __m512 ex = so4_fast_exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), x));
  __m512 denom = _mm512_add_ps(_mm512_set1_ps(1.0f), ex);
  __m512 r = _mm512_rcp14_ps(denom);
  r = _mm512_mul_ps(r, _mm512_fnmadd_ps(denom, r, _mm512_set1_ps(2.0f)));
  return _mm512_mul_ps(x, r);
}

static inline __m512 so4_fast_gelu_avx512(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  __m512 u = _mm512_mul_ps(x, _mm512_set1_ps(0.70710678118654752440f));
  __m512 au = _mm512_and_ps(u, absm);
  __m512 d = _mm512_fmadd_ps(_mm512_set1_ps(0.3275911f), au, one);
  __m512 t = _mm512_rcp14_ps(d);
  t = _mm512_mul_ps(t, _mm512_fnmadd_ps(d, t, _mm512_set1_ps(2.0f)));
  __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.061405429f), t, _mm512_set1_ps(-1.453152027f));
  p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(1.421413741f));
  p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-0.284496736f));
  p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(0.254829592f));
  p = _mm512_mul_ps(p, t);
  __m512 ex = so4_fast_exp_avx512(_mm512_mul_ps(au, _mm512_sub_ps(_mm512_setzero_ps(), au)));
  __m512 erf_abs = _mm512_sub_ps(one, _mm512_mul_ps(p, ex));
  __mmask16 neg = _mm512_cmp_ps_mask(u, _mm512_setzero_ps(), _CMP_LT_OQ);
  __m512 erf = _mm512_mask_sub_ps(erf_abs, neg, _mm512_setzero_ps(), erf_abs);
  return _mm512_mul_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.5f)), _mm512_add_ps(one, erf));
}

static inline __m512 so4_mlp_act_avx512(__m512 x, int mlp_act) {
  return mlp_act ? so4_fast_gelu_avx512(x) : so4_fast_silu_avx512(x);
}

// Ultra-fast 14-bit AVX-512 SiLU for int8-quantized FFN (degree-3 minimax exp2 + rcp14 -> < 1.5e-4 err vs 7.8e-3 int8 step!)
static inline __m512 so4_fast_silu_i8_avx512(__m512 x) {
  __m512 xc = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(_mm512_setzero_ps(), x), _mm512_set1_ps(-80.0f)), _mm512_set1_ps(80.0f));
  __m512 z = _mm512_mul_ps(xc, _mm512_set1_ps(1.4426950408889634f));
  __m512 kf = _mm512_roundscale_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 f = _mm512_sub_ps(z, kf);
  __m512 p = _mm512_fmadd_ps(f, _mm512_set1_ps(0.0558011f), _mm512_set1_ps(0.2402265f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.6931472f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
  __m512i ki = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127)), 23);
  __m512 denom = _mm512_fmadd_ps(p, _mm512_castsi512_ps(ki), _mm512_set1_ps(1.0f));
  return _mm512_mul_ps(x, _mm512_rcp14_ps(denom));
}

static inline void so4_rmsnorm_row(const float* x, const float* w, float* out, int D, float eps) {
  __m512 acc = _mm512_setzero_ps();
  for (int i = 0; i < D; i += 16) {
    __m512 vx = _mm512_loadu_ps(x + i);
    acc = _mm512_fmadd_ps(vx, vx, acc);
  }
  float inv = 1.0f / sqrtf(_mm512_reduce_add_ps(acc) / (float)D + eps);
  __m512 vinv = _mm512_set1_ps(inv);
  for (int i = 0; i < D; i += 16) {
    __m512 vx = _mm512_loadu_ps(x + i);
    __m512 vw = _mm512_loadu_ps(w + i);
    _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
  }
}

static inline void so4_rmsnorm_row_opt(const float* x, const float* w, float* out, int D, float eps) {
  if (w) so4_rmsnorm_row(x, w, out, D, eps);
  else memcpy(out, x, (size_t)D * sizeof(float));
}

// ---------- Zen 5 AVX-512 SO4-3.00 -> INT8 Slab Dequantizer (Zero-Spin 6-Thread pthread Pool + Non-Temporal Stores!) ----------
static void so4_dequant_slab_range(const uint8_t* __restrict__ so4_src,
                                   const uint32_t* __restrict__ cb_u32,
                                   int8_t* __restrict__ i8_dst,
                                   size_t p_begin, size_t p_end) {
  const __m512i vzero = _mm512_setzero_si512();
  int aligned64 = (((uintptr_t)i8_dst & 63u) == 0);
  for (size_t pi = p_begin; pi < p_end; ++pi) {
    const uint8_t* p = so4_src + pi * 192;
    int8_t* dst = i8_dst + pi * 512;
    for (int hi = 0; hi < 2; ++hi) {
      const uint8_t* b64 = p + hi * 64;
      const uint8_t* sgn32 = p + 128 + hi * 32;
      int8_t* out256 = dst + hi * 256;
      uint32_t prev = (uint32_t)(b64[63] & 7u) << 8;
      for (int ns = 0; ns < 4; ++ns) {
        SO4_ALIGNED(64) uint32_t tmp[16] ;
        const uint8_t* bp = b64 + ns * 16;
        for (int t = 0; t < 16; ++t) {
          uint32_t cur = (uint32_t)bp[t];
          tmp[t] = cb_u32[prev | cur];
          prev = (cur & 7u) << 8;
        }
        uint64_t m64;
        memcpy(&m64, sgn32 + ns * 8, 8);
        __m512i v = _mm512_load_si512((const void*)tmp);
        v = _mm512_mask_sub_epi8(v, (__mmask64)m64, vzero, v);
        if (aligned64)
          _mm512_stream_si512((__m512i*)(out256 + ns * 64), v);
        else
          _mm512_storeu_si512((void*)(out256 + ns * 64), v);
      }
    }
  }
  _mm_sfence();
}

// Interleaved 128x128x64 + Split-N Zen 5 W_vnni64 dequantizer:
//  - np512 < np512_split: writes NPU 128x128 interleaved [col(8), np1024, io, half(2)] via NT stores!
//  - np512 >= np512_split: packs L3-hot Zen 5 6x4 VNNI [n64, k4, 64, 4] via 1x vpermb (0.00ms extra time!)
static void so4_dequant_slab_128_range(const uint8_t* __restrict__ so4_src,
                                       const uint32_t* __restrict__ cb_u32,
                                       int8_t* __restrict__ i8_dst,
                                       int8_t* __restrict__ w_vnni_dst,
                                       int n_passes_512, int k_tiles, int pf_split_n,
                                       size_t ti_begin, size_t ti_end) {
  SO4_ALIGNED(64) static const int8_t tr_vnni8x8_arr[64]  = {
     0, 8,16,24,  1, 9,17,25,  2,10,18,26,  3,11,19,27,
     4,12,20,28,  5,13,21,29,  6,14,22,30,  7,15,23,31,
    32,40,48,56, 33,41,49,57, 34,42,50,58, 35,43,51,59,
    36,44,52,60, 37,45,53,61, 38,46,54,62, 39,47,55,63
  };
  const __m512i tr_vnni = _mm512_load_si512((const void*)tr_vnni8x8_arr);
  const __m512i vzero = _mm512_setzero_si512();
  int aligned64 = (((uintptr_t)i8_dst & 63u) == 0);
  int np512_split = (pf_split_n > 0 && pf_split_n < n_passes_512 * 512 && w_vnni_dst) ? (pf_split_n / 512) : n_passes_512;
  int np1024_split = np512_split >> 1;
  size_t col_tiles = (size_t)n_passes_512 * (size_t)k_tiles;
  size_t k4_tot = (size_t)k_tiles * 16;

  for (size_t ti = ti_begin; ti < ti_end; ++ti) {
    size_t col   = ti / col_tiles;
    size_t rem   = ti - col * col_tiles;
    size_t np512 = rem / (size_t)k_tiles;
    size_t io    = rem - np512 * (size_t)k_tiles;
    const uint8_t* src_tile = so4_src + ti * 1536;

    if ((int)np512 < np512_split) {
      // K128_VSW layout: [col(8)][np1024][k128][half(2)][nb(4)][k8(16)][wh(2)][64 B] (8192 B tile!)
      size_t k128_tiles = (size_t)k_tiles >> 1;
      size_t dst_ti = ((col * (size_t)np1024_split + (np512 >> 1)) * k128_tiles + (io >> 1)) * 2 + (np512 & 1);
      int8_t* dst_tile = i8_dst + dst_ti * 8192;
      int k8_base = (int)(io & 1) << 3;
      for (int pi = 0; pi < 8; ++pi) {
        int nh = pi >> 2;
        int kp = pi & 3;
        const uint8_t* p = src_tile + pi * 192;
        for (int hi = 0; hi < 2; ++hi) {
          int k8 = k8_base + (kp << 1) + hi;
          const uint8_t* b64 = p + hi * 64;
          const uint8_t* sgn32 = p + 128 + hi * 32;
          uint32_t prev = (uint32_t)(b64[63] & 7u) << 8;
          for (int ns = 0; ns < 4; ++ns) {
            SO4_ALIGNED(64) uint32_t tmp[16] ;
            const uint8_t* bp = b64 + ns * 16;
            for (int t = 0; t < 16; ++t) {
              uint32_t cur = (uint32_t)bp[t];
              tmp[t] = cb_u32[prev | cur];
              prev = (cur & 7u) << 8;
            }
            uint64_t m64; memcpy(&m64, sgn32 + ns * 8, 8);
            __m512i v = _mm512_load_si512((const void*)tmp);
            v = _mm512_mask_sub_epi8(v, (__mmask64)m64, vzero, v);
            int nb = (nh << 1) + (ns >> 1);
            int wh = ns & 1;
            int8_t* out64 = dst_tile + (size_t)((((nb << 4) + k8) << 1) | wh) * 64;
            if (aligned64) _mm512_stream_si512((__m512i*)out64, v);
            else           _mm512_storeu_si512((void*)out64, v);
          }
        }
      }
    } else {
      // Pack CPU tail directly into L3-hot cached W_vnni64[n64, k4, 64, 4]!
      size_t n64 = (np512 - (size_t)np512_split) * 8 + col;
      int8_t* w_n64 = w_vnni_dst + n64 * k4_tot * 256;
      for (int pi = 0; pi < 8; ++pi) {
        int nh = pi >> 2;
        int kp = pi & 3;
        const uint8_t* p = src_tile + pi * 192;
        for (int hi = 0; hi < 2; ++hi) {
          size_t k4_lo = io * 16 + (size_t)(kp * 2 + hi) * 2;
          int8_t* dst_lo = w_n64 + k4_lo * 256;
          int8_t* dst_hi = dst_lo + 256;
          const uint8_t* b64 = p + hi * 64;
          const uint8_t* sgn32 = p + 128 + hi * 32;
          uint32_t prev = (uint32_t)(b64[63] & 7u) << 8;
          for (int ns = 0; ns < 4; ++ns) {
            SO4_ALIGNED(64) uint32_t tmp[16] ;
            const uint8_t* bp = b64 + ns * 16;
            for (int t = 0; t < 16; ++t) {
              uint32_t cur = (uint32_t)bp[t];
              tmp[t] = cb_u32[prev | cur];
              prev = (cur & 7u) << 8;
            }
            uint64_t m64; memcpy(&m64, sgn32 + ns * 8, 8);
            __m512i v = _mm512_load_si512((const void*)tmp);
            v = _mm512_mask_sub_epi8(v, (__mmask64)m64, vzero, v);
            __m512i vp = _mm512_permutexvar_epi8(tr_vnni, v);
            size_t noff = (size_t)(nh * 32 + ns * 8) * 4;
            _mm256_store_si256((__m256i*)(dst_lo + noff), _mm512_castsi512_si256(vp));
            _mm256_store_si256((__m256i*)(dst_hi + noff), _mm512_extracti64x4_epi64(vp, 1));
          }
        }
      }
    }
  }
  _mm_sfence();
}

static void* so4_deq_worker_main(void* arg) {
  so4_deq_targ_t* ta = (so4_deq_targ_t*)arg;
  so4_deq_pool_t* pool = ta->pool;
  int tid = ta->tid;
  uint64_t seen_gen = 0;
  for (;;) {
    pthread_mutex_lock(&pool->mu);
    while (pool->job_gen == seen_gen && !pool->stop) pthread_cond_wait(&pool->cv_go, &pool->mu);
    if (pool->stop) {
      pthread_mutex_unlock(&pool->mu);
      break;
    }
    seen_gen = pool->job_gen;
    const uint8_t* src = pool->so4_src;
    void* dst_buf = pool->dst_dma_buf;
    int8_t* w_vnni = pool->w_vnni_dst;
    size_t n_pairs = pool->n_pairs;
    int np512 = pool->n_passes_512;
    int kt = pool->k_tiles;
    int ilv = pool->interleave_128;
    int spn = pool->pf_split_n;
    int athr = pool->active_thr;
    const uint32_t* cb = pool->cb_u32;
    pthread_mutex_unlock(&pool->mu);

    if (tid >= athr) continue;

    int8_t* dst_ptr = (int8_t*)so4_map_ptr(dst_buf);
    if (ilv) {
      size_t n_tiles = n_pairs >> 3;
      size_t t0 = (n_tiles * (size_t)tid) / (size_t)athr;
      size_t t1 = (n_tiles * (size_t)(tid + 1)) / (size_t)athr;
      so4_dequant_slab_128_range(src, cb, dst_ptr, w_vnni, np512, kt, spn, t0, t1);
    } else {
      size_t p0 = (n_pairs * (size_t)tid) / (size_t)athr;
      size_t p1 = (n_pairs * (size_t)(tid + 1)) / (size_t)athr;
      so4_dequant_slab_range(src, cb, dst_ptr, p0, p1);
      if (((uintptr_t)dst_ptr & 63u) != 0) so4_flush_st(dst_buf, p0 * 512, (p1 - p0) * 512);
    }

    pthread_mutex_lock(&pool->mu);
    pool->remaining--;
    if (pool->remaining == 0) pthread_cond_signal(&pool->cv_done);
    pthread_mutex_unlock(&pool->mu);
  }
  return NULL;
}

static inline void so4_deq_wait(so4_engine_t* e) {
  so4_deq_pool_t* pool = &e->deq;
  if (!pool->running) return;
  double t0 = so4_now_s();
  pthread_mutex_lock(&pool->mu);
  while (pool->remaining > 0) pthread_cond_wait(&pool->cv_done, &pool->mu);
  pthread_mutex_unlock(&pool->mu);
  e->t_deq_wait += so4_now_s() - t0;
}

static inline void so4_deq_start(so4_engine_t* e, const so4_lin_t* lin, int slot) {
  so4_deq_pool_t* pool = &e->deq;
  pthread_mutex_lock(&pool->mu);
  while (pool->remaining > 0) pthread_cond_wait(&pool->cv_done, &pool->mu);
  int use_128 = (e->has_i8_128 && e->use_i8_128 && lin->i8_pf512_128_exec != NULL) ? 1 : 0;
  int spn = (use_128 && lin->i8_pf_split_exec != NULL && lin->pf_split_n > 0 && lin->pf_split_n < lin->N) ? lin->pf_split_n : 0;
  int n_thr = (lin->w_len > 4000000) ? SO4_DEQ_THREADS : 2;
  if (n_thr > SO4_DEQ_THREADS) n_thr = SO4_DEQ_THREADS;
  pool->so4_src = (const uint8_t*)so4_map_ptr(e->w_slab) + lin->w_off;
  pool->dst_dma_buf = e->w_i8_buf[slot];
  pool->w_vnni_dst = spn ? e->w_vnni_cpu[slot] : NULL;
  pool->n_pairs = lin->w_len / 192;
  pool->n_passes_512 = lin->N / 512;
  pool->k_tiles = lin->K / 64;
  pool->interleave_128 = use_128;
  pool->pf_split_n = spn;
  pool->cb_u32 = e->cb_u32;
  pool->active_thr = n_thr;
  pool->remaining = n_thr;
  pool->job_gen++;
  pthread_cond_broadcast(&pool->cv_go);
  pthread_mutex_unlock(&pool->mu);
}

// ---------- Engine Lifecycle ----------
void* so4_engine_create(
    void* ctx, void* w_slab, const uint8_t* lut_16k,
    int n_layers, int H, int I, int n_heads, int n_kv, int head_dim,
    int vocab_size, int vocab_pad, int conv_k, int sliding_window,
    int use_sandwich, float eps, int max_seq
) {
  size_t esz = (sizeof(so4_engine_t) + 63u) & ~(size_t)63u;
  so4_engine_t* e = (so4_engine_t*)aligned_alloc(64, esz);
  if (!e) return NULL;
  memset(e, 0, esz);
  e->ctx = ctx; e->w_slab = w_slab;
  e->n_layers = n_layers; e->H = H; e->I = I;
  e->n_heads = n_heads; e->n_kv = n_kv; e->head_dim = head_dim;
  e->vocab_size = vocab_size; e->vocab_pad = vocab_pad;
  e->conv_k = conv_k; e->sliding_window = sliding_window;
  e->use_sandwich = use_sandwich; e->eps = eps; e->max_seq = max_seq;
  e->dec_dirty_k1 = 8; e->dec_dirty_k2 = 8;
  e->turbo_i8_enabled = 1;
  e->use_i8_128 = 1;
  e->pf_chain_enabled = 1;
  e->pf_opout_cpu = 1;
  e->hybrid_dec_enabled = 1;
  e->w13_cpu_m1 = 1;
  e->lm_cpu_m1 = 1;

  // Unpack 8 KiB L1D-resident codebook cb_u32[2048] directly from AIE2P lut_16k!
  for (int st = 0; st < 2048; ++st) {
    size_t off = ((size_t)(st >> 3) << 6) + ((size_t)(st & 7) << 2);
    memcpy(&e->cb_u32[st], lut_16k + off, 4);
  }

  int q1 = (H / 64) / 4;
  int q2 = (I / 64) / 4;
  e->w2_stream_passes       = (I > 7680) ? (H / 512) : 1;
  e->w2_pf512_passes        = H / 512;
  e->w2_i8_128_passes       = (H % 1024 == 0) ? (H / 1024) : (H / 512);
  e->lx_dec_k1_row_bytes    = (size_t)SO4_LUT_BYTES + (size_t)((q1 * 512 + 4095) / 4096) * 4096;
  e->lx_dec_k2_row_bytes    = (size_t)SO4_LUT_BYTES + (size_t)((q2 * 512 + 4095) / 4096) * 4096;
  e->lx_pf256_k1_row_bytes  = (size_t)SO4_LUT_BYTES + (size_t)(H / 64) * 4096;
  e->lx_pf256_k2_pass_bytes = (size_t)SO4_LUT_BYTES + (size_t)(I / 64) * 4096;
  e->lx_pf256_k2_row_bytes  = (size_t)e->w2_stream_passes * e->lx_pf256_k2_pass_bytes;
  e->lx_pf512_k1_row_bytes  = (size_t)SO4_LUT_BYTES + (size_t)(H / 64) * 8192;
  e->lx_pf512_k2_pass_bytes = (size_t)SO4_LUT_BYTES + (size_t)(I / 64) * 8192;
  e->lx_pf512_k2_row_bytes  = (size_t)e->w2_pf512_passes * e->lx_pf512_k2_pass_bytes;

  // v4 LUT-free X buffers for Pure-INT8 i8_pf512!
  e->x_i8_k1_row_bytes      = (size_t)(H / 64) * 8192;
  e->x_i8_k2_pass_bytes     = (size_t)(I / 64) * 8192;
  e->x_i8_k2_row_bytes      = (size_t)e->w2_pf512_passes * e->x_i8_k2_pass_bytes;

  e->lx_dec_k1   = xdna_alloc(ctx, 4 * e->lx_dec_k1_row_bytes);
  e->lx_dec_k2   = xdna_alloc(ctx, 4 * e->lx_dec_k2_row_bytes);
  size_t max_dec_y = (size_t)(vocab_pad / 512) * 32768;
  size_t min_dec_y = (size_t)((2 * I) / 512) * 32768;
  if (max_dec_y < min_dec_y) max_dec_y = min_dec_y;
  e->y_dec       = xdna_alloc(ctx, max_dec_y);
  e->lx_pf256_k1 = xdna_alloc(ctx, 4 * e->lx_pf256_k1_row_bytes);
  e->lx_pf256_k2 = xdna_alloc(ctx, 4 * e->lx_pf256_k2_row_bytes);
  e->lx_pf512_k1 = xdna_alloc(ctx, 4 * e->lx_pf512_k1_row_bytes);
  e->lx_pf512_k2 = xdna_alloc(ctx, 4 * e->lx_pf512_k2_row_bytes);
  size_t max_pf_n = (size_t)(2 * I > 3 * H ? 2 * I : 3 * H);
  e->y_pf_slot[0] = xdna_alloc(ctx, (size_t)SO4_CHUNK_MAX * max_pf_n * 2);
  e->y_pf_slot[1] = xdna_alloc(ctx, (size_t)SO4_CHUNK_MAX * max_pf_n * 2);
  e->y_pf        = e->y_pf_slot[0];
  e->y_pf_w2     = xdna_alloc(ctx, (size_t)512 * (size_t)H * 2);

  // Allocate ping-pong INT8 weight buffers (2 x max(N*K)) + 2x ping-pong LUT-free X_i8 buffers
  size_t max_w_i8 = (size_t)(2 * I) * (size_t)H;
  if ((size_t)3 * H * H > max_w_i8) max_w_i8 = (size_t)3 * H * H;
  e->w_i8_buf[0] = xdna_alloc(ctx, max_w_i8);
  e->w_i8_buf[1] = xdna_alloc(ctx, max_w_i8);
  for (int s = 0; s < 2; ++s) {
    e->x_i8_k1[s] = xdna_alloc(ctx, 4 * e->x_i8_k1_row_bytes);
    e->x_i8_k2[s] = xdna_alloc(ctx, 4 * e->x_i8_k2_row_bytes);
    memset(so4_map_ptr(e->x_i8_k1[s]), 0, 4 * e->x_i8_k1_row_bytes);
    memset(so4_map_ptr(e->x_i8_k2[s]), 0, 4 * e->x_i8_k2_row_bytes);
    so4_flush(e->x_i8_k1[s], 0, 4 * e->x_i8_k1_row_bytes);
    so4_flush(e->x_i8_k2[s], 0, 4 * e->x_i8_k2_row_bytes);
    e->w_vnni_cpu[s] = (int8_t*)aligned_alloc(64, (size_t)6144 * (size_t)H);
    e->x_u8_pf[s]    = (uint8_t*)aligned_alloc(64, (size_t)SO4_CHUNK_MAX * (size_t)H);
    e->y_cpu_slot[s] = (int32_t*)aligned_alloc(64, (size_t)SO4_CHUNK_MAX * (size_t)6144 * sizeof(int32_t));
  }
  e->w_vnni_opout = (int8_t*)aligned_alloc(64, (size_t)H * (size_t)H);
  e->x_u8_opout   = (uint8_t*)aligned_alloc(64, (size_t)SO4_PF_MAX * (size_t)H);
  e->y_i32_opout  = (int32_t*)aligned_alloc(64, (size_t)SO4_CHUNK_MAX * (size_t)H * sizeof(int32_t));

  pthread_mutex_init(&e->deq.mu, NULL);
  pthread_cond_init(&e->deq.cv_go, NULL);
  pthread_cond_init(&e->deq.cv_done, NULL);
  e->deq.job_gen = 0; e->deq.remaining = 0; e->deq.stop = 0; e->deq.running = 1;
  for (int t = 0; t < SO4_DEQ_THREADS; ++t) {
    e->deq.targs[t].pool = &e->deq;
    e->deq.targs[t].tid = t;
    pthread_create(&e->deq.thrs[t], NULL, so4_deq_worker_main, &e->deq.targs[t]);
  }

  // Pre-write LUT into all 4 rows (and all streaming passes for lx_pf256_k2 / lx_pf512_k2) ONCE!
  void* lx_bufs[6] = {e->lx_dec_k1, e->lx_dec_k2, e->lx_pf256_k1, e->lx_pf256_k2, e->lx_pf512_k1, e->lx_pf512_k2};
  size_t lx_rows[6] = {e->lx_dec_k1_row_bytes, e->lx_dec_k2_row_bytes,
                       e->lx_pf256_k1_row_bytes, e->lx_pf256_k2_row_bytes,
                       e->lx_pf512_k1_row_bytes, e->lx_pf512_k2_row_bytes};
  for (int b = 0; b < 6; ++b) {
    uint8_t* p = (uint8_t*)so4_map_ptr(lx_bufs[b]);
    memset(p, 0, 4 * lx_rows[b]);
    int n_rep = (b == 3) ? e->w2_stream_passes : ((b == 5) ? e->w2_pf512_passes : 1);
    size_t step_b = (b == 3) ? e->lx_pf256_k2_pass_bytes : ((b == 5) ? e->lx_pf512_k2_pass_bytes : lx_rows[b]);
    for (int r = 0; r < 4; ++r)
      for (int rp = 0; rp < n_rep; ++rp)
        memcpy(p + r * lx_rows[b] + rp * step_b, lut_16k, SO4_LUT_BYTES);
    so4_flush(lx_bufs[b], 0, 4 * lx_rows[b]);
  }

  int ck1 = conv_k > 1 ? conv_k - 1 : 1;
  e->conv_states       = (float*)calloc((size_t)n_layers * ck1 * H, sizeof(float));
  e->saved_conv_states = (float*)calloc((size_t)n_layers * ck1 * H, sizeof(float));
  e->conv_step_hist    = (float*)calloc((size_t)n_layers * 8 * ck1 * H, sizeof(float));
  for (int l = 0; l < n_layers; ++l) {
    e->k_cache[l] = NULL; e->v_cache[l] = NULL;
  }
  int max_op = 3 * H;
  if (H + 2 * n_kv * head_dim > max_op) max_op = H + 2 * n_kv * head_dim;
  e->h_cur     = (float*)aligned_alloc(64, (size_t)SO4_PF_MAX * H * sizeof(float));
  e->h_norm    = (float*)aligned_alloc(64, (size_t)SO4_CHUNK_MAX * H * sizeof(float));
  e->h_norm_b  = (float*)aligned_alloc(64, (size_t)SO4_CHUNK_MAX * H * sizeof(float));
  e->buf_op_in = (float*)aligned_alloc(64, (size_t)SO4_CHUNK_MAX * max_op * sizeof(float));
  e->buf_H     = (float*)aligned_alloc(64, (size_t)SO4_PF_MAX * H * sizeof(float));
  e->buf_I     = (float*)aligned_alloc(64, 8 * (size_t)I * sizeof(float));
  e->buf_2I    = (float*)aligned_alloc(64, 8 * (size_t)(2 * I) * sizeof(float));
  e->q_rot     = (float*)aligned_alloc(64, (size_t)SO4_CHUNK_MAX * n_heads * head_dim * sizeof(float));
  e->gate_buf  = (float*)aligned_alloc(64, (size_t)SO4_CHUNK_MAX * n_heads * sizeof(float));
  e->gate_buf_b= (float*)aligned_alloc(64, (size_t)SO4_CHUNK_MAX * n_heads * sizeof(float));
  return e;
}

static void so4_precompute_w_sum(so4_engine_t* e, so4_lin_t* lin);

void so4_engine_set_runtime_cfg(void* handle, int sliding_window, int use_sandwich, float eps) {
  so4_engine_t* e = (so4_engine_t*)handle;
  e->sliding_window = sliding_window;
  e->use_sandwich = use_sandwich;
  e->eps = eps;
}

void so4_engine_set_model_cfg(void* handle, int mlp_act, int rope_style,
                              int rope_rot_sliding, int rope_rot_full) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e) return;
  e->mlp_act = mlp_act;
  e->rope_style = rope_style;
  e->rope_rot_sliding = rope_rot_sliding;
  e->rope_rot_full = rope_rot_full;
}

void so4_engine_update_lut(void* handle, const uint8_t* lut_16k) {
  so4_engine_t* e = (so4_engine_t*)handle;
  uint32_t new_cb[2048];
  for (int st = 0; st < 2048; ++st) {
    size_t off = ((size_t)(st >> 3) << 6) + ((size_t)(st & 7) << 2);
    memcpy(&new_cb[st], lut_16k + off, 4);
  }
  if (memcmp(e->cb_u32, new_cb, sizeof(new_cb)) == 0) return;
  memcpy(e->cb_u32, new_cb, sizeof(new_cb));
  void* lx_bufs[6] = {e->lx_dec_k1, e->lx_dec_k2, e->lx_pf256_k1, e->lx_pf256_k2, e->lx_pf512_k1, e->lx_pf512_k2};
  size_t lx_rows[6] = {e->lx_dec_k1_row_bytes, e->lx_dec_k2_row_bytes,
                       e->lx_pf256_k1_row_bytes, e->lx_pf256_k2_row_bytes,
                       e->lx_pf512_k1_row_bytes, e->lx_pf512_k2_row_bytes};
  for (int b = 0; b < 6; ++b) {
    uint8_t* p = (uint8_t*)so4_map_ptr(lx_bufs[b]);
    int n_rep = (b == 3) ? e->w2_stream_passes : ((b == 5) ? e->w2_pf512_passes : 1);
    size_t step_b = (b == 3) ? e->lx_pf256_k2_pass_bytes : ((b == 5) ? e->lx_pf512_k2_pass_bytes : lx_rows[b]);
    for (int r = 0; r < 4; ++r)
      for (int rp = 0; rp < n_rep; ++rp)
        memcpy(p + r * lx_rows[b] + rp * step_b, lut_16k, SO4_LUT_BYTES);
    so4_flush(lx_bufs[b], 0, 4 * lx_rows[b]);
  }
}

void so4_engine_set_globals(
    void* handle, const float* emb_norm,
    const float* rope_cos_sl, const float* rope_sin_sl,
    const float* rope_cos_fu, const float* rope_sin_fu,
    void* lm_dec_exec, size_t lm_off, size_t lm_len,
    const float* lm_su, const float* lm_sv, const float* lm_rs
) {
  so4_engine_t* e = (so4_engine_t*)handle;
  e->emb_norm = emb_norm;
  e->rope_cos_sliding = rope_cos_sl; e->rope_sin_sliding = rope_sin_sl;
  e->rope_cos_full = rope_cos_fu; e->rope_sin_full = rope_sin_fu;
  if (e->lm_head.w_sum && e->lm_head.N != e->vocab_pad) {
    free(e->lm_head.w_sum); e->lm_head.w_sum = NULL;
  }
  e->lm_head.dec_exec = lm_dec_exec;
  e->lm_head.w_off = lm_off; e->lm_head.w_len = lm_len;
  e->lm_head.N = e->vocab_pad; e->lm_head.K = e->H;
  e->lm_head.su = lm_su; e->lm_head.sv = lm_sv; e->lm_head.rs = lm_rs;
  if (lm_len > 0) so4_precompute_w_sum(e, &e->lm_head);
}

// Precompute exact sum_k W_i8[n,k] for passes [np_start .. n_passes) once at load time (~0.3 ms/matrix)!
static void so4_precompute_w_sum_range(so4_engine_t* e, so4_lin_t* lin, int np_start) {
  int N = lin->N, K = lin->K;
  int n_passes = N / 512;
  int k_tiles = K / 64;
  if (np_start < 0) np_start = 0;
  if (np_start >= n_passes) return;
  if (!lin->w_sum) lin->w_sum = (int32_t*)calloc((size_t)N, sizeof(int32_t));
  const uint8_t* slab = (const uint8_t*)so4_map_ptr(e->w_slab) + lin->w_off;
  const uint32_t* cb = e->cb_u32;
  const __m512i vzero = _mm512_setzero_si512();
  int np_cnt = n_passes - np_start;

  #pragma omp parallel for schedule(static)
  for (int blk = 0; blk < 16 * np_cnt; ++blk) {
    int col_i = blk >> 1;
    int nh = blk & 1;
    int col = col_i / np_cnt;
    int np = np_start + (col_i % np_cnt);
    int col_np = col * n_passes + np;
    int n_base = (np * 8 + col) * 64 + nh * 32;
    const uint8_t* p_col_np = slab + (size_t)col_np * (size_t)k_tiles * 2 * 4 * 192;
    int32_t sums[32];
    memset(sums, 0, sizeof(sums));
    for (int io = 0; io < k_tiles; ++io) {
      const uint8_t* p_nh = p_col_np + ((size_t)io * 2 + (size_t)nh) * 4 * 192;
      for (int kp = 0; kp < 4; ++kp) {
        const uint8_t* p = p_nh + (size_t)kp * 192;
        for (int hi = 0; hi < 2; ++hi) {
          const uint8_t* b64 = p + hi * 64;
          const uint8_t* sgn32 = p + 128 + hi * 32;
          uint32_t prev = (uint32_t)(b64[63] & 7u) << 8;
          for (int ns = 0; ns < 4; ++ns) {
            SO4_ALIGNED(64) uint32_t tmp[16] ;
            const uint8_t* bp = b64 + ns * 16;
            for (int t = 0; t < 16; ++t) {
              uint32_t cur = (uint32_t)bp[t];
              tmp[t] = cb[prev | cur];
              prev = (cur & 7u) << 8;
            }
            uint64_t m64; memcpy(&m64, sgn32 + ns * 8, 8);
            __m512i w = _mm512_load_si512((const void*)tmp);
            w = _mm512_mask_sub_epi8(w, (__mmask64)m64, vzero, w);
            SO4_ALIGNED(64) int8_t wb[64] ;
            _mm512_store_si512((void*)wb, w);
            for (int k8 = 0; k8 < 8; ++k8)
              for (int n8 = 0; n8 < 8; ++n8)
                sums[ns * 8 + n8] += (int32_t)wb[k8 * 8 + n8];
          }
        }
      }
    }
    memcpy(lin->w_sum + n_base, sums, 32 * sizeof(int32_t));
  }
}

static void so4_precompute_w_sum(so4_engine_t* e, so4_lin_t* lin) {
  if (lin->w_sum) { free(lin->w_sum); lin->w_sum = NULL; }
  if (lin->w_len == 0) return;
  so4_precompute_w_sum_range(e, lin, 0);
}

void so4_engine_set_layer(
    void* handle, int l, int layer_type,
    const float* op_norm, const float* post_op_norm,
    const float* ffn_norm, const float* post_ffn_norm,
    const float* conv_w, const float* q_norm, const float* k_norm, const float* gate_proj,
    void** dec_execs, void** pf256_execs, void** pf512_execs,
    const size_t* w_offs, const size_t* w_lens, const int* Ns, const int* Ks, const int* shifts,
    const float** sus, const float** svs, const float** rss
) {
  so4_engine_t* e = (so4_engine_t*)handle;
  so4_layer_t* L = &e->layers[l];
  L->layer_type = layer_type;
  L->op_norm = op_norm; L->post_op_norm = post_op_norm;
  L->ffn_norm = ffn_norm; L->post_ffn_norm = post_ffn_norm;
  L->q_norm = q_norm; L->k_norm = k_norm; L->gate_proj = gate_proj;
  if (conv_w) {
    if (L->conv_w_T) free(L->conv_w_T);
    L->conv_w_T = (float*)aligned_alloc(64, (size_t)e->conv_k * e->H * sizeof(float));
    for (int d = 0; d < e->H; ++d)
      for (int k = 0; k < e->conv_k; ++k)
        L->conv_w_T[(size_t)k * e->H + d] = conv_w[(size_t)d * e->conv_k + k];
  }
  so4_lin_t* lins[4] = {&L->op_in, &L->op_out, &L->w13, &L->w2};
  for (int i = 0; i < 4; ++i) {
    if (lins[i]->w_sum && lins[i]->N != Ns[i]) {
      free(lins[i]->w_sum); lins[i]->w_sum = NULL;
    }
    lins[i]->dec_exec = dec_execs[i];
    lins[i]->pf256_exec = pf256_execs[i];
    lins[i]->pf512_exec = pf512_execs[i];
    lins[i]->w_off = w_offs[i]; lins[i]->w_len = w_lens[i];
    lins[i]->N = Ns[i]; lins[i]->K = Ks[i]; lins[i]->pf_shift = shifts[i];
    lins[i]->su = sus[i]; lins[i]->sv = svs[i]; lins[i]->rs = rss[i];
    so4_precompute_w_sum(e, lins[i]);
  }
  if (layer_type != 0 && !e->k_cache[l] && !e->k_pack_bf16[l]) {
    if (e->head_dim == 128) {
      int n_blks = (e->max_seq + 15) / 16;
      size_t pk_bytes = (size_t)e->n_kv * (size_t)n_blks * 64 * 16 * sizeof(uint32_t);
      e->k_pack_bf16[l] = (uint32_t*)aligned_alloc(64, pk_bytes);
      e->v_pack_bf16[l] = (uint32_t*)aligned_alloc(64, pk_bytes);
      memset(e->k_pack_bf16[l], 0, pk_bytes);
      memset(e->v_pack_bf16[l], 0, pk_bytes);
    } else {
      size_t kv_sz = (size_t)e->max_seq * e->n_kv * e->head_dim;
      e->k_cache[l] = (float*)calloc(kv_sz, sizeof(float));
      e->v_cache[l] = (float*)calloc(kv_sz, sizeof(float));
    }
  }
}

void so4_engine_set_layer_i8(void* handle, int l, void** i8_execs) {
  so4_engine_t* e = (so4_engine_t*)handle;
  so4_layer_t* L = &e->layers[l];
  so4_lin_t* lins[4] = {&L->op_in, &L->op_out, &L->w13, &L->w2};
  int all_ok = 1;
  for (int i = 0; i < 4; ++i) {
    lins[i]->i8_pf512_exec = i8_execs[i];
    if (!i8_execs[i]) all_ok = 0;
  }
  if (l == 0) e->has_i8_pf512 = all_ok;
  else if (!all_ok) e->has_i8_pf512 = 0;
}

void so4_engine_set_layer_i8_128(void* handle, int l, void** i8_128_execs) {
  so4_engine_t* e = (so4_engine_t*)handle;
  so4_layer_t* L = &e->layers[l];
  so4_lin_t* lins[4] = {&L->op_in, &L->op_out, &L->w13, &L->w2};
  int all_ok = 1;
  for (int i = 0; i < 4; ++i) {
    lins[i]->i8_pf512_128_exec = i8_128_execs[i];
    if (!i8_128_execs[i]) all_ok = 0;
  }
  if (l == 0) e->has_i8_128 = all_ok;
  else if (!all_ok) e->has_i8_128 = 0;
}

void so4_engine_set_i8_128(void* handle, int enable) {
  so4_engine_t* e = (so4_engine_t*)handle;
  e->use_i8_128 = enable ? 1 : 0;
}

void so4_engine_set_pf_chain(void* handle, int enable) {
  so4_engine_t* e = (so4_engine_t*)handle;
  e->pf_chain_enabled = enable ? 1 : 0;
}

void so4_engine_set_pf_opout_cpu(void* handle, int enable) {
  so4_engine_t* e = (so4_engine_t*)handle;
  e->pf_opout_cpu = enable ? 1 : 0;
}

void so4_engine_set_layer_pf_split(void* handle, int l, int which, void* split_exec, int split_n) {
  so4_engine_t* e = (so4_engine_t*)handle;
  so4_layer_t* L = &e->layers[l];
  so4_lin_t* lin = (which == 0) ? &L->op_in : ((which == 1) ? &L->op_out : &L->w13);
  int ok = (split_exec && split_n > 0 && split_n < lin->N && (split_n % 1024) == 0 &&
            (lin->N - split_n) <= 6144 && (which != 2 || split_n >= e->I)) ? 1 : 0;
  lin->i8_pf_split_exec = ok ? split_exec : NULL;
  lin->pf_split_n = ok ? split_n : 0;
}

void so4_engine_set_turbo(void* handle, int enable) {
  so4_engine_t* e = (so4_engine_t*)handle;
  e->turbo_i8_enabled = enable ? 1 : 0;
}

void so4_engine_set_hybrid_dec(void* handle, int enable) {
  so4_engine_t* e = (so4_engine_t*)handle;
  e->hybrid_dec_enabled = enable ? 1 : 0;
}

void so4_engine_set_dec_policy(void* handle, int w13_cpu_m1, int lm_cpu_m1) {
  so4_engine_t* e = (so4_engine_t*)handle;
  e->w13_cpu_m1 = w13_cpu_m1 ? 1 : 0;
  e->lm_cpu_m1  = lm_cpu_m1 ? 1 : 0;
}

void so4_engine_set_layer_split(void* handle, int l, void* w13_split_exec, int w13_split_n) {
  so4_engine_t* e = (so4_engine_t*)handle;
  so4_lin_t* lin = &e->layers[l].w13;
  lin->dec_split_exec = w13_split_exec;
  lin->dec_split_n = w13_split_n;
  if (!lin->w_sum && w13_split_exec && w13_split_n > 0 && w13_split_n < lin->N)
    so4_precompute_w_sum_range(e, lin, w13_split_n / 512);
}

void so4_engine_set_lm_split(void* handle, void* lm_split_exec, int lm_split_n) {
  so4_engine_t* e = (so4_engine_t*)handle;
  so4_lin_t* lin = &e->lm_head;
  lin->dec_split_exec = lm_split_exec;
  lin->dec_split_n = lm_split_n;
  if (!lin->w_sum && lm_split_exec && lm_split_n > 0 && lm_split_n < lin->N)
    so4_precompute_w_sum_range(e, lin, lm_split_n / 512);
}

double so4_engine_get_deq_wait(void* handle) {
  so4_engine_t* e = (so4_engine_t*)handle;
  return e->t_deq_wait;
}

void so4_engine_reset(void* handle) {
  so4_engine_t* e = (so4_engine_t*)handle;
  e->pos = 0;
  int ck1 = e->conv_k > 1 ? e->conv_k - 1 : 1;
  memset(e->conv_states, 0, (size_t)e->n_layers * ck1 * e->H * sizeof(float));
  e->npu_dispatches = 0;
  e->t_prep_x = e->t_npu = e->t_unpack_y = e->t_conv_gqa = e->t_norm_act = e->t_deq_wait = 0.0;
  e->t_w13_x2 = e->t_conv = e->t_gqa = e->t_z5_gemm = 0.0;
}

int so4_engine_save_state(void* handle) {
  so4_engine_t* e = (so4_engine_t*)handle;
  int ck1 = e->conv_k > 1 ? e->conv_k - 1 : 1;
  memcpy(e->saved_conv_states, e->conv_states, (size_t)e->n_layers * ck1 * e->H * sizeof(float));
  return e->pos;
}

void so4_engine_rollback(void* handle, int saved_pos) {
  so4_engine_t* e = (so4_engine_t*)handle;
  int ck1 = e->conv_k > 1 ? e->conv_k - 1 : 1;
  memcpy(e->conv_states, e->saved_conv_states, (size_t)e->n_layers * ck1 * e->H * sizeof(float));
  e->pos = saved_pos;
}

// Zero-replay exact rollback to state after step `accepted_count` (1..M) of the most recent step_m8!
void so4_engine_rollback_to_step(void* handle, int saved_pos, int accepted_count) {
  so4_engine_t* e = (so4_engine_t*)handle;
  int ck1 = e->conv_k > 1 ? e->conv_k - 1 : 1;
  if (accepted_count <= 0) {
    memcpy(e->conv_states, e->saved_conv_states, (size_t)e->n_layers * ck1 * e->H * sizeof(float));
    e->pos = saved_pos;
    return;
  }
  int m_idx = accepted_count - 1;
  size_t layer_stride = (size_t)ck1 * e->H;
  for (int l = 0; l < e->n_layers; ++l) {
    if (e->layers[l].layer_type == 0) {
      memcpy(e->conv_states + (size_t)l * layer_stride,
             e->conv_step_hist + ((size_t)l * 8 + (size_t)m_idx) * layer_stride,
             layer_stride * sizeof(float));
    }
  }
  e->pos = saved_pos + accepted_count;
}

void so4_engine_get_stats(void* handle, double* out6) {
  so4_engine_t* e = (so4_engine_t*)handle;
  out6[0] = (double)e->npu_dispatches;
  out6[1] = e->t_prep_x;
  out6[2] = e->t_npu;
  out6[3] = e->t_unpack_y;
  out6[4] = e->t_conv_gqa;
  out6[5] = e->t_norm_act;
}

void so4_engine_get_ext_stats(void* handle, double* out4) {
  so4_engine_t* e = (so4_engine_t*)handle;
  out4[0] = e->t_w13_x2;
  out4[1] = e->t_conv;
  out4[2] = e->t_gqa;
  out4[3] = e->t_z5_gemm;
}

void so4_engine_destroy(void* handle) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e) return;
  if (e->deq.running) {
    pthread_mutex_lock(&e->deq.mu);
    e->deq.stop = 1;
    pthread_cond_broadcast(&e->deq.cv_go);
    pthread_mutex_unlock(&e->deq.mu);
    for (int t = 0; t < SO4_DEQ_THREADS; ++t) pthread_join(e->deq.thrs[t], NULL);
    pthread_mutex_destroy(&e->deq.mu);
    pthread_cond_destroy(&e->deq.cv_go);
    pthread_cond_destroy(&e->deq.cv_done);
    e->deq.running = 0;
  }
  xdna_free(e->lx_dec_k1); xdna_free(e->lx_dec_k2); xdna_free(e->y_dec);
  xdna_free(e->lx_pf256_k1); xdna_free(e->lx_pf256_k2); xdna_free(e->lx_pf512_k1); xdna_free(e->lx_pf512_k2);
  xdna_free(e->y_pf_slot[0]); xdna_free(e->y_pf_slot[1]); xdna_free(e->y_pf_w2);
  xdna_free(e->w_i8_buf[0]); xdna_free(e->w_i8_buf[1]);
  xdna_free(e->x_i8_k1[0]); xdna_free(e->x_i8_k1[1]);
  xdna_free(e->x_i8_k2[0]); xdna_free(e->x_i8_k2[1]);
  free(e->w_vnni_cpu[0]); free(e->w_vnni_cpu[1]);
  free(e->x_u8_pf[0]); free(e->x_u8_pf[1]);
  free(e->y_cpu_slot[0]); free(e->y_cpu_slot[1]);
  free(e->w_vnni_opout); free(e->x_u8_opout); free(e->y_i32_opout);
  free(e->conv_states); free(e->saved_conv_states); free(e->conv_step_hist);
  for (int l = 0; l < e->n_layers; ++l) {
    free(e->k_cache[l]); free(e->v_cache[l]);
    free(e->k_pack_bf16[l]); free(e->v_pack_bf16[l]);
    if (e->layers[l].conv_w_T) free(e->layers[l].conv_w_T);
    free(e->layers[l].op_in.w_sum); free(e->layers[l].op_out.w_sum);
    free(e->layers[l].w13.w_sum);   free(e->layers[l].w2.w_sum);
  }
  free(e->lm_head.w_sum);
  if (e->paged_enabled) {
    free(e->kv_k_pool);
    free(e->kv_v_pool);
    free(e->kv_k_i8_pool);
    free(e->kv_v_i8_pool);
    free(e->kv_k_scale_pool);
    free(e->kv_k_bias_pool);
    free(e->kv_v_scale_pool);
    if (e->slots) {
      for (int s = 0; s < e->max_slots; ++s) {
        free(e->slots[s].block_table);
        free(e->slots[s].conv_states);
        free(e->slots[s].saved_conv_states);
        free(e->slots[s].conv_step_hist);
      }
      free(e->slots);
    }
  }
  free(e->h_cur); free(e->h_norm); free(e->h_norm_b); free(e->buf_op_in); free(e->buf_H);
  free(e->buf_I); free(e->buf_2I); free(e->q_rot); free(e->gate_buf); free(e->gate_buf_b);
  free(e);
}

// Forward-declare kt_map helper (used by both Zen 5 VNNI hybrid decode and prefill)
static inline void so4_build_kt_map(int K, int* kt_map);

// ---------- Core SO4-3.00 Decode Matmul (M = 1..8) ----------
static void so4_dec_prep_x_ex(so4_engine_t* e, const float* x_in, const float* su, int M, int K,
                              void* lx_buf, size_t row_bytes, int* dirty_m, float sx_out[8],
                              uint8_t (*x_u8_slab_out)[SO4_MAX_K]) {
  double t0 = so4_now_s();
  uint8_t* lx_ptr = (uint8_t*)so4_map_ptr(lx_buf);
  int q = (K / 64) / 4;
  int K4 = K / 4;
  SO4_ALIGNED(64) int8_t xq_tmp[8][SO4_MAX_K] ;
  for (int m = 0; m < M; ++m) {
    SO4_ALIGNED(64) float xrot[SO4_MAX_K] ;
    const float* xm = x_in + (size_t)m * K;
    __m512 vmax = _mm512_setzero_ps();
    const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    for (int b = 0; b < K; b += 128) {
      __m512 v[8];
      for (int i = 0; i < 8; ++i)
        v[i] = _mm512_mul_ps(_mm512_loadu_ps(xm + b + i*16), _mm512_loadu_ps(su + b + i*16));
      so4_fwht128_regs(v);
      for (int i = 0; i < 8; ++i) {
        _mm512_store_ps(xrot + b + i*16, v[i]);
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
      }
    }
    float amax = _mm512_reduce_max_ps(vmax);
    float sx = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    sx_out[m] = sx;
    __m512 vinv = _mm512_set1_ps(1.0f / sx);
    __m512 vc_lo = _mm512_set1_ps(-127.0f), vc_hi = _mm512_set1_ps(127.0f);
    for (int k = 0; k < K; k += 16) {
      __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vc_lo), vc_hi);
      _mm_storeu_si128((__m128i*)(xq_tmp[m] + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
    }
  }
  int need_zero = (*dirty_m > M);
  *dirty_m = M;
  for (int m = M; m < 8; ++m) sx_out[m] = 0.0f;

  for (int r = 0; r < 4; ++r) {
    int8_t* dst = (int8_t*)(lx_ptr + (size_t)r * row_bytes + SO4_LUT_BYTES);
    int k_row_base = r * K4;
    for (int qt = 0; qt < q; ++qt) {
      for (int kb = 0; kb < 8; ++kb) {
        int k0 = k_row_base + qt * 64 + kb * 8;
        int8_t* tile_d = dst + (size_t)(qt * 8 + kb) * 64;
        for (int m = 0; m < M; ++m) {
          uint64_t v8;
          memcpy(&v8, xq_tmp[m] + k0, 8);
          memcpy(tile_d + m * 8, &v8, 8);
        }
        if (need_zero) memset(tile_d + M * 8, 0, (size_t)(8 - M) * 8);
      }
    }
    so4_flush(lx_buf, (size_t)r * row_bytes + SO4_LUT_BYTES, (size_t)q * 512);
  }
  if (x_u8_slab_out) {
    int k_tiles = K / 64;
    int kt_map[256];
    so4_build_kt_map(K, kt_map);
    const __m512i v128 = _mm512_set1_epi8((char)128);
    for (int m = 0; m < M; ++m) {
      for (int io = 0; io < k_tiles; ++io) {
        int kt = kt_map[io];
        __m512i vx = _mm512_load_si512((const void*)(xq_tmp[m] + kt * 64));
        _mm512_store_si512((void*)(x_u8_slab_out[m] + io * 64), _mm512_add_epi8(vx, v128));
      }
    }
  }
  e->t_prep_x += so4_now_s() - t0;
}

static inline void so4_dec_prep_x(so4_engine_t* e, const float* x_in, const float* su, int M, int K,
                                  void* lx_buf, size_t row_bytes, int* dirty_m, float sx_out[8]) {
  so4_dec_prep_x_ex(e, x_in, su, M, K, lx_buf, row_bytes, dirty_m, sx_out, NULL);
}

// Bit-exact Zen 5 AVX-512 VNNI direct-from-SO4-slab compute for passes [np_begin .. np_end)!
// Supports BOTH normal linear (y_out != NULL) AND fused lm_head argmax (best_val/best_idx != NULL)!
static void so4_dec_cpu_vnni_range(so4_engine_t* e, const so4_lin_t* lin,
                                   uint8_t (*x_u8_slab)[SO4_MAX_K], const float sx[8],
                                   float* y_out, int M, int np_begin, int np_end,
                                   int vocab_limit, float* best_val_out, int* best_idx_out) {
  int N = lin->N, K = lin->K;
  int n_passes = N / 512;
  int k_tiles = K / 64;
  int b128_begin = np_begin * 4;
  int b128_end   = np_end * 4;
  SO4_ALIGNED(64) static const int8_t tr8x8_arr[64]  = {
     0, 8,16,24,32,40,48,56,  1, 9,17,25,33,41,49,57,
     2,10,18,26,34,42,50,58,  3,11,19,27,35,43,51,59,
     4,12,20,28,36,44,52,60,  5,13,21,29,37,45,53,61,
     6,14,22,30,38,46,54,62,  7,15,23,31,39,47,55,63
  };
  SO4_ALIGNED(64) static const int8_t rot1_arr[64]  = {
    63, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
    15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,
    31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,
    47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62
  };
  const __m512i tr8x8 = _mm512_load_si512((const void*)tr8x8_arr);
  const __m512i rot1  = _mm512_load_si512((const void*)rot1_arr);
  const __m512i vzero = _mm512_setzero_si512();
  const __m512i v7_64 = _mm512_set1_epi8(7);
  const uint8_t* slab = (const uint8_t*)so4_map_ptr(e->w_slab) + lin->w_off;
  const uint32_t* cb  = e->cb_u32;
  const int32_t* wsum = lin->w_sum;
  const float inv32 = 1.0f / 32.0f;

  if (best_val_out) {
    for (int m = 0; m < M; ++m) { best_val_out[m] = -1e30f; best_idx_out[m] = 0; }
  }

  #pragma omp parallel
  {
    float lbv[8]; int lbi[8];
    if (best_val_out) {
      for (int m = 0; m < M; ++m) { lbv[m] = -1e30f; lbi[m] = 0; }
    }
    #pragma omp for schedule(static) nowait
    for (int b128 = b128_begin; b128 < b128_end; ++b128) {
      int np_i = b128 >> 2;
      int cpair = b128 & 3;
      int n_base = b128 * 128;
      const float* rs_p = lin->rs + n_base;
      const float* sv_p = lin->sv + n_base;
      SO4_ALIGNED(64) int32_t dots[8][128] ;

      if (M == 1) {
        const uint8_t* x0 = x_u8_slab[0];
        for (int dc = 0; dc < 2; ++dc) {
          int col = cpair * 2 + dc;
          int col_np = col * n_passes + np_i;
          const uint8_t* p_cur = slab + (size_t)col_np * (size_t)k_tiles * 1536;
          __m512i acc[8];
          for (int i = 0; i < 8; ++i) acc[i] = _mm512_setzero_si512();

          // V8b_reg: 100% Contiguous Linear DRAM Stream (io outer, nh=0,1 inner -> ZERO 768B holes, 1x xv load)
          //          + ZERO Stack STLF (register 64-bit extract + _mm512_inserti32x4) + 2x prefetch!
          for (int io = 0; io < k_tiles; ++io) {
            _mm_prefetch((const char*)(p_cur + 1536), _MM_HINT_T0);
            _mm_prefetch((const char*)(p_cur + 3072), _MM_HINT_T0);
            __m512i xvs[8];
            for (int kb = 0; kb < 8; ++kb) {
              uint64_t x8; memcpy(&x8, x0 + (io * 8 + kb) * 8, 8);
              xvs[kb] = _mm512_set1_epi64((long long)x8);
            }
            for (int nh = 0; nh < 2; ++nh) {
              __m512i a0 = acc[nh * 4 + 0], a1 = acc[nh * 4 + 1];
              __m512i a2 = acc[nh * 4 + 2], a3 = acc[nh * 4 + 3];
              for (int kp = 0; kp < 4; ++kp) {
                const uint8_t* p = p_cur; p_cur += 192;
                for (int hi = 0; hi < 2; ++hi) {
                  __m512i xv = xvs[kp * 2 + hi];
                  __m512i vb = _mm512_loadu_si512((const void*)(p + hi * 64));
                  __m512i vp = _mm512_and_si512(_mm512_permutexvar_epi8(rot1, vb), v7_64);
                  __m512i i_lo = _mm512_or_si512(_mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(vp)), 8),
                                                 _mm512_cvtepu8_epi16(_mm512_castsi512_si256(vb)));
                  __m512i i_hi = _mm512_or_si512(_mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(vp, 1)), 8),
                                                 _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(vb, 1)));
                  const uint8_t* sgn32 = p + 128 + hi * 32;
                  #define SO4_VNNI_M1_NS(IVEC, HALF, NS, ACC) do { \
                    __m128i _v0 = _mm512_extracti32x4_epi32((IVEC), (HALF) * 2); \
                    __m128i _v1 = _mm512_extracti32x4_epi32((IVEC), (HALF) * 2 + 1); \
                    uint64_t _a = (uint64_t)_mm_cvtsi128_si64(_v0), _b = (uint64_t)_mm_extract_epi64(_v0, 1); \
                    uint64_t _c = (uint64_t)_mm_cvtsi128_si64(_v1), _d = (uint64_t)_mm_extract_epi64(_v1, 1); \
                    __m128i r0 = _mm_set_epi32((int)cb[_a >> 48], (int)cb[(_a >> 32) & 0xFFFF], (int)cb[(_a >> 16) & 0xFFFF], (int)cb[_a & 0xFFFF]); \
                    __m128i r1 = _mm_set_epi32((int)cb[_b >> 48], (int)cb[(_b >> 32) & 0xFFFF], (int)cb[(_b >> 16) & 0xFFFF], (int)cb[_b & 0xFFFF]); \
                    __m128i r2 = _mm_set_epi32((int)cb[_c >> 48], (int)cb[(_c >> 32) & 0xFFFF], (int)cb[(_c >> 16) & 0xFFFF], (int)cb[_c & 0xFFFF]); \
                    __m128i r3 = _mm_set_epi32((int)cb[_d >> 48], (int)cb[(_d >> 32) & 0xFFFF], (int)cb[(_d >> 16) & 0xFFFF], (int)cb[_d & 0xFFFF]); \
                    __m512i w = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(r0), r1, 1), r2, 2), r3, 3); \
                    uint64_t m64; memcpy(&m64, sgn32 + (NS) * 8, 8); \
                    w = _mm512_mask_sub_epi8(w, (__mmask64)m64, vzero, w); \
                    ACC = _mm512_dpbusd_epi32(ACC, xv, _mm512_permutexvar_epi8(tr8x8, w)); \
                  } while(0)
                  SO4_VNNI_M1_NS(i_lo, 0, 0, a0); SO4_VNNI_M1_NS(i_lo, 1, 1, a1);
                  SO4_VNNI_M1_NS(i_hi, 0, 2, a2); SO4_VNNI_M1_NS(i_hi, 1, 3, a3);
                  #undef SO4_VNNI_M1_NS
                }
              }
              acc[nh * 4 + 0] = a0; acc[nh * 4 + 1] = a1;
              acc[nh * 4 + 2] = a2; acc[nh * 4 + 3] = a3;
            }
          }
          for (int i = 0; i < 8; ++i) {
            SO4_ALIGNED(64) int32_t a16[16] ;
            _mm512_store_si512((void*)a16, acc[i]);
            int noff = dc * 64 + i * 8;
            for (int j = 0; j < 8; ++j)
              dots[0][noff + j] = (a16[2 * j] + a16[2 * j + 1]) - 128 * wsum[n_base + noff + j];
          }
        }
      } else {
        for (int dc = 0; dc < 2; ++dc) {
          int col = cpair * 2 + dc;
          int col_np = col * n_passes + np_i;
          const uint8_t* p_cur = slab + (size_t)col_np * (size_t)k_tiles * 1536;
          __m512i acc[8][8];
          for (int m = 0; m < M; ++m)
            for (int i = 0; i < 8; ++i) acc[m][i] = _mm512_setzero_si512();

          for (int io = 0; io < k_tiles; ++io) {
            _mm_prefetch((const char*)(p_cur + 1536), _MM_HINT_T0);
            _mm_prefetch((const char*)(p_cur + 3072), _MM_HINT_T0);
            __m512i xvs[8][8];
            for (int kb = 0; kb < 8; ++kb) {
              for (int m = 0; m < M; ++m) {
                uint64_t x8; memcpy(&x8, x_u8_slab[m] + (io * 8 + kb) * 8, 8);
                xvs[kb][m] = _mm512_set1_epi64((long long)x8);
              }
            }
            for (int nh = 0; nh < 2; ++nh) {
              for (int kp = 0; kp < 4; ++kp) {
                const uint8_t* p = p_cur; p_cur += 192;
                for (int hi = 0; hi < 2; ++hi) {
                  int kb = kp * 2 + hi;
                  __m512i vb = _mm512_loadu_si512((const void*)(p + hi * 64));
                  __m512i vp = _mm512_and_si512(_mm512_permutexvar_epi8(rot1, vb), v7_64);
                  __m512i i_lo = _mm512_or_si512(_mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(vp)), 8),
                                                 _mm512_cvtepu8_epi16(_mm512_castsi512_si256(vb)));
                  __m512i i_hi = _mm512_or_si512(_mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(vp, 1)), 8),
                                                 _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(vb, 1)));
                  const uint8_t* sgn32 = p + 128 + hi * 32;
                  #define SO4_VNNI_MN_NS(IVEC, HALF, NS) do { \
                    __m128i _v0 = _mm512_extracti32x4_epi32((IVEC), (HALF) * 2); \
                    __m128i _v1 = _mm512_extracti32x4_epi32((IVEC), (HALF) * 2 + 1); \
                    uint64_t _a = (uint64_t)_mm_cvtsi128_si64(_v0), _b = (uint64_t)_mm_extract_epi64(_v0, 1); \
                    uint64_t _c = (uint64_t)_mm_cvtsi128_si64(_v1), _d = (uint64_t)_mm_extract_epi64(_v1, 1); \
                    __m128i r0 = _mm_set_epi32((int)cb[_a >> 48], (int)cb[(_a >> 32) & 0xFFFF], (int)cb[(_a >> 16) & 0xFFFF], (int)cb[_a & 0xFFFF]); \
                    __m128i r1 = _mm_set_epi32((int)cb[_b >> 48], (int)cb[(_b >> 32) & 0xFFFF], (int)cb[(_b >> 16) & 0xFFFF], (int)cb[_b & 0xFFFF]); \
                    __m128i r2 = _mm_set_epi32((int)cb[_c >> 48], (int)cb[(_c >> 32) & 0xFFFF], (int)cb[(_c >> 16) & 0xFFFF], (int)cb[_c & 0xFFFF]); \
                    __m128i r3 = _mm_set_epi32((int)cb[_d >> 48], (int)cb[(_d >> 32) & 0xFFFF], (int)cb[(_d >> 16) & 0xFFFF], (int)cb[_d & 0xFFFF]); \
                    __m512i w = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(r0), r1, 1), r2, 2), r3, 3); \
                    uint64_t m64; memcpy(&m64, sgn32 + (NS) * 8, 8); \
                    w = _mm512_mask_sub_epi8(w, (__mmask64)m64, vzero, w); \
                    __m512i wt = _mm512_permutexvar_epi8(tr8x8, w); \
                    int _idx = nh * 4 + (NS); \
                    for (int m = 0; m < M; ++m) \
                      acc[m][_idx] = _mm512_dpbusd_epi32(acc[m][_idx], xvs[kb][m], wt); \
                  } while(0)
                  SO4_VNNI_MN_NS(i_lo, 0, 0); SO4_VNNI_MN_NS(i_lo, 1, 1);
                  SO4_VNNI_MN_NS(i_hi, 0, 2); SO4_VNNI_MN_NS(i_hi, 1, 3);
                  #undef SO4_VNNI_MN_NS
                }
              }
            }
          }
          for (int m = 0; m < M; ++m) {
            for (int i = 0; i < 8; ++i) {
              SO4_ALIGNED(64) int32_t a16[16] ;
              _mm512_store_si512((void*)a16, acc[m][i]);
              int noff = dc * 64 + i * 8;
              for (int j = 0; j < 8; ++j)
                dots[m][noff + j] = (a16[2 * j] + a16[2 * j + 1]) - 128 * wsum[n_base + noff + j];
            }
          }
        }
      }

      for (int m = 0; m < M; ++m) {
        __m512 vsc = _mm512_set1_ps(sx[m] * inv32);
        __m512 v[8];
        for (int vi = 0; vi < 8; ++vi) {
          __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), vsc);
          v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512((const void*)(dots[m] + vi * 16))), vrs);
        }
        so4_fwht128_regs(v);
        SO4_ALIGNED(64) float tmp128[128] ;
        float* dst = y_out ? (y_out + (size_t)m * N + n_base) : tmp128;
        __m512 vmax = _mm512_set1_ps(-1e30f);
        for (int i = 0; i < 8; ++i) {
          __m512 yv = _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16));
          _mm512_storeu_ps(dst + i * 16, yv);
          vmax = _mm512_max_ps(vmax, yv);
        }
        if (best_val_out && n_base < vocab_limit) {
          float bmax = _mm512_reduce_max_ps(vmax);
          if (bmax > lbv[m]) {
            int lim = vocab_limit - n_base; if (lim > 128) lim = 128;
            for (int k = 0; k < lim; ++k) {
              if (dst[k] > lbv[m]) { lbv[m] = dst[k]; lbi[m] = n_base + k; }
            }
          }
        }
      }
    }
    if (best_val_out) {
      #pragma omp critical
      {
        for (int m = 0; m < M; ++m) {
          if (lbv[m] > best_val_out[m] || (lbv[m] == best_val_out[m] && lbi[m] < best_idx_out[m])) {
            best_val_out[m] = lbv[m]; best_idx_out[m] = lbi[m];
          }
        }
      }
    }
  }
}

static void so4_dec_cpu_vnni_ex(so4_engine_t* e, const so4_lin_t* lin, const float* x_in, float* y_out, int M,
                              int vocab_limit, float* best_val_out, int* best_idx_out) {
  double t0 = so4_now_s();
  int N = lin->N, K = lin->K;
  int k_tiles = K / 64;
  int kt_map[256];
  so4_build_kt_map(K, kt_map);
  float sx[8];
  SO4_ALIGNED(64) uint8_t x_u8_slab[8][SO4_MAX_K] ;
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  for (int m = 0; m < M; ++m) {
    SO4_ALIGNED(64) float xrot[SO4_MAX_K] ;
    SO4_ALIGNED(64) int8_t xq8[SO4_MAX_K] ;
    const float* xm = x_in + (size_t)m * K;
    __m512 vmax = _mm512_setzero_ps();
    for (int b = 0; b < K; b += 128) {
      __m512 v[8];
      for (int i = 0; i < 8; ++i)
        v[i] = _mm512_mul_ps(_mm512_loadu_ps(xm + b + i * 16), _mm512_loadu_ps(lin->su + b + i * 16));
      so4_fwht128_regs(v);
      for (int i = 0; i < 8; ++i) {
        _mm512_store_ps(xrot + b + i * 16, v[i]);
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
      }
    }
    float amax = _mm512_reduce_max_ps(vmax);
    sx[m] = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    __m512 vinv = _mm512_set1_ps(1.0f / sx[m]);
    for (int k = 0; k < K; k += 16) {
      __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
      _mm_storeu_si128((__m128i*)(xq8 + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
    }
    const __m512i v128 = _mm512_set1_epi8((char)128);
    for (int io = 0; io < k_tiles; ++io) {
      int kt = kt_map[io];
      __m512i vx = _mm512_load_si512((const void*)(xq8 + kt * 64));
      _mm512_store_si512((void*)(x_u8_slab[m] + io * 64), _mm512_add_epi8(vx, v128));
    }
  }
  e->t_prep_x += so4_now_s() - t0;

  double t1 = so4_now_s();
  so4_dec_cpu_vnni_range(e, lin, x_u8_slab, sx, y_out, M, 0, N / 512, vocab_limit, best_val_out, best_idx_out);
  e->t_npu += so4_now_s() - t1;
}

static inline void so4_dec_cpu_vnni(so4_engine_t* e, const so4_lin_t* lin, const float* x_in, float* y_out, int M) {
  so4_dec_cpu_vnni_ex(e, lin, x_in, y_out, M, 0, NULL, NULL);
}

static void so4_dec_linear(so4_engine_t* e, const so4_lin_t* lin, const float* x_in, float* y_out, int M) {
  // Adaptive Hybrid Dispatch (V8b_reg Contiguous Zen 5 VNNI):
  //  - All small/medium matrices (op_out, qkv, conv_in, w2 <= 6.5MB) -> 100% V8b_reg CPU for M <= 8 (0us dispatch, beats NPU even at M=8!)
  //  - Large w13 (> 6.5MB): at M == 1 with w13_cpu_m1 -> 100% V8b_reg CPU (0.15-0.49ms, ZERO NPU dispatches across all 24 layers!);
  //    at M == 2..8 (or w13_cpu_m1==0) -> Concurrent Split-N (32-core NPU + 16-core V8b_reg CPU in parallel)!
  if (e->hybrid_dec_enabled && lin->w_sum &&
      (lin->w_len <= 6500000 || (M == 1 && (e->w13_cpu_m1 || lin->dec_split_n == 0)))) {
    so4_dec_cpu_vnni(e, lin, x_in, y_out, M);
    return;
  }
  int N = lin->N, K = lin->K;
  void* lx_buf = (K == e->H) ? e->lx_dec_k1 : e->lx_dec_k2;
  size_t row_b = (K == e->H) ? e->lx_dec_k1_row_bytes : e->lx_dec_k2_row_bytes;
  int* dirty_p = (K == e->H) ? &e->dec_dirty_k1 : &e->dec_dirty_k2;
  float sx[8];

  // Concurrent Split-N Dispatch (M <= 8): 32-core NPU computes [0..dec_split_n) WHILE 16-core Zen 5 V8b_reg computes [dec_split_n..N)!
  int use_split = (e->hybrid_dec_enabled && M <= 8 && lin->dec_split_exec && lin->w_sum && lin->dec_split_n > 0 && lin->dec_split_n < N) ? 1 : 0;
  SO4_ALIGNED(64) uint8_t x_u8_slab[8][SO4_MAX_K] ;
  so4_dec_prep_x_ex(e, x_in, lin->su, M, K, lx_buf, row_b, dirty_p, sx, use_split ? x_u8_slab : NULL);

  double t1 = so4_now_s();
  int n_passes_npu = use_split ? (lin->dec_split_n / 512) : (N / 512);
  size_t y_bytes = (size_t)n_passes_npu * 32768;
  void* bufs[3] = {lx_buf, e->w_slab, e->y_dec};
  size_t offs[3] = {0, lin->w_off, 0};
  size_t lens[3] = {4 * row_b, lin->w_len, y_bytes};
  if (use_split) {
    uint64_t sig = xdna_dispatch_async(e->ctx, lin->dec_split_exec, bufs, offs, lens, 3, 0);
    e->npu_dispatches++;
    so4_dec_cpu_vnni_range(e, lin, x_u8_slab, sx, y_out, M, n_passes_npu, N / 512, 0, NULL, NULL);
    xdna_wait(e->ctx, sig);
  } else {
    xdna_dispatch(e->ctx, lin->dec_exec, bufs, offs, lens, 3);
    e->npu_dispatches++;
  }
  e->t_npu += so4_now_s() - t1;

  double t2 = so4_now_s();
  so4_inval(e->y_dec, 0, y_bytes);
  const int32_t* y_raw = (const int32_t*)so4_map_ptr(e->y_dec);
  int n_blocks128 = n_passes_npu * 4;
  const float inv32 = 1.0f / 32.0f;
  #pragma omp parallel for schedule(static) if(n_blocks128 >= 64)
  for (int b128 = 0; b128 < n_blocks128; ++b128) {
    int np_i = b128 >> 2;
    int cpair = b128 & 3;
    int n_base = b128 * 128;
    const float* rs_p = lin->rs + n_base;
    const float* sv_p = lin->sv + n_base;
    const int32_t* p_base = y_raw + (size_t)np_i * 8192;
    for (int m = 0; m < M; ++m) {
      float sc_m = sx[m] * inv32;
      __m512 v[8];
      for (int dc = 0; dc < 2; ++dc) {
        int col = cpair * 2 + dc;
        const int32_t* p0 = p_base + (size_t)(col * 2 + 0) * 512;
        const int32_t* p1 = p_base + (size_t)(col * 2 + 1) * 512;
        for (int nh = 0; nh < 2; ++nh) {
          for (int g = 0; g < 2; ++g) {
            int off0 = (nh * 4 + g * 2) * 64 + m * 8;
            int off1 = (nh * 4 + g * 2 + 1) * 64 + m * 8;
            __m256i a0 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(p0 + off0)),
                                          _mm256_loadu_si256((const __m256i*)(p1 + off0)));
            __m256i a1 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(p0 + off1)),
                                          _mm256_loadu_si256((const __m256i*)(p1 + off1)));
            __m512i a16 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
            int vi = dc * 4 + nh * 2 + g;
            __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), _mm512_set1_ps(sc_m));
            v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(a16), vrs);
          }
        }
      }
      so4_fwht128_regs(v);
      float* dst = y_out + (size_t)m * N + n_base;
      for (int i = 0; i < 8; ++i)
        _mm512_storeu_ps(dst + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16)));
    }
  }
  e->t_unpack_y += so4_now_s() - t2;
}

// Fused lm_head: unpack + RHT128(sv) + register argmax (Pure V8b_reg CPU or Concurrent Split-N NPU + V8b_reg!)
static void so4_dec_lm_head(so4_engine_t* e, const float* x_in, int M, float* logits_out, int* argmax_out) {
  const so4_lin_t* lin = &e->lm_head;
  int N = lin->N, K = lin->K, V = e->vocab_size;
  if (e->hybrid_dec_enabled && lin->w_sum && M == 1 && (e->lm_cpu_m1 || lin->dec_split_n == 0)) {
    float bv[8]; int bi[8];
    so4_dec_cpu_vnni_ex(e, lin, x_in, logits_out, M, V, argmax_out ? bv : NULL, argmax_out ? bi : NULL);
    if (argmax_out) { for (int m = 0; m < M; ++m) argmax_out[m] = bi[m]; }
    return;
  }
  void* lx_buf = e->lx_dec_k1;
  size_t row_b = e->lx_dec_k1_row_bytes;
  float sx[8];
  int use_split = (e->hybrid_dec_enabled && M <= 8 && lin->dec_split_exec && lin->w_sum && lin->dec_split_n > 0 && lin->dec_split_n < N) ? 1 : 0;
  SO4_ALIGNED(64) uint8_t x_u8_slab[8][SO4_MAX_K] ;
  so4_dec_prep_x_ex(e, x_in, lin->su, M, K, lx_buf, row_b, &e->dec_dirty_k1, sx, use_split ? x_u8_slab : NULL);

  float best_val[8];
  int   best_idx[8];
  for (int m = 0; m < M; ++m) { best_val[m] = -1e30f; best_idx[m] = 0; }

  double t1 = so4_now_s();
  int n_passes_npu = use_split ? (lin->dec_split_n / 512) : (N / 512);
  size_t y_bytes = (size_t)n_passes_npu * 32768;
  void* bufs[3] = {lx_buf, e->w_slab, e->y_dec};
  size_t offs[3] = {0, lin->w_off, 0};
  size_t lens[3] = {4 * row_b, lin->w_len, y_bytes};
  if (use_split) {
    uint64_t sig = xdna_dispatch_async(e->ctx, lin->dec_split_exec, bufs, offs, lens, 3, 0);
    e->npu_dispatches++;
    so4_dec_cpu_vnni_range(e, lin, x_u8_slab, sx, logits_out, M, n_passes_npu, N / 512,
                           V, argmax_out ? best_val : NULL, argmax_out ? best_idx : NULL);
    xdna_wait(e->ctx, sig);
  } else {
    xdna_dispatch(e->ctx, lin->dec_exec, bufs, offs, lens, 3);
    e->npu_dispatches++;
  }
  e->t_npu += so4_now_s() - t1;

  double t2 = so4_now_s();
  so4_inval(e->y_dec, 0, y_bytes);
  const int32_t* y_raw = (const int32_t*)so4_map_ptr(e->y_dec);
  int n_blocks128 = n_passes_npu * 4;
  const float inv32 = 1.0f / 32.0f;

  #pragma omp parallel
  {
    float lbv[8];
    int   lbi[8];
    for (int m = 0; m < M; ++m) { lbv[m] = -1e30f; lbi[m] = 0; }

    #pragma omp for schedule(static) nowait
    for (int b128 = 0; b128 < n_blocks128; ++b128) {
      int np_i = b128 >> 2;
      int cpair = b128 & 3;
      int n_base = b128 * 128;
      const float* rs_p = lin->rs + n_base;
      const float* sv_p = lin->sv + n_base;
      const int32_t* p_base = y_raw + (size_t)np_i * 8192;
      for (int m = 0; m < M; ++m) {
        float sc_m = sx[m] * inv32;
        __m512 v[8];
        for (int dc = 0; dc < 2; ++dc) {
          int col = cpair * 2 + dc;
          const int32_t* p0 = p_base + (size_t)(col * 2 + 0) * 512;
          const int32_t* p1 = p_base + (size_t)(col * 2 + 1) * 512;
          for (int nh = 0; nh < 2; ++nh) {
            for (int g = 0; g < 2; ++g) {
              int off0 = (nh * 4 + g * 2) * 64 + m * 8;
              int off1 = (nh * 4 + g * 2 + 1) * 64 + m * 8;
              __m256i a0 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(p0 + off0)),
                                            _mm256_loadu_si256((const __m256i*)(p1 + off0)));
              __m256i a1 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(p0 + off1)),
                                            _mm256_loadu_si256((const __m256i*)(p1 + off1)));
              __m512i a16 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
              int vi = dc * 4 + nh * 2 + g;
              __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), _mm512_set1_ps(sc_m));
              v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(a16), vrs);
            }
          }
        }
        so4_fwht128_regs(v);
        SO4_ALIGNED(64) float tmp128[128] ;
        float* dst = logits_out ? (logits_out + (size_t)m * N + n_base) : tmp128;
        __m512 vmax = _mm512_set1_ps(-1e30f);
        for (int i = 0; i < 8; ++i) {
          __m512 yv = _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16));
          _mm512_storeu_ps(dst + i * 16, yv);
          vmax = _mm512_max_ps(vmax, yv);
        }
        if (argmax_out && n_base < V) {
          float bmax = _mm512_reduce_max_ps(vmax);
          if (bmax > lbv[m]) {
            int lim = V - n_base; if (lim > 128) lim = 128;
            for (int k = 0; k < lim; ++k) {
              if (dst[k] > lbv[m]) { lbv[m] = dst[k]; lbi[m] = n_base + k; }
            }
          }
        }
      }
    }
    if (argmax_out) {
      #pragma omp critical
      {
        for (int m = 0; m < M; ++m) {
          if (lbv[m] > best_val[m] || (lbv[m] == best_val[m] && lbi[m] < best_idx[m])) {
            best_val[m] = lbv[m]; best_idx[m] = lbi[m];
          }
        }
      }
    }
  }
  if (argmax_out) {
    for (int m = 0; m < M; ++m) argmax_out[m] = best_idx[m];
  }
  e->t_unpack_y += so4_now_s() - t2;
}

// ---------- Core SO4-3.00 Prefill Helpers (v2: 16-Core collapse(2) + Zero-buf_I Mega-Fusion!) ----------
static inline void so4_build_kt_map(int K, int* kt_map) {
  int k_tiles = K / 64;
  int q = k_tiles / 4;
  int burst_kt = (q % 8 == 0) ? 8 : ((q % 6 == 0) ? 6 : ((q % 4 == 0) ? 4 : 2));
  int n_bursts = q / burst_kt;
  int idx = 0;
  for (int bg = 0; bg < n_bursts; ++bg)
    for (int r = 0; r < 4; ++r)
      for (int bkt = 0; bkt < burst_kt; ++bkt)
        kt_map[idx++] = r * q + bg * burst_kt + bkt;
}

static void so4_pf_prep_x_slot_ex(so4_engine_t* e, const float* x_in, const float* norm_w, const float* su,
                                  const float* gate_proj, float* gate_dst,
                                  int M, int K, int use_512, int use_i8, int x_slot, int need_u8, float* sx_out) {
  double t0 = so4_now_s();
  size_t lut_off = use_i8 ? 0 : (size_t)SO4_LUT_BYTES;
  void* lx_buf = use_i8  ? ((K == e->H) ? e->x_i8_k1[x_slot] : e->x_i8_k2[x_slot])
               : use_512 ? ((K == e->H) ? e->lx_pf512_k1 : e->lx_pf512_k2)
                         : ((K == e->H) ? e->lx_pf256_k1 : e->lx_pf256_k2);
  size_t row_b = use_i8  ? ((K == e->H) ? e->x_i8_k1_row_bytes : e->x_i8_k2_row_bytes)
               : use_512 ? ((K == e->H) ? e->lx_pf512_k1_row_bytes : e->lx_pf512_k2_row_bytes)
                         : ((K == e->H) ? e->lx_pf256_k1_row_bytes : e->lx_pf256_k2_row_bytes);
  uint8_t* lx_ptr = (uint8_t*)so4_map_ptr(lx_buf);
  int use_nt = (use_i8 && (((uintptr_t)lx_ptr & 63u) == 0)) ? 1 : 0; // NT stream (0 RFO) + 16-core clflushopt = 1.000000 (0.00e+00)!
  int m_per_row = (use_512 || use_i8) ? 128 : 64;
  int m_blks = m_per_row / 8;
  int k_tiles = K / 64;
  int kt_map[256];
  so4_build_kt_map(K, kt_map);

  size_t rec_bytes = (size_t)m_per_row * 64;
  int use_k128 = (use_i8 && e->has_i8_128 && e->use_i8_128) ? 1 : 0;
  int active_rows = (M + m_per_row - 1) / m_per_row;
  if (active_rows > 4) active_rows = 4;
  int nH = e->n_heads;

  // 16-Core collapse(2) over (r, mb): 64 blocks + Optional L1D-hot Fused gate_proj + Non-Temporal _mm512_stream_si512!
  #pragma omp parallel
  {
    #pragma omp for collapse(2) schedule(dynamic, 1) nowait
    for (int r = 0; r < active_rows; ++r) {
      for (int mb = 0; mb < m_blks; ++mb) {
        int8_t* row_dst = (int8_t*)(lx_ptr + (size_t)r * row_b + lut_off);
        int tm0 = r * m_per_row + mb * 8;
        if (tm0 >= M) {
          __m512i vz = _mm512_setzero_si512();
          if (use_k128) {
            size_t mb_off = (size_t)(mb >> 1) * 2048 + (size_t)(mb & 1) * 64;
            for (int io = 0; io < k_tiles; ++io) {
              int8_t* d = row_dst + (size_t)(io >> 1) * 16384 + mb_off + (size_t)((io & 1) << 3) * 128;
              if (use_nt) { for (int kb = 0; kb < 8; ++kb) _mm512_stream_si512((__m512i*)(d + kb * 128), vz); }
              else        { for (int kb = 0; kb < 8; ++kb) _mm512_storeu_si512((void*)(d + kb * 128), vz); }
            }
          } else if (use_nt) {
            for (int io = 0; io < k_tiles; ++io) {
              int8_t* d = row_dst + (size_t)io * rec_bytes + (size_t)mb * 512;
              for (int kb = 0; kb < 8; ++kb) _mm512_stream_si512((__m512i*)(d + kb * 64), vz);
            }
          } else {
            for (int io = 0; io < k_tiles; ++io)
              memset(row_dst + (size_t)io * rec_bytes + (size_t)mb * 512, 0, 512);
          }
          continue;
        }
        int cnt = M - tm0; if (cnt > 8) cnt = 8;
        SO4_ALIGNED(64) int8_t xq8[8][SO4_MAX_K] ;
        for (int dm = 0; dm < cnt; ++dm) {
          int m = tm0 + dm;
          SO4_ALIGNED(64) float tmp[SO4_MAX_K] ;
          const float* src = x_in + (size_t)m * K;
          if (norm_w) {
            so4_rmsnorm_row(src, norm_w, tmp, K, e->eps);
            src = tmp;
          }
          if (gate_proj && gate_dst) {
            SO4_ALIGNED(64) float g_raw[64] ;
            for (int h = 0; h < nH; ++h) {
              const float* gw = gate_proj + (size_t)h * K;
              __m512 ga0 = _mm512_setzero_ps(), ga1 = _mm512_setzero_ps();
              for (int i = 0; i < K; i += 32) {
                ga0 = _mm512_fmadd_ps(_mm512_loadu_ps(src + i),      _mm512_loadu_ps(gw + i),      ga0);
                ga1 = _mm512_fmadd_ps(_mm512_loadu_ps(src + i + 16), _mm512_loadu_ps(gw + i + 16), ga1);
              }
              g_raw[h] = _mm512_reduce_add_ps(_mm512_add_ps(ga0, ga1));
            }
            float* gd = gate_dst + (size_t)m * nH;
            int h = 0;
            for (; h + 16 <= nH; h += 16) {
              __m512 vg = _mm512_load_ps(g_raw + h);
              __m512 ex = so4_fast_exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), vg));
              __m512 denom = _mm512_add_ps(_mm512_set1_ps(1.0f), ex);
              __m512 rc = _mm512_rcp14_ps(denom);
              rc = _mm512_mul_ps(rc, _mm512_fnmadd_ps(denom, rc, _mm512_set1_ps(2.0f)));
              _mm512_storeu_ps(gd + h, rc);
            }
            for (; h < nH; ++h) gd[h] = 1.0f / (1.0f + expf(-g_raw[h]));
          }
          SO4_ALIGNED(64) float xrot[SO4_MAX_K] ;
          __m512 vmax = _mm512_setzero_ps();
          const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
          for (int b = 0; b < K; b += 128) {
            __m512 v[8];
            for (int i = 0; i < 8; ++i)
              v[i] = _mm512_mul_ps(_mm512_loadu_ps(src + b + i*16), _mm512_loadu_ps(su + b + i*16));
            so4_fwht128_unscaled_regs(v);
            for (int i = 0; i < 8; ++i) {
              _mm512_store_ps(xrot + b + i*16, v[i]);
              vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
            }
          }
          float amax = _mm512_reduce_max_ps(vmax);
          float sx_u = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
          sx_out[m] = sx_u * 0.08838834764831845f;
          __m512 vinv = _mm512_set1_ps(1.0f / sx_u);
          __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
          for (int k = 0; k < K; k += 16) {
            __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
            _mm_storeu_si128((__m128i*)(xq8[dm] + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
          }
        }
        for (int dm = cnt; dm < 8; ++dm) memset(xq8[dm], 0, (size_t)K);
        int fill_u8 = (need_u8 && use_i8 && K == e->H && e->has_i8_128 && e->use_i8_128) ? 1 : 0;
        const __m512i v128_u8 = _mm512_set1_epi8((char)128);
        for (int io = 0; io < k_tiles; ++io) {
          int kt = kt_map[io];
          if (fill_u8) {
            for (int dm = 0; dm < cnt; ++dm) {
              __m512i vx = _mm512_load_si512((const void*)(xq8[dm] + kt * 64));
              _mm512_store_si512((void*)(e->x_u8_pf[x_slot] + (size_t)(tm0 + dm) * K + (size_t)io * 64),
                                 _mm512_add_epi8(vx, v128_u8));
            }
          }
          int8_t* dst_mb = use_k128
              ? (row_dst + (size_t)(io >> 1) * 16384 + (size_t)(mb >> 1) * 2048 + (size_t)((io & 1) << 3) * 128 + (size_t)(mb & 1) * 64)
              : (row_dst + (size_t)io * rec_bytes + (size_t)mb * 512);
          size_t kb_str = use_k128 ? 128 : 64;
          if (use_nt || use_k128) {
            __m512i r[8];
            for (int dm = 0; dm < 8; ++dm) r[dm] = _mm512_load_si512((const void*)(xq8[dm] + kt * 64));
            __m512i t0 = _mm512_unpacklo_epi64(r[0], r[1]), t1 = _mm512_unpackhi_epi64(r[0], r[1]);
            __m512i t2 = _mm512_unpacklo_epi64(r[2], r[3]), t3 = _mm512_unpackhi_epi64(r[2], r[3]);
            __m512i t4 = _mm512_unpacklo_epi64(r[4], r[5]), t5 = _mm512_unpackhi_epi64(r[4], r[5]);
            __m512i t6 = _mm512_unpacklo_epi64(r[6], r[7]), t7 = _mm512_unpackhi_epi64(r[6], r[7]);
            __m512i u0 = _mm512_shuffle_i64x2(t0, t2, 0x88), u1 = _mm512_shuffle_i64x2(t1, t3, 0x88);
            __m512i u2 = _mm512_shuffle_i64x2(t0, t2, 0xDD), u3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);
            __m512i u4 = _mm512_shuffle_i64x2(t4, t6, 0x88), u5 = _mm512_shuffle_i64x2(t5, t7, 0x88);
            __m512i u6 = _mm512_shuffle_i64x2(t4, t6, 0xDD), u7 = _mm512_shuffle_i64x2(t5, t7, 0xDD);
            __m512i pk[8] = {
              _mm512_shuffle_i64x2(u0, u4, 0x88), _mm512_shuffle_i64x2(u1, u5, 0x88),
              _mm512_shuffle_i64x2(u2, u6, 0x88), _mm512_shuffle_i64x2(u3, u7, 0x88),
              _mm512_shuffle_i64x2(u0, u4, 0xDD), _mm512_shuffle_i64x2(u1, u5, 0xDD),
              _mm512_shuffle_i64x2(u2, u6, 0xDD), _mm512_shuffle_i64x2(u3, u7, 0xDD),
            };
            if (use_nt) { for (int kb = 0; kb < 8; ++kb) _mm512_stream_si512((__m512i*)(dst_mb + (size_t)kb * kb_str), pk[kb]); }
            else        { for (int kb = 0; kb < 8; ++kb) _mm512_storeu_si512((void*)(dst_mb + (size_t)kb * kb_str), pk[kb]); }
          } else {
            for (int kb = 0; kb < 8; ++kb) {
              int k0 = kt * 64 + kb * 8;
              int8_t* td = dst_mb + kb * 64;
              for (int dm = 0; dm < 8; ++dm) {
                uint64_t v8; memcpy(&v8, xq8[dm] + k0, 8); memcpy(td + dm * 8, &v8, 8);
              }
            }
          }
        }
      }
    }
    if (use_nt) _mm_sfence();
    if (lut_off == 0) {
      #pragma omp barrier
      size_t total_lines = ((size_t)active_rows * row_b) >> 6;
      #pragma omp for schedule(static) nowait
      for (size_t i = 0; i < total_lines; ++i)
        _mm_clflushopt((void*)(lx_ptr + (i << 6)));
      _mm_sfence();
    }
  }
  if (lut_off != 0) {
    for (int r = 0; r < active_rows; ++r)
      so4_flush(lx_buf, (size_t)r * row_b + lut_off, (size_t)k_tiles * rec_bytes);
  }
  e->t_prep_x += so4_now_s() - t0;
}

static inline void so4_pf_prep_x_slot(so4_engine_t* e, const float* x_in, const float* norm_w, const float* su,
                                      int M, int K, int use_512, int use_i8, int x_slot, int need_u8, float* sx_out) {
  so4_pf_prep_x_slot_ex(e, x_in, norm_w, su, NULL, NULL, M, K, use_512, use_i8, x_slot, need_u8, sx_out);
}

static inline void so4_pf_prep_x(so4_engine_t* e, const float* x_in, const float* norm_w, const float* su,
                                 int M, int K, int use_512, int use_i8, int need_u8, float* sx_out) {
  so4_pf_prep_x_slot(e, x_in, norm_w, su, M, K, use_512, use_i8, 0, need_u8, sx_out);
}

#if defined(_MSC_VER)
static inline int32_t so4_ld32u(const void* p) { int32_t v; memcpy(&v, p, 4); return v; }

// 4x-Unrolled k4 Zen 5 6x4 Register-Tiled AVX-512 VNNI Microkernel (0 ZMM spills, 4x less loop overhead!)
static inline void so4_z5_vnni_6x4_u4(const uint8_t* x0, const uint8_t* x1, const uint8_t* x2,
                                      const uint8_t* x3, const uint8_t* x4, const uint8_t* x5,
                                      const int8_t* wp, const int32_t* wsum_p,
                                      int32_t* y0, size_t y_stride, int k4_tot) {
  __m512i acc[6][4];
  for (int r = 0; r < 6; ++r)
    for (int j = 0; j < 4; ++j)
      acc[r][j] = _mm512_setzero_si512();

  const uint8_t* xr[6] = { x0, x1, x2, x3, x4, x5 };
  const int8_t* w = wp;
  size_t kc = (size_t)(k4_tot >> 2);
  while (kc--) {
    for (int step = 0; step < 4; ++step) {
      const int8_t* wb = w + step * 256;
      __m512i xb0 = _mm512_set1_epi32(so4_ld32u(xr[0] + step * 4));
      __m512i xb1 = _mm512_set1_epi32(so4_ld32u(xr[1] + step * 4));
      __m512i xb2 = _mm512_set1_epi32(so4_ld32u(xr[2] + step * 4));
      __m512i xb3 = _mm512_set1_epi32(so4_ld32u(xr[3] + step * 4));
      __m512i xb4 = _mm512_set1_epi32(so4_ld32u(xr[4] + step * 4));
      __m512i xb5 = _mm512_set1_epi32(so4_ld32u(xr[5] + step * 4));
      for (int j = 0; j < 4; ++j) {
        __m512i wj = _mm512_load_si512((const void*)(wb + j * 64));
        acc[0][j] = _mm512_dpbusd_epi32(acc[0][j], xb0, wj);
        acc[1][j] = _mm512_dpbusd_epi32(acc[1][j], xb1, wj);
        acc[2][j] = _mm512_dpbusd_epi32(acc[2][j], xb2, wj);
        acc[3][j] = _mm512_dpbusd_epi32(acc[3][j], xb3, wj);
        acc[4][j] = _mm512_dpbusd_epi32(acc[4][j], xb4, wj);
        acc[5][j] = _mm512_dpbusd_epi32(acc[5][j], xb5, wj);
      }
    }
    w += 1024;
    for (int r = 0; r < 6; ++r) xr[r] += 16;
  }

  int32_t* y = y0;
  for (int r = 0; r < 6; ++r) {
    for (int j = 0; j < 4; ++j) {
      __m512i ws = _mm512_slli_epi32(_mm512_load_si512((const void*)(wsum_p + j * 16)), 7);
      _mm512_storeu_si512((void*)(y + j * 16), _mm512_sub_epi32(acc[r][j], ws));
    }
    y = (int32_t*)((const unsigned char*)y + y_stride);
  }
}
#else
// 4x-Unrolled k4 Zen 5 6x4 Register-Tiled AVX-512 VNNI Microkernel (0 ZMM spills, 4x less loop overhead!)
static inline void so4_z5_vnni_6x4_u4(const uint8_t* x0, const uint8_t* x1, const uint8_t* x2,
                                      const uint8_t* x3, const uint8_t* x4, const uint8_t* x5,
                                      const int8_t* wp, const int32_t* wsum_p,
                                      int32_t* y0, size_t y_stride, int k4_tot) {
  size_t k16_cnt = (size_t)(k4_tot >> 2);
  __asm__ __volatile__ (
    "vpxord %%zmm8,  %%zmm8,  %%zmm8\n\t"  "vpxord %%zmm9,  %%zmm9,  %%zmm9\n\t"
    "vpxord %%zmm10, %%zmm10, %%zmm10\n\t" "vpxord %%zmm11, %%zmm11, %%zmm11\n\t"
    "vpxord %%zmm12, %%zmm12, %%zmm12\n\t" "vpxord %%zmm13, %%zmm13, %%zmm13\n\t"
    "vpxord %%zmm14, %%zmm14, %%zmm14\n\t" "vpxord %%zmm15, %%zmm15, %%zmm15\n\t"
    "vpxord %%zmm16, %%zmm16, %%zmm16\n\t" "vpxord %%zmm17, %%zmm17, %%zmm17\n\t"
    "vpxord %%zmm18, %%zmm18, %%zmm18\n\t" "vpxord %%zmm19, %%zmm19, %%zmm19\n\t"
    "vpxord %%zmm20, %%zmm20, %%zmm20\n\t" "vpxord %%zmm21, %%zmm21, %%zmm21\n\t"
    "vpxord %%zmm22, %%zmm22, %%zmm22\n\t" "vpxord %%zmm23, %%zmm23, %%zmm23\n\t"
    "vpxord %%zmm24, %%zmm24, %%zmm24\n\t" "vpxord %%zmm25, %%zmm25, %%zmm25\n\t"
    "vpxord %%zmm26, %%zmm26, %%zmm26\n\t" "vpxord %%zmm27, %%zmm27, %%zmm27\n\t"
    "vpxord %%zmm28, %%zmm28, %%zmm28\n\t" "vpxord %%zmm29, %%zmm29, %%zmm29\n\t"
    "vpxord %%zmm30, %%zmm30, %%zmm30\n\t" "vpxord %%zmm31, %%zmm31, %%zmm31\n\t"
    ".p2align 5\n\t"
    "1:\n\t"
    // k+0
    "vmovdqa64    0(%[wp]), %%zmm4\n\t" "vmovdqa64   64(%[wp]), %%zmm5\n\t"
    "vmovdqa64  128(%[wp]), %%zmm6\n\t" "vmovdqa64  192(%[wp]), %%zmm7\n\t"
    "vpbroadcastd  0(%[x0]), %%zmm0\n\t" "vpbroadcastd  0(%[x1]), %%zmm1\n\t" "vpbroadcastd  0(%[x2]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm8\n\t"  "vpdpbusd %%zmm5, %%zmm0, %%zmm9\n\t"  "vpdpbusd %%zmm6, %%zmm0, %%zmm10\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm11\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm12\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm13\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm14\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm15\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm16\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm17\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm18\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm19\n\t"
    "vpbroadcastd  0(%[x3]), %%zmm0\n\t" "vpbroadcastd  0(%[x4]), %%zmm1\n\t" "vpbroadcastd  0(%[x5]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm20\n\t" "vpdpbusd %%zmm5, %%zmm0, %%zmm21\n\t" "vpdpbusd %%zmm6, %%zmm0, %%zmm22\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm23\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm24\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm25\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm26\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm27\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm28\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm29\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm30\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm31\n\t"
    // k+1
    "vmovdqa64  256(%[wp]), %%zmm4\n\t" "vmovdqa64  320(%[wp]), %%zmm5\n\t"
    "vmovdqa64  384(%[wp]), %%zmm6\n\t" "vmovdqa64  448(%[wp]), %%zmm7\n\t"
    "vpbroadcastd  4(%[x0]), %%zmm0\n\t" "vpbroadcastd  4(%[x1]), %%zmm1\n\t" "vpbroadcastd  4(%[x2]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm8\n\t"  "vpdpbusd %%zmm5, %%zmm0, %%zmm9\n\t"  "vpdpbusd %%zmm6, %%zmm0, %%zmm10\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm11\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm12\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm13\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm14\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm15\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm16\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm17\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm18\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm19\n\t"
    "vpbroadcastd  4(%[x3]), %%zmm0\n\t" "vpbroadcastd  4(%[x4]), %%zmm1\n\t" "vpbroadcastd  4(%[x5]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm20\n\t" "vpdpbusd %%zmm5, %%zmm0, %%zmm21\n\t" "vpdpbusd %%zmm6, %%zmm0, %%zmm22\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm23\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm24\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm25\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm26\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm27\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm28\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm29\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm30\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm31\n\t"
    // k+2
    "vmovdqa64  512(%[wp]), %%zmm4\n\t" "vmovdqa64  576(%[wp]), %%zmm5\n\t"
    "vmovdqa64  640(%[wp]), %%zmm6\n\t" "vmovdqa64  704(%[wp]), %%zmm7\n\t"
    "vpbroadcastd  8(%[x0]), %%zmm0\n\t" "vpbroadcastd  8(%[x1]), %%zmm1\n\t" "vpbroadcastd  8(%[x2]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm8\n\t"  "vpdpbusd %%zmm5, %%zmm0, %%zmm9\n\t"  "vpdpbusd %%zmm6, %%zmm0, %%zmm10\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm11\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm12\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm13\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm14\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm15\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm16\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm17\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm18\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm19\n\t"
    "vpbroadcastd  8(%[x3]), %%zmm0\n\t" "vpbroadcastd  8(%[x4]), %%zmm1\n\t" "vpbroadcastd  8(%[x5]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm20\n\t" "vpdpbusd %%zmm5, %%zmm0, %%zmm21\n\t" "vpdpbusd %%zmm6, %%zmm0, %%zmm22\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm23\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm24\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm25\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm26\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm27\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm28\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm29\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm30\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm31\n\t"
    // k+3
    "vmovdqa64  768(%[wp]), %%zmm4\n\t" "vmovdqa64  832(%[wp]), %%zmm5\n\t"
    "vmovdqa64  896(%[wp]), %%zmm6\n\t" "vmovdqa64  960(%[wp]), %%zmm7\n\t"
    "vpbroadcastd 12(%[x0]), %%zmm0\n\t" "vpbroadcastd 12(%[x1]), %%zmm1\n\t" "vpbroadcastd 12(%[x2]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm8\n\t"  "vpdpbusd %%zmm5, %%zmm0, %%zmm9\n\t"  "vpdpbusd %%zmm6, %%zmm0, %%zmm10\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm11\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm12\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm13\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm14\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm15\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm16\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm17\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm18\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm19\n\t"
    "vpbroadcastd 12(%[x3]), %%zmm0\n\t" "vpbroadcastd 12(%[x4]), %%zmm1\n\t" "vpbroadcastd 12(%[x5]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm20\n\t" "vpdpbusd %%zmm5, %%zmm0, %%zmm21\n\t" "vpdpbusd %%zmm6, %%zmm0, %%zmm22\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm23\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm24\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm25\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm26\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm27\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm28\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm29\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm30\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm31\n\t"
    "add $1024, %[wp]\n\t"
    "add $16, %[x0]\n\t" "add $16, %[x1]\n\t" "add $16, %[x2]\n\t"
    "add $16, %[x3]\n\t" "add $16, %[x4]\n\t" "add $16, %[x5]\n\t"
    "dec %[kc]\n\t"
    "jnz 1b\n\t"
    "vpslld $7,   0(%[ws]), %%zmm4\n\t" "vpslld $7,  64(%[ws]), %%zmm5\n\t"
    "vpslld $7, 128(%[ws]), %%zmm6\n\t" "vpslld $7, 192(%[ws]), %%zmm7\n\t"
    "vpsubd %%zmm4, %%zmm8,  %%zmm8\n\t"  "vmovdqu32 %%zmm8,    0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm9,  %%zmm9\n\t"  "vmovdqu32 %%zmm9,   64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm10, %%zmm10\n\t" "vmovdqu32 %%zmm10, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm11, %%zmm11\n\t" "vmovdqu32 %%zmm11, 192(%[y])\n\t"
    "add %[ys], %[y]\n\t"
    "vpsubd %%zmm4, %%zmm12, %%zmm12\n\t" "vmovdqu32 %%zmm12,   0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm13, %%zmm13\n\t" "vmovdqu32 %%zmm13,  64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm14, %%zmm14\n\t" "vmovdqu32 %%zmm14, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm15, %%zmm15\n\t" "vmovdqu32 %%zmm15, 192(%[y])\n\t"
    "add %[ys], %[y]\n\t"
    "vpsubd %%zmm4, %%zmm16, %%zmm16\n\t" "vmovdqu32 %%zmm16,   0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm17, %%zmm17\n\t" "vmovdqu32 %%zmm17,  64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm18, %%zmm18\n\t" "vmovdqu32 %%zmm18, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm19, %%zmm19\n\t" "vmovdqu32 %%zmm19, 192(%[y])\n\t"
    "add %[ys], %[y]\n\t"
    "vpsubd %%zmm4, %%zmm20, %%zmm20\n\t" "vmovdqu32 %%zmm20,   0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm21, %%zmm21\n\t" "vmovdqu32 %%zmm21,  64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm22, %%zmm22\n\t" "vmovdqu32 %%zmm22, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm23, %%zmm23\n\t" "vmovdqu32 %%zmm23, 192(%[y])\n\t"
    "add %[ys], %[y]\n\t"
    "vpsubd %%zmm4, %%zmm24, %%zmm24\n\t" "vmovdqu32 %%zmm24,   0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm25, %%zmm25\n\t" "vmovdqu32 %%zmm25,  64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm26, %%zmm26\n\t" "vmovdqu32 %%zmm26, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm27, %%zmm27\n\t" "vmovdqu32 %%zmm27, 192(%[y])\n\t"
    "add %[ys], %[y]\n\t"
    "vpsubd %%zmm4, %%zmm28, %%zmm28\n\t" "vmovdqu32 %%zmm28,   0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm29, %%zmm29\n\t" "vmovdqu32 %%zmm29,  64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm30, %%zmm30\n\t" "vmovdqu32 %%zmm30, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm31, %%zmm31\n\t" "vmovdqu32 %%zmm31, 192(%[y])\n\t"
    : [wp]"+r"(wp), [x0]"+r"(x0), [x1]"+r"(x1), [x2]"+r"(x2),
      [x3]"+r"(x3), [x4]"+r"(x4), [x5]"+r"(x5), [kc]"+r"(k16_cnt), [y]"+r"(y0)
    : [ws]"r"(wsum_p), [ys]"r"(y_stride)
    : "zmm0","zmm1","zmm2","zmm4","zmm5","zmm6","zmm7",
      "zmm8","zmm9","zmm10","zmm11","zmm12","zmm13","zmm14","zmm15",
      "zmm16","zmm17","zmm18","zmm19","zmm20","zmm21","zmm22","zmm23",
      "zmm24","zmm25","zmm26","zmm27","zmm28","zmm29","zmm30","zmm31",
      "cc","memory"
  );
}
#endif

// 16+ TOP/s Zen 5 6x4 Register-Tiled AVX-512 VNNI GEMM (4x-unrolled inline ASM -> GUARANTEED 0 ZMM SPILLS!)
// Computes EXACT int32 Y[M, N_cpu] = X_u8 @ W_vnni64^T - 128 * w_sum!
static void so4_pf_z5_vnni_6x4_raw(so4_engine_t* e,
                                   const uint8_t* __restrict__ X,
                                   const int8_t*  __restrict__ W,
                                   const int32_t* __restrict__ wsum,
                                   int32_t*       __restrict__ Y,
                                   int M, int N_cpu, int K) {
  if (N_cpu <= 0 || !wsum) return;
  double t0 = so4_now_s();
  int nb64 = N_cpu / 64;
  int k4_tot = K / 4;
  size_t y_stride = (size_t)N_cpu * sizeof(int32_t);
  int m_step = (M > 258) ? 258 : M;
  int n_mt = (M + m_step - 1) / m_step;

  #pragma omp parallel for collapse(2) schedule(dynamic, 1)
  for (int n64 = 0; n64 < nb64; ++n64) {
    for (int mt = 0; mt < n_mt; ++mt) {
      int m0 = mt * m_step;
      int m_end = m0 + m_step;
      if (m_end > M) m_end = M;
      const int8_t* Wbase = W + (size_t)n64 * (size_t)k4_tot * 256;
      const int32_t* wsum_p = wsum + n64 * 64;
      for (; m0 + 6 <= m_end; m0 += 6) {
        so4_z5_vnni_6x4_u4(
            X + (size_t)(m0 + 0) * K, X + (size_t)(m0 + 1) * K, X + (size_t)(m0 + 2) * K,
            X + (size_t)(m0 + 3) * K, X + (size_t)(m0 + 4) * K, X + (size_t)(m0 + 5) * K,
            Wbase, wsum_p, Y + (size_t)m0 * N_cpu + n64 * 64, y_stride, k4_tot);
      }
      if (m0 < m_end) {
        __m512i ws0 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum_p +  0)), 7);
        __m512i ws1 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum_p + 16)), 7);
        __m512i ws2 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum_p + 32)), 7);
        __m512i ws3 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum_p + 48)), 7);
        for (; m0 < m_end; ++m0) {
          __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512(), a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
          const int32_t* xp = (const int32_t*)(X + (size_t)m0 * K);
          const int8_t* wp = Wbase;
          for (int k = 0; k < k4_tot; ++k, wp += 256) {
            __m512i vx = _mm512_set1_epi32(xp[k]);
            a0 = _mm512_dpbusd_epi32(a0, vx, _mm512_load_si512((const void*)(wp +   0)));
            a1 = _mm512_dpbusd_epi32(a1, vx, _mm512_load_si512((const void*)(wp +  64)));
            a2 = _mm512_dpbusd_epi32(a2, vx, _mm512_load_si512((const void*)(wp + 128)));
            a3 = _mm512_dpbusd_epi32(a3, vx, _mm512_load_si512((const void*)(wp + 192)));
          }
          int32_t* dst = Y + (size_t)m0 * N_cpu + n64 * 64;
          _mm512_storeu_si512((void*)(dst +  0), _mm512_sub_epi32(a0, ws0));
          _mm512_storeu_si512((void*)(dst + 16), _mm512_sub_epi32(a1, ws1));
          _mm512_storeu_si512((void*)(dst + 32), _mm512_sub_epi32(a2, ws2));
          _mm512_storeu_si512((void*)(dst + 48), _mm512_sub_epi32(a3, ws3));
        }
      }
    }
  }
  e->t_z5_gemm += so4_now_s() - t0;
}

static inline void so4_pf_z5_vnni_6x4(so4_engine_t* e, const so4_lin_t* lin,
                                      int x_slot, int w_slot, int y_slot, int M) {
  int N_npu = lin->pf_split_n;
  int N_cpu = lin->N - N_npu;
  if (N_cpu <= 0 || !lin->w_sum) return;
  so4_pf_z5_vnni_6x4_raw(e, e->x_u8_pf[x_slot], e->w_vnni_cpu[w_slot],
                         lin->w_sum + N_npu, e->y_cpu_slot[y_slot], M, N_cpu, lin->K);
}

// 16-Core Parallel SO4 -> L3-Hot W_vnni64 Dequantizer (~0.08 ms for 2048x2048 op_out!)
static void so4_deq_full_vnni_omp(so4_engine_t* e, const so4_lin_t* lin, int8_t* __restrict__ w_vnni_dst) {
  SO4_ALIGNED(64) static const int8_t tr_vnni8x8_arr[64]  = {
     0, 8,16,24,  1, 9,17,25,  2,10,18,26,  3,11,19,27,
     4,12,20,28,  5,13,21,29,  6,14,22,30,  7,15,23,31,
    32,40,48,56, 33,41,49,57, 34,42,50,58, 35,43,51,59,
    36,44,52,60, 37,45,53,61, 38,46,54,62, 39,47,55,63
  };
  const uint8_t* so4_src = (const uint8_t*)so4_map_ptr(e->w_slab) + lin->w_off;
  const uint32_t* cb_u32 = e->cb_u32;
  int n_passes_512 = lin->N / 512;
  int k_tiles = lin->K / 64;
  size_t col_tiles = (size_t)n_passes_512 * (size_t)k_tiles;
  size_t total_tiles = 8 * col_tiles;
  size_t k4_tot = (size_t)k_tiles * 16;

  #pragma omp parallel for schedule(static)
  for (size_t ti = 0; ti < total_tiles; ++ti) {
    const __m512i tr_vnni = _mm512_load_si512((const void*)tr_vnni8x8_arr);
    const __m512i vzero = _mm512_setzero_si512();
    size_t col   = ti / col_tiles;
    size_t rem   = ti - col * col_tiles;
    size_t np512 = rem / (size_t)k_tiles;
    size_t io    = rem - np512 * (size_t)k_tiles;
    const uint8_t* src_tile = so4_src + ti * 1536;
    size_t n64 = np512 * 8 + col;
    int8_t* w_n64 = w_vnni_dst + n64 * k4_tot * 256;
    for (int pi = 0; pi < 8; ++pi) {
      int nh = pi >> 2;
      int kp = pi & 3;
      const uint8_t* p = src_tile + pi * 192;
      for (int hi = 0; hi < 2; ++hi) {
        size_t k4_lo = io * 16 + (size_t)(kp * 2 + hi) * 2;
        int8_t* dst_lo = w_n64 + k4_lo * 256;
        int8_t* dst_hi = dst_lo + 256;
        const uint8_t* b64 = p + hi * 64;
        const uint8_t* sgn32 = p + 128 + hi * 32;
        uint32_t prev = (uint32_t)(b64[63] & 7u) << 8;
        for (int ns = 0; ns < 4; ++ns) {
          SO4_ALIGNED(64) uint32_t tmp[16] ;
          const uint8_t* bp = b64 + ns * 16;
          for (int t = 0; t < 16; ++t) {
            uint32_t cur = (uint32_t)bp[t];
            tmp[t] = cb_u32[prev | cur];
            prev = (cur & 7u) << 8;
          }
          uint64_t m64; memcpy(&m64, sgn32 + ns * 8, 8);
          __m512i v = _mm512_load_si512((const void*)tmp);
          v = _mm512_mask_sub_epi8(v, (__mmask64)m64, vzero, v);
          __m512i vp = _mm512_permutexvar_epi8(tr_vnni, v);
          size_t noff = (size_t)(nh * 32 + ns * 8) * 4;
          _mm256_store_si256((__m256i*)(dst_lo + noff), _mm512_castsi512_si256(vp));
          _mm256_store_si256((__m256i*)(dst_hi + noff), _mm512_extracti64x4_epi64(vp, 1));
        }
      }
    }
  }
}

// Phase 5 Mega-Fused Zen 5 op_out (2048x2048) + post_op_norm + resid + ffn_norm + PrepX(w13 -> x_i8_k1[w13_x_slot])!
// Zero NPU dispatches, zero y_dma_buf, zero so4_inval, 100% L3-hot!
// If pre_x_u8 != NULL && pre_sx_op != NULL, skips Step 2 completely and reads directly from pre_x_u8!
static void so4_pf_z5_opout_and_prep_w13(so4_engine_t* e, const so4_layer_t* L,
                                         const float* bH_c, float* h_c, int Mc,
                                         int w13_x_slot, int need_u8, int do_deq,
                                         const uint8_t* pre_x_u8, const float* pre_sx_op, float* sx_w13_out) {
  int H = e->H;
  int k_tiles = H / 64;
  int kt_map[256];
  so4_build_kt_map(H, kt_map);
  const so4_lin_t* op_out = &L->op_out;
  const so4_lin_t* w13 = &L->w13;
  const float* post_op = e->use_sandwich ? L->post_op_norm : NULL;

  float sx_op_buf[512];
  const float* sx_op = pre_sx_op;
  const uint8_t* x_u8_src = pre_x_u8 ? pre_x_u8 : e->x_u8_opout;
  if (do_deq || !pre_sx_op) {
    double t0 = so4_now_s();
    if (do_deq) so4_deq_full_vnni_omp(e, op_out, e->w_vnni_opout);
    if (!pre_sx_op) {
      #pragma omp parallel for schedule(static)
      for (int m = 0; m < Mc; ++m) {
        const float* src = bH_c + (size_t)m * H;
        SO4_ALIGNED(64) float xrot[4096] ;
        SO4_ALIGNED(64) int8_t xq8[4096] ;
        __m512 vmax = _mm512_setzero_ps();
        const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        for (int b = 0; b < H; b += 128) {
          __m512 v[8];
          for (int i = 0; i < 8; ++i)
            v[i] = _mm512_mul_ps(_mm512_loadu_ps(src + b + i * 16), _mm512_loadu_ps(op_out->su + b + i * 16));
          so4_fwht128_unscaled_regs(v);
          for (int i = 0; i < 8; ++i) {
            _mm512_store_ps(xrot + b + i * 16, v[i]);
            vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
          }
        }
        float amax = _mm512_reduce_max_ps(vmax);
        float sx_u = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        sx_op_buf[m] = sx_u * 0.08838834764831845f;
        __m512 vinv = _mm512_set1_ps(1.0f / sx_u);
        __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
        for (int k = 0; k < H; k += 16) {
          __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
          _mm_storeu_si128((__m128i*)(xq8 + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
        }
        const __m512i v128 = _mm512_set1_epi8((char)128);
        uint8_t* xu_dst = e->x_u8_opout + (size_t)m * H;
        for (int io = 0; io < k_tiles; ++io) {
          __m512i vx = _mm512_load_si512((const void*)(xq8 + kt_map[io] * 64));
          _mm512_store_si512((void*)(xu_dst + io * 64), _mm512_add_epi8(vx, v128));
        }
      }
      sx_op = sx_op_buf;
      x_u8_src = e->x_u8_opout;
    }
    e->t_prep_x += so4_now_s() - t0;
  }

  // 3. 16+ TOP/s 4x-Unrolled Inline-ASM Zen 5 6x4 VNNI GEMM -> L3-hot y_i32_opout!
  so4_pf_z5_vnni_6x4_raw(e, x_u8_src, e->w_vnni_opout, op_out->w_sum, e->y_i32_opout, Mc, H, H);

  // 4. Single-pass L1D-hot Fused Epilogue: FWHT128 + sv + post_op_norm + h_c resid + ffn_norm + PrepX(w13 -> x_i8_k1)!
  double t2 = so4_now_s();
  uint8_t* lx_ptr = (uint8_t*)so4_map_ptr(e->x_i8_k1[w13_x_slot]);
  int use_nt = (((uintptr_t)lx_ptr & 63u) == 0) ? 1 : 0;
  size_t row_b = e->x_i8_k1_row_bytes;
  int active_rows = (Mc + 127) / 128;
  if (active_rows > 4) active_rows = 4;
  const float inv32 = (1.0f / 32.0f) * 0.08838834764831845f;
  int n_blocks128 = H / 128;

  #pragma omp parallel
  {
    #pragma omp for collapse(2) schedule(dynamic, 1) nowait
    for (int r = 0; r < active_rows; ++r) {
      for (int mb = 0; mb < 16; ++mb) {
        int8_t* row_dst = (int8_t*)(lx_ptr + (size_t)r * row_b);
        int tm0 = r * 128 + mb * 8;
        if (tm0 >= Mc) {
          __m512i vz = _mm512_setzero_si512();
          size_t mb_off = (size_t)(mb >> 1) * 2048 + (size_t)(mb & 1) * 64;
          for (int io = 0; io < k_tiles; ++io) {
            int8_t* d = row_dst + (size_t)(io >> 1) * 16384 + mb_off + (size_t)((io & 1) << 3) * 128;
            if (use_nt) { for (int kb = 0; kb < 8; ++kb) _mm512_stream_si512((__m512i*)(d + kb * 128), vz); }
            else        { for (int kb = 0; kb < 8; ++kb) _mm512_storeu_si512((void*)(d + kb * 128), vz); }
          }
          continue;
        }
        int cnt = Mc - tm0; if (cnt > 8) cnt = 8;
        SO4_ALIGNED(64) int8_t xq8[8][4096] ;
        const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
        for (int dm = 0; dm < cnt; ++dm) {
          int m = tm0 + dm;
          SO4_ALIGNED(64) float row_tmp[4096] ;
          SO4_ALIGNED(64) float xrot[4096] ;
          __m512 vsc = _mm512_set1_ps(sx_op[m] * inv32);
          const int32_t* ym = e->y_i32_opout + (size_t)m * H;
          __m512 op_sq = _mm512_setzero_ps();
          for (int b = 0; b < n_blocks128; ++b) {
            int nb = b * 128;
            const float* rs_p = op_out->rs + nb;
            const float* sv_p = op_out->sv + nb;
            __m512 v[8];
            for (int vi = 0; vi < 8; ++vi) {
              __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), vsc);
              v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512((const void*)(ym + nb + vi * 16))), vrs);
            }
            so4_fwht128_unscaled_regs(v);
            for (int i = 0; i < 8; ++i) {
              __m512 yv = _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16));
              _mm512_store_ps(row_tmp + nb + i * 16, yv);
              if (post_op) op_sq = _mm512_fmadd_ps(yv, yv, op_sq);
            }
          }
          float* hm = h_c + (size_t)m * H;
          __m512 acc_sq = _mm512_setzero_ps();
          if (post_op) {
            __m512 vinv_op = _mm512_set1_ps(1.0f / sqrtf(_mm512_reduce_add_ps(op_sq) / (float)H + e->eps));
            for (int i = 0; i < H; i += 16) {
              __m512 yo = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(row_tmp + i), vinv_op), _mm512_loadu_ps(post_op + i));
              __m512 vh = _mm512_add_ps(_mm512_loadu_ps(hm + i), yo);
              _mm512_storeu_ps(hm + i, vh);
              acc_sq = _mm512_fmadd_ps(vh, vh, acc_sq);
            }
          } else {
            for (int i = 0; i < H; i += 16) {
              __m512 vh = _mm512_add_ps(_mm512_loadu_ps(hm + i), _mm512_load_ps(row_tmp + i));
              _mm512_storeu_ps(hm + i, vh);
              acc_sq = _mm512_fmadd_ps(vh, vh, acc_sq);
            }
          }
          float inv_fn = 1.0f / sqrtf(_mm512_reduce_add_ps(acc_sq) / (float)H + e->eps);
          __m512 vinv_fn = _mm512_set1_ps(inv_fn);
          __m512 vmax = _mm512_setzero_ps();
          for (int b = 0; b < H; b += 128) {
            __m512 v[8];
            for (int i = 0; i < 8; ++i) {
              __m512 vh = _mm512_loadu_ps(hm + b + i * 16);
              __m512 vw = _mm512_mul_ps(_mm512_loadu_ps(L->ffn_norm + b + i * 16), _mm512_loadu_ps(w13->su + b + i * 16));
              v[i] = _mm512_mul_ps(_mm512_mul_ps(vh, vinv_fn), vw);
            }
            so4_fwht128_unscaled_regs(v);
            for (int i = 0; i < 8; ++i) {
              _mm512_store_ps(xrot + b + i * 16, v[i]);
              vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
            }
          }
          float amax = _mm512_reduce_max_ps(vmax);
          float sx_u = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
          sx_w13_out[m] = sx_u * 0.08838834764831845f;
          __m512 vinv_q = _mm512_set1_ps(1.0f / sx_u);
          for (int k = 0; k < H; k += 16) {
            __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv_q), vlo), vhi);
            _mm_storeu_si128((__m128i*)(xq8[dm] + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
          }
        }
        for (int dm = cnt; dm < 8; ++dm) memset(xq8[dm], 0, (size_t)H);
        const __m512i v128_u8 = _mm512_set1_epi8((char)128);
        for (int io = 0; io < k_tiles; ++io) {
          int kt = kt_map[io];
          if (need_u8) {
            for (int dm = 0; dm < cnt; ++dm) {
              __m512i vx = _mm512_load_si512((const void*)(xq8[dm] + kt * 64));
              _mm512_store_si512((void*)(e->x_u8_pf[w13_x_slot] + (size_t)(tm0 + dm) * H + (size_t)io * 64),
                                 _mm512_add_epi8(vx, v128_u8));
            }
          }
          int8_t* dst_mb = row_dst + (size_t)(io >> 1) * 16384 + (size_t)(mb >> 1) * 2048
                         + (size_t)((io & 1) << 3) * 128 + (size_t)(mb & 1) * 64;
          __m512i rr[8];
          for (int dm = 0; dm < 8; ++dm) rr[dm] = _mm512_load_si512((const void*)(xq8[dm] + kt * 64));
          __m512i t0 = _mm512_unpacklo_epi64(rr[0], rr[1]), t1 = _mm512_unpackhi_epi64(rr[0], rr[1]);
          __m512i t2 = _mm512_unpacklo_epi64(rr[2], rr[3]), t3 = _mm512_unpackhi_epi64(rr[2], rr[3]);
          __m512i t4 = _mm512_unpacklo_epi64(rr[4], rr[5]), t5 = _mm512_unpackhi_epi64(rr[4], rr[5]);
          __m512i t6 = _mm512_unpacklo_epi64(rr[6], rr[7]), t7 = _mm512_unpackhi_epi64(rr[6], rr[7]);
          __m512i u0 = _mm512_shuffle_i64x2(t0, t2, 0x88), u1 = _mm512_shuffle_i64x2(t1, t3, 0x88);
          __m512i u2 = _mm512_shuffle_i64x2(t0, t2, 0xDD), u3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);
          __m512i u4 = _mm512_shuffle_i64x2(t4, t6, 0x88), u5 = _mm512_shuffle_i64x2(t5, t7, 0x88);
          __m512i u6 = _mm512_shuffle_i64x2(t4, t6, 0xDD), u7 = _mm512_shuffle_i64x2(t5, t7, 0xDD);
          if (use_nt) {
            _mm512_stream_si512((__m512i*)(dst_mb + 0 * 128), _mm512_shuffle_i64x2(u0, u4, 0x88));
            _mm512_stream_si512((__m512i*)(dst_mb + 1 * 128), _mm512_shuffle_i64x2(u1, u5, 0x88));
            _mm512_stream_si512((__m512i*)(dst_mb + 2 * 128), _mm512_shuffle_i64x2(u2, u6, 0x88));
            _mm512_stream_si512((__m512i*)(dst_mb + 3 * 128), _mm512_shuffle_i64x2(u3, u7, 0x88));
            _mm512_stream_si512((__m512i*)(dst_mb + 4 * 128), _mm512_shuffle_i64x2(u0, u4, 0xDD));
            _mm512_stream_si512((__m512i*)(dst_mb + 5 * 128), _mm512_shuffle_i64x2(u1, u5, 0xDD));
            _mm512_stream_si512((__m512i*)(dst_mb + 6 * 128), _mm512_shuffle_i64x2(u2, u6, 0xDD));
            _mm512_stream_si512((__m512i*)(dst_mb + 7 * 128), _mm512_shuffle_i64x2(u3, u7, 0xDD));
          } else {
            _mm512_storeu_si512((void*)(dst_mb + 0 * 128), _mm512_shuffle_i64x2(u0, u4, 0x88));
            _mm512_storeu_si512((void*)(dst_mb + 1 * 128), _mm512_shuffle_i64x2(u1, u5, 0x88));
            _mm512_storeu_si512((void*)(dst_mb + 2 * 128), _mm512_shuffle_i64x2(u2, u6, 0x88));
            _mm512_storeu_si512((void*)(dst_mb + 3 * 128), _mm512_shuffle_i64x2(u3, u7, 0x88));
            _mm512_storeu_si512((void*)(dst_mb + 4 * 128), _mm512_shuffle_i64x2(u0, u4, 0xDD));
            _mm512_storeu_si512((void*)(dst_mb + 5 * 128), _mm512_shuffle_i64x2(u1, u5, 0xDD));
            _mm512_storeu_si512((void*)(dst_mb + 6 * 128), _mm512_shuffle_i64x2(u2, u6, 0xDD));
            _mm512_storeu_si512((void*)(dst_mb + 7 * 128), _mm512_shuffle_i64x2(u3, u7, 0xDD));
          }
        }
      }
    }
    if (use_nt) _mm_sfence();
    #pragma omp barrier
    size_t total_lines = ((size_t)active_rows * row_b) >> 6;
    #pragma omp for schedule(static) nowait
    for (size_t i = 0; i < total_lines; ++i)
      _mm_clflushopt((void*)(lx_ptr + (i << 6)));
    _mm_sfence();
  }
  e->t_unpack_y += so4_now_s() - t2;
}

static inline int so4_lin_pf_split_active(const so4_engine_t* e, const so4_lin_t* lin) {
  return (e->has_i8_128 && e->use_i8_128 && lin->i8_pf_split_exec != NULL &&
          lin->pf_split_n > 0 && lin->pf_split_n < lin->N && lin->w_sum != NULL) ? 1 : 0;
}

static inline uint64_t so4_pf_submit_i8_ex(so4_engine_t* e, const so4_lin_t* lin,
                                           int x_slot, int w_slot, int y_slot,
                                           int wait_deq, const so4_lin_t* next_deq_lin,
                                           uint64_t wait_sem) {
  int K = lin->K;
  int use_128 = (e->has_i8_128 && e->use_i8_128 && lin->i8_pf512_128_exec != NULL) ? 1 : 0;
  int use_sp  = so4_lin_pf_split_active(e, lin);
  int N_npu   = use_sp ? lin->pf_split_n : lin->N;
  void* lx_buf = (K == e->H) ? e->x_i8_k1[x_slot] : e->x_i8_k2[x_slot];
  size_t row_b = (K == e->H) ? e->x_i8_k1_row_bytes
                             : (use_128 ? ((size_t)e->w2_i8_128_passes * e->x_i8_k2_pass_bytes) : e->x_i8_k2_row_bytes);
  size_t y_bytes = (size_t)512 * (size_t)N_npu * 2;
  if (wait_deq) so4_deq_wait(e);
  if (next_deq_lin) so4_deq_start(e, next_deq_lin, w_slot ^ 1);
  void* exec = use_sp ? lin->i8_pf_split_exec : (use_128 ? lin->i8_pf512_128_exec : lin->i8_pf512_exec);
  void* bufs[3] = {lx_buf, e->w_i8_buf[w_slot], e->y_pf_slot[y_slot]};
  size_t offs[3] = {0, 0, 0};
  size_t lens[3] = {4 * row_b, (size_t)N_npu * (size_t)K, y_bytes};
  uint64_t sig = xdna_dispatch_async(e->ctx, exec, bufs, offs, lens, 3, wait_sem);
  e->npu_dispatches++;
  return sig;
}

static inline uint64_t so4_pf_submit_i8(so4_engine_t* e, const so4_lin_t* lin,
                                        int x_slot, int w_slot, int y_slot,
                                        int wait_deq, const so4_lin_t* next_deq_lin) {
  return so4_pf_submit_i8_ex(e, lin, x_slot, w_slot, y_slot, wait_deq, next_deq_lin, 0);
}

static void so4_pf_unpack_y_buf_ex(so4_engine_t* e, const so4_lin_t* lin, const float* sx,
                                   int M, int use_512, int use_i8,
                                   void* y_dma_buf, const int32_t* y_cpu, float* y_out,
                                   const float* post_norm_w, float* resid_inout) {
  double t2 = so4_now_s();
  int N = lin->N;
  int use_128 = (use_i8 && e->has_i8_128 && e->use_i8_128 && lin->i8_pf512_128_exec != NULL) ? 1 : 0;
  int use_sp  = (use_128 && y_cpu != NULL && lin->pf_split_n > 0 && lin->pf_split_n < N) ? 1 : 0;
  int N_npu   = use_sp ? lin->pf_split_n : N;
  int N_cpu   = N - N_npu;
  int b128_npu = N_npu / 128;
  int n_passes = use_128 ? (N_npu / 1024) : (N_npu / 512);
  int m_per_row = (use_512 || use_i8) ? 128 : 64;
  int m_blks = m_per_row / 8;
  size_t y_bytes = (size_t)4 * (size_t)m_per_row * (size_t)N_npu * 2;

  so4_inval(y_dma_buf, 0, y_bytes);
  const int16_t* y_raw = (const int16_t*)so4_map_ptr(y_dma_buf);
  size_t half_stride = (size_t)m_per_row * 64;
  size_t r_stride    = use_128 ? ((size_t)2 * half_stride) : half_stride;
  size_t pass_stride = (size_t)2 * r_stride;
  size_t pair_stride = (size_t)n_passes * pass_stride;
  size_t col_stride  = (size_t)2 * pair_stride;
  float shift_scale  = ((float)(1 << lin->pf_shift) / 32.0f) * 0.08838834764831845f;
  const float inv32  = (1.0f / 32.0f) * 0.08838834764831845f;
  int n_blocks128 = N / 128;
  int active_rows = (M + m_per_row - 1) / m_per_row;
  if (active_rows > 4) active_rows = 4;

  // 16-Core collapse(2) over (r_idx, mb): all 8 tokens share exact same 64B cache lines in y_raw!
  #pragma omp parallel for collapse(2) schedule(dynamic, 1)
  for (int r_idx = 0; r_idx < active_rows; ++r_idx) {
    for (int mb = 0; mb < m_blks; ++mb) {
      int tm0 = r_idx * m_per_row + mb * 8;
      if (tm0 >= M) continue;
      int cnt = M - tm0; if (cnt > 8) cnt = 8;
      int pair = r_idx >> 1, rip = r_idx & 1;
      size_t pr_off = (size_t)pair * pair_stride + (size_t)rip * r_stride
                    + (use_i8 ? ((size_t)(mb >> 1) * 1024 + (size_t)(mb & 1) * 128) : ((size_t)mb * 512));

      SO4_ALIGNED(64) float row_tmp[8][4096] ;
      for (int b128 = 0; b128 < n_blocks128; ++b128) {
        int n_base = b128 * 128;
        const float* rs_p = lin->rs + n_base;
        const float* sv_p = lin->sv + n_base;
        if (b128 < b128_npu) {
          int np_i = use_128 ? (b128 >> 3) : (b128 >> 2);
          size_t h_off = use_128 ? ((size_t)((b128 >> 2) & 1) * half_stride) : 0;
          int cpair = b128 & 3;
          const int16_t* p_c0 = y_raw + (size_t)(cpair * 2 + 0) * col_stride + (size_t)np_i * pass_stride + pr_off + h_off;
          const int16_t* p_c1 = y_raw + (size_t)(cpair * 2 + 1) * col_stride + (size_t)np_i * pass_stride + pr_off + h_off;
          if (b128 + 2 < b128_npu) {
            int bn = b128 + 2;
            int npn = use_128 ? (bn >> 3) : (bn >> 2);
            size_t hn = use_128 ? ((size_t)((bn >> 2) & 1) * half_stride) : 0;
            int cpn = bn & 3;
            const int16_t* qn0 = y_raw + (size_t)(cpn * 2 + 0) * col_stride + (size_t)npn * pass_stride + pr_off + hn;
            const int16_t* qn1 = y_raw + (size_t)(cpn * 2 + 1) * col_stride + (size_t)npn * pass_stride + pr_off + hn;
            for (int k = 0; k < 4; ++k) {
              _mm_prefetch((const char*)(qn0 + k * 256), _MM_HINT_T0);
              _mm_prefetch((const char*)(qn0 + k * 256 + 64), _MM_HINT_T0);
              _mm_prefetch((const char*)(qn1 + k * 256), _MM_HINT_T0);
              _mm_prefetch((const char*)(qn1 + k * 256 + 64), _MM_HINT_T0);
            }
          }
          for (int dm = 0; dm < cnt; ++dm) {
            int m = tm0 + dm;
            __m512 vsc = _mm512_set1_ps(sx[m] * shift_scale);
            __m512 v[8];
            const int16_t* ps[2] = {p_c0, p_c1};
            for (int dc = 0; dc < 2; ++dc) {
              const int16_t* p = ps[dc];
              for (int nh = 0; nh < 2; ++nh) {
                for (int g = 0; g < 2; ++g) {
                  int off0 = (use_i8 ? ((nh * 2 + g) * 256) : ((nh * 4 + g * 2) * 64)) + dm * 8;
                  int off1 = off0 + 64;
                  __m128i s0 = _mm_loadu_si128((const __m128i*)(p + off0));
                  __m128i s1 = _mm_loadu_si128((const __m128i*)(p + off1));
                  __m256i s16 = _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
                  int vi = dc * 4 + nh * 2 + g;
                  __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), vsc);
                  v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16)), vrs);
                }
              }
            }
            so4_fwht128_unscaled_regs(v);
            float* dst_row = (resid_inout && post_norm_w) ? row_tmp[dm] : (y_out + (size_t)m * N);
            for (int i = 0; i < 8; ++i)
              _mm512_storeu_ps(dst_row + n_base + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16)));
          }
        } else {
          // Exact int32 CPU tail computed concurrently by Zen 5 6x4 VNNI!
          int n_cpu_off = n_base - N_npu;
          for (int dm = 0; dm < cnt; ++dm) {
            int m = tm0 + dm;
            __m512 vsc = _mm512_set1_ps(sx[m] * inv32);
            const int32_t* yc = y_cpu + (size_t)m * N_cpu + n_cpu_off;
            __m512 v[8];
            for (int vi = 0; vi < 8; ++vi) {
              __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), vsc);
              v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512((const void*)(yc + vi * 16))), vrs);
            }
            so4_fwht128_unscaled_regs(v);
            float* dst_row = (resid_inout && post_norm_w) ? row_tmp[dm] : (y_out + (size_t)m * N);
            for (int i = 0; i < 8; ++i)
              _mm512_storeu_ps(dst_row + n_base + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16)));
          }
        }
      }
      if (resid_inout) {
        for (int dm = 0; dm < cnt; ++dm) {
          int m = tm0 + dm;
          float* res = resid_inout + (size_t)m * N;
          if (post_norm_w) {
            so4_rmsnorm_row(row_tmp[dm], post_norm_w, row_tmp[dm], N, e->eps);
            for (int i = 0; i < N; i += 16)
              _mm512_storeu_ps(res + i, _mm512_add_ps(_mm512_loadu_ps(res + i), _mm512_load_ps(row_tmp[dm] + i)));
          } else {
            const float* src_r = y_out + (size_t)m * N;
            for (int i = 0; i < N; i += 16)
              _mm512_storeu_ps(res + i, _mm512_add_ps(_mm512_loadu_ps(res + i), _mm512_loadu_ps(src_r + i)));
          }
        }
      }
    }
  }
  e->t_unpack_y += so4_now_s() - t2;
}

static inline void so4_pf_unpack_y_buf(so4_engine_t* e, const so4_lin_t* lin, const float* sx,
                                       int M, int use_512, int use_i8,
                                       void* y_dma_buf, float* y_out,
                                       const float* post_norm_w, float* resid_inout) {
  so4_pf_unpack_y_buf_ex(e, lin, sx, M, use_512, use_i8, y_dma_buf, NULL, y_out, post_norm_w, resid_inout);
}

static void so4_pf_dispatch_and_unpack(so4_engine_t* e, const so4_lin_t* lin, const float* sx,
                                       int M, int use_512, int use_i8, int w_slot, int wait_cur, const so4_lin_t* next_lin,
                                       void* y_dma_buf, float* y_out,
                                       const float* post_norm_w, float* resid_inout) {
  int N = lin->N, K = lin->K;
  int use_128 = (use_i8 && e->has_i8_128 && e->use_i8_128 && lin->i8_pf512_128_exec != NULL) ? 1 : 0;
  int use_sp  = (use_128 && so4_lin_pf_split_active(e, lin)) ? 1 : 0;
  int N_npu   = use_sp ? lin->pf_split_n : N;
  int m_per_row = (use_512 || use_i8) ? 128 : 64;
  void* lx_buf = use_i8  ? ((K == e->H) ? e->x_i8_k1[0] : e->x_i8_k2[0])
               : use_512 ? ((K == e->H) ? e->lx_pf512_k1 : e->lx_pf512_k2)
                         : ((K == e->H) ? e->lx_pf256_k1 : e->lx_pf256_k2);
  size_t row_b = use_i8  ? ((K == e->H) ? e->x_i8_k1_row_bytes : (use_128 ? ((size_t)e->w2_i8_128_passes * e->x_i8_k2_pass_bytes) : e->x_i8_k2_row_bytes))
               : use_512 ? ((K == e->H) ? e->lx_pf512_k1_row_bytes : e->lx_pf512_k2_row_bytes)
                         : ((K == e->H) ? e->lx_pf256_k1_row_bytes : e->lx_pf256_k2_row_bytes);
  void* exec = use_sp ? lin->i8_pf_split_exec : (use_128 ? lin->i8_pf512_128_exec : (use_i8 ? lin->i8_pf512_exec : (use_512 ? lin->pf512_exec : lin->pf256_exec)));
  size_t y_bytes = (size_t)4 * (size_t)m_per_row * (size_t)N_npu * 2;

  if (use_i8) {
    if (wait_cur) so4_deq_wait(e);
    if (next_lin) so4_deq_start(e, next_lin, w_slot ^ 1);
  }
  double t1 = so4_now_s();
  void* bufs[3] = {lx_buf, use_i8 ? e->w_i8_buf[w_slot] : e->w_slab, y_dma_buf};
  size_t offs[3] = {0, use_i8 ? 0 : lin->w_off, 0};
  size_t lens[3] = {4 * row_b, use_i8 ? ((size_t)N_npu * (size_t)K) : lin->w_len, y_bytes};
  if (use_sp) {
    uint64_t sig = xdna_dispatch_async(e->ctx, exec, bufs, offs, lens, 3, 0);
    e->npu_dispatches++;
    so4_pf_z5_vnni_6x4(e, lin, 0, w_slot, 0, M);
    xdna_wait(e->ctx, sig);
  } else {
    xdna_dispatch(e->ctx, exec, bufs, offs, lens, 3);
    e->npu_dispatches++;
  }
  e->t_npu += so4_now_s() - t1;

  so4_pf_unpack_y_buf_ex(e, lin, sx, M, use_512, use_i8, y_dma_buf, use_sp ? e->y_cpu_slot[0] : NULL, y_out, post_norm_w, resid_inout);
}

// Cache-Line-Friendly (outer b, inner dm) + Non-Temporal direct stream w13_y (+ optional Split-N y_cpu) -> SiLU -> x_i8_k2[x2_slot]!
static void so4_pf_w13_to_x2_nt(so4_engine_t* e, const so4_lin_t* w13, const so4_lin_t* w2,
                                const float* sx_in, int M,
                                void* y_w13_buf, const int32_t* y_cpu, void* x2_buf, float* sx_w2_out) {
  double t2 = so4_now_s();
  int N = w13->N, I = e->I;
  int use_128 = (e->has_i8_128 && e->use_i8_128 && w13->i8_pf512_128_exec != NULL) ? 1 : 0;
  int w2_128  = (e->has_i8_128 && e->use_i8_128 && w2->i8_pf512_128_exec  != NULL) ? 1 : 0;
  int use_sp  = (use_128 && y_cpu != NULL && w13->pf_split_n > 0 && w13->pf_split_n < N) ? 1 : 0;
  int N_npu   = use_sp ? w13->pf_split_n : N;
  int N_cpu   = N - N_npu;
  int b128_npu = N_npu / 128;
  int n_passes = use_128 ? (N_npu / 1024) : (N_npu / 512);
  int mpr = 128, mblks = 16;
  size_t y_bytes = (size_t)512 * (size_t)N_npu * 2;
  so4_inval(y_w13_buf, 0, y_bytes);
  const int16_t* y_raw = (const int16_t*)so4_map_ptr(y_w13_buf);

  size_t half_stride = (size_t)mpr * 64;
  size_t r_stride    = use_128 ? ((size_t)2 * half_stride) : half_stride;
  size_t pass_stride = (size_t)2 * r_stride;
  size_t pair_stride = (size_t)n_passes * pass_stride;
  size_t col_stride  = (size_t)2 * pair_stride;
  float shift_scale  = (float)(1 << w13->pf_shift) / 32.0f;
  int i_blocks128    = I / 128;

  int k_tiles_w2 = I / 64;
  int kt_map_w2[256];
  so4_build_kt_map(I, kt_map_w2);
  uint8_t* x2_ptr = (uint8_t*)so4_map_ptr(x2_buf);
  int use_nt = (((uintptr_t)x2_ptr & 63u) == 0) ? 1 : 0; // Verified 1.000000 (0.00e+00) bit-exact with clflushopt!
  int n_rep_w2 = w2_128 ? e->w2_i8_128_passes : e->w2_pf512_passes;
  size_t pass_b_w2 = e->x_i8_k2_pass_bytes;
  size_t row_b_w2  = (size_t)n_rep_w2 * pass_b_w2;
  size_t rec_bytes_w2 = (size_t)128 * 64;
  int active_r = (M + 127) / 128;
  if (active_r > 4) active_r = 4;

  #pragma omp parallel
  {
    #pragma omp for collapse(2) schedule(dynamic, 1) nowait
    for (int r_w2 = 0; r_w2 < active_r; ++r_w2) {
    for (int mb_w2 = 0; mb_w2 < mblks; ++mb_w2) {
      int local_m0 = r_w2 * 128 + mb_w2 * 8;
      if (local_m0 >= M) {
        __m512i vz = _mm512_setzero_si512();
        size_t mb_off = (size_t)(mb_w2 >> 1) * 2048 + (size_t)(mb_w2 & 1) * 64;
        for (int rp = 0; rp < n_rep_w2; ++rp) {
          int8_t* rd = (int8_t*)(x2_ptr + (size_t)r_w2 * row_b_w2 + (size_t)rp * pass_b_w2);
          for (int io = 0; io < k_tiles_w2; ++io) {
            if (w2_128) {
              int8_t* d = rd + (size_t)(io >> 1) * 16384 + mb_off + (size_t)((io & 1) << 3) * 128;
              if (use_nt) { for (int kb = 0; kb < 8; ++kb) _mm512_stream_si512((__m512i*)(d + kb * 128), vz); }
              else        { for (int kb = 0; kb < 8; ++kb) _mm512_storeu_si512((void*)(d + kb * 128), vz); }
            } else {
              int8_t* d = rd + (size_t)io * rec_bytes_w2 + (size_t)mb_w2 * 512;
              if (use_nt) { for (int kb = 0; kb < 8; ++kb) _mm512_stream_si512((__m512i*)(d + kb * 64), vz); }
              else        { memset(d, 0, 512); }
            }
          }
        }
        continue;
      }
      int cnt = M - local_m0; if (cnt > 8) cnt = 8;
      int pair_s = r_w2 >> 1, rip_s = r_w2 & 1;
      size_t pr_off = (size_t)pair_s * pair_stride + (size_t)rip_s * r_stride
                    + (size_t)(mb_w2 >> 1) * 1024 + (size_t)(mb_w2 & 1) * 128;

      // 2x smaller BF16 L2-resident xrot (123 KiB vs 246 KiB, 2x less L2 write/read!) + ZERO-SPILL ZMM allocation!
      int xrot_stride = I + 32;
      SO4_ALIGNED(64) uint16_t xrot_bf_buf[8 * (SO4_MAX_K + 32)] ;
      uint16_t* xrot_bf[8];
      for (int dm = 0; dm < 8; ++dm) xrot_bf[dm] = xrot_bf_buf + (size_t)dm * xrot_stride;
      SO4_ALIGNED(64) float vmax_arr[8][16] ;
      float vsc_s[8];
      for (int dm = 0; dm < cnt; ++dm) {
        _mm512_store_ps(vmax_arr[dm], _mm512_setzero_ps());
        vsc_s[dm] = sx_in[local_m0 + dm] * shift_scale * 0.08838834764831845f;
      }
      const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));

      for (int b = 0; b < i_blocks128; ++b) {
        int b128_1 = b, b128_3 = i_blocks128 + b;
        int np1 = use_128 ? (b128_1 >> 3) : (b128_1 >> 2);
        size_t h1_off = use_128 ? ((size_t)((b128_1 >> 2) & 1) * half_stride) : 0;
        int cp1 = b128_1 & 3;
        const float* rs1 = w13->rs + b128_1 * 128;
        const float* sv1 = w13->sv + b128_1 * 128;
        const float* rs3 = w13->rs + b128_3 * 128;
        const float* sv3 = w13->sv + b128_3 * 128;
        const float* su2 = w2->su + b * 128;
        const int16_t* p1s[2] = {
          y_raw + (size_t)(cp1 * 2 + 0) * col_stride + (size_t)np1 * pass_stride + pr_off + h1_off,
          y_raw + (size_t)(cp1 * 2 + 1) * col_stride + (size_t)np1 * pass_stride + pr_off + h1_off
        };
        int w3_on_cpu = (b128_3 >= b128_npu) ? 1 : 0;
        const int16_t* p3s[2] = {NULL, NULL};
        if (!w3_on_cpu) {
          int np3 = use_128 ? (b128_3 >> 3) : (b128_3 >> 2);
          size_t h3_off = use_128 ? ((size_t)((b128_3 >> 2) & 1) * half_stride) : 0;
          int cp3 = b128_3 & 3;
          p3s[0] = y_raw + (size_t)(cp3 * 2 + 0) * col_stride + (size_t)np3 * pass_stride + pr_off + h3_off;
          p3s[1] = y_raw + (size_t)(cp3 * 2 + 1) * col_stride + (size_t)np3 * pass_stride + pr_off + h3_off;
        }
        if (b + 2 < i_blocks128) {
          int bn1 = b + 2, bn3 = i_blocks128 + b + 2;
          int npn1 = use_128 ? (bn1 >> 3) : (bn1 >> 2);
          size_t hn1 = use_128 ? ((size_t)((bn1 >> 2) & 1) * half_stride) : 0;
          int cpn1 = bn1 & 3;
          const int16_t* qn10 = y_raw + (size_t)(cpn1 * 2 + 0) * col_stride + (size_t)npn1 * pass_stride + pr_off + hn1;
          const int16_t* qn11 = y_raw + (size_t)(cpn1 * 2 + 1) * col_stride + (size_t)npn1 * pass_stride + pr_off + hn1;
          for (int k = 0; k < 4; ++k) {
            _mm_prefetch((const char*)(qn10 + k * 256), _MM_HINT_T0);
            _mm_prefetch((const char*)(qn10 + k * 256 + 64), _MM_HINT_T0);
            _mm_prefetch((const char*)(qn11 + k * 256), _MM_HINT_T0);
            _mm_prefetch((const char*)(qn11 + k * 256 + 64), _MM_HINT_T0);
          }
          if (bn3 < b128_npu) {
            int npn3 = use_128 ? (bn3 >> 3) : (bn3 >> 2);
            size_t hn3 = use_128 ? ((size_t)((bn3 >> 2) & 1) * half_stride) : 0;
            int cpn3 = bn3 & 3;
            const int16_t* qn30 = y_raw + (size_t)(cpn3 * 2 + 0) * col_stride + (size_t)npn3 * pass_stride + pr_off + hn3;
            const int16_t* qn31 = y_raw + (size_t)(cpn3 * 2 + 1) * col_stride + (size_t)npn3 * pass_stride + pr_off + hn3;
            for (int k = 0; k < 4; ++k) {
              _mm_prefetch((const char*)(qn30 + k * 256), _MM_HINT_T0);
              _mm_prefetch((const char*)(qn30 + k * 256 + 64), _MM_HINT_T0);
              _mm_prefetch((const char*)(qn31 + k * 256), _MM_HINT_T0);
              _mm_prefetch((const char*)(qn31 + k * 256 + 64), _MM_HINT_T0);
            }
          }
        }
        int w3_cpu_off = b128_3 * 128 - N_npu;
        // L1D-hot 512B scratch (ZERO 32-ZMM register spill across dm loop!)
        SO4_ALIGNED(64) float sv3_su2[128] ;
        const __m512 vcpu_rel = _mm512_set1_ps(1.0f / (float)(1 << w13->pf_shift));
        for (int i = 0; i < 8; ++i)
          _mm512_store_ps(sv3_su2 + i * 16, _mm512_mul_ps(_mm512_loadu_ps(sv3 + i * 16), _mm512_loadu_ps(su2 + i * 16)));

        for (int dm = 0; dm < cnt; ++dm) {
          // Phase 1: w1 -> FWHT128 -> SiLU in-place (peak 12 ZMMs!)
          __m512 v1[8];
          for (int dc = 0; dc < 2; ++dc) {
            const int16_t* q1 = p1s[dc];
            for (int nh = 0; nh < 2; ++nh) {
              for (int g = 0; g < 2; ++g) {
                int off0 = (nh * 2 + g) * 256 + dm * 8;
                int vi = dc * 4 + nh * 2 + g;
                __m256i s16_1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(q1 + off0))),
                                                        _mm_loadu_si128((const __m128i*)(q1 + off0 + 64)), 1);
                v1[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16_1)), _mm512_loadu_ps(rs1 + vi * 16));
              }
            }
          }
          so4_fwht128_unscaled_regs(v1);
          __m512 vsc = _mm512_set1_ps(vsc_s[dm]);
          for (int i = 0; i < 8; ++i)
            v1[i] = so4_fast_silu_i8_avx512(_mm512_mul_ps(v1[i], _mm512_mul_ps(_mm512_loadu_ps(sv1 + i * 16), vsc)));

          // Phase 2: w3 -> FWHT128 (peak 20 ZMMs -> ZERO register spills!)
          __m512 v3[8];
          if (!w3_on_cpu) {
            for (int dc = 0; dc < 2; ++dc) {
              const int16_t* q3 = p3s[dc];
              for (int nh = 0; nh < 2; ++nh) {
                for (int g = 0; g < 2; ++g) {
                  int off0 = (nh * 2 + g) * 256 + dm * 8;
                  int vi = dc * 4 + nh * 2 + g;
                  __m256i s16_3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(q3 + off0))),
                                                          _mm_loadu_si128((const __m128i*)(q3 + off0 + 64)), 1);
                  v3[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16_3)), _mm512_loadu_ps(rs3 + vi * 16));
                }
              }
            }
          } else {
            const int32_t* yc3 = y_cpu + (size_t)(local_m0 + dm) * N_cpu + w3_cpu_off;
            for (int vi = 0; vi < 8; ++vi)
              v3[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512((const void*)(yc3 + vi * 16))),
                                     _mm512_mul_ps(_mm512_loadu_ps(rs3 + vi * 16), vcpu_rel));
          }
          so4_fwht128_unscaled_regs(v3);

          // Phase 3: act = silu(w1) * w3 * sv3 * su2 -> FWHT128 in-place -> store BF16 + vmax (peak 13 ZMMs!)
          for (int i = 0; i < 8; ++i)
            v1[i] = _mm512_mul_ps(v1[i], _mm512_mul_ps(v3[i], _mm512_load_ps(sv3_su2 + i * 16)));
          so4_fwht128_unscaled_regs(v1);
          __m512 vm = _mm512_load_ps(vmax_arr[dm]);
          uint16_t* xdst = xrot_bf[dm] + b * 128;
          for (int i = 0; i < 8; i += 2) {
            vm = _mm512_max_ps(vm, _mm512_and_ps(v1[i], absm));
            vm = _mm512_max_ps(vm, _mm512_and_ps(v1[i + 1], absm));
            _mm512_store_si512((void*)(xdst + i * 16), (__m512i)_mm512_cvtne2ps_pbh(v1[i + 1], v1[i]));
          }
          _mm512_store_ps(vmax_arr[dm], vm);
        }
      }

      // Quantize from 2x smaller BF16 xrot + directly NT-stream ALL n_rep_w2 passes into x2_buf!
      __m512 vinv[8];
      const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
      for (int dm = 0; dm < cnt; ++dm) {
        float amax = _mm512_reduce_max_ps(_mm512_load_ps(vmax_arr[dm]));
        float sx_u = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        sx_w2_out[local_m0 + dm] = sx_u * vsc_s[dm] * 0.08838834764831845f;
        vinv[dm] = _mm512_set1_ps(1.0f / sx_u);
      }
      int8_t* base_row = (int8_t*)(x2_ptr + (size_t)r_w2 * row_b_w2);
      for (int io = 0; io < k_tiles_w2; ++io) {
        int kt = kt_map_w2[io];
        __m512i r[8];
        for (int dm = 0; dm < cnt; ++dm) {
          const uint16_t* xr = xrot_bf[dm] + kt * 64;
          __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i*)(xr +  0))), 16));
          __m512 f1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i*)(xr + 16))), 16));
          __m512 f2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i*)(xr + 32))), 16));
          __m512 f3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i*)(xr + 48))), 16));
          __m128i c0 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f0, vinv[dm]), vlo), vhi)));
          __m128i c1 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f1, vinv[dm]), vlo), vhi)));
          __m128i c2 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f2, vinv[dm]), vlo), vhi)));
          __m128i c3 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f3, vinv[dm]), vlo), vhi)));
          __m512i z = _mm512_castsi128_si512(c0);
          z = _mm512_inserti32x4(z, c1, 1);
          z = _mm512_inserti32x4(z, c2, 2);
          r[dm] = _mm512_inserti32x4(z, c3, 3);
        }
        for (int dm = cnt; dm < 8; ++dm) r[dm] = _mm512_setzero_si512();
        // Zero-STLF pure-register 8x8 64-bit ZMM transpose!
        __m512i t0 = _mm512_unpacklo_epi64(r[0], r[1]), t1 = _mm512_unpackhi_epi64(r[0], r[1]);
        __m512i t2 = _mm512_unpacklo_epi64(r[2], r[3]), t3 = _mm512_unpackhi_epi64(r[2], r[3]);
        __m512i t4 = _mm512_unpacklo_epi64(r[4], r[5]), t5 = _mm512_unpackhi_epi64(r[4], r[5]);
        __m512i t6 = _mm512_unpacklo_epi64(r[6], r[7]), t7 = _mm512_unpackhi_epi64(r[6], r[7]);
        __m512i u0 = _mm512_shuffle_i64x2(t0, t2, 0x88), u1 = _mm512_shuffle_i64x2(t1, t3, 0x88);
        __m512i u2 = _mm512_shuffle_i64x2(t0, t2, 0xDD), u3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);
        __m512i u4 = _mm512_shuffle_i64x2(t4, t6, 0x88), u5 = _mm512_shuffle_i64x2(t5, t7, 0x88);
        __m512i u6 = _mm512_shuffle_i64x2(t4, t6, 0xDD), u7 = _mm512_shuffle_i64x2(t5, t7, 0xDD);
        __m512i pack[8] = {
          _mm512_shuffle_i64x2(u0, u4, 0x88), _mm512_shuffle_i64x2(u1, u5, 0x88),
          _mm512_shuffle_i64x2(u2, u6, 0x88), _mm512_shuffle_i64x2(u3, u7, 0x88),
          _mm512_shuffle_i64x2(u0, u4, 0xDD), _mm512_shuffle_i64x2(u1, u5, 0xDD),
          _mm512_shuffle_i64x2(u2, u6, 0xDD), _mm512_shuffle_i64x2(u3, u7, 0xDD),
        };
        size_t off_io = w2_128
            ? ((size_t)(io >> 1) * 16384 + (size_t)(mb_w2 >> 1) * 2048 + (size_t)((io & 1) << 3) * 128 + (size_t)(mb_w2 & 1) * 64)
            : ((size_t)io * rec_bytes_w2 + (size_t)mb_w2 * 512);
        size_t kb_str = w2_128 ? 128 : 64;
        for (int rp = 0; rp < n_rep_w2; ++rp) {
          int8_t* dst_mb = base_row + (size_t)rp * pass_b_w2 + off_io;
          if (use_nt) {
            for (int kb = 0; kb < 8; ++kb) _mm512_stream_si512((__m512i*)(dst_mb + (size_t)kb * kb_str), pack[kb]);
          } else {
            for (int kb = 0; kb < 8; ++kb) _mm512_storeu_si512((void*)(dst_mb + (size_t)kb * kb_str), pack[kb]);
          }
        }
      }
    }
    }
    if (use_nt) _mm_sfence();
    #pragma omp barrier
    size_t total_lines = ((size_t)active_r * row_b_w2) >> 6;
    #pragma omp for schedule(static) nowait
    for (size_t i = 0; i < total_lines; ++i)
      _mm_clflushopt((void*)(x2_ptr + (i << 6)));
    _mm_sfence();
  }
  double dt_x2 = so4_now_s() - t2;
  e->t_unpack_y += dt_x2;
  e->t_w13_x2   += dt_x2;
}

// ZERO-buf_I MEGA-FUSED FFN: w13 NPU -> UnpY+H128(sv)+SiLU+w2.su+H128+int8+pack directly into lx_k2/x_i8_k2 -> w2 NPU (into y_pf_w2) -> post_ffn_norm+resid!
static void so4_pf_w13_to_w2_megafused(so4_engine_t* e, const so4_lin_t* w13, const so4_lin_t* w2,
                                       const float* post_ffn_norm, const float* sx_in, int M,
                                       int use_512, int use_i8, int wait_w13, int deq_w2,
                                       const so4_lin_t* next_after_w2,
                                       float* h_cur_chunk, float* buf_H_chunk) {
  int N = w13->N; // 2*I
  int I = e->I;
  int use_128 = (use_i8 && e->has_i8_128 && e->use_i8_128 && w13->i8_pf512_128_exec != NULL) ? 1 : 0;
  int use_sp  = (use_128 && so4_lin_pf_split_active(e, w13)) ? 1 : 0;
  int N_npu   = use_sp ? w13->pf_split_n : N;
  int m_per_row_src = (use_512 || use_i8) ? 128 : 64;
  void* lx_buf = use_i8 ? e->x_i8_k1[0] : (use_512 ? e->lx_pf512_k1 : e->lx_pf256_k1);
  size_t row_b = use_i8 ? e->x_i8_k1_row_bytes : (use_512 ? e->lx_pf512_k1_row_bytes : e->lx_pf256_k1_row_bytes);
  void* exec = use_sp ? w13->i8_pf_split_exec : (use_128 ? w13->i8_pf512_128_exec : (use_i8 ? w13->i8_pf512_exec : (use_512 ? w13->pf512_exec : w13->pf256_exec)));
  size_t y_bytes = (size_t)4 * (size_t)m_per_row_src * (size_t)N_npu * 2;

  int w2_i8 = (use_i8 && w2->i8_pf512_exec != NULL) ? 1 : 0;
  if (use_i8) {
    if (wait_w13) so4_deq_wait(e); // ensure w13 in slot 0 is ready
    if (w2_i8 && deq_w2) so4_deq_start(e, w2, 1); // overlap w2 dequant (slot 1) with w13 NPU!
  }
  double t1 = so4_now_s();
  void* bufs[3] = {lx_buf, use_i8 ? e->w_i8_buf[0] : e->w_slab, e->y_pf};
  size_t offs[3] = {0, use_i8 ? 0 : w13->w_off, 0};
  size_t lens[3] = {4 * row_b, use_i8 ? ((size_t)N_npu * (size_t)e->H) : w13->w_len, y_bytes};
  if (use_sp) {
    uint64_t sig = xdna_dispatch_async(e->ctx, exec, bufs, offs, lens, 3, 0);
    e->npu_dispatches++;
    so4_pf_z5_vnni_6x4(e, w13, 0, 0, 0, M);
    xdna_wait(e->ctx, sig);
  } else {
    xdna_dispatch(e->ctx, exec, bufs, offs, lens, 3);
    e->npu_dispatches++;
  }
  e->t_npu += so4_now_s() - t1;

  if (use_i8 && w2_i8) {
    float sx_w2[512];
    so4_pf_w13_to_x2_nt(e, w13, w2, sx_in, M, e->y_pf, use_sp ? e->y_cpu_slot[0] : NULL, e->x_i8_k2[0], sx_w2);
    so4_pf_dispatch_and_unpack(e, w2, sx_w2, M, 1, 1, 1, deq_w2, next_after_w2,
                               e->y_pf_w2, buf_H_chunk, post_ffn_norm, h_cur_chunk);
    return;
  }

  so4_inval(e->y_pf, 0, y_bytes);
  const int16_t* y_raw = (const int16_t*)so4_map_ptr(e->y_pf);
  int n_passes       = N / 512;
  size_t col_stride  = (size_t)2 * n_passes * 2 * m_per_row_src * 64;
  size_t pair_stride = (size_t)n_passes * 2 * m_per_row_src * 64;
  size_t pass_stride = (size_t)2 * m_per_row_src * 64;
  size_t r_stride    = (size_t)m_per_row_src * 64;
  float shift_scale  = (float)(1 << w13->pf_shift) / 32.0f;
  int i_blocks128    = I / 128;

  int k_tiles_w2 = I / 64;
  int kt_map_w2[256];
  so4_build_kt_map(I, kt_map_w2);
  int w2_512 = (w2_i8 || (use_512 && w2->pf512_exec != NULL)) ? 1 : 0;
  int chunk_m_w2 = w2_512 ? 512 : 256;
  int mpr_w2 = w2_512 ? 128 : 64;
  int mblks_w2 = mpr_w2 / 8;
  size_t lut_off_w2 = w2_i8 ? 0 : (size_t)SO4_LUT_BYTES;
  void* lx_w2_buf = w2_i8 ? e->x_i8_k2[0] : (w2_512 ? e->lx_pf512_k2 : e->lx_pf256_k2);
  uint8_t* lx_w2_ptr = (uint8_t*)so4_map_ptr(lx_w2_buf);
  size_t row_b_w2 = w2_i8 ? e->x_i8_k2_row_bytes : (w2_512 ? e->lx_pf512_k2_row_bytes : e->lx_pf256_k2_row_bytes);
  size_t pass_b_w2 = w2_i8 ? e->x_i8_k2_pass_bytes : (w2_512 ? e->lx_pf512_k2_pass_bytes : e->lx_pf256_k2_pass_bytes);
  int n_rep_w2 = w2_512 ? e->w2_pf512_passes : e->w2_stream_passes;
  size_t rec_bytes_w2 = (size_t)mpr_w2 * 64;

  for (int m0 = 0; m0 < M; m0 += chunk_m_w2) {
    int mc = M - m0; if (mc > chunk_m_w2) mc = chunk_m_w2;
    int active_r_w2 = (mc + mpr_w2 - 1) / mpr_w2;
    float sx_w2[512];

    double t2 = so4_now_s();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int r_w2 = 0; r_w2 < active_r_w2; ++r_w2) {
      for (int mb_w2 = 0; mb_w2 < mblks_w2; ++mb_w2) {
        int8_t* row_dst = (int8_t*)(lx_w2_ptr + (size_t)r_w2 * row_b_w2 + lut_off_w2);
        int local_m0 = r_w2 * mpr_w2 + mb_w2 * 8;
        if (local_m0 >= mc) {
          for (int io = 0; io < k_tiles_w2; ++io)
            memset(row_dst + (size_t)io * rec_bytes_w2 + (size_t)mb_w2 * 512, 0, 512);
          continue;
        }
        int cnt = mc - local_m0; if (cnt > 8) cnt = 8;
        int glob_m0 = m0 + local_m0;
        int r_src  = glob_m0 / m_per_row_src;
        int mb_src = (glob_m0 - r_src * m_per_row_src) >> 3;
        int pair_s = r_src >> 1, rip_s = r_src & 1;
        size_t pr_off = (size_t)pair_s * pair_stride + (size_t)rip_s * r_stride
                      + (use_i8 ? ((size_t)(mb_src >> 1) * 1024 + (size_t)(mb_src & 1) * 128) : ((size_t)mb_src * 512));

        // L1D-hot per-token buffer (30 KiB for I=7680 -> fits 100% in Zen 5 48 KiB L1D cache!)
        SO4_ALIGNED(64) int8_t xq8[8][SO4_MAX_K] ;
        const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);

        for (int dm = 0; dm < cnt; ++dm) {
          SO4_ALIGNED(64) float xrot[SO4_MAX_K] ;
          __m512 vmax = _mm512_setzero_ps();
          __m512 vsc = _mm512_set1_ps(sx_in[glob_m0 + dm] * shift_scale);

          for (int b = 0; b < i_blocks128; ++b) {
            int b128_1 = b;
            int b128_3 = i_blocks128 + b;
            int np1 = b128_1 >> 2, cp1 = b128_1 & 3;
            int np3 = b128_3 >> 2, cp3 = b128_3 & 3;
            const float* rs1 = w13->rs + b128_1 * 128;
            const float* sv1 = w13->sv + b128_1 * 128;
            const float* rs3 = w13->rs + b128_3 * 128;
            const float* sv3 = w13->sv + b128_3 * 128;
            const float* su2 = w2->su + b * 128;

            const int16_t* p1s[2] = {
              y_raw + (size_t)(cp1 * 2 + 0) * col_stride + (size_t)np1 * pass_stride + pr_off,
              y_raw + (size_t)(cp1 * 2 + 1) * col_stride + (size_t)np1 * pass_stride + pr_off
            };
            const int16_t* p3s[2] = {
              y_raw + (size_t)(cp3 * 2 + 0) * col_stride + (size_t)np3 * pass_stride + pr_off,
              y_raw + (size_t)(cp3 * 2 + 1) * col_stride + (size_t)np3 * pass_stride + pr_off
            };
            __m512 v1[8], v3[8];
            for (int dc = 0; dc < 2; ++dc) {
              const int16_t* q1 = p1s[dc];
              const int16_t* q3 = p3s[dc];
              for (int nh = 0; nh < 2; ++nh) {
                for (int g = 0; g < 2; ++g) {
                  int off0 = (use_i8 ? ((nh * 2 + g) * 256) : ((nh * 4 + g * 2) * 64)) + dm * 8;
                  int off1 = off0 + 64;
                  int vi = dc * 4 + nh * 2 + g;
                  __m256i s16_1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(q1 + off0))),
                                                          _mm_loadu_si128((const __m128i*)(q1 + off1)), 1);
                  v1[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16_1)),
                                         _mm512_mul_ps(_mm512_loadu_ps(rs1 + vi * 16), vsc));
                  __m256i s16_3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(q3 + off0))),
                                                          _mm_loadu_si128((const __m128i*)(q3 + off1)), 1);
                  v3[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16_3)),
                                         _mm512_mul_ps(_mm512_loadu_ps(rs3 + vi * 16), vsc));
                }
              }
            }
            so4_fwht128_regs(v1);
            so4_fwht128_regs(v3);
            __m512 act[8];
            for (int i = 0; i < 8; ++i) {
              __m512 a1 = _mm512_mul_ps(v1[i], _mm512_loadu_ps(sv1 + i * 16));
              __m512 a3 = _mm512_mul_ps(v3[i], _mm512_loadu_ps(sv3 + i * 16));
              act[i] = _mm512_mul_ps(_mm512_mul_ps(so4_mlp_act_avx512(a1, e->mlp_act), a3), _mm512_loadu_ps(su2 + i * 16));
            }
            so4_fwht128_regs(act);
            for (int i = 0; i < 8; ++i) {
              _mm512_store_ps(xrot + b * 128 + i * 16, act[i]);
              vmax = _mm512_max_ps(vmax, _mm512_and_ps(act[i], absm));
            }
          }
          float amax = _mm512_reduce_max_ps(vmax);
          float sx = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
          sx_w2[local_m0 + dm] = sx;
          __m512 vinv = _mm512_set1_ps(1.0f / sx);
          for (int k = 0; k < I; k += 16) {
            __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
            _mm_storeu_si128((__m128i*)(xq8[dm] + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
          }
        }
        for (int dm = cnt; dm < 8; ++dm) memset(xq8[dm], 0, (size_t)I);
        for (int io = 0; io < k_tiles_w2; ++io) {
          int kt = kt_map_w2[io];
          int8_t* dst_mb = row_dst + (size_t)io * rec_bytes_w2 + (size_t)mb_w2 * 512;
          for (int kb = 0; kb < 8; ++kb) {
            int k0 = kt * 64 + kb * 8;
            int8_t* td = dst_mb + kb * 64;
            for (int dm = 0; dm < 8; ++dm) {
              uint64_t v8; memcpy(&v8, xq8[dm] + k0, 8); memcpy(td + dm * 8, &v8, 8);
            }
          }
        }
      }
    }
    if (n_rep_w2 > 1) {
      size_t x_bytes = (size_t)k_tiles_w2 * rec_bytes_w2;
      #pragma omp parallel for schedule(static)
      for (int r_w2 = 0; r_w2 < active_r_w2; ++r_w2) {
        const uint8_t* src_x = lx_w2_ptr + (size_t)r_w2 * row_b_w2 + lut_off_w2;
        for (int rp = 1; rp < n_rep_w2; ++rp) {
          memcpy(lx_w2_ptr + (size_t)r_w2 * row_b_w2 + (size_t)rp * pass_b_w2 + lut_off_w2,
                 src_x, x_bytes);
        }
        so4_flush_st(lx_w2_buf, (size_t)r_w2 * row_b_w2, row_b_w2);
      }
    } else {
      #pragma omp parallel for schedule(static)
      for (int r_w2 = 0; r_w2 < active_r_w2; ++r_w2)
        so4_flush_st(lx_w2_buf, (size_t)r_w2 * row_b_w2 + lut_off_w2, (size_t)k_tiles_w2 * rec_bytes_w2);
    }
    e->t_unpack_y += so4_now_s() - t2;

    // Dispatch w2 (slot 1 -> prefetches next_after_w2 into slot 0!) into dedicated y_pf_w2 -> unpack + fused post_ffn_norm + residual!
    so4_pf_dispatch_and_unpack(e, w2, sx_w2, mc, w2_512, w2_i8, 1, deq_w2,
                               (m0 + chunk_m_w2 >= M) ? next_after_w2 : NULL,
                               e->y_pf_w2,
                               buf_H_chunk + (size_t)m0 * e->H,
                               post_ffn_norm, h_cur_chunk + (size_t)m0 * e->H);
  }
}

// ---------- Phase 5B Mega-Fused Conv Unpack + Row-Major FIR Conv -> x_u8_opout ----------
// Unpacks conv_in (3H = [B, C, X]) directly into bx[M, H] = B*X and c[M, H] = C (saves 4 MiB write + 4 MiB read!).
static void so4_pf_unpack_conv_in(so4_engine_t* e, const so4_lin_t* lin, const float* sx,
                                  int M, void* y_dma_buf, float* bx_out, float* c_out) {
  double t2 = so4_now_s();
  int N = lin->N, H = e->H;
  int use_128 = (e->has_i8_128 && e->use_i8_128 && lin->i8_pf512_128_exec != NULL) ? 1 : 0;
  int n_passes = use_128 ? (N / 1024) : (N / 512);
  size_t y_bytes = (size_t)512 * (size_t)N * 2;
  so4_inval(y_dma_buf, 0, y_bytes);
  const int16_t* y_raw = (const int16_t*)so4_map_ptr(y_dma_buf);
  size_t half_stride = (size_t)128 * 64;
  size_t r_stride    = use_128 ? ((size_t)2 * half_stride) : half_stride;
  size_t pass_stride = (size_t)2 * r_stride;
  size_t pair_stride = (size_t)n_passes * pass_stride;
  size_t col_stride  = (size_t)2 * pair_stride;
  float shift_scale  = ((float)(1 << lin->pf_shift) / 32.0f) * 0.08838834764831845f;
  int h_b128 = H / 128;
  int active_rows = (M + 127) / 128;
  if (active_rows > 4) active_rows = 4;

  #pragma omp parallel for collapse(2) schedule(dynamic, 1)
  for (int r_idx = 0; r_idx < active_rows; ++r_idx) {
    for (int mb = 0; mb < 16; ++mb) {
      int tm0 = r_idx * 128 + mb * 8;
      if (tm0 >= M) continue;
      int cnt = M - tm0; if (cnt > 8) cnt = 8;
      int pair = r_idx >> 1, rip = r_idx & 1;
      size_t pr_off = (size_t)pair * pair_stride + (size_t)rip * r_stride
                    + (size_t)(mb >> 1) * 1024 + (size_t)(mb & 1) * 128;

      for (int b = 0; b < h_b128; ++b) {
        int bB = b, bC = h_b128 + b, bX = 2 * h_b128 + b;
        int npB = use_128 ? (bB >> 3) : (bB >> 2), cpB = bB & 3;
        int npC = use_128 ? (bC >> 3) : (bC >> 2), cpC = bC & 3;
        int npX = use_128 ? (bX >> 3) : (bX >> 2), cpX = bX & 3;
        size_t hB = use_128 ? ((size_t)((bB >> 2) & 1) * half_stride) : 0;
        size_t hC = use_128 ? ((size_t)((bC >> 2) & 1) * half_stride) : 0;
        size_t hX = use_128 ? ((size_t)((bX >> 2) & 1) * half_stride) : 0;

        const int16_t* pB[2] = {
          y_raw + (size_t)(cpB * 2 + 0) * col_stride + (size_t)npB * pass_stride + pr_off + hB,
          y_raw + (size_t)(cpB * 2 + 1) * col_stride + (size_t)npB * pass_stride + pr_off + hB
        };
        const int16_t* pC[2] = {
          y_raw + (size_t)(cpC * 2 + 0) * col_stride + (size_t)npC * pass_stride + pr_off + hC,
          y_raw + (size_t)(cpC * 2 + 1) * col_stride + (size_t)npC * pass_stride + pr_off + hC
        };
        const int16_t* pX[2] = {
          y_raw + (size_t)(cpX * 2 + 0) * col_stride + (size_t)npX * pass_stride + pr_off + hX,
          y_raw + (size_t)(cpX * 2 + 1) * col_stride + (size_t)npX * pass_stride + pr_off + hX
        };
        const float* rsB = lin->rs + bB * 128; const float* svB = lin->sv + bB * 128;
        const float* rsC = lin->rs + bC * 128; const float* svC = lin->sv + bC * 128;
        const float* rsX = lin->rs + bX * 128; const float* svX = lin->sv + bX * 128;

        for (int dm = 0; dm < cnt; ++dm) {
          int m = tm0 + dm;
          __m512 vsc = _mm512_set1_ps(sx[m] * shift_scale);
          __m512 vB[8], vX[8];
          for (int dc = 0; dc < 2; ++dc) {
            const int16_t* qB = pB[dc];
            const int16_t* qX = pX[dc];
            for (int nh = 0; nh < 2; ++nh) {
              for (int g = 0; g < 2; ++g) {
                int off0 = (nh * 2 + g) * 256 + dm * 8;
                int vi = dc * 4 + nh * 2 + g;
                __m256i sB = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(qB + off0))),
                                                     _mm_loadu_si128((const __m128i*)(qB + off0 + 64)), 1);
                __m256i sX = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(qX + off0))),
                                                     _mm_loadu_si128((const __m128i*)(qX + off0 + 64)), 1);
                vB[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(sB)), _mm512_mul_ps(_mm512_loadu_ps(rsB + vi * 16), vsc));
                vX[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(sX)), _mm512_mul_ps(_mm512_loadu_ps(rsX + vi * 16), vsc));
              }
            }
          }
          so4_fwht128_unscaled_regs(vB);
          so4_fwht128_unscaled_regs(vX);
          float* bxd = bx_out + (size_t)m * H + b * 128;
          for (int i = 0; i < 8; ++i) {
            __m512 xb = _mm512_mul_ps(vB[i], _mm512_loadu_ps(svB + i * 16));
            __m512 xx = _mm512_mul_ps(vX[i], _mm512_loadu_ps(svX + i * 16));
            _mm512_storeu_ps(bxd + i * 16, _mm512_mul_ps(xb, xx));
          }

          __m512 vC[8];
          for (int dc = 0; dc < 2; ++dc) {
            const int16_t* qC = pC[dc];
            for (int nh = 0; nh < 2; ++nh) {
              for (int g = 0; g < 2; ++g) {
                int off0 = (nh * 2 + g) * 256 + dm * 8;
                int vi = dc * 4 + nh * 2 + g;
                __m256i sC = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(qC + off0))),
                                                     _mm_loadu_si128((const __m128i*)(qC + off0 + 64)), 1);
                vC[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(sC)), _mm512_mul_ps(_mm512_loadu_ps(rsC + vi * 16), vsc));
              }
            }
          }
          so4_fwht128_unscaled_regs(vC);
          float* cd = c_out + (size_t)m * H + b * 128;
          for (int i = 0; i < 8; ++i)
            _mm512_storeu_ps(cd + i * 16, _mm512_mul_ps(vC[i], _mm512_loadu_ps(svC + i * 16)));
        }
      }
    }
  }
  e->t_unpack_y += so4_now_s() - t2;
}

// Embarrassingly Parallel Row-Major FIR Conv + L1D-Hot op_out->su + FWHT128 + x_u8_dst (ZERO bH_arr traffic!)
static void so4_pf_conv_to_u8_opout(so4_engine_t* e, int l, const float* bx_buf, const float* c_buf,
                                    int M, uint8_t* x_u8_dst, float* sx_op_out) {
  double t0 = so4_now_s();
  int H = e->H, ck = e->conv_k, ck1 = ck - 1;
  const so4_layer_t* L = &e->layers[l];
  const float* cwT = L->conv_w_T;
  const float* op_su = L->op_out.su;
  float* st = e->conv_states + (size_t)l * ck1 * H;
  int k_tiles = H / 64;
  int kt_map[256];
  so4_build_kt_map(H, kt_map);

  #pragma omp parallel for schedule(dynamic, 8)
  for (int m = 0; m < M; ++m) {
    const float* srcs[8];
    for (int k = 0; k < ck; ++k) {
      int t = m - (ck1 - k);
      srcs[k] = (t >= 0) ? (bx_buf + (size_t)t * H) : (st + (size_t)(ck1 + t) * H);
    }
    const float* cm = c_buf + (size_t)m * H;
    SO4_ALIGNED(64) float xrot[4096] ;
    SO4_ALIGNED(64) int8_t xq8[4096] ;
    __m512 vmax = _mm512_setzero_ps();
    const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    for (int b = 0; b < H; b += 128) {
      __m512 v[8];
      for (int i = 0; i < 8; ++i) {
        int off = b + i * 16;
        __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(srcs[ck1] + off), _mm512_load_ps(cwT + (size_t)ck1 * H + off));
        for (int k = 0; k < ck1; ++k)
          acc = _mm512_fmadd_ps(_mm512_loadu_ps(srcs[k] + off), _mm512_load_ps(cwT + (size_t)k * H + off), acc);
        __m512 yv = _mm512_mul_ps(_mm512_loadu_ps(cm + off), acc);
        v[i] = _mm512_mul_ps(yv, _mm512_loadu_ps(op_su + off));
      }
      so4_fwht128_unscaled_regs(v);
      for (int i = 0; i < 8; ++i) {
        _mm512_store_ps(xrot + b + i * 16, v[i]);
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
      }
    }
    float amax = _mm512_reduce_max_ps(vmax);
    float sx_u = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    sx_op_out[m] = sx_u * 0.08838834764831845f;
    __m512 vinv = _mm512_set1_ps(1.0f / sx_u);
    __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
    for (int k = 0; k < H; k += 16) {
      __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
      _mm_storeu_si128((__m128i*)(xq8 + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
    }
    const __m512i v128 = _mm512_set1_epi8((char)128);
    uint8_t* xu_dst = x_u8_dst + (size_t)m * H;
    for (int io = 0; io < k_tiles; ++io) {
      __m512i vx = _mm512_load_si512((const void*)(xq8 + kt_map[io] * 64));
      _mm512_store_si512((void*)(xu_dst + io * 64), _mm512_add_epi8(vx, v128));
    }
  }
  // Update conv_states from final ck1 tokens
  if (M >= ck1) {
    for (int k = 0; k < ck1; ++k)
      memcpy(st + (size_t)k * H, bx_buf + (size_t)(M - ck1 + k) * H, (size_t)H * sizeof(float));
  } else if (ck1 > 0) {
    int shift = ck1 - M;
    for (int k = 0; k < shift; ++k)
      memcpy(st + (size_t)k * H, st + (size_t)(k + M) * H, (size_t)H * sizeof(float));
    for (int k = 0; k < M; ++k)
      memcpy(st + (size_t)(shift + k) * H, bx_buf + (size_t)k * H, (size_t)H * sizeof(float));
  }
  double dt_c = so4_now_s() - t0;
  e->t_conv_gqa += dt_c;
  e->t_conv     += dt_c;
}

// ---------- v2/v5 Row-Major AVX-512 ShortConv + Tiled 4-Query Flash-GQA ----------
static void so4_run_conv(so4_engine_t* e, int l, const float* bcx, float* out, int M, int save_hist) {
  double t0 = so4_now_s();
  int H = e->H, ck = e->conv_k, ck1 = ck - 1;
  const float* cwT = e->layers[l].conv_w_T; // [ck, H]
  float* st = e->conv_states + (size_t)l * ck1 * H; // [ck1, H]
  float* sh = save_hist ? (e->conv_step_hist + (size_t)l * 8 * ck1 * H) : NULL;

  if (M >= 16 && !sh) {
    // Row-Major 16-Core Embarrassingly Parallel FIR Conv (ZERO 24 KiB L1D stride-aliasing, 1x sequential bcx read!)
    SO4_ALIGNED(64) float new_st[8][4096] ;
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
      const float* row_m = bcx + (size_t)m * 3 * H;
      float* dst = out + (size_t)m * H;
      for (int d = 0; d < H; d += 16) {
        __m512 bx = _mm512_mul_ps(_mm512_loadu_ps(row_m + d), _mm512_loadu_ps(row_m + 2 * H + d));
        __m512 acc = _mm512_mul_ps(bx, _mm512_load_ps(cwT + (size_t)ck1 * H + d));
        for (int k = 0; k < ck1; ++k) {
          int t = m - (ck1 - k);
          __m512 sk;
          if (t >= 0) {
            const float* rt = bcx + (size_t)t * 3 * H + d;
            sk = _mm512_mul_ps(_mm512_loadu_ps(rt), _mm512_loadu_ps(rt + 2 * H));
          } else {
            sk = _mm512_loadu_ps(st + (size_t)(ck1 + t) * H + d);
          }
          acc = _mm512_fmadd_ps(sk, _mm512_load_ps(cwT + (size_t)k * H + d), acc);
        }
        _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(row_m + H + d), acc));
        if (m >= M - ck1) {
          _mm512_store_ps(new_st[m - (M - ck1)] + d, bx);
        }
      }
    }
    for (int k = 0; k < ck1; ++k) memcpy(st + (size_t)k * H, new_st[k], (size_t)H * sizeof(float));
    double dt_c = so4_now_s() - t0;
    e->t_conv_gqa += dt_c;
    e->t_conv     += dt_c;
    return;
  }

  int n_vec = H / 16;
  #pragma omp parallel for schedule(static) if(M >= 16)
  for (int dv = 0; dv < n_vec; ++dv) {
    int d = dv * 16;
    __m512 w[8];
    for (int k = 0; k < ck; ++k) w[k] = _mm512_load_ps(cwT + (size_t)k * H + d);
    __m512 s[8];
    for (int k = 0; k < ck1; ++k) s[k] = _mm512_loadu_ps(st + (size_t)k * H + d);

    for (int m = 0; m < M; ++m) {
      const float* row = bcx + (size_t)m * 3 * H + d;
      __m512 vB = _mm512_loadu_ps(row);
      __m512 vC = _mm512_loadu_ps(row + H);
      __m512 vX = _mm512_loadu_ps(row + 2 * H);
      __m512 bx = _mm512_mul_ps(vB, vX);
      __m512 acc = _mm512_mul_ps(bx, w[ck1]);
      for (int k = 0; k < ck1; ++k) acc = _mm512_fmadd_ps(s[k], w[k], acc);
      for (int k = 0; k < ck1 - 1; ++k) s[k] = s[k + 1];
      if (ck1 > 0) s[ck1 - 1] = bx;
      _mm512_storeu_ps(out + (size_t)m * H + d, _mm512_mul_ps(vC, acc));
      if (sh) {
        float* shm = sh + (size_t)m * ck1 * H + d;
        for (int k = 0; k < ck1; ++k) _mm512_storeu_ps(shm + (size_t)k * H, s[k]);
      }
    }
    for (int k = 0; k < ck1; ++k) _mm512_storeu_ps(st + (size_t)k * H + d, s[k]);
  }
  double dt_c = so4_now_s() - t0;
  e->t_conv_gqa += dt_c;
  e->t_conv     += dt_c;
}

static void so4_run_gqa_ex(so4_engine_t* e, int l, const float* qkv, const float* x_norm,
                           const float* precomp_gate, float* out, int M, int start_pos) {
  double t0 = so4_now_s();
  const so4_layer_t* L = &e->layers[l];
  int H = e->H, nH = e->n_heads, nKV = e->n_kv, Dh = e->head_dim;
  int qd = nH * Dh, kvd = nKV * Dh, tot_qkv = qd + 2 * kvd;
  int rep = nH / nKV;
  int half = Dh / 2;
  int rope_rot = (e->rope_style == 1) ? ((L->layer_type == 1) ? e->rope_rot_sliding : e->rope_rot_full) : Dh;
  if (rope_rot <= 0 || rope_rot > Dh) rope_rot = Dh;
  int rhalf = (rope_rot / 2) & ~15;
  if (rhalf <= 0) rhalf = half;
  const float* cos_tbl = (L->layer_type == 1) ? e->rope_cos_sliding : e->rope_cos_full;
  const float* sin_tbl = (L->layer_type == 1) ? e->rope_sin_sliding : e->rope_sin_full;
  float* kc = e->k_cache[l]; // [nKV, max_seq, Dh] fallback when Dh != 128
  float* vc = e->v_cache[l]; // [nKV, max_seq, Dh]
  uint32_t* k_pack = e->k_pack_bf16[l]; // [nKV, n_blks, 64, 16] packed BF16 pairs (Dh == 128)
  uint32_t* v_pack = e->v_pack_bf16[l]; // [nKV, n_blks, 8, 8, 16] packed BF16 key-pairs (Dh == 128)
  int use_i8_kv = (Dh == 128 && e->active_bt != NULL && e->kv_int8) ? 1 : 0;
  int use_bf16 = (!use_i8_kv && Dh == 128 && (e->active_bt != NULL || (k_pack != NULL && v_pack != NULL))) ? 1 : 0;
  size_t kv_head_stride = (size_t)e->max_seq * Dh;
  int sw = (L->layer_type == 1) ? e->sliding_window : 0;
  const float* gate_src = (L->gate_proj && precomp_gate) ? precomp_gate : e->gate_buf;

  // 1. Q/K RMSNorm + RoPE + Direct BF16 or INT8 Q/K/V pack (schedule(static, 16) -> 0 false sharing!)
  uint32_t* q_bf_buf = (uint32_t*)e->q_rot; // [M, nH, 64] uint32 BF16 pairs (or [M, nH, 36] uint32 INT8 Q + scale!)
  int ai_i8 = use_i8_kv ? e->attn_layer_idx[l] : -1;
  #pragma omp parallel for schedule(static, 16) if(M >= 8)
  for (int m = 0; m < M; ++m) {
    int p = start_pos + m;
    const float* row = qkv + (size_t)m * tot_qkv;
    const float* cp = cos_tbl + (size_t)p * Dh;
    const float* sp = sin_tbl + (size_t)p * Dh;
    SO4_ALIGNED(64) float tmp[256] ;
    if (use_i8_kv) {
      __m512 c0=_mm512_loadu_ps(cp+ 0), c1=_mm512_loadu_ps(cp+16), c2=_mm512_loadu_ps(cp+32), c3=_mm512_loadu_ps(cp+48);
      __m512 c4=_mm512_loadu_ps(cp+64), c5=_mm512_loadu_ps(cp+80), c6=_mm512_loadu_ps(cp+96), c7=_mm512_loadu_ps(cp+112);
      __m512 s0=_mm512_loadu_ps(sp+ 0), s1=_mm512_loadu_ps(sp+16), s2=_mm512_loadu_ps(sp+32), s3=_mm512_loadu_ps(sp+48);
      __m512 s4=_mm512_loadu_ps(sp+64), s5=_mm512_loadu_ps(sp+80), s6=_mm512_loadu_ps(sp+96), s7=_mm512_loadu_ps(sp+112);
      SO4_ALIGNED(64) float rot[128] ;
      for (int h = 0; h < nH; ++h) {
        so4_rmsnorm_row_opt(row + h * 128, L->q_norm, tmp, 128, e->eps);
        __m512 x0=_mm512_load_ps(tmp+ 0), x1=_mm512_load_ps(tmp+16), x2=_mm512_load_ps(tmp+32), x3=_mm512_load_ps(tmp+48);
        __m512 x4=_mm512_load_ps(tmp+64), x5=_mm512_load_ps(tmp+80), x6=_mm512_load_ps(tmp+96), x7=_mm512_load_ps(tmp+112);
        _mm512_store_ps(rot+  0, _mm512_fnmadd_ps(x4,s0,_mm512_mul_ps(x0,c0)));
        _mm512_store_ps(rot+ 16, _mm512_fnmadd_ps(x5,s1,_mm512_mul_ps(x1,c1)));
        _mm512_store_ps(rot+ 32, _mm512_fnmadd_ps(x6,s2,_mm512_mul_ps(x2,c2)));
        _mm512_store_ps(rot+ 48, _mm512_fnmadd_ps(x7,s3,_mm512_mul_ps(x3,c3)));
        _mm512_store_ps(rot+ 64, _mm512_fmadd_ps (x0,s4,_mm512_mul_ps(x4,c4)));
        _mm512_store_ps(rot+ 80, _mm512_fmadd_ps (x1,s5,_mm512_mul_ps(x5,c5)));
        _mm512_store_ps(rot+ 96, _mm512_fmadd_ps (x2,s6,_mm512_mul_ps(x6,c6)));
        _mm512_store_ps(rot+112, _mm512_fmadd_ps (x3,s7,_mm512_mul_ps(x7,c7)));
        uint32_t* qrec = q_bf_buf + ((size_t)m * nH + h) * 36;
        float qs = 1.0f;
        so4_kv_i8_quant_q(rot, qrec, &qs);
        memcpy(qrec + 32, &qs, sizeof(float));
      }
      int blk = p >> 4, j = p & 15;
      int pb = e->active_bt[blk];
      for (int h = 0; h < nKV; ++h) {
        so4_rmsnorm_row_opt(row + qd + h * 128, L->k_norm, tmp, 128, e->eps);
        __m512 x0=_mm512_load_ps(tmp+ 0), x1=_mm512_load_ps(tmp+16), x2=_mm512_load_ps(tmp+32), x3=_mm512_load_ps(tmp+48);
        __m512 x4=_mm512_load_ps(tmp+64), x5=_mm512_load_ps(tmp+80), x6=_mm512_load_ps(tmp+96), x7=_mm512_load_ps(tmp+112);
        _mm512_store_ps(rot+  0, _mm512_fnmadd_ps(x4,s0,_mm512_mul_ps(x0,c0)));
        _mm512_store_ps(rot+ 16, _mm512_fnmadd_ps(x5,s1,_mm512_mul_ps(x1,c1)));
        _mm512_store_ps(rot+ 32, _mm512_fnmadd_ps(x6,s2,_mm512_mul_ps(x2,c2)));
        _mm512_store_ps(rot+ 48, _mm512_fnmadd_ps(x7,s3,_mm512_mul_ps(x3,c3)));
        _mm512_store_ps(rot+ 64, _mm512_fmadd_ps (x0,s4,_mm512_mul_ps(x4,c4)));
        _mm512_store_ps(rot+ 80, _mm512_fmadd_ps (x1,s5,_mm512_mul_ps(x5,c5)));
        _mm512_store_ps(rot+ 96, _mm512_fmadd_ps (x2,s6,_mm512_mul_ps(x6,c6)));
        _mm512_store_ps(rot+112, _mm512_fmadd_ps (x3,s7,_mm512_mul_ps(x7,c7)));
        so4_kv_i8_write_kv(e, pb, ai_i8, h, j, rot, row + qd + kvd + h * 128);
      }
    } else if (use_bf16) {
      __m512 c0=_mm512_loadu_ps(cp+ 0), c1=_mm512_loadu_ps(cp+16), c2=_mm512_loadu_ps(cp+32), c3=_mm512_loadu_ps(cp+48);
      __m512 c4=_mm512_loadu_ps(cp+64), c5=_mm512_loadu_ps(cp+80), c6=_mm512_loadu_ps(cp+96), c7=_mm512_loadu_ps(cp+112);
      __m512 s0=_mm512_loadu_ps(sp+ 0), s1=_mm512_loadu_ps(sp+16), s2=_mm512_loadu_ps(sp+32), s3=_mm512_loadu_ps(sp+48);
      __m512 s4=_mm512_loadu_ps(sp+64), s5=_mm512_loadu_ps(sp+80), s6=_mm512_loadu_ps(sp+96), s7=_mm512_loadu_ps(sp+112);
      for (int h = 0; h < nH; ++h) {
        so4_rmsnorm_row_opt(row + h * 128, L->q_norm, tmp, 128, e->eps);
        __m512 x0=_mm512_load_ps(tmp+ 0), x1=_mm512_load_ps(tmp+16), x2=_mm512_load_ps(tmp+32), x3=_mm512_load_ps(tmp+48);
        __m512 x4=_mm512_load_ps(tmp+64), x5=_mm512_load_ps(tmp+80), x6=_mm512_load_ps(tmp+96), x7=_mm512_load_ps(tmp+112);
        __m512 r0=_mm512_fnmadd_ps(x4,s0,_mm512_mul_ps(x0,c0)), r1=_mm512_fnmadd_ps(x5,s1,_mm512_mul_ps(x1,c1));
        __m512 r2=_mm512_fnmadd_ps(x6,s2,_mm512_mul_ps(x2,c2)), r3=_mm512_fnmadd_ps(x7,s3,_mm512_mul_ps(x3,c3));
        __m512 r4=_mm512_fmadd_ps (x0,s4,_mm512_mul_ps(x4,c4)), r5=_mm512_fmadd_ps (x1,s5,_mm512_mul_ps(x5,c5));
        __m512 r6=_mm512_fmadd_ps (x2,s6,_mm512_mul_ps(x6,c6)), r7=_mm512_fmadd_ps (x3,s7,_mm512_mul_ps(x7,c7));
        uint32_t* qd_bf = q_bf_buf + ((size_t)m * nH + h) * 64;
        _mm512_store_si512((void*)(qd_bf +  0), (__m512i)_mm512_cvtne2ps_pbh(r1, r0));
        _mm512_store_si512((void*)(qd_bf + 16), (__m512i)_mm512_cvtne2ps_pbh(r3, r2));
        _mm512_store_si512((void*)(qd_bf + 32), (__m512i)_mm512_cvtne2ps_pbh(r5, r4));
        _mm512_store_si512((void*)(qd_bf + 48), (__m512i)_mm512_cvtne2ps_pbh(r7, r6));
      }
      int blk = p >> 4, j = p & 15, kpair = j >> 1, khalf = j & 1;
      for (int h = 0; h < nKV; ++h) {
        so4_rmsnorm_row_opt(row + qd + h * 128, L->k_norm, tmp, 128, e->eps);
        __m512 x0=_mm512_load_ps(tmp+ 0), x1=_mm512_load_ps(tmp+16), x2=_mm512_load_ps(tmp+32), x3=_mm512_load_ps(tmp+48);
        __m512 x4=_mm512_load_ps(tmp+64), x5=_mm512_load_ps(tmp+80), x6=_mm512_load_ps(tmp+96), x7=_mm512_load_ps(tmp+112);
        __m512 r0=_mm512_fnmadd_ps(x4,s0,_mm512_mul_ps(x0,c0)), r1=_mm512_fnmadd_ps(x5,s1,_mm512_mul_ps(x1,c1));
        __m512 r2=_mm512_fnmadd_ps(x6,s2,_mm512_mul_ps(x2,c2)), r3=_mm512_fnmadd_ps(x7,s3,_mm512_mul_ps(x3,c3));
        __m512 r4=_mm512_fmadd_ps (x0,s4,_mm512_mul_ps(x4,c4)), r5=_mm512_fmadd_ps (x1,s5,_mm512_mul_ps(x5,c5));
        __m512 r6=_mm512_fmadd_ps (x2,s6,_mm512_mul_ps(x6,c6)), r7=_mm512_fmadd_ps (x3,s7,_mm512_mul_ps(x7,c7));
        SO4_ALIGNED(64) uint32_t k_pairs[64] ;
        _mm512_store_si512((void*)(k_pairs +  0), (__m512i)_mm512_cvtne2ps_pbh(r1, r0));
        _mm512_store_si512((void*)(k_pairs + 16), (__m512i)_mm512_cvtne2ps_pbh(r3, r2));
        _mm512_store_si512((void*)(k_pairs + 32), (__m512i)_mm512_cvtne2ps_pbh(r5, r4));
        _mm512_store_si512((void*)(k_pairs + 48), (__m512i)_mm512_cvtne2ps_pbh(r7, r6));
        uint32_t* kp_blk = so4_kv_k_blk(e, l, h, blk);
        for (int dp = 0; dp < 64; ++dp) kp_blk[dp * 16 + j] = k_pairs[dp];

        const float* vsrc = row + qd + kvd + h * 128;
        uint32_t* vp_blk = so4_kv_v_blk(e, l, h, blk);
        for (int d16 = 0; d16 < 8; ++d16) {
          SO4_ALIGNED(32) uint16_t v16[16] ;
          _mm256_store_si256((__m256i*)v16, (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(vsrc + d16 * 16)));
          uint16_t* dst16 = (uint16_t*)(vp_blk + (kpair * 8 + d16) * 16);
          for (int lane = 0; lane < 16; ++lane) dst16[lane * 2 + khalf] = v16[lane];
        }
      }
    } else {
      for (int h = 0; h < nH; ++h) {
        so4_rmsnorm_row_opt(row + h * Dh, L->q_norm, tmp, Dh, e->eps);
        float* dst = e->q_rot + ((size_t)m * nH + h) * Dh;
        for (int i = 0; i < rhalf; i += 16) {
          __m512 x1 = _mm512_load_ps(tmp + i), x2 = _mm512_load_ps(tmp + i + rhalf);
          __m512 c1 = _mm512_loadu_ps(cp + i), s1 = _mm512_loadu_ps(sp + i);
          __m512 c2 = _mm512_loadu_ps(cp + i + rhalf), s2 = _mm512_loadu_ps(sp + i + rhalf);
          _mm512_storeu_ps(dst + i,         _mm512_fnmadd_ps(x2, s1, _mm512_mul_ps(x1, c1)));
          _mm512_storeu_ps(dst + i + rhalf, _mm512_fmadd_ps(x1, s2, _mm512_mul_ps(x2, c2)));
        }
        if (2 * rhalf < Dh) memcpy(dst + 2 * rhalf, tmp + 2 * rhalf, (size_t)(Dh - 2 * rhalf) * sizeof(float));
      }
      for (int h = 0; h < nKV; ++h) {
        so4_rmsnorm_row_opt(row + qd + h * Dh, L->k_norm, tmp, Dh, e->eps);
        float* kd = kc + (size_t)h * kv_head_stride + (size_t)p * Dh;
        for (int i = 0; i < rhalf; i += 16) {
          __m512 x1 = _mm512_load_ps(tmp + i), x2 = _mm512_load_ps(tmp + i + rhalf);
          __m512 c1 = _mm512_loadu_ps(cp + i), s1 = _mm512_loadu_ps(sp + i);
          __m512 c2 = _mm512_loadu_ps(cp + i + rhalf), s2 = _mm512_loadu_ps(sp + i + rhalf);
          _mm512_storeu_ps(kd + i,         _mm512_fnmadd_ps(x2, s1, _mm512_mul_ps(x1, c1)));
          _mm512_storeu_ps(kd + i + rhalf, _mm512_fmadd_ps(x1, s2, _mm512_mul_ps(x2, c2)));
        }
        if (2 * rhalf < Dh) memcpy(kd + 2 * rhalf, tmp + 2 * rhalf, (size_t)(Dh - 2 * rhalf) * sizeof(float));
        memcpy(vc + (size_t)h * kv_head_stride + (size_t)p * Dh, row + qd + kvd + h * Dh, (size_t)Dh * sizeof(float));
      }
    }
    if (!L->gate_proj) {
      float* gm = e->gate_buf + (size_t)m * nH;
      for (int h = 0; h < nH; ++h) gm[h] = 1.0f;
    }
  }
  if (L->gate_proj && !precomp_gate) {
    // 4-Token Tiled AVX-512 gate_proj: load each gw[h] ONCE for 4 tokens (4x less L2 traffic!)
    int n_m4g = (M + 3) >> 2;
    #pragma omp parallel for schedule(static) if(M >= 8)
    for (int mb4 = 0; mb4 < n_m4g; ++mb4) {
      int m0 = mb4 << 2;
      int bm = M - m0; if (bm > 4) bm = 4;
      if (bm == 4) {
        const float* x0 = x_norm + (size_t)(m0 + 0) * H;
        const float* x1 = x_norm + (size_t)(m0 + 1) * H;
        const float* x2 = x_norm + (size_t)(m0 + 2) * H;
        const float* x3 = x_norm + (size_t)(m0 + 3) * H;
        for (int h = 0; h < nH; ++h) {
          const float* gw = L->gate_proj + (size_t)h * H;
          __m512 g0 = _mm512_setzero_ps(), g1 = _mm512_setzero_ps();
          __m512 g2 = _mm512_setzero_ps(), g3 = _mm512_setzero_ps();
          for (int i = 0; i < H; i += 16) {
            __m512 vw = _mm512_loadu_ps(gw + i);
            g0 = _mm512_fmadd_ps(_mm512_loadu_ps(x0 + i), vw, g0);
            g1 = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + i), vw, g1);
            g2 = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + i), vw, g2);
            g3 = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + i), vw, g3);
          }
          e->gate_buf[(size_t)(m0 + 0) * nH + h] = 1.0f / (1.0f + expf(-_mm512_reduce_add_ps(g0)));
          e->gate_buf[(size_t)(m0 + 1) * nH + h] = 1.0f / (1.0f + expf(-_mm512_reduce_add_ps(g1)));
          e->gate_buf[(size_t)(m0 + 2) * nH + h] = 1.0f / (1.0f + expf(-_mm512_reduce_add_ps(g2)));
          e->gate_buf[(size_t)(m0 + 3) * nH + h] = 1.0f / (1.0f + expf(-_mm512_reduce_add_ps(g3)));
        }
      } else {
        for (int dm = 0; dm < bm; ++dm) {
          const float* xnm = x_norm + (size_t)(m0 + dm) * H;
          float* gm = e->gate_buf + (size_t)(m0 + dm) * nH;
          for (int h = 0; h < nH; ++h) {
            const float* gw = L->gate_proj + (size_t)h * H;
            __m512 gacc = _mm512_setzero_ps();
            for (int i = 0; i < H; i += 16)
              gacc = _mm512_fmadd_ps(_mm512_loadu_ps(xnm + i), _mm512_loadu_ps(gw + i), gacc);
            gm[h] = 1.0f / (1.0f + expf(-_mm512_reduce_add_ps(gacc)));
          }
        }
      }
    }
  }

  // 2. 4.64 TFLOP/s Zen 5 AVX512-BF16 / AVX512-VNNI INT8 Flash-GQA
  float scale = 1.0f / sqrtf((float)Dh);
  if (use_i8_kv) {
    #pragma omp parallel for collapse(2) schedule(dynamic, 1) if(M * nH >= 16)
    for (int it_m = 0; it_m < M; ++it_m) {
      for (int h = 0; h < nH; ++h) {
        int m = M - 1 - it_m; // LPT reverse schedule!
        int p = start_pos + m;
        int kv_h = h / rep;
        int k_start = (sw > 0 && p >= sw) ? (p - sw + 1) : 0;
        int blk_s = k_start >> 4, blk_e = p >> 4;
        const uint32_t* qrec = q_bf_buf + ((size_t)m * nH + h) * 36;
        float q_scale = 1.0f; memcpy(&q_scale, qrec + 32, sizeof(float));
        float qs_inv = q_scale * scale;
        __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
        __m512 a4=_mm512_setzero_ps(), a5=_mm512_setzero_ps(), a6=_mm512_setzero_ps(), a7=_mm512_setzero_ps();
        float max_s = -1e30f, sum_e = 0.0f;
        for (int blk = blk_s; blk <= blk_e; ++blk) {
          int t0_k = blk << 4, t1_k = t0_k + 15;
          int pb = e->active_bt[blk];
          size_t sidx = so4_kv_i8_slot(e, pb, ai_i8, kv_h);
          __m512 vs = so4_kv_i8_qk_block(qrec, qs_inv,
                                         e->kv_k_i8_pool + sidx * 512,
                                         e->kv_k_scale_pool + sidx * 16,
                                         e->kv_k_bias_pool + sidx * 16);
          __mmask16 kmask = 0xFFFF;
          if (t0_k < k_start || t1_k > p) {
            uint16_t m16 = 0;
            for (int j = 0; j < 16; ++j) {
              int tk = t0_k + j;
              if (tk >= k_start && tk <= p) m16 |= (uint16_t)(1u << j);
            }
            kmask = m16;
          }
          if (kmask == 0) continue;
          float bmax = _mm512_mask_reduce_max_ps(kmask, vs);
          if (bmax > max_s) {
            float corr = expf(max_s - bmax);
            sum_e *= corr;
            __m512 vc = _mm512_set1_ps(corr);
            a0=_mm512_mul_ps(a0,vc); a1=_mm512_mul_ps(a1,vc); a2=_mm512_mul_ps(a2,vc); a3=_mm512_mul_ps(a3,vc);
            a4=_mm512_mul_ps(a4,vc); a5=_mm512_mul_ps(a5,vc); a6=_mm512_mul_ps(a6,vc); a7=_mm512_mul_ps(a7,vc);
            max_s = bmax;
          }
          __m512 vw = _mm512_maskz_mov_ps(kmask, so4_fast_exp_avx512(_mm512_sub_ps(vs, _mm512_set1_ps(max_s))));
          sum_e += _mm512_reduce_add_ps(vw);
          so4_kv_i8_pv_block(vw, e->kv_v_i8_pool + sidx * 512, e->kv_v_scale_pool + sidx * 16,
                             &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7);
        }
        float inv_se = gate_src[(size_t)m * nH + h] / (sum_e + 1e-12f);
        __m512 vis = _mm512_set1_ps(inv_se);
        float* dst = out + (size_t)m * qd + h * 128;
        _mm512_storeu_ps(dst +   0, _mm512_mul_ps(a0, vis)); _mm512_storeu_ps(dst +  16, _mm512_mul_ps(a1, vis));
        _mm512_storeu_ps(dst +  32, _mm512_mul_ps(a2, vis)); _mm512_storeu_ps(dst +  48, _mm512_mul_ps(a3, vis));
        _mm512_storeu_ps(dst +  64, _mm512_mul_ps(a4, vis)); _mm512_storeu_ps(dst +  80, _mm512_mul_ps(a5, vis));
        _mm512_storeu_ps(dst +  96, _mm512_mul_ps(a6, vis)); _mm512_storeu_ps(dst + 112, _mm512_mul_ps(a7, vis));
      }
    }
  } else if (use_bf16 && M >= 16 && rep == 4) {
    __m512 vscale = _mm512_set1_ps(scale);
    int n_m4 = (M + 3) >> 2;
    #pragma omp parallel for collapse(2) schedule(dynamic, 2)
    for (int it = 0; it < n_m4; ++it) {
      for (int kv_h = 0; kv_h < nKV; ++kv_h) {
        int mb4 = n_m4 - 1 - it;
        int m0 = mb4 << 2;
        int bm = M - m0; if (bm > 4) bm = 4;
        int h0 = kv_h * 4;
        int p_dm[4] = {0,0,0,0}, ks_dm[4] = {0,0,0,0};
        for (int dm = 0; dm < bm; ++dm) {
          p_dm[dm] = start_pos + m0 + dm;
          ks_dm[dm] = (sw > 0 && p_dm[dm] >= sw) ? (p_dm[dm] - sw + 1) : 0;
        }
        int blk_s = ks_dm[0] >> 4;
        int blk_e = p_dm[bm - 1] >> 4;

        const uint32_t* q_bf[4][4];
        SO4_ALIGNED(64) float acc[4][4][128] ;
        float max_s[4][4], sum_e[4][4];
        for (int dm = 0; dm < bm; ++dm) {
          for (int r = 0; r < 4; ++r) {
            q_bf[dm][r] = q_bf_buf + ((size_t)(m0 + dm) * nH + h0 + r) * 64;
            memset(acc[dm][r], 0, 128 * sizeof(float));
            max_s[dm][r] = -1e30f; sum_e[dm][r] = 0.0f;
          }
        }
        for (int blk = blk_s; blk <= blk_e; ++blk) {
          int t0_k = blk << 4, t1_k = t0_k + 15;
          const uint32_t* kp = so4_kv_k_blk(e, l, kv_h, blk);
          const uint32_t* vp = so4_kv_v_blk(e, l, kv_h, blk);

          __m512 s[4][4];
          if (bm == 4) {
            __m512 s00=_mm512_setzero_ps(),s01=_mm512_setzero_ps(),s02=_mm512_setzero_ps(),s03=_mm512_setzero_ps();
            __m512 s10=_mm512_setzero_ps(),s11=_mm512_setzero_ps(),s12=_mm512_setzero_ps(),s13=_mm512_setzero_ps();
            __m512 s20=_mm512_setzero_ps(),s21=_mm512_setzero_ps(),s22=_mm512_setzero_ps(),s23=_mm512_setzero_ps();
            __m512 s30=_mm512_setzero_ps(),s31=_mm512_setzero_ps(),s32=_mm512_setzero_ps(),s33=_mm512_setzero_ps();
            for (int dp = 0; dp < 64; ++dp) {
              __m512bh vk = (__m512bh)_mm512_load_si512((const void*)(kp + dp * 16));
              s00=_mm512_dpbf16_ps(s00,(__m512bh)_mm512_set1_epi32((int)q_bf[0][0][dp]),vk);
              s01=_mm512_dpbf16_ps(s01,(__m512bh)_mm512_set1_epi32((int)q_bf[0][1][dp]),vk);
              s02=_mm512_dpbf16_ps(s02,(__m512bh)_mm512_set1_epi32((int)q_bf[0][2][dp]),vk);
              s03=_mm512_dpbf16_ps(s03,(__m512bh)_mm512_set1_epi32((int)q_bf[0][3][dp]),vk);
              s10=_mm512_dpbf16_ps(s10,(__m512bh)_mm512_set1_epi32((int)q_bf[1][0][dp]),vk);
              s11=_mm512_dpbf16_ps(s11,(__m512bh)_mm512_set1_epi32((int)q_bf[1][1][dp]),vk);
              s12=_mm512_dpbf16_ps(s12,(__m512bh)_mm512_set1_epi32((int)q_bf[1][2][dp]),vk);
              s13=_mm512_dpbf16_ps(s13,(__m512bh)_mm512_set1_epi32((int)q_bf[1][3][dp]),vk);
              s20=_mm512_dpbf16_ps(s20,(__m512bh)_mm512_set1_epi32((int)q_bf[2][0][dp]),vk);
              s21=_mm512_dpbf16_ps(s21,(__m512bh)_mm512_set1_epi32((int)q_bf[2][1][dp]),vk);
              s22=_mm512_dpbf16_ps(s22,(__m512bh)_mm512_set1_epi32((int)q_bf[2][2][dp]),vk);
              s23=_mm512_dpbf16_ps(s23,(__m512bh)_mm512_set1_epi32((int)q_bf[2][3][dp]),vk);
              s30=_mm512_dpbf16_ps(s30,(__m512bh)_mm512_set1_epi32((int)q_bf[3][0][dp]),vk);
              s31=_mm512_dpbf16_ps(s31,(__m512bh)_mm512_set1_epi32((int)q_bf[3][1][dp]),vk);
              s32=_mm512_dpbf16_ps(s32,(__m512bh)_mm512_set1_epi32((int)q_bf[3][2][dp]),vk);
              s33=_mm512_dpbf16_ps(s33,(__m512bh)_mm512_set1_epi32((int)q_bf[3][3][dp]),vk);
            }
            s[0][0]=_mm512_mul_ps(s00,vscale); s[0][1]=_mm512_mul_ps(s01,vscale); s[0][2]=_mm512_mul_ps(s02,vscale); s[0][3]=_mm512_mul_ps(s03,vscale);
            s[1][0]=_mm512_mul_ps(s10,vscale); s[1][1]=_mm512_mul_ps(s11,vscale); s[1][2]=_mm512_mul_ps(s12,vscale); s[1][3]=_mm512_mul_ps(s13,vscale);
            s[2][0]=_mm512_mul_ps(s20,vscale); s[2][1]=_mm512_mul_ps(s21,vscale); s[2][2]=_mm512_mul_ps(s22,vscale); s[2][3]=_mm512_mul_ps(s23,vscale);
            s[3][0]=_mm512_mul_ps(s30,vscale); s[3][1]=_mm512_mul_ps(s31,vscale); s[3][2]=_mm512_mul_ps(s32,vscale); s[3][3]=_mm512_mul_ps(s33,vscale);
          } else {
            for (int dm = 0; dm < bm; ++dm)
              for (int r = 0; r < 4; ++r) s[dm][r] = _mm512_setzero_ps();
            for (int dp = 0; dp < 64; ++dp) {
              __m512bh vk = (__m512bh)_mm512_load_si512((const void*)(kp + dp * 16));
              for (int dm = 0; dm < bm; ++dm)
                for (int r = 0; r < 4; ++r)
                  s[dm][r] = _mm512_dpbf16_ps(s[dm][r], (__m512bh)_mm512_set1_epi32((int)q_bf[dm][r][dp]), vk);
            }
            for (int dm = 0; dm < bm; ++dm)
              for (int r = 0; r < 4; ++r) s[dm][r] = _mm512_mul_ps(s[dm][r], vscale);
          }

          SO4_ALIGNED(64) uint32_t w_bf[4][4][8] ;
          int all_unmasked = (t0_k >= ks_dm[bm - 1] && t1_k <= p_dm[0]) ? 1 : 0;
          for (int dm = 0; dm < bm; ++dm) {
            __mmask16 kmask = 0xFFFF;
            if (!all_unmasked) {
              uint16_t m16 = 0;
              for (int j = 0; j < 16; ++j) {
                int tk = t0_k + j;
                if (tk >= ks_dm[dm] && tk <= p_dm[dm]) m16 |= (uint16_t)(1u << j);
              }
              kmask = m16;
            }
            if (kmask == 0) {
              for (int r = 0; r < 4; ++r) memset(w_bf[dm][r], 0, 32);
              continue;
            }
            for (int r = 0; r < 4; ++r) {
              __m512 vs = s[dm][r];
              float bmax = _mm512_mask_reduce_max_ps(kmask, vs);
              if (bmax > max_s[dm][r]) {
                float corr = expf(max_s[dm][r] - bmax);
                sum_e[dm][r] *= corr;
                __m512 vcorr = _mm512_set1_ps(corr);
                for (int i = 0; i < 128; i += 16)
                  _mm512_store_ps(acc[dm][r] + i, _mm512_mul_ps(_mm512_load_ps(acc[dm][r] + i), vcorr));
                max_s[dm][r] = bmax;
              }
              __m512 vw = _mm512_maskz_mov_ps(kmask, so4_fast_exp_avx512(_mm512_sub_ps(vs, _mm512_set1_ps(max_s[dm][r]))));
              sum_e[dm][r] += _mm512_reduce_add_ps(vw);
              _mm256_store_si256((__m256i*)w_bf[dm][r], (__m256i)_mm512_cvtneps_pbh(vw));
            }
          }

          if (bm == 4) {
            for (int d16 = 0; d16 < 8; ++d16) {
              int i = d16 * 16;
              __m512 a00=_mm512_load_ps(acc[0][0]+i),a01=_mm512_load_ps(acc[0][1]+i),a02=_mm512_load_ps(acc[0][2]+i),a03=_mm512_load_ps(acc[0][3]+i);
              __m512 a10=_mm512_load_ps(acc[1][0]+i),a11=_mm512_load_ps(acc[1][1]+i),a12=_mm512_load_ps(acc[1][2]+i),a13=_mm512_load_ps(acc[1][3]+i);
              __m512 a20=_mm512_load_ps(acc[2][0]+i),a21=_mm512_load_ps(acc[2][1]+i),a22=_mm512_load_ps(acc[2][2]+i),a23=_mm512_load_ps(acc[2][3]+i);
              __m512 a30=_mm512_load_ps(acc[3][0]+i),a31=_mm512_load_ps(acc[3][1]+i),a32=_mm512_load_ps(acc[3][2]+i),a33=_mm512_load_ps(acc[3][3]+i);
              for (int kpair = 0; kpair < 8; ++kpair) {
                __m512bh vv = (__m512bh)_mm512_load_si512((const void*)(vp + (kpair * 8 + d16) * 16));
                a00=_mm512_dpbf16_ps(a00,(__m512bh)_mm512_set1_epi32((int)w_bf[0][0][kpair]),vv);
                a01=_mm512_dpbf16_ps(a01,(__m512bh)_mm512_set1_epi32((int)w_bf[0][1][kpair]),vv);
                a02=_mm512_dpbf16_ps(a02,(__m512bh)_mm512_set1_epi32((int)w_bf[0][2][kpair]),vv);
                a03=_mm512_dpbf16_ps(a03,(__m512bh)_mm512_set1_epi32((int)w_bf[0][3][kpair]),vv);
                a10=_mm512_dpbf16_ps(a10,(__m512bh)_mm512_set1_epi32((int)w_bf[1][0][kpair]),vv);
                a11=_mm512_dpbf16_ps(a11,(__m512bh)_mm512_set1_epi32((int)w_bf[1][1][kpair]),vv);
                a12=_mm512_dpbf16_ps(a12,(__m512bh)_mm512_set1_epi32((int)w_bf[1][2][kpair]),vv);
                a13=_mm512_dpbf16_ps(a13,(__m512bh)_mm512_set1_epi32((int)w_bf[1][3][kpair]),vv);
                a20=_mm512_dpbf16_ps(a20,(__m512bh)_mm512_set1_epi32((int)w_bf[2][0][kpair]),vv);
                a21=_mm512_dpbf16_ps(a21,(__m512bh)_mm512_set1_epi32((int)w_bf[2][1][kpair]),vv);
                a22=_mm512_dpbf16_ps(a22,(__m512bh)_mm512_set1_epi32((int)w_bf[2][2][kpair]),vv);
                a23=_mm512_dpbf16_ps(a23,(__m512bh)_mm512_set1_epi32((int)w_bf[2][3][kpair]),vv);
                a30=_mm512_dpbf16_ps(a30,(__m512bh)_mm512_set1_epi32((int)w_bf[3][0][kpair]),vv);
                a31=_mm512_dpbf16_ps(a31,(__m512bh)_mm512_set1_epi32((int)w_bf[3][1][kpair]),vv);
                a32=_mm512_dpbf16_ps(a32,(__m512bh)_mm512_set1_epi32((int)w_bf[3][2][kpair]),vv);
                a33=_mm512_dpbf16_ps(a33,(__m512bh)_mm512_set1_epi32((int)w_bf[3][3][kpair]),vv);
              }
              _mm512_store_ps(acc[0][0]+i,a00);_mm512_store_ps(acc[0][1]+i,a01);_mm512_store_ps(acc[0][2]+i,a02);_mm512_store_ps(acc[0][3]+i,a03);
              _mm512_store_ps(acc[1][0]+i,a10);_mm512_store_ps(acc[1][1]+i,a11);_mm512_store_ps(acc[1][2]+i,a12);_mm512_store_ps(acc[1][3]+i,a13);
              _mm512_store_ps(acc[2][0]+i,a20);_mm512_store_ps(acc[2][1]+i,a21);_mm512_store_ps(acc[2][2]+i,a22);_mm512_store_ps(acc[2][3]+i,a23);
              _mm512_store_ps(acc[3][0]+i,a30);_mm512_store_ps(acc[3][1]+i,a31);_mm512_store_ps(acc[3][2]+i,a32);_mm512_store_ps(acc[3][3]+i,a33);
            }
          } else {
            for (int dm = 0; dm < bm; ++dm) {
              for (int d16 = 0; d16 < 8; ++d16) {
                int i = d16 * 16;
                __m512 a0=_mm512_load_ps(acc[dm][0]+i), a1=_mm512_load_ps(acc[dm][1]+i);
                __m512 a2=_mm512_load_ps(acc[dm][2]+i), a3=_mm512_load_ps(acc[dm][3]+i);
                for (int kpair = 0; kpair < 8; ++kpair) {
                  __m512bh vv = (__m512bh)_mm512_load_si512((const void*)(vp + (kpair * 8 + d16) * 16));
                  a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_set1_epi32((int)w_bf[dm][0][kpair]), vv);
                  a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_set1_epi32((int)w_bf[dm][1][kpair]), vv);
                  a2 = _mm512_dpbf16_ps(a2, (__m512bh)_mm512_set1_epi32((int)w_bf[dm][2][kpair]), vv);
                  a3 = _mm512_dpbf16_ps(a3, (__m512bh)_mm512_set1_epi32((int)w_bf[dm][3][kpair]), vv);
                }
                _mm512_store_ps(acc[dm][0]+i, a0); _mm512_store_ps(acc[dm][1]+i, a1);
                _mm512_store_ps(acc[dm][2]+i, a2); _mm512_store_ps(acc[dm][3]+i, a3);
              }
            }
          }
        }
        for (int dm = 0; dm < bm; ++dm) {
          for (int r = 0; r < 4; ++r) {
            int h = h0 + r;
            float inv_se = gate_src[(size_t)(m0 + dm) * nH + h] / (sum_e[dm][r] + 1e-12f);
            __m512 vis = _mm512_set1_ps(inv_se);
            float* dst = out + (size_t)(m0 + dm) * qd + h * 128;
            for (int i = 0; i < 128; i += 16)
              _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_load_ps(acc[dm][r] + i), vis));
          }
        }
      }
    }
  } else if (use_bf16) {
    // Register-Resident AVX512-BF16 Decode / General GQA (ALL 8 acc ZMMs live in registers across all blocks!)
    __m512 vscale = _mm512_set1_ps(scale);
    #pragma omp parallel for collapse(2) schedule(static) if(M * nH >= 16)
    for (int m = 0; m < M; ++m) {
      for (int h = 0; h < nH; ++h) {
        int p = start_pos + m;
        int kv_h = h / rep;
        int k_start = (sw > 0 && p >= sw) ? (p - sw + 1) : 0;
        int blk_s = k_start >> 4, blk_e = p >> 4;
        const uint32_t* q_bf = q_bf_buf + ((size_t)m * nH + h) * 64;
        __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
        __m512 a4=_mm512_setzero_ps(), a5=_mm512_setzero_ps(), a6=_mm512_setzero_ps(), a7=_mm512_setzero_ps();
        float max_s = -1e30f, sum_e = 0.0f;

        for (int blk = blk_s; blk <= blk_e; ++blk) {
          int t0_k = blk << 4, t1_k = t0_k + 15;
          const uint32_t* kp = so4_kv_k_blk(e, l, kv_h, blk);
          const uint32_t* vp = so4_kv_v_blk(e, l, kv_h, blk);
          __m512 vs = _mm512_setzero_ps();
          for (int dp = 0; dp < 64; ++dp)
            vs = _mm512_dpbf16_ps(vs, (__m512bh)_mm512_set1_epi32((int)q_bf[dp]), (__m512bh)_mm512_load_si512((const void*)(kp + dp * 16)));
          vs = _mm512_mul_ps(vs, vscale);
          __mmask16 kmask = 0xFFFF;
          if (t0_k < k_start || t1_k > p) {
            uint16_t m16 = 0;
            for (int j = 0; j < 16; ++j) {
              int tk = t0_k + j;
              if (tk >= k_start && tk <= p) m16 |= (uint16_t)(1u << j);
            }
            kmask = m16;
          }
          if (kmask == 0) continue;
          float bmax = _mm512_mask_reduce_max_ps(kmask, vs);
          if (bmax > max_s) {
            float corr = expf(max_s - bmax);
            sum_e *= corr;
            __m512 vc = _mm512_set1_ps(corr);
            a0=_mm512_mul_ps(a0,vc); a1=_mm512_mul_ps(a1,vc); a2=_mm512_mul_ps(a2,vc); a3=_mm512_mul_ps(a3,vc);
            a4=_mm512_mul_ps(a4,vc); a5=_mm512_mul_ps(a5,vc); a6=_mm512_mul_ps(a6,vc); a7=_mm512_mul_ps(a7,vc);
            max_s = bmax;
          }
          __m512 vw = _mm512_maskz_mov_ps(kmask, so4_fast_exp_avx512(_mm512_sub_ps(vs, _mm512_set1_ps(max_s))));
          sum_e += _mm512_reduce_add_ps(vw);
          SO4_ALIGNED(32) uint32_t w_bf[8] ;
          _mm256_store_si256((__m256i*)w_bf, (__m256i)_mm512_cvtneps_pbh(vw));
          for (int kpair = 0; kpair < 8; ++kpair) {
            __m512bh vwp = (__m512bh)_mm512_set1_epi32((int)w_bf[kpair]);
            const uint32_t* vpk = vp + (size_t)kpair * 8 * 16;
            a0 = _mm512_dpbf16_ps(a0, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 0 * 16)));
            a1 = _mm512_dpbf16_ps(a1, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 1 * 16)));
            a2 = _mm512_dpbf16_ps(a2, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 2 * 16)));
            a3 = _mm512_dpbf16_ps(a3, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 3 * 16)));
            a4 = _mm512_dpbf16_ps(a4, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 4 * 16)));
            a5 = _mm512_dpbf16_ps(a5, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 5 * 16)));
            a6 = _mm512_dpbf16_ps(a6, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 6 * 16)));
            a7 = _mm512_dpbf16_ps(a7, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 7 * 16)));
          }
        }
        float inv_se = gate_src[(size_t)m * nH + h] / (sum_e + 1e-12f);
        __m512 vis = _mm512_set1_ps(inv_se);
        float* dst = out + (size_t)m * qd + h * 128;
        _mm512_storeu_ps(dst +   0, _mm512_mul_ps(a0, vis)); _mm512_storeu_ps(dst +  16, _mm512_mul_ps(a1, vis));
        _mm512_storeu_ps(dst +  32, _mm512_mul_ps(a2, vis)); _mm512_storeu_ps(dst +  48, _mm512_mul_ps(a3, vis));
        _mm512_storeu_ps(dst +  64, _mm512_mul_ps(a4, vis)); _mm512_storeu_ps(dst +  80, _mm512_mul_ps(a5, vis));
        _mm512_storeu_ps(dst +  96, _mm512_mul_ps(a6, vis)); _mm512_storeu_ps(dst + 112, _mm512_mul_ps(a7, vis));
      }
    }
  } else if (M >= 16 && rep == 4 && Dh == 128) {
    int n_m4 = (M + 3) >> 2;
    #pragma omp parallel for collapse(2) schedule(dynamic, 2)
    for (int mb4 = 0; mb4 < n_m4; ++mb4) {
      for (int kv_h = 0; kv_h < nKV; ++kv_h) {
        int m0 = mb4 << 2;
        int bm = M - m0; if (bm > 4) bm = 4;
        int h0 = kv_h * 4;
        const float* kc_h = kc + (size_t)kv_h * kv_head_stride;
        const float* vc_h = vc + (size_t)kv_h * kv_head_stride;
        int p_dm[4] = {0,0,0,0}, ks_dm[4] = {0,0,0,0};
        for (int dm = 0; dm < bm; ++dm) {
          p_dm[dm] = start_pos + m0 + dm;
          ks_dm[dm] = (sw > 0 && p_dm[dm] >= sw) ? (p_dm[dm] - sw + 1) : 0;
        }
        int k_min = ks_dm[0];
        int k_max = p_dm[bm - 1];
        int total_k = k_max - k_min + 1;

        const float* qp[4][4];
        SO4_ALIGNED(64) float acc[4][4][128] ;
        float max_s[4][4], sum_e[4][4];
        for (int dm = 0; dm < bm; ++dm) {
          for (int r = 0; r < 4; ++r) {
            qp[dm][r] = e->q_rot + ((size_t)(m0 + dm) * nH + h0 + r) * 128;
            memset(acc[dm][r], 0, 128 * sizeof(float));
            max_s[dm][r] = -1e30f; sum_e[dm][r] = 0.0f;
          }
        }
        for (int blk = 0; blk < total_k; blk += 16) {
          int bk = total_k - blk; if (bk > 16) bk = 16;
          int t0_k = k_min + blk;
          int t1_k = t0_k + bk - 1;
          SO4_ALIGNED(64) float sc_blk[4][4][16] ;

          // QK^T: Load each K[t] (8 ZMMs = 128 floats) ONCE for all bm*4 = 16 queries!
          for (int j = 0; j < bk; ++j) {
            const float* kh = kc_h + (size_t)(t0_k + j) * 128;
            __m512 k0 = _mm512_loadu_ps(kh +   0), k1 = _mm512_loadu_ps(kh +  16);
            __m512 k2 = _mm512_loadu_ps(kh +  32), k3 = _mm512_loadu_ps(kh +  48);
            __m512 k4 = _mm512_loadu_ps(kh +  64), k5 = _mm512_loadu_ps(kh +  80);
            __m512 k6 = _mm512_loadu_ps(kh +  96), k7 = _mm512_loadu_ps(kh + 112);
            for (int dm = 0; dm < bm; ++dm) {
              for (int r = 0; r < 4; ++r) {
                const float* q = qp[dm][r];
                __m512 d0 = _mm512_mul_ps(_mm512_loadu_ps(q +   0), k0);
                __m512 d1 = _mm512_mul_ps(_mm512_loadu_ps(q +  16), k1);
                d0 = _mm512_fmadd_ps(_mm512_loadu_ps(q +  32), k2, d0);
                d1 = _mm512_fmadd_ps(_mm512_loadu_ps(q +  48), k3, d1);
                d0 = _mm512_fmadd_ps(_mm512_loadu_ps(q +  64), k4, d0);
                d1 = _mm512_fmadd_ps(_mm512_loadu_ps(q +  80), k5, d1);
                d0 = _mm512_fmadd_ps(_mm512_loadu_ps(q +  96), k6, d0);
                d1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 112), k7, d1);
                sc_blk[dm][r][j] = _mm512_reduce_add_ps(_mm512_add_ps(d0, d1)) * scale;
              }
            }
          }
          for (int dm = 0; dm < bm; ++dm)
            for (int r = 0; r < 4; ++r)
              for (int j = bk; j < 16; ++j) sc_blk[dm][r][j] = -1e30f;

          // Online softmax per (dm, r) with exact causal + sliding-window 16-bit mask!
          SO4_ALIGNED(64) float w_blk[4][4][16] ;
          int all_unmasked = (t0_k >= ks_dm[bm - 1] && t1_k <= p_dm[0]) ? 1 : 0;
          __mmask16 full_m = (bk == 16) ? 0xFFFF : (uint16_t)((1u << bk) - 1u);
          for (int dm = 0; dm < bm; ++dm) {
            __mmask16 kmask = full_m;
            if (!all_unmasked) {
              uint16_t m16 = 0;
              for (int j = 0; j < bk; ++j) {
                int tk = t0_k + j;
                if (tk >= ks_dm[dm] && tk <= p_dm[dm]) m16 |= (uint16_t)(1u << j);
              }
              kmask = m16;
            }
            if (kmask == 0) {
              for (int r = 0; r < 4; ++r) memset(w_blk[dm][r], 0, 16 * sizeof(float));
              continue;
            }
            for (int r = 0; r < 4; ++r) {
              __m512 vs = _mm512_load_ps(sc_blk[dm][r]);
              float bmax = _mm512_mask_reduce_max_ps(kmask, vs);
              if (bmax > max_s[dm][r]) {
                float corr = expf(max_s[dm][r] - bmax);
                sum_e[dm][r] *= corr;
                __m512 vcorr = _mm512_set1_ps(corr);
                for (int i = 0; i < 128; i += 16)
                  _mm512_store_ps(acc[dm][r] + i, _mm512_mul_ps(_mm512_load_ps(acc[dm][r] + i), vcorr));
                max_s[dm][r] = bmax;
              }
              __m512 vw = _mm512_maskz_mov_ps(kmask, so4_fast_exp_avx512(_mm512_sub_ps(vs, _mm512_set1_ps(max_s[dm][r]))));
              sum_e[dm][r] += _mm512_reduce_add_ps(vw);
              _mm512_store_ps(w_blk[dm][r], vw);
            }
          }

          // Register-Tiled PV: keep ALL 16 accumulators (4 tokens x 4 heads = 16 ZMMs) in registers across all bk keys!
          if (bm == 4) {
            for (int i = 0; i < 128; i += 16) {
              __m512 a00=_mm512_load_ps(acc[0][0]+i), a01=_mm512_load_ps(acc[0][1]+i), a02=_mm512_load_ps(acc[0][2]+i), a03=_mm512_load_ps(acc[0][3]+i);
              __m512 a10=_mm512_load_ps(acc[1][0]+i), a11=_mm512_load_ps(acc[1][1]+i), a12=_mm512_load_ps(acc[1][2]+i), a13=_mm512_load_ps(acc[1][3]+i);
              __m512 a20=_mm512_load_ps(acc[2][0]+i), a21=_mm512_load_ps(acc[2][1]+i), a22=_mm512_load_ps(acc[2][2]+i), a23=_mm512_load_ps(acc[2][3]+i);
              __m512 a30=_mm512_load_ps(acc[3][0]+i), a31=_mm512_load_ps(acc[3][1]+i), a32=_mm512_load_ps(acc[3][2]+i), a33=_mm512_load_ps(acc[3][3]+i);
              for (int j = 0; j < bk; ++j) {
                __m512 vv = _mm512_loadu_ps(vc_h + (size_t)(t0_k + j) * 128 + i);
                a00 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[0][0][j]), vv, a00);
                a01 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[0][1][j]), vv, a01);
                a02 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[0][2][j]), vv, a02);
                a03 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[0][3][j]), vv, a03);
                a10 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[1][0][j]), vv, a10);
                a11 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[1][1][j]), vv, a11);
                a12 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[1][2][j]), vv, a12);
                a13 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[1][3][j]), vv, a13);
                a20 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[2][0][j]), vv, a20);
                a21 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[2][1][j]), vv, a21);
                a22 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[2][2][j]), vv, a22);
                a23 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[2][3][j]), vv, a23);
                a30 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[3][0][j]), vv, a30);
                a31 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[3][1][j]), vv, a31);
                a32 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[3][2][j]), vv, a32);
                a33 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[3][3][j]), vv, a33);
              }
              _mm512_store_ps(acc[0][0]+i, a00); _mm512_store_ps(acc[0][1]+i, a01); _mm512_store_ps(acc[0][2]+i, a02); _mm512_store_ps(acc[0][3]+i, a03);
              _mm512_store_ps(acc[1][0]+i, a10); _mm512_store_ps(acc[1][1]+i, a11); _mm512_store_ps(acc[1][2]+i, a12); _mm512_store_ps(acc[1][3]+i, a13);
              _mm512_store_ps(acc[2][0]+i, a20); _mm512_store_ps(acc[2][1]+i, a21); _mm512_store_ps(acc[2][2]+i, a22); _mm512_store_ps(acc[2][3]+i, a23);
              _mm512_store_ps(acc[3][0]+i, a30); _mm512_store_ps(acc[3][1]+i, a31); _mm512_store_ps(acc[3][2]+i, a32); _mm512_store_ps(acc[3][3]+i, a33);
            }
          } else {
            for (int dm = 0; dm < bm; ++dm) {
              for (int i = 0; i < 128; i += 32) {
                __m512 a00=_mm512_load_ps(acc[dm][0]+i), a01=_mm512_load_ps(acc[dm][0]+i+16);
                __m512 a10=_mm512_load_ps(acc[dm][1]+i), a11=_mm512_load_ps(acc[dm][1]+i+16);
                __m512 a20=_mm512_load_ps(acc[dm][2]+i), a21=_mm512_load_ps(acc[dm][2]+i+16);
                __m512 a30=_mm512_load_ps(acc[dm][3]+i), a31=_mm512_load_ps(acc[dm][3]+i+16);
                for (int j = 0; j < bk; ++j) {
                  const float* vh = vc_h + (size_t)(t0_k + j) * 128 + i;
                  __m512 v0 = _mm512_loadu_ps(vh), v1 = _mm512_loadu_ps(vh + 16);
                  a00 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[dm][0][j]), v0, a00); a01 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[dm][0][j]), v1, a01);
                  a10 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[dm][1][j]), v0, a10); a11 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[dm][1][j]), v1, a11);
                  a20 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[dm][2][j]), v0, a20); a21 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[dm][2][j]), v1, a21);
                  a30 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[dm][3][j]), v0, a30); a31 = _mm512_fmadd_ps(_mm512_set1_ps(w_blk[dm][3][j]), v1, a31);
                }
                _mm512_store_ps(acc[dm][0]+i, a00); _mm512_store_ps(acc[dm][0]+i+16, a01);
                _mm512_store_ps(acc[dm][1]+i, a10); _mm512_store_ps(acc[dm][1]+i+16, a11);
                _mm512_store_ps(acc[dm][2]+i, a20); _mm512_store_ps(acc[dm][2]+i+16, a21);
                _mm512_store_ps(acc[dm][3]+i, a30); _mm512_store_ps(acc[dm][3]+i+16, a31);
              }
            }
          }
        }
        for (int dm = 0; dm < bm; ++dm) {
          for (int r = 0; r < 4; ++r) {
            int h = h0 + r;
            float inv_se = gate_src[(size_t)(m0 + dm) * nH + h] / (sum_e[dm][r] + 1e-12f);
            __m512 vis = _mm512_set1_ps(inv_se);
            float* dst = out + (size_t)(m0 + dm) * qd + h * 128;
            for (int i = 0; i < 128; i += 16)
              _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_load_ps(acc[dm][r] + i), vis));
          }
        }
      }
    }
  } else if (M >= 8 && rep <= 8) {
    #pragma omp parallel for collapse(2) schedule(dynamic, 4)
    for (int m = 0; m < M; ++m) {
      for (int kv_h = 0; kv_h < nKV; ++kv_h) {
        int p = start_pos + m;
        int k_start = (sw > 0 && p >= sw) ? (p - sw + 1) : 0;
        int h0 = kv_h * rep;
        const float* kc_h = kc + (size_t)kv_h * kv_head_stride;
        const float* vc_h = vc + (size_t)kv_h * kv_head_stride;
        const float* q_ptrs[8];
        SO4_ALIGNED(64) float acc[8][256] ;
        float max_s[8], sum_e[8];
        for (int r = 0; r < rep; ++r) {
          q_ptrs[r] = e->q_rot + ((size_t)m * nH + h0 + r) * Dh;
          memset(acc[r], 0, (size_t)Dh * sizeof(float));
          max_s[r] = -1e30f; sum_e[r] = 0.0f;
        }
        int total_k = p - k_start + 1;
        for (int blk = 0; blk < total_k; blk += 16) {
          int bk = total_k - blk; if (bk > 16) bk = 16;
          int t0_k = k_start + blk;
          SO4_ALIGNED(64) float sc_blk[8][16] ;
          if (rep == 4) {
            const float* q0 = q_ptrs[0]; const float* q1 = q_ptrs[1];
            const float* q2 = q_ptrs[2]; const float* q3 = q_ptrs[3];
            for (int j = 0; j < bk; ++j) {
              const float* kh = kc_h + (size_t)(t0_k + j) * Dh;
              __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps(), d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
              for (int i = 0; i < Dh; i += 16) {
                __m512 vk = _mm512_loadu_ps(kh + i);
                d0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + i), vk, d0);
                d1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + i), vk, d1);
                d2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + i), vk, d2);
                d3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + i), vk, d3);
              }
              sc_blk[0][j] = _mm512_reduce_add_ps(d0) * scale;
              sc_blk[1][j] = _mm512_reduce_add_ps(d1) * scale;
              sc_blk[2][j] = _mm512_reduce_add_ps(d2) * scale;
              sc_blk[3][j] = _mm512_reduce_add_ps(d3) * scale;
            }
          } else {
            for (int j = 0; j < bk; ++j) {
              const float* kh = kc_h + (size_t)(t0_k + j) * Dh;
              for (int r = 0; r < rep; ++r) {
                const float* qh = q_ptrs[r];
                __m512 da = _mm512_setzero_ps();
                for (int i = 0; i < Dh; i += 16)
                  da = _mm512_fmadd_ps(_mm512_loadu_ps(qh + i), _mm512_loadu_ps(kh + i), da);
                sc_blk[r][j] = _mm512_reduce_add_ps(da) * scale;
              }
            }
          }
          for (int j = bk; j < 16; ++j)
            for (int r = 0; r < rep; ++r) sc_blk[r][j] = -1e30f;

          SO4_ALIGNED(64) float w_blk[8][16] ;
          __mmask16 kmask = (bk == 16) ? 0xFFFF : (uint16_t)((1u << bk) - 1u);
          for (int r = 0; r < rep; ++r) {
            __m512 vs = _mm512_load_ps(sc_blk[r]);
            float bmax = _mm512_mask_reduce_max_ps(kmask, vs);
            float nmax = (bmax > max_s[r]) ? bmax : max_s[r];
            if (nmax > max_s[r]) {
              float corr = expf(max_s[r] - nmax);
              sum_e[r] *= corr;
              __m512 vcorr = _mm512_set1_ps(corr);
              for (int i = 0; i < Dh; i += 16)
                _mm512_store_ps(acc[r] + i, _mm512_mul_ps(_mm512_load_ps(acc[r] + i), vcorr));
              max_s[r] = nmax;
            }
            __m512 vw = _mm512_maskz_mov_ps(kmask, so4_fast_exp_avx512(_mm512_sub_ps(vs, _mm512_set1_ps(max_s[r]))));
            sum_e[r] += _mm512_reduce_add_ps(vw);
            _mm512_store_ps(w_blk[r], vw);
          }
          if (rep == 4) {
            // Register-tiled PV: keep 2x16 = 32 dims x 4 heads (8 ZMMs) in registers across all bk keys (16x less L1D traffic!)
            for (int i = 0; i < Dh; i += 32) {
              __m512 a00 = _mm512_load_ps(acc[0] + i), a01 = _mm512_load_ps(acc[0] + i + 16);
              __m512 a10 = _mm512_load_ps(acc[1] + i), a11 = _mm512_load_ps(acc[1] + i + 16);
              __m512 a20 = _mm512_load_ps(acc[2] + i), a21 = _mm512_load_ps(acc[2] + i + 16);
              __m512 a30 = _mm512_load_ps(acc[3] + i), a31 = _mm512_load_ps(acc[3] + i + 16);
              for (int j = 0; j < bk; ++j) {
                const float* vh = vc_h + (size_t)(t0_k + j) * Dh + i;
                __m512 v0 = _mm512_loadu_ps(vh), v1 = _mm512_loadu_ps(vh + 16);
                __m512 w0 = _mm512_set1_ps(w_blk[0][j]), w1 = _mm512_set1_ps(w_blk[1][j]);
                __m512 w2 = _mm512_set1_ps(w_blk[2][j]), w3 = _mm512_set1_ps(w_blk[3][j]);
                a00 = _mm512_fmadd_ps(w0, v0, a00); a01 = _mm512_fmadd_ps(w0, v1, a01);
                a10 = _mm512_fmadd_ps(w1, v0, a10); a11 = _mm512_fmadd_ps(w1, v1, a11);
                a20 = _mm512_fmadd_ps(w2, v0, a20); a21 = _mm512_fmadd_ps(w2, v1, a21);
                a30 = _mm512_fmadd_ps(w3, v0, a30); a31 = _mm512_fmadd_ps(w3, v1, a31);
              }
              _mm512_store_ps(acc[0] + i, a00); _mm512_store_ps(acc[0] + i + 16, a01);
              _mm512_store_ps(acc[1] + i, a10); _mm512_store_ps(acc[1] + i + 16, a11);
              _mm512_store_ps(acc[2] + i, a20); _mm512_store_ps(acc[2] + i + 16, a21);
              _mm512_store_ps(acc[3] + i, a30); _mm512_store_ps(acc[3] + i + 16, a31);
            }
          } else {
            for (int j = 0; j < bk; ++j) {
              const float* vh = vc_h + (size_t)(t0_k + j) * Dh;
              for (int r = 0; r < rep; ++r) {
                __m512 vw = _mm512_set1_ps(w_blk[r][j]);
                for (int i = 0; i < Dh; i += 16)
                  _mm512_store_ps(acc[r] + i, _mm512_fmadd_ps(vw, _mm512_loadu_ps(vh + i), _mm512_load_ps(acc[r] + i)));
              }
            }
          }
        }
        for (int r = 0; r < rep; ++r) {
          int h = h0 + r;
          float inv_se = gate_src[(size_t)m * nH + h] / (sum_e[r] + 1e-12f);
          __m512 vis = _mm512_set1_ps(inv_se);
          float* dst = out + (size_t)m * qd + h * Dh;
          for (int i = 0; i < Dh; i += 16)
            _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_load_ps(acc[r] + i), vis));
        }
      }
    }
  } else {
    // M < 8 (Decode): parallelize over all (m, h) across threads with 16-key vectorized blocks!
    #pragma omp parallel for collapse(2) schedule(static) if(M * nH >= 16)
    for (int m = 0; m < M; ++m) {
      for (int h = 0; h < nH; ++h) {
        int p = start_pos + m;
        int kv_h = h / rep;
        const float* kc_h = kc + (size_t)kv_h * kv_head_stride;
        const float* vc_h = vc + (size_t)kv_h * kv_head_stride;
        int k_start = (sw > 0 && p >= sw) ? (p - sw + 1) : 0;
        const float* qh = e->q_rot + ((size_t)m * nH + h) * Dh;
        SO4_ALIGNED(64) float acc[256] ;
        memset(acc, 0, (size_t)Dh * sizeof(float));
        float max_s = -1e30f, sum_e = 0.0f;
        int total_k = p - k_start + 1;
        for (int blk = 0; blk < total_k; blk += 16) {
          int bk = total_k - blk; if (bk > 16) bk = 16;
          int t0_k = k_start + blk;
          SO4_ALIGNED(64) float sc_blk[16] ;
          for (int j = 0; j < bk; ++j) {
            const float* kh = kc_h + (size_t)(t0_k + j) * Dh;
            __m512 da = _mm512_setzero_ps();
            for (int i = 0; i < Dh; i += 16)
              da = _mm512_fmadd_ps(_mm512_loadu_ps(qh + i), _mm512_loadu_ps(kh + i), da);
            sc_blk[j] = _mm512_reduce_add_ps(da) * scale;
          }
          for (int j = bk; j < 16; ++j) sc_blk[j] = -1e30f;
          __mmask16 kmask = (bk == 16) ? 0xFFFF : (uint16_t)((1u << bk) - 1u);
          __m512 vs = _mm512_load_ps(sc_blk);
          float bmax = _mm512_mask_reduce_max_ps(kmask, vs);
          if (bmax > max_s) {
            float corr = expf(max_s - bmax);
            sum_e *= corr;
            __m512 vcorr = _mm512_set1_ps(corr);
            for (int i = 0; i < Dh; i += 16)
              _mm512_store_ps(acc + i, _mm512_mul_ps(_mm512_load_ps(acc + i), vcorr));
            max_s = bmax;
          }
          __m512 vw = _mm512_maskz_mov_ps(kmask, so4_fast_exp_avx512(_mm512_sub_ps(vs, _mm512_set1_ps(max_s))));
          sum_e += _mm512_reduce_add_ps(vw);
          SO4_ALIGNED(64) float w_blk[16] ;
          _mm512_store_ps(w_blk, vw);
          for (int j = 0; j < bk; ++j) {
            const float* vh = vc_h + (size_t)(t0_k + j) * Dh;
            __m512 vwj = _mm512_set1_ps(w_blk[j]);
            for (int i = 0; i < Dh; i += 16)
              _mm512_store_ps(acc + i, _mm512_fmadd_ps(vwj, _mm512_loadu_ps(vh + i), _mm512_load_ps(acc + i)));
          }
        }
        float inv_se = gate_src[(size_t)m * nH + h] / (sum_e + 1e-12f);
        __m512 vis = _mm512_set1_ps(inv_se);
        float* dst = out + (size_t)m * qd + h * Dh;
        for (int i = 0; i < Dh; i += 16)
          _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_load_ps(acc + i), vis));
      }
    }
  }
  double dt_g = so4_now_s() - t0;
  e->t_conv_gqa += dt_g;
  e->t_gqa      += dt_g;
}

static inline void so4_run_gqa(so4_engine_t* e, int l, const float* qkv, const float* x_norm, float* out, int M, int start_pos) {
  so4_run_gqa_ex(e, l, qkv, x_norm, NULL, out, M, start_pos);
}

// ---------- Phase 5D Mega-Fused Attention Unpack (NPU qkv -> q_bf + k_pack + v_pack) & GQA -> x_u8_opout ----------
static inline void so4_transpose_16x16_u32(const uint32_t src[16][64], int dp0, uint32_t* dst_base) {
  __m512i r[16];
  for (int j = 0; j < 16; ++j) r[j] = _mm512_load_si512((const void*)(src[j] + dp0));
  __m512i a[16];
  for (int k = 0; k < 8; ++k) {
    a[2 * k + 0] = _mm512_unpacklo_epi32(r[2 * k], r[2 * k + 1]);
    a[2 * k + 1] = _mm512_unpackhi_epi32(r[2 * k], r[2 * k + 1]);
  }
  __m512i b[16];
  for (int g = 0; g < 4; ++g) {
    b[g * 4 + 0] = _mm512_unpacklo_epi64(a[g * 4 + 0], a[g * 4 + 2]);
    b[g * 4 + 1] = _mm512_unpackhi_epi64(a[g * 4 + 0], a[g * 4 + 2]);
    b[g * 4 + 2] = _mm512_unpacklo_epi64(a[g * 4 + 1], a[g * 4 + 3]);
    b[g * 4 + 3] = _mm512_unpackhi_epi64(a[g * 4 + 1], a[g * 4 + 3]);
  }
  for (int q = 0; q < 4; ++q) {
    __m512i c0 = _mm512_shuffle_i32x4(b[0 * 4 + q], b[1 * 4 + q], 0x88);
    __m512i c1 = _mm512_shuffle_i32x4(b[0 * 4 + q], b[1 * 4 + q], 0xDD);
    __m512i c2 = _mm512_shuffle_i32x4(b[2 * 4 + q], b[3 * 4 + q], 0x88);
    __m512i c3 = _mm512_shuffle_i32x4(b[2 * 4 + q], b[3 * 4 + q], 0xDD);
    _mm512_store_si512((void*)(dst_base + (size_t)(dp0 +  0 + q) * 16), _mm512_shuffle_i32x4(c0, c2, 0x88));
    _mm512_store_si512((void*)(dst_base + (size_t)(dp0 +  4 + q) * 16), _mm512_shuffle_i32x4(c1, c3, 0x88));
    _mm512_store_si512((void*)(dst_base + (size_t)(dp0 +  8 + q) * 16), _mm512_shuffle_i32x4(c0, c2, 0xDD));
    _mm512_store_si512((void*)(dst_base + (size_t)(dp0 + 12 + q) * 16), _mm512_shuffle_i32x4(c1, c3, 0xDD));
  }
}

// Unpacks NPU qkv (3072 = 16Q+4K+4V, Dh=128) directly into q_bf_buf + AVX-512 vectorized k_pack/v_pack (ZERO 6 MiB buf_op_in!)
static void so4_pf_unpack_qkv_bf16(so4_engine_t* e, int l, const float* sx, int M, int start_pos, void* y_dma_buf) {
  double t2 = so4_now_s();
  const so4_layer_t* L = &e->layers[l];
  const so4_lin_t* lin = &L->op_in;
  int N = lin->N, nH = e->n_heads, nKV = e->n_kv;
  int n_passes = N / 1024;
  size_t y_bytes = (size_t)512 * (size_t)N * 2;
  so4_inval(y_dma_buf, 0, y_bytes);
  const int16_t* y_raw = (const int16_t*)so4_map_ptr(y_dma_buf);
  size_t half_stride = (size_t)128 * 64;
  size_t r_stride    = (size_t)2 * half_stride;
  size_t pass_stride = (size_t)2 * r_stride;
  size_t pair_stride = (size_t)n_passes * pass_stride;
  size_t col_stride  = (size_t)2 * pair_stride;
  float shift_scale  = ((float)(1 << lin->pf_shift) / 32.0f) * 0.08838834764831845f;
  const float* cos_tbl = (L->layer_type == 1) ? e->rope_cos_sliding : e->rope_cos_full;
  const float* sin_tbl = (L->layer_type == 1) ? e->rope_sin_sliding : e->rope_sin_full;
  uint32_t* q_bf_buf = (uint32_t*)e->q_rot;
  int active_rows = (M + 127) / 128;
  if (active_rows > 4) active_rows = 4;
  const float inv128 = 1.0f / 128.0f;

  #pragma omp parallel for collapse(2) schedule(dynamic, 1)
  for (int r_idx = 0; r_idx < active_rows; ++r_idx) {
    for (int mp = 0; mp < 8; ++mp) {
      int tm0_16 = r_idx * 128 + mp * 16;
      if (tm0_16 >= M) continue;
      int cnt16 = M - tm0_16; if (cnt16 > 16) cnt16 = 16;
      int pair = r_idx >> 1, rip = r_idx & 1;
      size_t mp_off = (size_t)pair * pair_stride + (size_t)rip * r_stride + (size_t)mp * 1024;
      int blk = (start_pos + tm0_16) >> 4;

      SO4_ALIGNED(64) uint32_t k_tmp[4][16][64]  ;
      SO4_ALIGNED(64) uint16_t v_tmp[4][16][128] ;

      // Loop m_half (0..1) -> head h -> dm (0..7): keeps y_raw, rs, sv 100% L1D-hot across all 8 tokens!
      for (int m_half = 0; m_half < 2; ++m_half) {
        int j0 = m_half * 8;
        if (j0 >= cnt16) break;
        int cnt8 = cnt16 - j0; if (cnt8 > 8) cnt8 = 8;
        size_t pr_off = mp_off + (size_t)m_half * 128;
        float vsc_arr[8];
        const float* cp_arr[8];
        const float* sp_arr[8];
        for (int dm = 0; dm < cnt8; ++dm) {
          int m = tm0_16 + j0 + dm;
          int p = start_pos + m;
          vsc_arr[dm] = sx[m] * shift_scale;
          cp_arr[dm] = cos_tbl + (size_t)p * 128;
          sp_arr[dm] = sin_tbl + (size_t)p * 128;
        }
        // 16 Q heads (b = 0..15)
        for (int h = 0; h < nH; ++h) {
          int b = h;
          int np = b >> 3, cp_c = b & 3;
          size_t h_off = (size_t)((b >> 2) & 1) * half_stride;
          const int16_t* p0 = y_raw + (size_t)(cp_c * 2 + 0) * col_stride + (size_t)np * pass_stride + pr_off + h_off;
          const int16_t* p1 = y_raw + (size_t)(cp_c * 2 + 1) * col_stride + (size_t)np * pass_stride + pr_off + h_off;
          const float* rs = lin->rs + b * 128;
          const float* sv = lin->sv + b * 128;
          for (int dm = 0; dm < cnt8; ++dm) {
            int m = tm0_16 + j0 + dm;
            __m512 vsc = _mm512_set1_ps(vsc_arr[dm]);
            __m512 v[8];
            for (int dc = 0; dc < 2; ++dc) {
              const int16_t* q = (dc == 0) ? p0 : p1;
              for (int nh = 0; nh < 2; ++nh) {
                for (int g = 0; g < 2; ++g) {
                  int off0 = (nh * 2 + g) * 256 + dm * 8;
                  int vi = dc * 4 + nh * 2 + g;
                  __m256i s16 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(q + off0))),
                                                        _mm_loadu_si128((const __m128i*)(q + off0 + 64)), 1);
                  v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16)), _mm512_mul_ps(_mm512_loadu_ps(rs + vi * 16), vsc));
                }
              }
            }
            so4_fwht128_unscaled_regs(v);
            __m512 sq0 = _mm512_setzero_ps(), sq1 = _mm512_setzero_ps();
            for (int i = 0; i < 8; i += 2) {
              v[i]   = _mm512_mul_ps(v[i],   _mm512_loadu_ps(sv + i * 16));
              v[i+1] = _mm512_mul_ps(v[i+1], _mm512_loadu_ps(sv + (i + 1) * 16));
              sq0 = _mm512_fmadd_ps(v[i],   v[i],   sq0);
              sq1 = _mm512_fmadd_ps(v[i+1], v[i+1], sq1);
            }
            __m512 vinv = _mm512_set1_ps(1.0f / sqrtf(_mm512_reduce_add_ps(_mm512_add_ps(sq0, sq1)) * inv128 + e->eps));
            for (int i = 0; i < 8; ++i) v[i] = _mm512_mul_ps(_mm512_mul_ps(v[i], vinv), _mm512_loadu_ps(L->q_norm + i * 16));
            const float* cp = cp_arr[dm];
            const float* sp = sp_arr[dm];
            __m512 r0=_mm512_fnmadd_ps(v[4],_mm512_loadu_ps(sp+ 0),_mm512_mul_ps(v[0],_mm512_loadu_ps(cp+ 0)));
            __m512 r1=_mm512_fnmadd_ps(v[5],_mm512_loadu_ps(sp+16),_mm512_mul_ps(v[1],_mm512_loadu_ps(cp+16)));
            __m512 r2=_mm512_fnmadd_ps(v[6],_mm512_loadu_ps(sp+32),_mm512_mul_ps(v[2],_mm512_loadu_ps(cp+32)));
            __m512 r3=_mm512_fnmadd_ps(v[7],_mm512_loadu_ps(sp+48),_mm512_mul_ps(v[3],_mm512_loadu_ps(cp+48)));
            __m512 r4=_mm512_fmadd_ps (v[0],_mm512_loadu_ps(sp+64),_mm512_mul_ps(v[4],_mm512_loadu_ps(cp+64)));
            __m512 r5=_mm512_fmadd_ps (v[1],_mm512_loadu_ps(sp+80),_mm512_mul_ps(v[5],_mm512_loadu_ps(cp+80)));
            __m512 r6=_mm512_fmadd_ps (v[2],_mm512_loadu_ps(sp+96),_mm512_mul_ps(v[6],_mm512_loadu_ps(cp+96)));
            __m512 r7=_mm512_fmadd_ps (v[3],_mm512_loadu_ps(sp+112),_mm512_mul_ps(v[7],_mm512_loadu_ps(cp+112)));
            uint32_t* qd_bf = q_bf_buf + ((size_t)m * nH + h) * 64;
            _mm512_store_si512((void*)(qd_bf +  0), (__m512i)_mm512_cvtne2ps_pbh(r1, r0));
            _mm512_store_si512((void*)(qd_bf + 16), (__m512i)_mm512_cvtne2ps_pbh(r3, r2));
            _mm512_store_si512((void*)(qd_bf + 32), (__m512i)_mm512_cvtne2ps_pbh(r5, r4));
            _mm512_store_si512((void*)(qd_bf + 48), (__m512i)_mm512_cvtne2ps_pbh(r7, r6));
          }
        }
        // 4 K heads (b = nH .. nH+nKV-1)
        for (int h = 0; h < nKV; ++h) {
          int b = nH + h;
          int np = b >> 3, cp_c = b & 3;
          size_t h_off = (size_t)((b >> 2) & 1) * half_stride;
          const int16_t* p0 = y_raw + (size_t)(cp_c * 2 + 0) * col_stride + (size_t)np * pass_stride + pr_off + h_off;
          const int16_t* p1 = y_raw + (size_t)(cp_c * 2 + 1) * col_stride + (size_t)np * pass_stride + pr_off + h_off;
          const float* rs = lin->rs + b * 128;
          const float* sv = lin->sv + b * 128;
          for (int dm = 0; dm < cnt8; ++dm) {
            int j = j0 + dm;
            __m512 vsc = _mm512_set1_ps(vsc_arr[dm]);
            __m512 v[8];
            for (int dc = 0; dc < 2; ++dc) {
              const int16_t* q = (dc == 0) ? p0 : p1;
              for (int nh = 0; nh < 2; ++nh) {
                for (int g = 0; g < 2; ++g) {
                  int off0 = (nh * 2 + g) * 256 + dm * 8;
                  int vi = dc * 4 + nh * 2 + g;
                  __m256i s16 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(q + off0))),
                                                        _mm_loadu_si128((const __m128i*)(q + off0 + 64)), 1);
                  v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16)), _mm512_mul_ps(_mm512_loadu_ps(rs + vi * 16), vsc));
                }
              }
            }
            so4_fwht128_unscaled_regs(v);
            __m512 sq0 = _mm512_setzero_ps(), sq1 = _mm512_setzero_ps();
            for (int i = 0; i < 8; i += 2) {
              v[i]   = _mm512_mul_ps(v[i],   _mm512_loadu_ps(sv + i * 16));
              v[i+1] = _mm512_mul_ps(v[i+1], _mm512_loadu_ps(sv + (i + 1) * 16));
              sq0 = _mm512_fmadd_ps(v[i],   v[i],   sq0);
              sq1 = _mm512_fmadd_ps(v[i+1], v[i+1], sq1);
            }
            __m512 vinv = _mm512_set1_ps(1.0f / sqrtf(_mm512_reduce_add_ps(_mm512_add_ps(sq0, sq1)) * inv128 + e->eps));
            for (int i = 0; i < 8; ++i) v[i] = _mm512_mul_ps(_mm512_mul_ps(v[i], vinv), _mm512_loadu_ps(L->k_norm + i * 16));
            const float* cp = cp_arr[dm];
            const float* sp = sp_arr[dm];
            __m512 r0=_mm512_fnmadd_ps(v[4],_mm512_loadu_ps(sp+ 0),_mm512_mul_ps(v[0],_mm512_loadu_ps(cp+ 0)));
            __m512 r1=_mm512_fnmadd_ps(v[5],_mm512_loadu_ps(sp+16),_mm512_mul_ps(v[1],_mm512_loadu_ps(cp+16)));
            __m512 r2=_mm512_fnmadd_ps(v[6],_mm512_loadu_ps(sp+32),_mm512_mul_ps(v[2],_mm512_loadu_ps(cp+32)));
            __m512 r3=_mm512_fnmadd_ps(v[7],_mm512_loadu_ps(sp+48),_mm512_mul_ps(v[3],_mm512_loadu_ps(cp+48)));
            __m512 r4=_mm512_fmadd_ps (v[0],_mm512_loadu_ps(sp+64),_mm512_mul_ps(v[4],_mm512_loadu_ps(cp+64)));
            __m512 r5=_mm512_fmadd_ps (v[1],_mm512_loadu_ps(sp+80),_mm512_mul_ps(v[5],_mm512_loadu_ps(cp+80)));
            __m512 r6=_mm512_fmadd_ps (v[2],_mm512_loadu_ps(sp+96),_mm512_mul_ps(v[6],_mm512_loadu_ps(cp+96)));
            __m512 r7=_mm512_fmadd_ps (v[3],_mm512_loadu_ps(sp+112),_mm512_mul_ps(v[7],_mm512_loadu_ps(cp+112)));
            _mm512_store_si512((void*)(k_tmp[h][j] +  0), (__m512i)_mm512_cvtne2ps_pbh(r1, r0));
            _mm512_store_si512((void*)(k_tmp[h][j] + 16), (__m512i)_mm512_cvtne2ps_pbh(r3, r2));
            _mm512_store_si512((void*)(k_tmp[h][j] + 32), (__m512i)_mm512_cvtne2ps_pbh(r5, r4));
            _mm512_store_si512((void*)(k_tmp[h][j] + 48), (__m512i)_mm512_cvtne2ps_pbh(r7, r6));
          }
        }
        // 4 V heads (b = nH+nKV .. nH+2*nKV-1)
        for (int h = 0; h < nKV; ++h) {
          int b = nH + nKV + h;
          int np = b >> 3, cp_c = b & 3;
          size_t h_off = (size_t)((b >> 2) & 1) * half_stride;
          const int16_t* p0 = y_raw + (size_t)(cp_c * 2 + 0) * col_stride + (size_t)np * pass_stride + pr_off + h_off;
          const int16_t* p1 = y_raw + (size_t)(cp_c * 2 + 1) * col_stride + (size_t)np * pass_stride + pr_off + h_off;
          const float* rs = lin->rs + b * 128;
          const float* sv = lin->sv + b * 128;
          for (int dm = 0; dm < cnt8; ++dm) {
            int j = j0 + dm;
            __m512 vsc = _mm512_set1_ps(vsc_arr[dm]);
            __m512 v[8];
            for (int dc = 0; dc < 2; ++dc) {
              const int16_t* q = (dc == 0) ? p0 : p1;
              for (int nh = 0; nh < 2; ++nh) {
                for (int g = 0; g < 2; ++g) {
                  int off0 = (nh * 2 + g) * 256 + dm * 8;
                  int vi = dc * 4 + nh * 2 + g;
                  __m256i s16 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(q + off0))),
                                                        _mm_loadu_si128((const __m128i*)(q + off0 + 64)), 1);
                  v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16)), _mm512_mul_ps(_mm512_loadu_ps(rs + vi * 16), vsc));
                }
              }
            }
            so4_fwht128_unscaled_regs(v);
            for (int i = 0; i < 8; ++i) {
              __m512 vv = _mm512_mul_ps(v[i], _mm512_loadu_ps(sv + i * 16));
              _mm256_store_si256((__m256i*)(v_tmp[h][j] + i * 16), (__m256i)_mm512_cvtneps_pbh(vv));
            }
          }
        }
      }
      for (int h = 0; h < nKV; ++h) {
        for (int j = cnt16; j < 16; ++j) {
          memset(k_tmp[h][j], 0, 64 * sizeof(uint32_t));
          memset(v_tmp[h][j], 0, 128 * sizeof(uint16_t));
        }
        uint32_t* kp_blk = so4_kv_k_blk(e, l, h, blk);
        for (int dp0 = 0; dp0 < 64; dp0 += 16)
          so4_transpose_16x16_u32(k_tmp[h], dp0, kp_blk);
        uint32_t* vp_blk = so4_kv_v_blk(e, l, h, blk);
        for (int kpair = 0; kpair < 8; ++kpair) {
          const uint16_t* v0 = v_tmp[h][2 * kpair + 0];
          const uint16_t* v1 = v_tmp[h][2 * kpair + 1];
          for (int d16 = 0; d16 < 8; ++d16) {
            __m512i lo = _mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i*)(v0 + d16 * 16)));
            __m512i hi = _mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i*)(v1 + d16 * 16)));
            _mm512_store_si512((void*)(vp_blk + (kpair * 8 + d16) * 16), _mm512_or_si512(lo, _mm512_slli_epi32(hi, 16)));
          }
        }
      }
    }
  }
  e->t_unpack_y += so4_now_s() - t2;
}

// Mega-Fused AVX512-BF16 Flash-GQA -> L1D-hot op_out->su + FWHT128 + x_u8_dst (ZERO 4 MiB bH_arr traffic, LPT reverse schedule!)
static void so4_pf_gqa_bf16_to_u8_opout(so4_engine_t* e, int l, const float* precomp_gate,
                                        int M, int start_pos, uint8_t* x_u8_dst, float* sx_op_out) {
  double t0 = so4_now_s();
  const so4_layer_t* L = &e->layers[l];
  int H = e->H, nH = e->n_heads, nKV = e->n_kv;
  const uint32_t* q_bf_buf = (const uint32_t*)e->q_rot;
  const float* op_su = L->op_out.su;
  const float* gate_src = (L->gate_proj && precomp_gate) ? precomp_gate : NULL;
  int sw = (L->layer_type == 1) ? e->sliding_window : 0;
  float scale = 1.0f / sqrtf(128.0f);
  int k_tiles = H / 64;
  int kt_map[256];
  so4_build_kt_map(H, kt_map);
  int n_m4 = (M + 3) >> 2;

  #pragma omp parallel for schedule(dynamic, 1)
  for (int it = 0; it < n_m4; ++it) {
    int mb4 = n_m4 - 1 - it;
    int m0 = mb4 << 2;
    int bm = M - m0; if (bm > 4) bm = 4;
    int p_dm[4] = {0,0,0,0}, ks_dm[4] = {0,0,0,0};
    for (int dm = 0; dm < bm; ++dm) {
      p_dm[dm] = start_pos + m0 + dm;
      ks_dm[dm] = (sw > 0 && p_dm[dm] >= sw) ? (p_dm[dm] - sw + 1) : 0;
    }
    int blk_s = ks_dm[0] >> 4;
    int blk_e = p_dm[bm - 1] >> 4;
    __m512 vscale = _mm512_set1_ps(scale);
    const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    SO4_ALIGNED(64) float xrot[4][2048] ;
    __m512 vmax[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };

    for (int kv_h = 0; kv_h < nKV; ++kv_h) {
      int h0 = kv_h * 4;
      const uint32_t* q_bf[4][4];
      SO4_ALIGNED(64) float acc[4][4][128] ;
      float max_s[4][4], sum_e[4][4];
      for (int dm = 0; dm < bm; ++dm) {
        for (int r = 0; r < 4; ++r) {
          q_bf[dm][r] = q_bf_buf + ((size_t)(m0 + dm) * nH + h0 + r) * 64;
          memset(acc[dm][r], 0, 128 * sizeof(float));
          max_s[dm][r] = -1e30f; sum_e[dm][r] = 0.0f;
        }
      }
      for (int blk = blk_s; blk <= blk_e; ++blk) {
        int t0_k = blk << 4, t1_k = t0_k + 15;
        const uint32_t* kp = so4_kv_k_blk(e, l, kv_h, blk);
        const uint32_t* vp = so4_kv_v_blk(e, l, kv_h, blk);

        __m512 s[4][4];
        if (bm == 4) {
          __m512 s00=_mm512_setzero_ps(),s01=_mm512_setzero_ps(),s02=_mm512_setzero_ps(),s03=_mm512_setzero_ps();
          __m512 s10=_mm512_setzero_ps(),s11=_mm512_setzero_ps(),s12=_mm512_setzero_ps(),s13=_mm512_setzero_ps();
          __m512 s20=_mm512_setzero_ps(),s21=_mm512_setzero_ps(),s22=_mm512_setzero_ps(),s23=_mm512_setzero_ps();
          __m512 s30=_mm512_setzero_ps(),s31=_mm512_setzero_ps(),s32=_mm512_setzero_ps(),s33=_mm512_setzero_ps();
          for (int dp = 0; dp < 64; ++dp) {
            __m512bh vk = (__m512bh)_mm512_load_si512((const void*)(kp + dp * 16));
            s00=_mm512_dpbf16_ps(s00,(__m512bh)_mm512_set1_epi32((int)q_bf[0][0][dp]),vk);
            s01=_mm512_dpbf16_ps(s01,(__m512bh)_mm512_set1_epi32((int)q_bf[0][1][dp]),vk);
            s02=_mm512_dpbf16_ps(s02,(__m512bh)_mm512_set1_epi32((int)q_bf[0][2][dp]),vk);
            s03=_mm512_dpbf16_ps(s03,(__m512bh)_mm512_set1_epi32((int)q_bf[0][3][dp]),vk);
            s10=_mm512_dpbf16_ps(s10,(__m512bh)_mm512_set1_epi32((int)q_bf[1][0][dp]),vk);
            s11=_mm512_dpbf16_ps(s11,(__m512bh)_mm512_set1_epi32((int)q_bf[1][1][dp]),vk);
            s12=_mm512_dpbf16_ps(s12,(__m512bh)_mm512_set1_epi32((int)q_bf[1][2][dp]),vk);
            s13=_mm512_dpbf16_ps(s13,(__m512bh)_mm512_set1_epi32((int)q_bf[1][3][dp]),vk);
            s20=_mm512_dpbf16_ps(s20,(__m512bh)_mm512_set1_epi32((int)q_bf[2][0][dp]),vk);
            s21=_mm512_dpbf16_ps(s21,(__m512bh)_mm512_set1_epi32((int)q_bf[2][1][dp]),vk);
            s22=_mm512_dpbf16_ps(s22,(__m512bh)_mm512_set1_epi32((int)q_bf[2][2][dp]),vk);
            s23=_mm512_dpbf16_ps(s23,(__m512bh)_mm512_set1_epi32((int)q_bf[2][3][dp]),vk);
            s30=_mm512_dpbf16_ps(s30,(__m512bh)_mm512_set1_epi32((int)q_bf[3][0][dp]),vk);
            s31=_mm512_dpbf16_ps(s31,(__m512bh)_mm512_set1_epi32((int)q_bf[3][1][dp]),vk);
            s32=_mm512_dpbf16_ps(s32,(__m512bh)_mm512_set1_epi32((int)q_bf[3][2][dp]),vk);
            s33=_mm512_dpbf16_ps(s33,(__m512bh)_mm512_set1_epi32((int)q_bf[3][3][dp]),vk);
          }
          s[0][0]=_mm512_mul_ps(s00,vscale); s[0][1]=_mm512_mul_ps(s01,vscale); s[0][2]=_mm512_mul_ps(s02,vscale); s[0][3]=_mm512_mul_ps(s03,vscale);
          s[1][0]=_mm512_mul_ps(s10,vscale); s[1][1]=_mm512_mul_ps(s11,vscale); s[1][2]=_mm512_mul_ps(s12,vscale); s[1][3]=_mm512_mul_ps(s13,vscale);
          s[2][0]=_mm512_mul_ps(s20,vscale); s[2][1]=_mm512_mul_ps(s21,vscale); s[2][2]=_mm512_mul_ps(s22,vscale); s[2][3]=_mm512_mul_ps(s23,vscale);
          s[3][0]=_mm512_mul_ps(s30,vscale); s[3][1]=_mm512_mul_ps(s31,vscale); s[3][2]=_mm512_mul_ps(s32,vscale); s[3][3]=_mm512_mul_ps(s33,vscale);
        } else {
          for (int dm = 0; dm < bm; ++dm)
            for (int r = 0; r < 4; ++r) s[dm][r] = _mm512_setzero_ps();
          for (int dp = 0; dp < 64; ++dp) {
            __m512bh vk = (__m512bh)_mm512_load_si512((const void*)(kp + dp * 16));
            for (int dm = 0; dm < bm; ++dm)
              for (int r = 0; r < 4; ++r)
                s[dm][r] = _mm512_dpbf16_ps(s[dm][r], (__m512bh)_mm512_set1_epi32((int)q_bf[dm][r][dp]), vk);
          }
          for (int dm = 0; dm < bm; ++dm)
            for (int r = 0; r < 4; ++r) s[dm][r] = _mm512_mul_ps(s[dm][r], vscale);
        }

        SO4_ALIGNED(64) uint32_t w_bf[4][4][8] ;
        int all_unmasked = (t0_k >= ks_dm[bm - 1] && t1_k <= p_dm[0]) ? 1 : 0;
        for (int dm = 0; dm < bm; ++dm) {
          __mmask16 kmask = 0xFFFF;
          if (!all_unmasked) {
            uint16_t m16 = 0;
            for (int j = 0; j < 16; ++j) {
              int tk = t0_k + j;
              if (tk >= ks_dm[dm] && tk <= p_dm[dm]) m16 |= (uint16_t)(1u << j);
            }
            kmask = m16;
          }
          if (kmask == 0) {
            for (int r = 0; r < 4; ++r) memset(w_bf[dm][r], 0, 32);
            continue;
          }
          for (int r = 0; r < 4; ++r) {
            __m512 vs = s[dm][r];
            float bmax = _mm512_mask_reduce_max_ps(kmask, vs);
            if (bmax > max_s[dm][r]) {
              float corr = expf(max_s[dm][r] - bmax);
              sum_e[dm][r] *= corr;
              __m512 vcorr = _mm512_set1_ps(corr);
              for (int i = 0; i < 128; i += 16)
                _mm512_store_ps(acc[dm][r] + i, _mm512_mul_ps(_mm512_load_ps(acc[dm][r] + i), vcorr));
              max_s[dm][r] = bmax;
            }
            __m512 vw = _mm512_maskz_mov_ps(kmask, so4_fast_exp_avx512(_mm512_sub_ps(vs, _mm512_set1_ps(max_s[dm][r]))));
            sum_e[dm][r] += _mm512_reduce_add_ps(vw);
            _mm256_store_si256((__m256i*)w_bf[dm][r], (__m256i)_mm512_cvtneps_pbh(vw));
          }
        }

        if (bm == 4) {
          for (int d16 = 0; d16 < 8; ++d16) {
            int i = d16 * 16;
            __m512 a00=_mm512_load_ps(acc[0][0]+i),a01=_mm512_load_ps(acc[0][1]+i),a02=_mm512_load_ps(acc[0][2]+i),a03=_mm512_load_ps(acc[0][3]+i);
            __m512 a10=_mm512_load_ps(acc[1][0]+i),a11=_mm512_load_ps(acc[1][1]+i),a12=_mm512_load_ps(acc[1][2]+i),a13=_mm512_load_ps(acc[1][3]+i);
            __m512 a20=_mm512_load_ps(acc[2][0]+i),a21=_mm512_load_ps(acc[2][1]+i),a22=_mm512_load_ps(acc[2][2]+i),a23=_mm512_load_ps(acc[2][3]+i);
            __m512 a30=_mm512_load_ps(acc[3][0]+i),a31=_mm512_load_ps(acc[3][1]+i),a32=_mm512_load_ps(acc[3][2]+i),a33=_mm512_load_ps(acc[3][3]+i);
            for (int kpair = 0; kpair < 8; ++kpair) {
              __m512bh vv = (__m512bh)_mm512_load_si512((const void*)(vp + (kpair * 8 + d16) * 16));
              a00=_mm512_dpbf16_ps(a00,(__m512bh)_mm512_set1_epi32((int)w_bf[0][0][kpair]),vv);
              a01=_mm512_dpbf16_ps(a01,(__m512bh)_mm512_set1_epi32((int)w_bf[0][1][kpair]),vv);
              a02=_mm512_dpbf16_ps(a02,(__m512bh)_mm512_set1_epi32((int)w_bf[0][2][kpair]),vv);
              a03=_mm512_dpbf16_ps(a03,(__m512bh)_mm512_set1_epi32((int)w_bf[0][3][kpair]),vv);
              a10=_mm512_dpbf16_ps(a10,(__m512bh)_mm512_set1_epi32((int)w_bf[1][0][kpair]),vv);
              a11=_mm512_dpbf16_ps(a11,(__m512bh)_mm512_set1_epi32((int)w_bf[1][1][kpair]),vv);
              a12=_mm512_dpbf16_ps(a12,(__m512bh)_mm512_set1_epi32((int)w_bf[1][2][kpair]),vv);
              a13=_mm512_dpbf16_ps(a13,(__m512bh)_mm512_set1_epi32((int)w_bf[1][3][kpair]),vv);
              a20=_mm512_dpbf16_ps(a20,(__m512bh)_mm512_set1_epi32((int)w_bf[2][0][kpair]),vv);
              a21=_mm512_dpbf16_ps(a21,(__m512bh)_mm512_set1_epi32((int)w_bf[2][1][kpair]),vv);
              a22=_mm512_dpbf16_ps(a22,(__m512bh)_mm512_set1_epi32((int)w_bf[2][2][kpair]),vv);
              a23=_mm512_dpbf16_ps(a23,(__m512bh)_mm512_set1_epi32((int)w_bf[2][3][kpair]),vv);
              a30=_mm512_dpbf16_ps(a30,(__m512bh)_mm512_set1_epi32((int)w_bf[3][0][kpair]),vv);
              a31=_mm512_dpbf16_ps(a31,(__m512bh)_mm512_set1_epi32((int)w_bf[3][1][kpair]),vv);
              a32=_mm512_dpbf16_ps(a32,(__m512bh)_mm512_set1_epi32((int)w_bf[3][2][kpair]),vv);
              a33=_mm512_dpbf16_ps(a33,(__m512bh)_mm512_set1_epi32((int)w_bf[3][3][kpair]),vv);
            }
            _mm512_store_ps(acc[0][0]+i,a00);_mm512_store_ps(acc[0][1]+i,a01);_mm512_store_ps(acc[0][2]+i,a02);_mm512_store_ps(acc[0][3]+i,a03);
            _mm512_store_ps(acc[1][0]+i,a10);_mm512_store_ps(acc[1][1]+i,a11);_mm512_store_ps(acc[1][2]+i,a12);_mm512_store_ps(acc[1][3]+i,a13);
            _mm512_store_ps(acc[2][0]+i,a20);_mm512_store_ps(acc[2][1]+i,a21);_mm512_store_ps(acc[2][2]+i,a22);_mm512_store_ps(acc[2][3]+i,a23);
            _mm512_store_ps(acc[3][0]+i,a30);_mm512_store_ps(acc[3][1]+i,a31);_mm512_store_ps(acc[3][2]+i,a32);_mm512_store_ps(acc[3][3]+i,a33);
          }
        } else {
          for (int dm = 0; dm < bm; ++dm) {
            for (int d16 = 0; d16 < 8; ++d16) {
              int i = d16 * 16;
              __m512 a0=_mm512_load_ps(acc[dm][0]+i), a1=_mm512_load_ps(acc[dm][1]+i);
              __m512 a2=_mm512_load_ps(acc[dm][2]+i), a3=_mm512_load_ps(acc[dm][3]+i);
              for (int kpair = 0; kpair < 8; ++kpair) {
                __m512bh vv = (__m512bh)_mm512_load_si512((const void*)(vp + (kpair * 8 + d16) * 16));
                a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_set1_epi32((int)w_bf[dm][0][kpair]), vv);
                a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_set1_epi32((int)w_bf[dm][1][kpair]), vv);
                a2 = _mm512_dpbf16_ps(a2, (__m512bh)_mm512_set1_epi32((int)w_bf[dm][2][kpair]), vv);
                a3 = _mm512_dpbf16_ps(a3, (__m512bh)_mm512_set1_epi32((int)w_bf[dm][3][kpair]), vv);
              }
              _mm512_store_ps(acc[dm][0]+i, a0); _mm512_store_ps(acc[dm][1]+i, a1);
              _mm512_store_ps(acc[dm][2]+i, a2); _mm512_store_ps(acc[dm][3]+i, a3);
            }
          }
        }
      }
      // L1D-hot Fused Epilogue per head (1 head = 1 exact FWHT128 block!)
      for (int dm = 0; dm < bm; ++dm) {
        __m512 vm = vmax[dm];
        for (int r = 0; r < 4; ++r) {
          int h = h0 + r;
          float gv = gate_src ? gate_src[(size_t)(m0 + dm) * nH + h] : 1.0f;
          __m512 vis = _mm512_set1_ps(gv / (sum_e[dm][r] + 1e-12f));
          const float* su_h = op_su + h * 128;
          __m512 v[8];
          for (int i = 0; i < 8; ++i)
            v[i] = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(acc[dm][r] + i * 16), vis), _mm512_loadu_ps(su_h + i * 16));
          so4_fwht128_unscaled_regs(v);
          float* xd = xrot[dm] + h * 128;
          for (int i = 0; i < 8; ++i) {
            _mm512_store_ps(xd + i * 16, v[i]);
            vm = _mm512_max_ps(vm, _mm512_and_ps(v[i], absm));
          }
        }
        vmax[dm] = vm;
      }
    }
    const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
    const __m512i v128 = _mm512_set1_epi8((char)128);
    for (int dm = 0; dm < bm; ++dm) {
      int m = m0 + dm;
      float amax = _mm512_reduce_max_ps(vmax[dm]);
      float sx_u = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
      sx_op_out[m] = sx_u * 0.08838834764831845f;
      __m512 vinv = _mm512_set1_ps(1.0f / sx_u);
      SO4_ALIGNED(64) int8_t xq8[2048] ;
      for (int k = 0; k < H; k += 16) {
        __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot[dm] + k), vinv), vlo), vhi);
        _mm_storeu_si128((__m128i*)(xq8 + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
      }
      uint8_t* xu_dst = x_u8_dst + (size_t)m * H;
      for (int io = 0; io < k_tiles; ++io) {
        __m512i vx = _mm512_load_si512((const void*)(xq8 + kt_map[io] * 64));
        _mm512_store_si512((void*)(xu_dst + io * 64), _mm512_add_epi8(vx, v128));
      }
    }
  }
  double dt_g = so4_now_s() - t0;
  e->t_conv_gqa += dt_g;
  e->t_gqa      += dt_g;
}

// ---------- Public Forward Entrypoints: Decode (M=1..8) and Prefill (M=1..max_seq) ----------
static void so4_engine_step_m8_impl(so4_engine_t* e, const float* emb_in, int M,
                                    float* logits_out, int* argmax_out, float* hidden_out) {
  if (M <= 0) return;
  int H = e->H, I = e->I;
  memcpy(e->h_cur, emb_in, (size_t)M * H * sizeof(float));
  int start_pos = e->pos;

  for (int l = 0; l < e->n_layers; ++l) {
    const so4_layer_t* L = &e->layers[l];
    double tn0 = so4_now_s();
    for (int m = 0; m < M; ++m) so4_rmsnorm_row(e->h_cur + m * H, L->op_norm, e->h_norm + m * H, H, e->eps);
    e->t_norm_act += so4_now_s() - tn0;

    so4_dec_linear(e, &L->op_in, e->h_norm, e->buf_op_in, M);
    if (L->layer_type == 0)
      so4_run_conv(e, l, e->buf_op_in, e->buf_H, M, (M > 1 && M <= 8) ? 1 : 0);
    else
      so4_run_gqa(e, l, e->buf_op_in, e->h_norm, e->buf_H, M, start_pos);

    so4_dec_linear(e, &L->op_out, e->buf_H, e->h_norm, M);
    tn0 = so4_now_s();
    for (int m = 0; m < M; ++m) {
      float* ym = e->h_norm + m * H;
      if (e->use_sandwich) so4_rmsnorm_row(ym, L->post_op_norm, ym, H, e->eps);
      float* hm = e->h_cur + m * H;
      for (int i = 0; i < H; i += 16)
        _mm512_storeu_ps(hm + i, _mm512_add_ps(_mm512_loadu_ps(hm + i), _mm512_loadu_ps(ym + i)));
      so4_rmsnorm_row(hm, L->ffn_norm, e->h_norm + m * H, H, e->eps);
    }
    e->t_norm_act += so4_now_s() - tn0;

    so4_dec_linear(e, &L->w13, e->h_norm, e->buf_2I, M);
    tn0 = so4_now_s();
    for (int m = 0; m < M; ++m) {
      const float* w1 = e->buf_2I + (size_t)m * 2 * I;
      const float* w3 = w1 + I;
      float* dst = e->buf_I + (size_t)m * I;
      for (int i = 0; i < I; i += 16)
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(so4_mlp_act_avx512(_mm512_loadu_ps(w1 + i), e->mlp_act), _mm512_loadu_ps(w3 + i)));
    }
    e->t_norm_act += so4_now_s() - tn0;

    so4_dec_linear(e, &L->w2, e->buf_I, e->buf_H, M);
    tn0 = so4_now_s();
    for (int m = 0; m < M; ++m) {
      float* ym = e->buf_H + m * H;
      if (e->use_sandwich) so4_rmsnorm_row(ym, L->post_ffn_norm, ym, H, e->eps);
      float* hm = e->h_cur + m * H;
      for (int i = 0; i < H; i += 16)
        _mm512_storeu_ps(hm + i, _mm512_add_ps(_mm512_loadu_ps(hm + i), _mm512_loadu_ps(ym + i)));
    }
    e->t_norm_act += so4_now_s() - tn0;
  }

  e->pos += M;
  for (int m = 0; m < M; ++m) so4_rmsnorm_row(e->h_cur + m * H, e->emb_norm, e->h_norm + m * H, H, e->eps);
  if (hidden_out) memcpy(hidden_out, e->h_norm, (size_t)M * H * sizeof(float));
  if (e->lm_head.dec_exec && (logits_out || argmax_out)) {
    so4_dec_lm_head(e, e->h_norm, M, logits_out, argmax_out);
  }
}

void so4_engine_step_m8(void* handle, const float* emb_in, int M, float* logits_out, int* argmax_out) {
  so4_engine_step_m8_impl((so4_engine_t*)handle, emb_in, M, logits_out, argmax_out, NULL);
}

static void so4_pf_prep_opin_chunk(so4_engine_t* e, const so4_layer_t* L,
                                   const float* h_c, int Mc, int x_slot, float* gate_dst, float* sx_out) {
  int nu8 = so4_lin_pf_split_active(e, &L->op_in);
  const float* gp = (L->layer_type != 0 && L->gate_proj) ? L->gate_proj : NULL;
  so4_pf_prep_x_slot_ex(e, h_c, L->op_norm, L->op_in.su, gp, gp ? gate_dst : NULL, Mc, e->H, 1, 1, x_slot, nu8, sx_out);
}

static inline void so4_pf_wait_npu(so4_engine_t* e, uint64_t sem) {
  double tw = so4_now_s();
  xdna_wait(e->ctx, sem);
  e->t_npu += so4_now_s() - tw;
}

// Hardware-chained + Concurrent Split-N Zen 5 6x4 VNNI transition step (100% race-free!):
//  1. If chaining enabled: queue nxt_lin on NPU timeline wait_sem=cur_sem BEFORE cur_lin finishes!
//  2. If cur_lin has Split-N enabled: run 9.34 TOP/s Zen 5 6x4 VNNI tail on cur_in_s/cur_ws concurrently!
//  3. Wait for cur_sem (guarantees NPU & CPU are both done reading cur_ws), then launch next background deq into cur_ws!
static inline uint64_t so4_pf_chain_step(
    so4_engine_t* e,
    uint64_t cur_sem, const so4_lin_t* cur_lin, int cur_in_s, int cur_ws, int cur_mc,
    const so4_lin_t* nxt_lin, int nxt_s, int nxt_ws, int wait_nxt_deq,
    const so4_lin_t* deq_after_wait_lin, int deq_after_wait_slot) {
  int cur_sp = so4_lin_pf_split_active(e, cur_lin);
  uint64_t sem_next = 0;
  if (nxt_lin && e->pf_chain_enabled) {
    if (wait_nxt_deq) so4_deq_wait(e);
    sem_next = so4_pf_submit_i8_ex(e, nxt_lin, nxt_s, nxt_ws, nxt_s, 0, NULL, cur_sem);
  }
  if (cur_sp) {
    so4_pf_z5_vnni_6x4(e, cur_lin, cur_in_s, cur_ws, cur_in_s, cur_mc);
  }
  so4_pf_wait_npu(e, cur_sem);
  if (nxt_lin && !e->pf_chain_enabled) {
    if (wait_nxt_deq) so4_deq_wait(e);
    if (deq_after_wait_lin) so4_deq_start(e, deq_after_wait_lin, deq_after_wait_slot);
    sem_next = so4_pf_submit_i8_ex(e, nxt_lin, nxt_s, nxt_ws, nxt_s, 0, NULL, 0);
  } else if (deq_after_wait_lin) {
    so4_deq_start(e, deq_after_wait_lin, deq_after_wait_slot);
  }
  return sem_next;
}

// Phase 5 Zero-Stall Heterogeneous NPU + Zen 5 Super-Pipeline (pf_opout_cpu == 1, n_chunks == 2 or 4!):
//  - Moves ALL 24 op_out (2048x2048 conv_out + o_proj) OFF NPU onto 9.26 TOP/s Zen 5 6x4 VNNI with FUSED post_op_norm + resid + PrepX(w13)!
//  - Eliminates 48 NPU dispatches (-18.2 ms NPU!) AND hides 100% of heavy GQA(last_c) + op_out(1) BEHIND w13(0) on NPU!
//  - Only 3 NPU weight matrices per layer (op_in -> w13 -> w2) ping-ponging across w_i8_buf[w_in] and w_i8_buf[w_in^1]!
static void so4_pf_run_async_pipe_v5(so4_engine_t* e, int Ms, int n_chunks, int super_pos) {
  int H = e->H;
  float sx_a[4][512], sx_b[4][512], sx_w2[4][512], sx_op[4][512];
  int Mc_arr[4];
  float* h_arr[4];
  float* bH_arr[4];
  uint8_t* xu_op[4];
  for (int c = 0; c < n_chunks; ++c) {
    int m_off = c * 512;
    int mc = Ms - m_off; if (mc > 512) mc = 512;
    Mc_arr[c] = mc;
    h_arr[c]  = e->h_cur + (size_t)m_off * H;
    bH_arr[c] = e->buf_H + (size_t)m_off * H;
    xu_op[c]  = e->x_u8_opout + (size_t)c * 512 * H;
  }
  float* gate_slot[2] = {e->gate_buf, e->gate_buf_b};
  int last_c = n_chunks - 1;

  // Prologue: deq(L0.op_in -> w[0]), PrepX(L0.op_in, c=0 -> slot 0), submit L0.op_in(0) + start deq(L0.w13 -> w[1])!
  int w_in = 0;
  so4_deq_start(e, &e->layers[0].op_in, w_in);
  so4_pf_prep_opin_chunk(e, &e->layers[0], h_arr[0], Mc_arr[0], 0, gate_slot[0], sx_a[0]);
  uint64_t sem = so4_pf_submit_i8(e, &e->layers[0].op_in, 0, w_in, 0, 1, &e->layers[0].w13);
  int in_s = 0;

  for (int l = 0; l < e->n_layers; ++l) {
    const so4_layer_t* L = &e->layers[l];
    const so4_lin_t* next_l_op_in = (l + 1 < e->n_layers) ? &e->layers[l + 1].op_in : NULL;
    const float* post_ffn = e->use_sandwich ? L->post_ffn_norm : NULL;
    int sp_in  = so4_lin_pf_split_active(e, &L->op_in);
    int sp_w13 = so4_lin_pf_split_active(e, &L->w13);
    int w_13 = w_in ^ 1;
    int w_2  = w_in;
    int fuse_conv = ((n_chunks == 2 || n_chunks == 4) && L->layer_type == 0 && !sp_in) ? 1 : 0;
    int fuse_attn = ((n_chunks == 2 || n_chunks == 4) && L->layer_type != 0 && !sp_in && e->head_dim == 128 &&
                     e->n_kv == 4 && (e->n_heads / e->n_kv) == 4 && e->H == 2048 &&
                     ((e->active_bt != NULL && !e->kv_int8) || (e->active_bt == NULL && e->k_pack_bf16[l] != NULL && e->v_pack_bf16[l] != NULL)) &&
                     (super_pos & 15) == 0) ? 1 : 0;
    int fused_op  = (fuse_conv || fuse_attn) ? 1 : 0;

    // PHASE A: op_in(0 .. last_c) -> directly chains to w13(0)!
    for (int c = 0; c < n_chunks; ++c) {
      int fs = in_s ^ 1;
      if (c == 0) {
        if (l > 0) {
          const so4_layer_t* Lp = &e->layers[l - 1];
          so4_pf_unpack_y_buf(e, &Lp->w2, sx_w2[last_c], Mc_arr[last_c], 1, 1, e->y_pf_slot[fs],
                              bH_arr[last_c], e->use_sandwich ? Lp->post_ffn_norm : NULL, h_arr[last_c]);
        }
        // Hide L->op_out SO4->W_vnni64 dequant (0.075ms) inside idle op_in(0) window instead of op_in(1)!
        double td0 = so4_now_s();
        so4_deq_full_vnni_omp(e, &L->op_out, e->w_vnni_opout);
        e->t_prep_x += so4_now_s() - td0;
      }
      if (c > 0) {
        if (fuse_conv) {
          so4_pf_unpack_conv_in(e, &L->op_in, sx_a[c - 1], Mc_arr[c - 1], e->y_pf_slot[fs],
                                e->buf_op_in, e->buf_op_in + (size_t)Mc_arr[c - 1] * H);
          so4_pf_conv_to_u8_opout(e, l, e->buf_op_in, e->buf_op_in + (size_t)Mc_arr[c - 1] * H,
                                  Mc_arr[c - 1], xu_op[c - 1], sx_op[c - 1]);
        } else if (fuse_attn) {
          so4_pf_unpack_qkv_bf16(e, l, sx_a[c - 1], Mc_arr[c - 1], super_pos + (c - 1) * 512, e->y_pf_slot[fs]);
          so4_pf_gqa_bf16_to_u8_opout(e, l, L->gate_proj ? gate_slot[fs] : NULL, Mc_arr[c - 1],
                                      super_pos + (c - 1) * 512, xu_op[c - 1], sx_op[c - 1]);
        } else {
          so4_pf_unpack_y_buf_ex(e, &L->op_in, sx_a[c - 1], Mc_arr[c - 1], 1, 1, e->y_pf_slot[fs],
                                 sp_in ? e->y_cpu_slot[fs] : NULL, e->buf_op_in, NULL, NULL);
          if (L->layer_type == 0)
            so4_run_conv(e, l, e->buf_op_in, bH_arr[c - 1], Mc_arr[c - 1], 0);
          else
            so4_run_gqa_ex(e, l, e->buf_op_in, NULL, L->gate_proj ? gate_slot[fs] : NULL,
                           bH_arr[c - 1], Mc_arr[c - 1], super_pos + (c - 1) * 512);
        }
      }
      if (c + 1 < n_chunks) {
        so4_pf_prep_opin_chunk(e, L, h_arr[c + 1], Mc_arr[c + 1], fs, gate_slot[fs], sx_a[c + 1]);
        sem = so4_pf_chain_step(e, sem, &L->op_in, in_s, w_in, Mc_arr[c], &L->op_in, fs, w_in, 0, NULL, 0);
      } else {
        so4_pf_z5_opout_and_prep_w13(e, L, fused_op ? NULL : bH_arr[0], h_arr[0], Mc_arr[0], fs, sp_w13, 0,
                                     fused_op ? xu_op[0] : NULL, fused_op ? sx_op[0] : NULL, sx_b[0]);
        sem = so4_pf_chain_step(e, sem, &L->op_in, in_s, w_in, Mc_arr[c], &L->w13, fs, w_13, 1, &L->w2, w_2);
      }
      in_s = fs;
    }

    // PHASE B: FFN 2-chunk pairs (cb = 0, 2): w13(cb) hides GQA/Conv(last_c) + Z5_opout(1)!
    for (int cb = 0; cb < n_chunks; cb += 2) {
      int is_last_pair = (cb + 2 >= n_chunks);
      // Substep A: during NPU w13(cb) (on w_13, in_s)
      {
        int fs = in_s ^ 1;
        if (cb == 0) {
          // Hide heavy op_in(last_c) UnpY + GQA/Conv(last_c) + Z5_opout(1) + PrepX(w13, 1) BEHIND NPU w13(0)!
          if (fuse_conv) {
            so4_pf_unpack_conv_in(e, &L->op_in, sx_a[last_c], Mc_arr[last_c], e->y_pf_slot[fs],
                                  e->buf_op_in, e->buf_op_in + (size_t)Mc_arr[last_c] * H);
            so4_pf_conv_to_u8_opout(e, l, e->buf_op_in, e->buf_op_in + (size_t)Mc_arr[last_c] * H,
                                    Mc_arr[last_c], xu_op[last_c], sx_op[last_c]);
          } else if (fuse_attn) {
            so4_pf_unpack_qkv_bf16(e, l, sx_a[last_c], Mc_arr[last_c], super_pos + last_c * 512, e->y_pf_slot[fs]);
            so4_pf_gqa_bf16_to_u8_opout(e, l, L->gate_proj ? gate_slot[fs] : NULL, Mc_arr[last_c],
                                        super_pos + last_c * 512, xu_op[last_c], sx_op[last_c]);
          } else {
            so4_pf_unpack_y_buf_ex(e, &L->op_in, sx_a[last_c], Mc_arr[last_c], 1, 1, e->y_pf_slot[fs],
                                   sp_in ? e->y_cpu_slot[fs] : NULL, e->buf_op_in, NULL, NULL);
            if (L->layer_type == 0)
              so4_run_conv(e, l, e->buf_op_in, bH_arr[last_c], Mc_arr[last_c], 0);
            else
              so4_run_gqa_ex(e, l, e->buf_op_in, NULL, L->gate_proj ? gate_slot[fs] : NULL,
                             bH_arr[last_c], Mc_arr[last_c], super_pos + last_c * 512);
          }
          so4_pf_z5_opout_and_prep_w13(e, L, fused_op ? NULL : bH_arr[1], h_arr[1], Mc_arr[1], fs, sp_w13, 0,
                                       fused_op ? xu_op[1] : NULL, fused_op ? sx_op[1] : NULL, sx_b[1]);
        } else {
          so4_pf_unpack_y_buf(e, &L->w2, sx_w2[cb - 1], Mc_arr[cb - 1], 1, 1, e->y_pf_slot[fs],
                              bH_arr[cb - 1], post_ffn, h_arr[cb - 1]);
          so4_pf_z5_opout_and_prep_w13(e, L, fused_op ? NULL : bH_arr[cb + 1], h_arr[cb + 1], Mc_arr[cb + 1], fs, sp_w13, 0,
                                       fused_op ? xu_op[cb + 1] : NULL, fused_op ? sx_op[cb + 1] : NULL, sx_b[cb + 1]);
        }
        sem = so4_pf_chain_step(e, sem, &L->w13, in_s, w_13, Mc_arr[cb], &L->w13, fs, w_13, 0, NULL, 0);
        in_s = fs;
      }
      // Substep B: during NPU w13(cb + 1)
      {
        int fs = in_s ^ 1;
        so4_pf_w13_to_x2_nt(e, &L->w13, &L->w2, sx_b[cb], Mc_arr[cb], e->y_pf_slot[fs],
                            sp_w13 ? e->y_cpu_slot[fs] : NULL, e->x_i8_k2[fs], sx_w2[cb]);
        sem = so4_pf_chain_step(e, sem, &L->w13, in_s, w_13, Mc_arr[cb + 1], &L->w2, fs, w_2,
                                (cb == 0) ? 1 : 0, is_last_pair ? next_l_op_in : NULL, w_13);
        in_s = fs;
      }
      // Substep C: during NPU w2(cb)
      {
        int fs = in_s ^ 1;
        so4_pf_w13_to_x2_nt(e, &L->w13, &L->w2, sx_b[cb + 1], Mc_arr[cb + 1], e->y_pf_slot[fs],
                            sp_w13 ? e->y_cpu_slot[fs] : NULL, e->x_i8_k2[fs], sx_w2[cb + 1]);
        sem = so4_pf_chain_step(e, sem, &L->w2, in_s, w_2, Mc_arr[cb], &L->w2, fs, w_2, 0, NULL, 0);
        in_s = fs;
      }
      // Substep D: during NPU w2(cb + 1)
      {
        int fs = in_s ^ 1;
        so4_pf_unpack_y_buf(e, &L->w2, sx_w2[cb], Mc_arr[cb], 1, 1, e->y_pf_slot[fs],
                            bH_arr[cb], post_ffn, h_arr[cb]);
        if (!is_last_pair) {
          so4_pf_z5_opout_and_prep_w13(e, L, fused_op ? NULL : bH_arr[cb + 2], h_arr[cb + 2], Mc_arr[cb + 2], fs, sp_w13, 0,
                                       fused_op ? xu_op[cb + 2] : NULL, fused_op ? sx_op[cb + 2] : NULL, sx_b[cb + 2]);
          sem = so4_pf_chain_step(e, sem, &L->w2, in_s, w_2, Mc_arr[cb + 1], &L->w13, fs, w_13, 0, NULL, 0);
          in_s = fs;
        } else if (l + 1 < e->n_layers) {
          so4_pf_prep_opin_chunk(e, &e->layers[l + 1], h_arr[0], Mc_arr[0], fs, gate_slot[fs], sx_a[0]);
          sem = so4_pf_chain_step(e, sem, &L->w2, in_s, w_2, Mc_arr[cb + 1], &e->layers[l + 1].op_in, fs, w_13, 1,
                                  &e->layers[l + 1].w13, w_2);
          in_s = fs;
          w_in ^= 1;
        } else {
          so4_pf_wait_npu(e, sem);
          so4_pf_unpack_y_buf(e, &L->w2, sx_w2[cb + 1], Mc_arr[cb + 1], 1, 1, e->y_pf_slot[in_s],
                              bH_arr[cb + 1], post_ffn, h_arr[cb + 1]);
        }
      }
    }
  }
}

// Zero-Bubble Ping-Pong Async Heterogeneous NPU+Zen5 Split-N + Chained Prefill Pipeline (n_chunks == 2 or 4 -> M=1024, 2048!)
// Runs 100% of PrepX + UnpY + Conv/GQA + MegaFused w13->x2 + 9.34 TOP/s Zen 5 6x4 VNNI Split-N CONCURRENTLY with 32-core XDNA2 NPU!
static void so4_pf_run_async_pipe(so4_engine_t* e, int Ms, int n_chunks, int super_pos) {
  if (e->pf_opout_cpu && e->has_i8_128 && e->use_i8_128 && e->layers[0].op_out.w_sum != NULL) {
    so4_pf_run_async_pipe_v5(e, Ms, n_chunks, super_pos);
    return;
  }
  int H = e->H;
  float sx_a[4][512], sx_b[4][512], sx_w2[4][512];
  int Mc_arr[4];
  float* h_arr[4];
  float* bH_arr[4];
  for (int c = 0; c < n_chunks; ++c) {
    int m_off = c * 512;
    int mc = Ms - m_off; if (mc > 512) mc = 512;
    Mc_arr[c] = mc;
    h_arr[c]  = e->h_cur + (size_t)m_off * H;
    bH_arr[c] = e->buf_H + (size_t)m_off * H;
  }
  float* gate_slot[2] = {e->gate_buf, e->gate_buf_b};
  int last_c = n_chunks - 1;

  // Prologue: start deq(L0.op_in -> w[0]), PrepX(L0.op_in, c=0 -> slot 0), launch NPU L0.op_in(0) + deq(L0.op_out -> w[1])!
  so4_deq_start(e, &e->layers[0].op_in, 0);
  so4_pf_prep_opin_chunk(e, &e->layers[0], h_arr[0], Mc_arr[0], 0, gate_slot[0], sx_a[0]);
  uint64_t sem = so4_pf_submit_i8(e, &e->layers[0].op_in, 0, 0, 0, 1, &e->layers[0].op_out);
  int in_s = 0;

  for (int l = 0; l < e->n_layers; ++l) {
    const so4_layer_t* L = &e->layers[l];
    const so4_lin_t* next_l_op_in = (l + 1 < e->n_layers) ? &e->layers[l + 1].op_in : NULL;
    const float* post_op  = e->use_sandwich ? L->post_op_norm  : NULL;
    const float* post_ffn = e->use_sandwich ? L->post_ffn_norm : NULL;
    int sp_in  = so4_lin_pf_split_active(e, &L->op_in);
    int sp_out = so4_lin_pf_split_active(e, &L->op_out);
    int sp_w13 = so4_lin_pf_split_active(e, &L->w13);

    // 1. op_in (c = 0 .. n_chunks - 1) overlapped with prev layer w2(last_c), op_in(c-1) UnpY+Conv/GQA, next PrepX, and Split-N CPU tail!
    for (int c = 0; c < n_chunks; ++c) {
      int fs = in_s ^ 1;
      if (c == 0 && l > 0) {
        const so4_layer_t* Lp = &e->layers[l - 1];
        so4_pf_unpack_y_buf(e, &Lp->w2, sx_w2[last_c], Mc_arr[last_c], 1, 1, e->y_pf_slot[fs],
                            bH_arr[last_c], e->use_sandwich ? Lp->post_ffn_norm : NULL, h_arr[last_c]);
      }
      if (c > 0) {
        so4_pf_unpack_y_buf_ex(e, &L->op_in, sx_a[c - 1], Mc_arr[c - 1], 1, 1, e->y_pf_slot[fs],
                               sp_in ? e->y_cpu_slot[fs] : NULL, e->buf_op_in, NULL, NULL);
        if (L->layer_type == 0)
          so4_run_conv(e, l, e->buf_op_in, bH_arr[c - 1], Mc_arr[c - 1], 0);
        else
          so4_run_gqa_ex(e, l, e->buf_op_in, NULL, L->gate_proj ? gate_slot[fs] : NULL,
                         bH_arr[c - 1], Mc_arr[c - 1], super_pos + (c - 1) * 512);
      }
      if (c + 1 < n_chunks) {
        so4_pf_prep_opin_chunk(e, L, h_arr[c + 1], Mc_arr[c + 1], fs, gate_slot[fs], sx_a[c + 1]);
        sem = so4_pf_chain_step(e, sem, &L->op_in, in_s, 0, Mc_arr[c], &L->op_in, fs, 0, 0, NULL, 0);
      } else {
        so4_pf_prep_x_slot(e, bH_arr[0], NULL, L->op_out.su, Mc_arr[0], H, 1, 1, fs, sp_out, sx_b[0]);
        sem = so4_pf_chain_step(e, sem, &L->op_in, in_s, 0, Mc_arr[c], &L->op_out, fs, 1, 1, &L->w13, 0);
      }
      in_s = fs;
    }

    // 2. op_out (c = 0 .. n_chunks - 1) overlapped with op_in(last_c) UnpY+Conv/GQA, op_out(c-1) UnpY+resid, next PrepX, and Split-N CPU tail!
    for (int c = 0; c < n_chunks; ++c) {
      int fs = in_s ^ 1;
      if (c == 0) {
        so4_pf_unpack_y_buf_ex(e, &L->op_in, sx_a[last_c], Mc_arr[last_c], 1, 1, e->y_pf_slot[fs],
                               sp_in ? e->y_cpu_slot[fs] : NULL, e->buf_op_in, NULL, NULL);
        if (L->layer_type == 0)
          so4_run_conv(e, l, e->buf_op_in, bH_arr[last_c], Mc_arr[last_c], 0);
        else
          so4_run_gqa_ex(e, l, e->buf_op_in, NULL, L->gate_proj ? gate_slot[fs] : NULL,
                         bH_arr[last_c], Mc_arr[last_c], super_pos + last_c * 512);
      } else {
        so4_pf_unpack_y_buf_ex(e, &L->op_out, sx_b[c - 1], Mc_arr[c - 1], 1, 1, e->y_pf_slot[fs],
                               sp_out ? e->y_cpu_slot[fs] : NULL, bH_arr[c - 1], post_op, h_arr[c - 1]);
      }
      if (c + 1 < n_chunks) {
        so4_pf_prep_x_slot(e, bH_arr[c + 1], NULL, L->op_out.su, Mc_arr[c + 1], H, 1, 1, fs, sp_out, sx_b[c + 1]);
        sem = so4_pf_chain_step(e, sem, &L->op_out, in_s, 1, Mc_arr[c], &L->op_out, fs, 1, 0, NULL, 0);
      } else {
        so4_pf_prep_x_slot(e, h_arr[0], L->ffn_norm, L->w13.su, Mc_arr[0], H, 1, 1, fs, sp_w13, sx_a[0]);
        sem = so4_pf_chain_step(e, sem, &L->op_out, in_s, 1, Mc_arr[c], &L->w13, fs, 0, 1, &L->w2, 1);
      }
      in_s = fs;
    }

    // 3. FFN 2-chunk pairs (cb = 0, 2): w13(cb) -> w13(cb+1) -> w2(cb) -> w2(cb+1), 100% overlapped with NT MegaFused w13->x2 + Split-N CPU tail!
    for (int cb = 0; cb < n_chunks; cb += 2) {
      int is_last_pair = (cb + 2 >= n_chunks);
      // Substep A: during NPU w13(cb)
      {
        int fs = in_s ^ 1;
        if (cb == 0)
          so4_pf_unpack_y_buf_ex(e, &L->op_out, sx_b[last_c], Mc_arr[last_c], 1, 1, e->y_pf_slot[fs],
                                 sp_out ? e->y_cpu_slot[fs] : NULL, bH_arr[last_c], post_op, h_arr[last_c]);
        else
          so4_pf_unpack_y_buf(e, &L->w2, sx_w2[cb - 1], Mc_arr[cb - 1], 1, 1, e->y_pf_slot[fs],
                              bH_arr[cb - 1], post_ffn, h_arr[cb - 1]);
        so4_pf_prep_x_slot(e, h_arr[cb + 1], L->ffn_norm, L->w13.su, Mc_arr[cb + 1], H, 1, 1, fs, sp_w13, sx_a[cb + 1]);
        sem = so4_pf_chain_step(e, sem, &L->w13, in_s, 0, Mc_arr[cb], &L->w13, fs, 0, 0, NULL, 0);
        in_s = fs;
      }
      // Substep B: during NPU w13(cb + 1)
      {
        int fs = in_s ^ 1;
        so4_pf_w13_to_x2_nt(e, &L->w13, &L->w2, sx_a[cb], Mc_arr[cb], e->y_pf_slot[fs],
                            sp_w13 ? e->y_cpu_slot[fs] : NULL, e->x_i8_k2[fs], sx_w2[cb]);
        sem = so4_pf_chain_step(e, sem, &L->w13, in_s, 0, Mc_arr[cb + 1], &L->w2, fs, 1,
                                (cb == 0) ? 1 : 0, is_last_pair ? next_l_op_in : NULL, 0);
        in_s = fs;
      }
      // Substep C: during NPU w2(cb)
      {
        int fs = in_s ^ 1;
        so4_pf_w13_to_x2_nt(e, &L->w13, &L->w2, sx_a[cb + 1], Mc_arr[cb + 1], e->y_pf_slot[fs],
                            sp_w13 ? e->y_cpu_slot[fs] : NULL, e->x_i8_k2[fs], sx_w2[cb + 1]);
        sem = so4_pf_chain_step(e, sem, &L->w2, in_s, 1, Mc_arr[cb], &L->w2, fs, 1, 0, NULL, 0);
        in_s = fs;
      }
      // Substep D: during NPU w2(cb + 1)
      {
        int fs = in_s ^ 1;
        so4_pf_unpack_y_buf(e, &L->w2, sx_w2[cb], Mc_arr[cb], 1, 1, e->y_pf_slot[fs],
                            bH_arr[cb], post_ffn, h_arr[cb]);
        if (!is_last_pair) {
          so4_pf_prep_x_slot(e, h_arr[cb + 2], L->ffn_norm, L->w13.su, Mc_arr[cb + 2], H, 1, 1, fs, sp_w13, sx_a[cb + 2]);
          sem = so4_pf_chain_step(e, sem, &L->w2, in_s, 1, Mc_arr[cb + 1], &L->w13, fs, 0, 0, NULL, 0);
          in_s = fs;
        } else if (l + 1 < e->n_layers) {
          so4_pf_prep_opin_chunk(e, &e->layers[l + 1], h_arr[0], Mc_arr[0], fs, gate_slot[fs], sx_a[0]);
          sem = so4_pf_chain_step(e, sem, &L->w2, in_s, 1, Mc_arr[cb + 1], &e->layers[l + 1].op_in, fs, 0, 1,
                                  &e->layers[l + 1].op_out, 1);
          in_s = fs;
        } else {
          so4_pf_wait_npu(e, sem);
          so4_pf_unpack_y_buf(e, &L->w2, sx_w2[cb + 1], Mc_arr[cb + 1], 1, 1, e->y_pf_slot[in_s],
                              bH_arr[cb + 1], post_ffn, h_arr[cb + 1]);
        }
      }
    }
  }
}

static void so4_engine_prefill_impl(so4_engine_t* e, const float* emb_in, int M,
                                    float* last_logits_out, int* last_argmax_out, float* last_hidden_out) {
  if (M <= 0) return;
  int H = e->H;
  if (M <= 8) {
    float* tmp_lg  = last_logits_out ? (float*)aligned_alloc(64, (size_t)M * e->vocab_pad * sizeof(float)) : NULL;
    float* tmp_hid = last_hidden_out ? (float*)aligned_alloc(64, (size_t)M * H * sizeof(float)) : NULL;
    int am[8];
    so4_engine_step_m8_impl(e, emb_in, M, tmp_lg, last_argmax_out ? am : NULL, tmp_hid);
    if (last_logits_out) {
      memcpy(last_logits_out, tmp_lg + (size_t)(M - 1) * e->vocab_pad, (size_t)e->vocab_size * sizeof(float));
      free(tmp_lg);
    }
    if (last_hidden_out) {
      memcpy(last_hidden_out, tmp_hid + (size_t)(M - 1) * H, (size_t)H * sizeof(float));
      free(tmp_hid);
    }
    if (last_argmax_out) *last_argmax_out = am[M - 1];
    return;
  }
  int use_512 = (M > 256 && (e->layers[0].w13.pf512_exec != NULL || (e->has_i8_pf512 && e->turbo_i8_enabled))) ? 1 : 0;
  int use_i8_super = (use_512 && e->has_i8_pf512 && e->turbo_i8_enabled) ? 1 : 0;
  // Layer-Outer super-batching (up to 2048 tokens = 4 x 512 chunks) in Turbo INT8 mode:
  // Each weight matrix is dequantized ONCE per layer and reused across all chunks (up to 4x less dequant + 0.0ms DeqWait)!
  int super_max = use_i8_super ? SO4_PF_MAX : (use_512 ? 512 : 256);
  for (int m_super = 0; m_super < M; m_super += super_max) {
    int Ms = M - m_super; if (Ms > super_max) Ms = super_max;
    int c512 = (Ms > 256 && (e->layers[0].w13.pf512_exec != NULL || use_i8_super)) ? 1 : 0;
    int c_i8 = (c512 && use_i8_super) ? 1 : 0;
    int chunk_sz = c512 ? 512 : 256;
    int n_chunks = (Ms + chunk_sz - 1) / chunk_sz;

    memcpy(e->h_cur, emb_in + (size_t)m_super * H, (size_t)Ms * H * sizeof(float));
    int super_pos = e->pos;

    if (c_i8 && (n_chunks == 2 || n_chunks == 4)) {
      so4_pf_run_async_pipe(e, Ms, n_chunks, super_pos);
    } else {
      float sx[512];
      if (c_i8) {
        so4_deq_start(e, &e->layers[0].op_in, 0);
      }

      for (int l = 0; l < e->n_layers; ++l) {
        const so4_layer_t* L = &e->layers[l];
        const so4_lin_t* next_l_op_in = (l + 1 < e->n_layers) ? &e->layers[l + 1].op_in : NULL;
        int sp_in  = c_i8 ? so4_lin_pf_split_active(e, &L->op_in) : 0;
        int sp_out = c_i8 ? so4_lin_pf_split_active(e, &L->op_out) : 0;
        int sp_w13 = c_i8 ? so4_lin_pf_split_active(e, &L->w13) : 0;

        // 1. op_in (slot 0 -> prefetches op_out into slot 1 on c==0) + Conv / GQA across all chunks!
        for (int c = 0; c < n_chunks; ++c) {
          int m_off = c * chunk_sz;
          int Mc = Ms - m_off; if (Mc > chunk_sz) Mc = chunk_sz;
          float* h_c = e->h_cur + (size_t)m_off * H;
          float* bH_c = e->buf_H + (size_t)m_off * H;
          int wait_c = (c == 0) ? 1 : 0;
          const so4_lin_t* nxt = (c == 0) ? &L->op_out : NULL;
          if (L->layer_type == 0) {
            so4_pf_prep_x(e, h_c, L->op_norm, L->op_in.su, Mc, H, c512, c_i8, sp_in, sx);
            so4_pf_dispatch_and_unpack(e, &L->op_in, sx, Mc, c512, c_i8, 0, wait_c, nxt, e->y_pf, e->buf_op_in, NULL, NULL);
            so4_run_conv(e, l, e->buf_op_in, bH_c, Mc, 0);
          } else {
            if (L->gate_proj) {
              double tn0 = so4_now_s();
              #pragma omp parallel for schedule(static)
              for (int m = 0; m < Mc; ++m) so4_rmsnorm_row(h_c + (size_t)m * H, L->op_norm, e->h_norm + (size_t)m * H, H, e->eps);
              e->t_norm_act += so4_now_s() - tn0;
              so4_pf_prep_x(e, e->h_norm, NULL, L->op_in.su, Mc, H, c512, c_i8, sp_in, sx);
            } else {
              so4_pf_prep_x(e, h_c, L->op_norm, L->op_in.su, Mc, H, c512, c_i8, sp_in, sx);
            }
            so4_pf_dispatch_and_unpack(e, &L->op_in, sx, Mc, c512, c_i8, 0, wait_c, nxt, e->y_pf, e->buf_op_in, NULL, NULL);
            so4_run_gqa(e, l, e->buf_op_in, e->h_norm, bH_c, Mc, super_pos + m_off);
          }
        }

        // 2. op_out (slot 1 -> prefetches w13 into slot 0 on c==0) + post_op_norm + residual!
        for (int c = 0; c < n_chunks; ++c) {
          int m_off = c * chunk_sz;
          int Mc = Ms - m_off; if (Mc > chunk_sz) Mc = chunk_sz;
          float* h_c = e->h_cur + (size_t)m_off * H;
          float* bH_c = e->buf_H + (size_t)m_off * H;
          so4_pf_prep_x(e, bH_c, NULL, L->op_out.su, Mc, H, c512, c_i8, sp_out, sx);
          so4_pf_dispatch_and_unpack(e, &L->op_out, sx, Mc, c512, c_i8, 1, (c == 0) ? 1 : 0, (c == 0) ? &L->w13 : NULL,
                                     e->y_pf, bH_c, e->use_sandwich ? L->post_op_norm : NULL, h_c);
        }

        // 3. Zero-buf_I Mega-Fused FFN (w13 slot 0 + w2 slot 1 BOTH resident across all chunks!)
        for (int c = 0; c < n_chunks; ++c) {
          int m_off = c * chunk_sz;
          int Mc = Ms - m_off; if (Mc > chunk_sz) Mc = chunk_sz;
          float* h_c = e->h_cur + (size_t)m_off * H;
          float* bH_c = e->buf_H + (size_t)m_off * H;
          so4_pf_prep_x(e, h_c, L->ffn_norm, L->w13.su, Mc, H, c512, c_i8, sp_w13, sx);
          so4_pf_w13_to_w2_megafused(e, &L->w13, &L->w2, e->use_sandwich ? L->post_ffn_norm : NULL, sx, Mc,
                                     c512, c_i8, (c == 0) ? 1 : 0, (c == 0) ? 1 : 0,
                                     (c == n_chunks - 1) ? next_l_op_in : NULL,
                                     h_c, bH_c);
        }
      }
    }
    e->pos += Ms;

    if (m_super + Ms == M && (last_logits_out || last_argmax_out || last_hidden_out)) {
      so4_rmsnorm_row(e->h_cur + (size_t)(Ms - 1) * H, e->emb_norm, e->h_norm, H, e->eps);
      if (last_hidden_out) memcpy(last_hidden_out, e->h_norm, (size_t)H * sizeof(float));
      if (e->lm_head.dec_exec && (last_logits_out || last_argmax_out)) {
        float* lg_buf = last_logits_out ? (float*)aligned_alloc(64, (size_t)e->vocab_pad * sizeof(float)) : NULL;
        int am1 = 0;
        so4_dec_lm_head(e, e->h_norm, 1, lg_buf, last_argmax_out ? &am1 : NULL);
        if (last_logits_out) {
          memcpy(last_logits_out, lg_buf, (size_t)e->vocab_size * sizeof(float));
          free(lg_buf);
        }
        if (last_argmax_out) *last_argmax_out = am1;
      }
    }
  }
}

void so4_engine_prefill(void* handle, const float* emb_in, int M, float* last_logits_out, int* last_argmax_out) {
  so4_engine_prefill_impl((so4_engine_t*)handle, emb_in, M, last_logits_out, last_argmax_out, NULL);
}

// ====================================================================================================
// Phase 6: Paged BF16 KV Pool, Zero-Copy Radix Prefix Sharing & Multi-Sequence Continuous Batching!
// ====================================================================================================

void so4_engine_set_kv_int8(void* handle, int enable) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || e->paged_enabled) return;
  e->kv_int8 = enable ? 1 : 0;
}

int so4_engine_init_paged(void* handle, int max_slots, int num_kv_blocks) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || e->head_dim != 128 || max_slots <= 0 || num_kv_blocks <= 0) return -1;
  if (e->paged_enabled) return 0;

  int n_attn = 0;
  for (int l = 0; l < e->n_layers; ++l) {
    if (e->layers[l].layer_type != 0) e->attn_layer_idx[l] = n_attn++;
    else e->attn_layer_idx[l] = -1;
  }
  e->n_attn_layers = n_attn;
  e->max_slots = max_slots;
  e->num_kv_blocks = num_kv_blocks;

  size_t n_slots_tot = (size_t)num_kv_blocks * (size_t)n_attn * (size_t)e->n_kv;
  if (e->kv_int8) {
    e->kv_k_i8_pool    = (uint32_t*)aligned_alloc(64, n_slots_tot * 512 * sizeof(uint32_t));
    e->kv_v_i8_pool    = (uint32_t*)aligned_alloc(64, n_slots_tot * 512 * sizeof(uint32_t));
    e->kv_k_scale_pool = (float*)aligned_alloc(64, n_slots_tot * 16 * sizeof(float));
    e->kv_k_bias_pool  = (int32_t*)aligned_alloc(64, n_slots_tot * 16 * sizeof(int32_t));
    e->kv_v_scale_pool = (float*)aligned_alloc(64, n_slots_tot * 16 * sizeof(float));
    if (!e->kv_k_i8_pool || !e->kv_v_i8_pool || !e->kv_k_scale_pool || !e->kv_k_bias_pool || !e->kv_v_scale_pool) {
      free(e->kv_k_i8_pool); free(e->kv_v_i8_pool);
      free(e->kv_k_scale_pool); free(e->kv_k_bias_pool); free(e->kv_v_scale_pool);
      e->kv_k_i8_pool = NULL; e->kv_v_i8_pool = NULL;
      e->kv_k_scale_pool = NULL; e->kv_k_bias_pool = NULL; e->kv_v_scale_pool = NULL;
      return -2;
    }
    memset(e->kv_k_i8_pool, 0, n_slots_tot * 512 * sizeof(uint32_t));
    memset(e->kv_v_i8_pool, 0, n_slots_tot * 512 * sizeof(uint32_t));
    memset(e->kv_k_scale_pool, 0, n_slots_tot * 16 * sizeof(float));
    memset(e->kv_k_bias_pool, 0, n_slots_tot * 16 * sizeof(int32_t));
    memset(e->kv_v_scale_pool, 0, n_slots_tot * 16 * sizeof(float));
  } else {
    size_t pool_u32 = n_slots_tot * 1024;
    e->kv_k_pool = (uint32_t*)aligned_alloc(64, pool_u32 * sizeof(uint32_t));
    e->kv_v_pool = (uint32_t*)aligned_alloc(64, pool_u32 * sizeof(uint32_t));
    if (!e->kv_k_pool || !e->kv_v_pool) {
      free(e->kv_k_pool); free(e->kv_v_pool);
      e->kv_k_pool = NULL; e->kv_v_pool = NULL;
      return -2;
    }
    memset(e->kv_k_pool, 0, pool_u32 * sizeof(uint32_t));
    memset(e->kv_v_pool, 0, pool_u32 * sizeof(uint32_t));
  }

  int cap_blocks = (e->max_seq + 15) / 16;
  int ck1 = e->conv_k > 1 ? e->conv_k - 1 : 1;
  size_t cs_elems = (size_t)e->n_layers * (size_t)ck1 * (size_t)e->H;
  e->slots = (so4_slot_t*)calloc((size_t)max_slots, sizeof(so4_slot_t));
  for (int s = 0; s < max_slots; ++s) {
    e->slots[s].pos = 0;
    e->slots[s].n_blocks = 0;
    e->slots[s].cap_blocks = cap_blocks;
    e->slots[s].block_table       = (int*)calloc((size_t)cap_blocks, sizeof(int));
    e->slots[s].conv_states       = (float*)calloc(cs_elems, sizeof(float));
    e->slots[s].saved_conv_states = (float*)calloc(cs_elems, sizeof(float));
    e->slots[s].conv_step_hist    = (float*)calloc(8 * cs_elems, sizeof(float));
  }
  e->active_bt = NULL;
  e->paged_enabled = 1;
  return 0;
}

void so4_engine_kv_zero_block(void* handle, int phys_blk) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !e->paged_enabled || phys_blk < 0 || phys_blk >= e->num_kv_blocks) return;
  size_t blk_slots = (size_t)e->n_attn_layers * (size_t)e->n_kv;
  if (e->kv_int8) {
    memset(e->kv_k_i8_pool    + (size_t)phys_blk * blk_slots * 512, 0, blk_slots * 512 * sizeof(uint32_t));
    memset(e->kv_v_i8_pool    + (size_t)phys_blk * blk_slots * 512, 0, blk_slots * 512 * sizeof(uint32_t));
    memset(e->kv_k_scale_pool + (size_t)phys_blk * blk_slots * 16,  0, blk_slots * 16 * sizeof(float));
    memset(e->kv_k_bias_pool  + (size_t)phys_blk * blk_slots * 16,  0, blk_slots * 16 * sizeof(int32_t));
    memset(e->kv_v_scale_pool + (size_t)phys_blk * blk_slots * 16,  0, blk_slots * 16 * sizeof(float));
  } else {
    size_t blk_u32 = blk_slots * 1024;
    memset(e->kv_k_pool + (size_t)phys_blk * blk_u32, 0, blk_u32 * sizeof(uint32_t));
    memset(e->kv_v_pool + (size_t)phys_blk * blk_u32, 0, blk_u32 * sizeof(uint32_t));
  }
}

void so4_engine_kv_copy_block(void* handle, int dst_blk, int src_blk) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !e->paged_enabled) return;
  if (dst_blk < 0 || dst_blk >= e->num_kv_blocks || src_blk < 0 || src_blk >= e->num_kv_blocks) return;
  if (dst_blk == src_blk) return;
  size_t blk_slots = (size_t)e->n_attn_layers * (size_t)e->n_kv;
  if (e->kv_int8) {
    memcpy(e->kv_k_i8_pool    + (size_t)dst_blk * blk_slots * 512, e->kv_k_i8_pool    + (size_t)src_blk * blk_slots * 512, blk_slots * 512 * sizeof(uint32_t));
    memcpy(e->kv_v_i8_pool    + (size_t)dst_blk * blk_slots * 512, e->kv_v_i8_pool    + (size_t)src_blk * blk_slots * 512, blk_slots * 512 * sizeof(uint32_t));
    memcpy(e->kv_k_scale_pool + (size_t)dst_blk * blk_slots * 16,  e->kv_k_scale_pool + (size_t)src_blk * blk_slots * 16,  blk_slots * 16 * sizeof(float));
    memcpy(e->kv_k_bias_pool  + (size_t)dst_blk * blk_slots * 16,  e->kv_k_bias_pool  + (size_t)src_blk * blk_slots * 16,  blk_slots * 16 * sizeof(int32_t));
    memcpy(e->kv_v_scale_pool + (size_t)dst_blk * blk_slots * 16,  e->kv_v_scale_pool + (size_t)src_blk * blk_slots * 16,  blk_slots * 16 * sizeof(float));
  } else {
    size_t blk_u32 = blk_slots * 1024;
    memcpy(e->kv_k_pool + (size_t)dst_blk * blk_u32, e->kv_k_pool + (size_t)src_blk * blk_u32, blk_u32 * sizeof(uint32_t));
    memcpy(e->kv_v_pool + (size_t)dst_blk * blk_u32, e->kv_v_pool + (size_t)src_blk * blk_u32, blk_u32 * sizeof(uint32_t));
  }
}

void so4_engine_slot_set_state(void* handle, int slot_id, int pos,
                               const int* block_ids, int n_blocks, const float* conv_state_in) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !e->paged_enabled || slot_id < 0 || slot_id >= e->max_slots) return;
  so4_slot_t* sl = &e->slots[slot_id];
  sl->pos = pos;
  if (n_blocks > sl->cap_blocks) n_blocks = sl->cap_blocks;
  sl->n_blocks = n_blocks;
  if (block_ids && n_blocks > 0) memcpy(sl->block_table, block_ids, (size_t)n_blocks * sizeof(int));
  int ck1 = e->conv_k > 1 ? e->conv_k - 1 : 1;
  size_t cs_bytes = (size_t)e->n_layers * (size_t)ck1 * (size_t)e->H * sizeof(float);
  if (conv_state_in) memcpy(sl->conv_states, conv_state_in, cs_bytes);
  else               memset(sl->conv_states, 0, cs_bytes);
}

void so4_engine_slot_update_blocks(void* handle, int slot_id, const int* block_ids, int n_blocks) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !e->paged_enabled || slot_id < 0 || slot_id >= e->max_slots) return;
  so4_slot_t* sl = &e->slots[slot_id];
  if (n_blocks > sl->cap_blocks) n_blocks = sl->cap_blocks;
  sl->n_blocks = n_blocks;
  if (block_ids && n_blocks > 0) memcpy(sl->block_table, block_ids, (size_t)n_blocks * sizeof(int));
}

void so4_engine_slot_get_conv_state(void* handle, int slot_id, float* conv_state_out) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !e->paged_enabled || slot_id < 0 || slot_id >= e->max_slots || !conv_state_out) return;
  int ck1 = e->conv_k > 1 ? e->conv_k - 1 : 1;
  size_t cs_bytes = (size_t)e->n_layers * (size_t)ck1 * (size_t)e->H * sizeof(float);
  memcpy(conv_state_out, e->slots[slot_id].conv_states, cs_bytes);
}

int so4_engine_slot_get_pos(void* handle, int slot_id) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !e->paged_enabled || slot_id < 0 || slot_id >= e->max_slots) return -1;
  return e->slots[slot_id].pos;
}

int so4_engine_slot_save_state(void* handle, int slot_id) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !e->paged_enabled || slot_id < 0 || slot_id >= e->max_slots) return -1;
  so4_slot_t* sl = &e->slots[slot_id];
  int ck1 = e->conv_k > 1 ? e->conv_k - 1 : 1;
  size_t cs_bytes = (size_t)e->n_layers * (size_t)ck1 * (size_t)e->H * sizeof(float);
  memcpy(sl->saved_conv_states, sl->conv_states, cs_bytes);
  return sl->pos;
}

void so4_engine_slot_rollback_to_step(void* handle, int slot_id, int saved_pos, int accepted_count) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !e->paged_enabled || slot_id < 0 || slot_id >= e->max_slots) return;
  so4_slot_t* sl = &e->slots[slot_id];
  int ck1 = e->conv_k > 1 ? e->conv_k - 1 : 1;
  if (accepted_count <= 0) {
    memcpy(sl->conv_states, sl->saved_conv_states, (size_t)e->n_layers * ck1 * e->H * sizeof(float));
    sl->pos = saved_pos;
    return;
  }
  int m_idx = accepted_count - 1;
  size_t layer_stride = (size_t)ck1 * e->H;
  for (int l = 0; l < e->n_layers; ++l) {
    if (e->layers[l].layer_type == 0) {
      memcpy(sl->conv_states + (size_t)l * layer_stride,
             sl->conv_step_hist + ((size_t)l * 8 + (size_t)m_idx) * layer_stride,
             layer_stride * sizeof(float));
    }
  }
  sl->pos = saved_pos + accepted_count;
}

void so4_engine_prefill_slot(void* handle, int slot_id, const float* emb_in, int M,
                             float* last_logits_out, int* last_argmax_out, float* last_hidden_out) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !e->paged_enabled || slot_id < 0 || slot_id >= e->max_slots || M <= 0) return;
  so4_slot_t* sl = &e->slots[slot_id];
  float* orig_cs = e->conv_states;
  float* orig_sv = e->saved_conv_states;
  float* orig_sh = e->conv_step_hist;
  const int* orig_bt = e->active_bt;
  int orig_pos = e->pos;

  e->conv_states       = sl->conv_states;
  e->saved_conv_states = sl->saved_conv_states;
  e->conv_step_hist    = sl->conv_step_hist;
  e->active_bt         = sl->block_table;
  e->pos               = sl->pos;

  so4_engine_prefill_impl(e, emb_in, M, last_logits_out, last_argmax_out, last_hidden_out);

  sl->pos              = e->pos;
  e->conv_states       = orig_cs;
  e->saved_conv_states = orig_sv;
  e->conv_step_hist    = orig_sh;
  e->active_bt         = orig_bt;
  e->pos               = orig_pos;
}

void so4_engine_step_slot_m8(void* handle, int slot_id, const float* emb_in, int M,
                             float* logits_out, int* argmax_out, float* hidden_out) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !e->paged_enabled || slot_id < 0 || slot_id >= e->max_slots || M <= 0 || M > 8) return;
  so4_slot_t* sl = &e->slots[slot_id];
  float* orig_cs = e->conv_states;
  float* orig_sv = e->saved_conv_states;
  float* orig_sh = e->conv_step_hist;
  const int* orig_bt = e->active_bt;
  int orig_pos = e->pos;

  e->conv_states       = sl->conv_states;
  e->saved_conv_states = sl->saved_conv_states;
  e->conv_step_hist    = sl->conv_step_hist;
  e->active_bt         = sl->block_table;
  e->pos               = sl->pos;

  so4_engine_step_m8_impl(e, emb_in, M, logits_out, argmax_out, hidden_out);

  sl->pos              = e->pos;
  e->conv_states       = orig_cs;
  e->saved_conv_states = orig_sv;
  e->conv_step_hist    = orig_sh;
  e->active_bt         = orig_bt;
  e->pos               = orig_pos;
}

// Multi-sequence independent ShortConv step (1 token per distinct slot m = 0..B-1!)
static void so4_run_conv_batch(so4_engine_t* e, int l, const int* slot_ids, const float* bcx, float* out, int B) {
  double t0 = so4_now_s();
  int H = e->H, ck = e->conv_k, ck1 = ck - 1;
  const float* cwT = e->layers[l].conv_w_T;
  int n_vec = H / 16;

  #pragma omp parallel for collapse(2) schedule(static) if(B >= 2)
  for (int m = 0; m < B; ++m) {
    for (int dv = 0; dv < n_vec; ++dv) {
      int d = dv * 16;
      float* st = e->slots[slot_ids[m]].conv_states + (size_t)l * ck1 * H + d;
      const float* row = bcx + (size_t)m * 3 * H + d;
      __m512 vB = _mm512_loadu_ps(row);
      __m512 vC = _mm512_loadu_ps(row + H);
      __m512 vX = _mm512_loadu_ps(row + 2 * H);
      __m512 bx = _mm512_mul_ps(vB, vX);
      __m512 acc = _mm512_mul_ps(bx, _mm512_load_ps(cwT + (size_t)ck1 * H + d));
      __m512 s[8];
      for (int k = 0; k < ck1; ++k) {
        s[k] = _mm512_loadu_ps(st + (size_t)k * H);
        acc = _mm512_fmadd_ps(s[k], _mm512_load_ps(cwT + (size_t)k * H + d), acc);
      }
      for (int k = 0; k < ck1 - 1; ++k) _mm512_storeu_ps(st + (size_t)k * H, s[k + 1]);
      if (ck1 > 0) _mm512_storeu_ps(st + (size_t)(ck1 - 1) * H, bx);
      _mm512_storeu_ps(out + (size_t)m * H + d, _mm512_mul_ps(vC, acc));
    }
  }
  double dt_c = so4_now_s() - t0;
  e->t_conv_gqa += dt_c;
  e->t_conv     += dt_c;
}

// Multi-sequence independent Paged BF16 Flash-GQA step (1 token per distinct slot m = 0..B-1!)
static void so4_run_gqa_batch(so4_engine_t* e, int l, const int* slot_ids,
                              const float* qkv, const float* x_norm, float* out, int B) {
  double t0 = so4_now_s();
  const so4_layer_t* L = &e->layers[l];
  int H = e->H, nH = e->n_heads, nKV = e->n_kv, Dh = e->head_dim;
  int qd = nH * Dh, kvd = nKV * Dh, tot_qkv = qd + 2 * kvd;
  int rep = nH / nKV;
  int ai = e->attn_layer_idx[l];
  const float* cos_tbl = (L->layer_type == 1) ? e->rope_cos_sliding : e->rope_cos_full;
  const float* sin_tbl = (L->layer_type == 1) ? e->rope_sin_sliding : e->rope_sin_full;
  int sw = (L->layer_type == 1) ? e->sliding_window : 0;
  uint32_t* q_bf_buf = (uint32_t*)e->q_rot;

  // 1. Q/K RMSNorm + RoPE + per-slot Paged BF16 K/V pack + gate_proj
  #pragma omp parallel for schedule(static) if(B >= 2)
  for (int m = 0; m < B; ++m) {
    const so4_slot_t* sl = &e->slots[slot_ids[m]];
    int p = sl->pos;
    int blk = p >> 4, j = p & 15, kpair = j >> 1, khalf = j & 1;
    int pb = sl->block_table[blk];
    const float* row = qkv + (size_t)m * tot_qkv;
    const float* cp = cos_tbl + (size_t)p * 128;
    const float* sp = sin_tbl + (size_t)p * 128;
    SO4_ALIGNED(64) float tmp[128] ;
    __m512 c0=_mm512_loadu_ps(cp+ 0), c1=_mm512_loadu_ps(cp+16), c2=_mm512_loadu_ps(cp+32), c3=_mm512_loadu_ps(cp+48);
    __m512 c4=_mm512_loadu_ps(cp+64), c5=_mm512_loadu_ps(cp+80), c6=_mm512_loadu_ps(cp+96), c7=_mm512_loadu_ps(cp+112);
    __m512 s0=_mm512_loadu_ps(sp+ 0), s1=_mm512_loadu_ps(sp+16), s2=_mm512_loadu_ps(sp+32), s3=_mm512_loadu_ps(sp+48);
    __m512 s4=_mm512_loadu_ps(sp+64), s5=_mm512_loadu_ps(sp+80), s6=_mm512_loadu_ps(sp+96), s7=_mm512_loadu_ps(sp+112);

    for (int h = 0; h < nH; ++h) {
      so4_rmsnorm_row_opt(row + h * 128, L->q_norm, tmp, 128, e->eps);
      __m512 x0=_mm512_load_ps(tmp+ 0), x1=_mm512_load_ps(tmp+16), x2=_mm512_load_ps(tmp+32), x3=_mm512_load_ps(tmp+48);
      __m512 x4=_mm512_load_ps(tmp+64), x5=_mm512_load_ps(tmp+80), x6=_mm512_load_ps(tmp+96), x7=_mm512_load_ps(tmp+112);
      __m512 r0=_mm512_fnmadd_ps(x4,s0,_mm512_mul_ps(x0,c0)), r1=_mm512_fnmadd_ps(x5,s1,_mm512_mul_ps(x1,c1));
      __m512 r2=_mm512_fnmadd_ps(x6,s2,_mm512_mul_ps(x2,c2)), r3=_mm512_fnmadd_ps(x7,s3,_mm512_mul_ps(x3,c3));
      __m512 r4=_mm512_fmadd_ps (x0,s4,_mm512_mul_ps(x4,c4)), r5=_mm512_fmadd_ps (x1,s5,_mm512_mul_ps(x5,c5));
      __m512 r6=_mm512_fmadd_ps (x2,s6,_mm512_mul_ps(x6,c6)), r7=_mm512_fmadd_ps (x3,s7,_mm512_mul_ps(x7,c7));
      if (e->kv_int8) {
        SO4_ALIGNED(64) float rot[128] ;
        _mm512_store_ps(rot+  0, r0); _mm512_store_ps(rot+ 16, r1); _mm512_store_ps(rot+ 32, r2); _mm512_store_ps(rot+ 48, r3);
        _mm512_store_ps(rot+ 64, r4); _mm512_store_ps(rot+ 80, r5); _mm512_store_ps(rot+ 96, r6); _mm512_store_ps(rot+112, r7);
        uint32_t* qrec = q_bf_buf + ((size_t)m * nH + h) * 36;
        float qs = 1.0f;
        so4_kv_i8_quant_q(rot, qrec, &qs);
        memcpy(qrec + 32, &qs, sizeof(float));
      } else {
        uint32_t* qd_bf = q_bf_buf + ((size_t)m * nH + h) * 64;
        _mm512_store_si512((void*)(qd_bf +  0), (__m512i)_mm512_cvtne2ps_pbh(r1, r0));
        _mm512_store_si512((void*)(qd_bf + 16), (__m512i)_mm512_cvtne2ps_pbh(r3, r2));
        _mm512_store_si512((void*)(qd_bf + 32), (__m512i)_mm512_cvtne2ps_pbh(r5, r4));
        _mm512_store_si512((void*)(qd_bf + 48), (__m512i)_mm512_cvtne2ps_pbh(r7, r6));
      }
    }
    for (int h = 0; h < nKV; ++h) {
      so4_rmsnorm_row_opt(row + qd + h * 128, L->k_norm, tmp, 128, e->eps);
      __m512 x0=_mm512_load_ps(tmp+ 0), x1=_mm512_load_ps(tmp+16), x2=_mm512_load_ps(tmp+32), x3=_mm512_load_ps(tmp+48);
      __m512 x4=_mm512_load_ps(tmp+64), x5=_mm512_load_ps(tmp+80), x6=_mm512_load_ps(tmp+96), x7=_mm512_load_ps(tmp+112);
      __m512 r0=_mm512_fnmadd_ps(x4,s0,_mm512_mul_ps(x0,c0)), r1=_mm512_fnmadd_ps(x5,s1,_mm512_mul_ps(x1,c1));
      __m512 r2=_mm512_fnmadd_ps(x6,s2,_mm512_mul_ps(x2,c2)), r3=_mm512_fnmadd_ps(x7,s3,_mm512_mul_ps(x3,c3));
      __m512 r4=_mm512_fmadd_ps (x0,s4,_mm512_mul_ps(x4,c4)), r5=_mm512_fmadd_ps (x1,s5,_mm512_mul_ps(x5,c5));
      __m512 r6=_mm512_fmadd_ps (x2,s6,_mm512_mul_ps(x6,c6)), r7=_mm512_fmadd_ps (x3,s7,_mm512_mul_ps(x7,c7));
      if (e->kv_int8) {
        SO4_ALIGNED(64) float rot[128] ;
        _mm512_store_ps(rot+  0, r0); _mm512_store_ps(rot+ 16, r1); _mm512_store_ps(rot+ 32, r2); _mm512_store_ps(rot+ 48, r3);
        _mm512_store_ps(rot+ 64, r4); _mm512_store_ps(rot+ 80, r5); _mm512_store_ps(rot+ 96, r6); _mm512_store_ps(rot+112, r7);
        so4_kv_i8_write_kv(e, pb, ai, h, j, rot, row + qd + kvd + h * 128);
      } else {
        SO4_ALIGNED(64) uint32_t k_pairs[64] ;
        _mm512_store_si512((void*)(k_pairs +  0), (__m512i)_mm512_cvtne2ps_pbh(r1, r0));
        _mm512_store_si512((void*)(k_pairs + 16), (__m512i)_mm512_cvtne2ps_pbh(r3, r2));
        _mm512_store_si512((void*)(k_pairs + 32), (__m512i)_mm512_cvtne2ps_pbh(r5, r4));
        _mm512_store_si512((void*)(k_pairs + 48), (__m512i)_mm512_cvtne2ps_pbh(r7, r6));
        uint32_t* kp_blk = e->kv_k_pool + (((size_t)pb * (size_t)e->n_attn_layers + (size_t)ai) * (size_t)nKV + (size_t)h) * 1024;
        for (int dp = 0; dp < 64; ++dp) kp_blk[dp * 16 + j] = k_pairs[dp];

        const float* vsrc = row + qd + kvd + h * 128;
        uint32_t* vp_blk = e->kv_v_pool + (((size_t)pb * (size_t)e->n_attn_layers + (size_t)ai) * (size_t)nKV + (size_t)h) * 1024;
        for (int d16 = 0; d16 < 8; ++d16) {
          SO4_ALIGNED(32) uint16_t v16[16] ;
          _mm256_store_si256((__m256i*)v16, (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(vsrc + d16 * 16)));
          uint16_t* dst16 = (uint16_t*)(vp_blk + (kpair * 8 + d16) * 16);
          for (int lane = 0; lane < 16; ++lane) dst16[lane * 2 + khalf] = v16[lane];
        }
      }
    }
    float* gm = e->gate_buf + (size_t)m * nH;
    if (L->gate_proj) {
      const float* xnm = x_norm + (size_t)m * H;
      for (int h = 0; h < nH; ++h) {
        const float* gw = L->gate_proj + (size_t)h * H;
        __m512 gacc = _mm512_setzero_ps();
        for (int i = 0; i < H; i += 16)
          gacc = _mm512_fmadd_ps(_mm512_loadu_ps(xnm + i), _mm512_loadu_ps(gw + i), gacc);
        gm[h] = 1.0f / (1.0f + expf(-_mm512_reduce_add_ps(gacc)));
      }
    } else {
      for (int h = 0; h < nH; ++h) gm[h] = 1.0f;
    }
  }

  // 2. Register-Resident AVX512-BF16 / AVX512-VNNI INT8 Paged Flash-GQA across all B * nH heads in parallel!
  float scale_f = 1.0f / sqrtf(128.0f);
  __m512 vscale = _mm512_set1_ps(scale_f);
  #pragma omp parallel for collapse(2) schedule(dynamic, 1)
  for (int m = 0; m < B; ++m) {
    for (int h = 0; h < nH; ++h) {
      const so4_slot_t* sl = &e->slots[slot_ids[m]];
      int p = sl->pos;
      const int* bt = sl->block_table;
      int kv_h = h / rep;
      int k_start = (sw > 0 && p >= sw) ? (p - sw + 1) : 0;
      int blk_s = k_start >> 4, blk_e = p >> 4;
      __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
      __m512 a4=_mm512_setzero_ps(), a5=_mm512_setzero_ps(), a6=_mm512_setzero_ps(), a7=_mm512_setzero_ps();
      float max_s = -1e30f, sum_e = 0.0f;

      if (e->kv_int8) {
        const uint32_t* qrec = q_bf_buf + ((size_t)m * nH + h) * 36;
        float q_scale = 1.0f; memcpy(&q_scale, qrec + 32, sizeof(float));
        float qs_inv = q_scale * scale_f;
        for (int blk = blk_s; blk <= blk_e; ++blk) {
          int t0_k = blk << 4, t1_k = t0_k + 15;
          int pb = bt[blk];
          size_t sidx = so4_kv_i8_slot(e, pb, ai, kv_h);
          __m512 vs = so4_kv_i8_qk_block(qrec, qs_inv,
                                         e->kv_k_i8_pool + sidx * 512,
                                         e->kv_k_scale_pool + sidx * 16,
                                         e->kv_k_bias_pool + sidx * 16);
          __mmask16 kmask = 0xFFFF;
          if (t0_k < k_start || t1_k > p) {
            uint16_t m16 = 0;
            for (int j = 0; j < 16; ++j) {
              int tk = t0_k + j;
              if (tk >= k_start && tk <= p) m16 |= (uint16_t)(1u << j);
            }
            kmask = m16;
          }
          if (kmask == 0) continue;
          float bmax = _mm512_mask_reduce_max_ps(kmask, vs);
          if (bmax > max_s) {
            float corr = expf(max_s - bmax);
            sum_e *= corr;
            __m512 vc = _mm512_set1_ps(corr);
            a0=_mm512_mul_ps(a0,vc); a1=_mm512_mul_ps(a1,vc); a2=_mm512_mul_ps(a2,vc); a3=_mm512_mul_ps(a3,vc);
            a4=_mm512_mul_ps(a4,vc); a5=_mm512_mul_ps(a5,vc); a6=_mm512_mul_ps(a6,vc); a7=_mm512_mul_ps(a7,vc);
            max_s = bmax;
          }
          __m512 vw = _mm512_maskz_mov_ps(kmask, so4_fast_exp_avx512(_mm512_sub_ps(vs, _mm512_set1_ps(max_s))));
          sum_e += _mm512_reduce_add_ps(vw);
          so4_kv_i8_pv_block(vw, e->kv_v_i8_pool + sidx * 512, e->kv_v_scale_pool + sidx * 16,
                             &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7);
        }
      } else {
        const uint32_t* q_bf = q_bf_buf + ((size_t)m * nH + h) * 64;
        for (int blk = blk_s; blk <= blk_e; ++blk) {
          int t0_k = blk << 4, t1_k = t0_k + 15;
          int pb = bt[blk];
          const uint32_t* kp = e->kv_k_pool + (((size_t)pb * (size_t)e->n_attn_layers + (size_t)ai) * (size_t)nKV + (size_t)kv_h) * 1024;
          const uint32_t* vp = e->kv_v_pool + (((size_t)pb * (size_t)e->n_attn_layers + (size_t)ai) * (size_t)nKV + (size_t)kv_h) * 1024;
          __m512 vs = _mm512_setzero_ps();
          for (int dp = 0; dp < 64; ++dp)
            vs = _mm512_dpbf16_ps(vs, (__m512bh)_mm512_set1_epi32((int)q_bf[dp]), (__m512bh)_mm512_load_si512((const void*)(kp + dp * 16)));
          vs = _mm512_mul_ps(vs, vscale);
          __mmask16 kmask = 0xFFFF;
          if (t0_k < k_start || t1_k > p) {
            uint16_t m16 = 0;
            for (int j = 0; j < 16; ++j) {
              int tk = t0_k + j;
              if (tk >= k_start && tk <= p) m16 |= (uint16_t)(1u << j);
            }
            kmask = m16;
          }
          if (kmask == 0) continue;
          float bmax = _mm512_mask_reduce_max_ps(kmask, vs);
          if (bmax > max_s) {
            float corr = expf(max_s - bmax);
            sum_e *= corr;
            __m512 vc = _mm512_set1_ps(corr);
            a0=_mm512_mul_ps(a0,vc); a1=_mm512_mul_ps(a1,vc); a2=_mm512_mul_ps(a2,vc); a3=_mm512_mul_ps(a3,vc);
            a4=_mm512_mul_ps(a4,vc); a5=_mm512_mul_ps(a5,vc); a6=_mm512_mul_ps(a6,vc); a7=_mm512_mul_ps(a7,vc);
            max_s = bmax;
          }
          __m512 vw = _mm512_maskz_mov_ps(kmask, so4_fast_exp_avx512(_mm512_sub_ps(vs, _mm512_set1_ps(max_s))));
          sum_e += _mm512_reduce_add_ps(vw);
          SO4_ALIGNED(32) uint32_t w_bf[8] ;
          _mm256_store_si256((__m256i*)w_bf, (__m256i)_mm512_cvtneps_pbh(vw));
          for (int kpair = 0; kpair < 8; ++kpair) {
            __m512bh vwp = (__m512bh)_mm512_set1_epi32((int)w_bf[kpair]);
            const uint32_t* vpk = vp + (size_t)kpair * 8 * 16;
            a0 = _mm512_dpbf16_ps(a0, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 0 * 16)));
            a1 = _mm512_dpbf16_ps(a1, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 1 * 16)));
            a2 = _mm512_dpbf16_ps(a2, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 2 * 16)));
            a3 = _mm512_dpbf16_ps(a3, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 3 * 16)));
            a4 = _mm512_dpbf16_ps(a4, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 4 * 16)));
            a5 = _mm512_dpbf16_ps(a5, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 5 * 16)));
            a6 = _mm512_dpbf16_ps(a6, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 6 * 16)));
            a7 = _mm512_dpbf16_ps(a7, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 7 * 16)));
          }
        }
      }
      float inv_se = e->gate_buf[(size_t)m * nH + h] / (sum_e + 1e-12f);
      __m512 vis = _mm512_set1_ps(inv_se);
      float* dst = out + (size_t)m * qd + h * 128;
      _mm512_storeu_ps(dst +   0, _mm512_mul_ps(a0, vis)); _mm512_storeu_ps(dst +  16, _mm512_mul_ps(a1, vis));
      _mm512_storeu_ps(dst +  32, _mm512_mul_ps(a2, vis)); _mm512_storeu_ps(dst +  48, _mm512_mul_ps(a3, vis));
      _mm512_storeu_ps(dst +  64, _mm512_mul_ps(a4, vis)); _mm512_storeu_ps(dst +  80, _mm512_mul_ps(a5, vis));
      _mm512_storeu_ps(dst +  96, _mm512_mul_ps(a6, vis)); _mm512_storeu_ps(dst + 112, _mm512_mul_ps(a7, vis));
    }
  }
  double dt_g = so4_now_s() - t0;
  e->t_conv_gqa += dt_g;
  e->t_gqa      += dt_g;
}

// True Multi-Sequence Continuous Batching Decode (B = 1..8 independent concurrent sequences in ONE batched pass!)
void so4_engine_step_batch(void* handle, const int* slot_ids, const float* emb_in, int B,
                           float* logits_out, int* argmax_out, float* hidden_out) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !e->paged_enabled || !slot_ids || B <= 0 || B > 8) return;
  int H = e->H, I = e->I;
  memcpy(e->h_cur, emb_in, (size_t)B * H * sizeof(float));

  for (int l = 0; l < e->n_layers; ++l) {
    const so4_layer_t* L = &e->layers[l];
    double tn0 = so4_now_s();
    for (int m = 0; m < B; ++m) so4_rmsnorm_row(e->h_cur + (size_t)m * H, L->op_norm, e->h_norm + (size_t)m * H, H, e->eps);
    e->t_norm_act += so4_now_s() - tn0;

    so4_dec_linear(e, &L->op_in, e->h_norm, e->buf_op_in, B);
    if (L->layer_type == 0)
      so4_run_conv_batch(e, l, slot_ids, e->buf_op_in, e->buf_H, B);
    else
      so4_run_gqa_batch(e, l, slot_ids, e->buf_op_in, e->h_norm, e->buf_H, B);

    so4_dec_linear(e, &L->op_out, e->buf_H, e->h_norm, B);
    tn0 = so4_now_s();
    for (int m = 0; m < B; ++m) {
      float* ym = e->h_norm + (size_t)m * H;
      if (e->use_sandwich) so4_rmsnorm_row(ym, L->post_op_norm, ym, H, e->eps);
      float* hm = e->h_cur + (size_t)m * H;
      for (int i = 0; i < H; i += 16)
        _mm512_storeu_ps(hm + i, _mm512_add_ps(_mm512_loadu_ps(hm + i), _mm512_loadu_ps(ym + i)));
      so4_rmsnorm_row(hm, L->ffn_norm, e->h_norm + (size_t)m * H, H, e->eps);
    }
    e->t_norm_act += so4_now_s() - tn0;

    so4_dec_linear(e, &L->w13, e->h_norm, e->buf_2I, B);
    tn0 = so4_now_s();
    for (int m = 0; m < B; ++m) {
      const float* w1 = e->buf_2I + (size_t)m * 2 * I;
      const float* w3 = w1 + I;
      float* dst = e->buf_I + (size_t)m * I;
      for (int i = 0; i < I; i += 16)
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(so4_mlp_act_avx512(_mm512_loadu_ps(w1 + i), e->mlp_act), _mm512_loadu_ps(w3 + i)));
    }
    e->t_norm_act += so4_now_s() - tn0;

    so4_dec_linear(e, &L->w2, e->buf_I, e->buf_H, B);
    tn0 = so4_now_s();
    for (int m = 0; m < B; ++m) {
      float* ym = e->buf_H + (size_t)m * H;
      if (e->use_sandwich) so4_rmsnorm_row(ym, L->post_ffn_norm, ym, H, e->eps);
      float* hm = e->h_cur + (size_t)m * H;
      for (int i = 0; i < H; i += 16)
        _mm512_storeu_ps(hm + i, _mm512_add_ps(_mm512_loadu_ps(hm + i), _mm512_loadu_ps(ym + i)));
    }
    e->t_norm_act += so4_now_s() - tn0;
  }

  for (int m = 0; m < B; ++m) e->slots[slot_ids[m]].pos += 1;
  for (int m = 0; m < B; ++m) so4_rmsnorm_row(e->h_cur + (size_t)m * H, e->emb_norm, e->h_norm + (size_t)m * H, H, e->eps);
  if (hidden_out) memcpy(hidden_out, e->h_norm, (size_t)B * H * sizeof(float));
  if (e->lm_head.dec_exec && (logits_out || argmax_out)) {
    so4_dec_lm_head(e, e->h_norm, B, logits_out, argmax_out);
  }
}

// ====================================================================================================
// Phase 7: d1-Omni-2B Single-Pass Set-Attention Decision Forward (`d1_attention = "set"`)!
//   - Full-attention layers (layer_type == 2): bidirectional over state + per-question set isolation:
//       sees(tq, tk) = (tq < state_len) || (tk < state_len) || (question_ids[tq] == question_ids[tk])
//   - Conv & Sliding-Window (window=256) layers: 100% causal (exact match to LiquidAI d1/attention.py!)
//   - Zero token generation: projects lm_head ONLY at `slot_positions[0..n_slots-1]` + optional hidden_out[M, H]!
//   - Never touches paged chat KV pool or active sequence slots!
// ====================================================================================================
static void so4_d1_pack_full_qkv(so4_engine_t* e, int l, const float* qkv, const float* x_norm,
                                 int Mc, int start_pos, uint32_t* q_all_bf, float* g_all) {
  const so4_layer_t* L = &e->layers[l];
  int H = e->H, nH = e->n_heads, nKV = e->n_kv;
  int qd = nH * 128, kvd = nKV * 128, tot_qkv = qd + 2 * kvd;
  const float* cos_tbl = e->rope_cos_full;
  const float* sin_tbl = e->rope_sin_full;
  int n_blks = (e->max_seq + 15) / 16;

  #pragma omp parallel for schedule(static, 16) if(Mc >= 8)
  for (int m = 0; m < Mc; ++m) {
    int p = start_pos + m;
    const float* row = qkv + (size_t)m * tot_qkv;
    const float* cp = cos_tbl + (size_t)p * 128;
    const float* sp = sin_tbl + (size_t)p * 128;
    SO4_ALIGNED(64) float tmp[128] ;
    __m512 c0=_mm512_loadu_ps(cp+ 0), c1=_mm512_loadu_ps(cp+16), c2=_mm512_loadu_ps(cp+32), c3=_mm512_loadu_ps(cp+48);
    __m512 c4=_mm512_loadu_ps(cp+64), c5=_mm512_loadu_ps(cp+80), c6=_mm512_loadu_ps(cp+96), c7=_mm512_loadu_ps(cp+112);
    __m512 s0=_mm512_loadu_ps(sp+ 0), s1=_mm512_loadu_ps(sp+16), s2=_mm512_loadu_ps(sp+32), s3=_mm512_loadu_ps(sp+48);
    __m512 s4=_mm512_loadu_ps(sp+64), s5=_mm512_loadu_ps(sp+80), s6=_mm512_loadu_ps(sp+96), s7=_mm512_loadu_ps(sp+112);

    for (int h = 0; h < nH; ++h) {
      so4_rmsnorm_row_opt(row + h * 128, L->q_norm, tmp, 128, e->eps);
      __m512 x0=_mm512_load_ps(tmp+ 0), x1=_mm512_load_ps(tmp+16), x2=_mm512_load_ps(tmp+32), x3=_mm512_load_ps(tmp+48);
      __m512 x4=_mm512_load_ps(tmp+64), x5=_mm512_load_ps(tmp+80), x6=_mm512_load_ps(tmp+96), x7=_mm512_load_ps(tmp+112);
      __m512 r0=_mm512_fnmadd_ps(x4,s0,_mm512_mul_ps(x0,c0)), r1=_mm512_fnmadd_ps(x5,s1,_mm512_mul_ps(x1,c1));
      __m512 r2=_mm512_fnmadd_ps(x6,s2,_mm512_mul_ps(x2,c2)), r3=_mm512_fnmadd_ps(x7,s3,_mm512_mul_ps(x3,c3));
      __m512 r4=_mm512_fmadd_ps (x0,s4,_mm512_mul_ps(x4,c4)), r5=_mm512_fmadd_ps (x1,s5,_mm512_mul_ps(x5,c5));
      __m512 r6=_mm512_fmadd_ps (x2,s6,_mm512_mul_ps(x6,c6)), r7=_mm512_fmadd_ps (x3,s7,_mm512_mul_ps(x7,c7));
      uint32_t* qd_bf = q_all_bf + ((size_t)p * nH + h) * 64;
      _mm512_store_si512((void*)(qd_bf +  0), (__m512i)_mm512_cvtne2ps_pbh(r1, r0));
      _mm512_store_si512((void*)(qd_bf + 16), (__m512i)_mm512_cvtne2ps_pbh(r3, r2));
      _mm512_store_si512((void*)(qd_bf + 32), (__m512i)_mm512_cvtne2ps_pbh(r5, r4));
      _mm512_store_si512((void*)(qd_bf + 48), (__m512i)_mm512_cvtne2ps_pbh(r7, r6));
    }
    int blk = p >> 4, j = p & 15, kpair = j >> 1, khalf = j & 1;
    for (int h = 0; h < nKV; ++h) {
      so4_rmsnorm_row_opt(row + qd + h * 128, L->k_norm, tmp, 128, e->eps);
      __m512 x0=_mm512_load_ps(tmp+ 0), x1=_mm512_load_ps(tmp+16), x2=_mm512_load_ps(tmp+32), x3=_mm512_load_ps(tmp+48);
      __m512 x4=_mm512_load_ps(tmp+64), x5=_mm512_load_ps(tmp+80), x6=_mm512_load_ps(tmp+96), x7=_mm512_load_ps(tmp+112);
      __m512 r0=_mm512_fnmadd_ps(x4,s0,_mm512_mul_ps(x0,c0)), r1=_mm512_fnmadd_ps(x5,s1,_mm512_mul_ps(x1,c1));
      __m512 r2=_mm512_fnmadd_ps(x6,s2,_mm512_mul_ps(x2,c2)), r3=_mm512_fnmadd_ps(x7,s3,_mm512_mul_ps(x3,c3));
      __m512 r4=_mm512_fmadd_ps (x0,s4,_mm512_mul_ps(x4,c4)), r5=_mm512_fmadd_ps (x1,s5,_mm512_mul_ps(x5,c5));
      __m512 r6=_mm512_fmadd_ps (x2,s6,_mm512_mul_ps(x6,c6)), r7=_mm512_fmadd_ps (x3,s7,_mm512_mul_ps(x7,c7));
      SO4_ALIGNED(64) uint32_t k_pairs[64] ;
      _mm512_store_si512((void*)(k_pairs +  0), (__m512i)_mm512_cvtne2ps_pbh(r1, r0));
      _mm512_store_si512((void*)(k_pairs + 16), (__m512i)_mm512_cvtne2ps_pbh(r3, r2));
      _mm512_store_si512((void*)(k_pairs + 32), (__m512i)_mm512_cvtne2ps_pbh(r5, r4));
      _mm512_store_si512((void*)(k_pairs + 48), (__m512i)_mm512_cvtne2ps_pbh(r7, r6));
      uint32_t* kp_blk = e->k_pack_bf16[l] + ((size_t)h * (size_t)n_blks + (size_t)blk) * 1024;
      for (int dp = 0; dp < 64; ++dp) kp_blk[dp * 16 + j] = k_pairs[dp];

      const float* vsrc = row + qd + kvd + h * 128;
      uint32_t* vp_blk = e->v_pack_bf16[l] + ((size_t)h * (size_t)n_blks + (size_t)blk) * 1024;
      for (int d16 = 0; d16 < 8; ++d16) {
        SO4_ALIGNED(32) uint16_t v16[16] ;
        _mm256_store_si256((__m256i*)v16, (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(vsrc + d16 * 16)));
        uint16_t* dst16 = (uint16_t*)(vp_blk + (kpair * 8 + d16) * 16);
        for (int lane = 0; lane < 16; ++lane) dst16[lane * 2 + khalf] = v16[lane];
      }
    }
    float* gm = g_all + (size_t)p * nH;
    if (L->gate_proj) {
      const float* xnm = x_norm + (size_t)m * H;
      for (int h = 0; h < nH; ++h) {
        const float* gw = L->gate_proj + (size_t)h * H;
        __m512 gacc = _mm512_setzero_ps();
        for (int i = 0; i < H; i += 16)
          gacc = _mm512_fmadd_ps(_mm512_loadu_ps(xnm + i), _mm512_loadu_ps(gw + i), gacc);
        gm[h] = 1.0f / (1.0f + expf(-_mm512_reduce_add_ps(gacc)));
      }
    } else {
      for (int h = 0; h < nH; ++h) gm[h] = 1.0f;
    }
  }
}

static void so4_d1_run_set_full_attn(so4_engine_t* e, int l, const uint32_t* q_all_bf, const float* g_all,
                                     int M, int state_len, const int* question_ids, float* bH_all) {
  double t0 = so4_now_s();
  int nH = e->n_heads, nKV = e->n_kv, rep = nH / nKV, qd = nH * 128;
  int n_blks_alloc = (e->max_seq + 15) / 16;
  int total_blks = (M + 15) >> 4;
  __m512 vscale = _mm512_set1_ps(1.0f / sqrtf(128.0f));

  #pragma omp parallel for collapse(2) schedule(dynamic, 4)
  for (int m = 0; m < M; ++m) {
    for (int h = 0; h < nH; ++h) {
      int kv_h = h / rep;
      int q_is_state = (m < state_len) ? 1 : 0;
      int q_grp = question_ids ? question_ids[m] : -1;
      const uint32_t* q_bf = q_all_bf + ((size_t)m * nH + h) * 64;
      __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
      __m512 a4=_mm512_setzero_ps(), a5=_mm512_setzero_ps(), a6=_mm512_setzero_ps(), a7=_mm512_setzero_ps();
      float max_s = -1e30f, sum_e = 0.0f;

      for (int blk = 0; blk < total_blks; ++blk) {
        int t0_k = blk << 4, t1_k = t0_k + 15;
        uint16_t m16 = 0;
        if (!question_ids) {
          // Pure causal fallback
          if (t0_k > m) break;
          if (t1_k <= m) m16 = 0xFFFF;
          else {
            for (int j = 0; j < 16; ++j) if (t0_k + j <= m) m16 |= (uint16_t)(1u << j);
          }
        } else if (q_is_state) {
          // State token sees EVERY real token in [0..M-1]!
          if (t1_k < M) m16 = 0xFFFF;
          else {
            for (int j = 0; j < 16; ++j) if (t0_k + j < M) m16 |= (uint16_t)(1u << j);
          }
        } else {
          // Question token sees state [0..state_len-1] AND its own question (question_ids[tk] == q_grp)!
          if (t1_k < state_len) {
            m16 = 0xFFFF;
          } else {
            for (int j = 0; j < 16; ++j) {
              int tk = t0_k + j;
              if (tk < M && (tk < state_len || question_ids[tk] == q_grp)) m16 |= (uint16_t)(1u << j);
            }
          }
        }
        if (m16 == 0) continue;
        __mmask16 kmask = m16;

        const uint32_t* kp = e->k_pack_bf16[l] + ((size_t)kv_h * (size_t)n_blks_alloc + (size_t)blk) * 1024;
        const uint32_t* vp = e->v_pack_bf16[l] + ((size_t)kv_h * (size_t)n_blks_alloc + (size_t)blk) * 1024;
        __m512 vs = _mm512_setzero_ps();
        for (int dp = 0; dp < 64; ++dp)
          vs = _mm512_dpbf16_ps(vs, (__m512bh)_mm512_set1_epi32((int)q_bf[dp]), (__m512bh)_mm512_load_si512((const void*)(kp + dp * 16)));
        vs = _mm512_mul_ps(vs, vscale);

        float bmax = _mm512_mask_reduce_max_ps(kmask, vs);
        if (bmax > max_s) {
          float corr = expf(max_s - bmax);
          sum_e *= corr;
          __m512 vc = _mm512_set1_ps(corr);
          a0=_mm512_mul_ps(a0,vc); a1=_mm512_mul_ps(a1,vc); a2=_mm512_mul_ps(a2,vc); a3=_mm512_mul_ps(a3,vc);
          a4=_mm512_mul_ps(a4,vc); a5=_mm512_mul_ps(a5,vc); a6=_mm512_mul_ps(a6,vc); a7=_mm512_mul_ps(a7,vc);
          max_s = bmax;
        }
        __m512 vw = _mm512_maskz_mov_ps(kmask, so4_fast_exp_avx512(_mm512_sub_ps(vs, _mm512_set1_ps(max_s))));
        sum_e += _mm512_reduce_add_ps(vw);
        SO4_ALIGNED(32) uint32_t w_bf[8] ;
        _mm256_store_si256((__m256i*)w_bf, (__m256i)_mm512_cvtneps_pbh(vw));
        for (int kpair = 0; kpair < 8; ++kpair) {
          __m512bh vwp = (__m512bh)_mm512_set1_epi32((int)w_bf[kpair]);
          const uint32_t* vpk = vp + (size_t)kpair * 8 * 16;
          a0 = _mm512_dpbf16_ps(a0, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 0 * 16)));
          a1 = _mm512_dpbf16_ps(a1, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 1 * 16)));
          a2 = _mm512_dpbf16_ps(a2, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 2 * 16)));
          a3 = _mm512_dpbf16_ps(a3, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 3 * 16)));
          a4 = _mm512_dpbf16_ps(a4, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 4 * 16)));
          a5 = _mm512_dpbf16_ps(a5, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 5 * 16)));
          a6 = _mm512_dpbf16_ps(a6, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 6 * 16)));
          a7 = _mm512_dpbf16_ps(a7, vwp, (__m512bh)_mm512_load_si512((const void*)(vpk + 7 * 16)));
        }
      }
      float inv_se = g_all[(size_t)m * nH + h] / (sum_e + 1e-12f);
      __m512 vis = _mm512_set1_ps(inv_se);
      float* dst = bH_all + (size_t)m * qd + h * 128;
      _mm512_storeu_ps(dst +   0, _mm512_mul_ps(a0, vis)); _mm512_storeu_ps(dst +  16, _mm512_mul_ps(a1, vis));
      _mm512_storeu_ps(dst +  32, _mm512_mul_ps(a2, vis)); _mm512_storeu_ps(dst +  48, _mm512_mul_ps(a3, vis));
      _mm512_storeu_ps(dst +  64, _mm512_mul_ps(a4, vis)); _mm512_storeu_ps(dst +  80, _mm512_mul_ps(a5, vis));
      _mm512_storeu_ps(dst +  96, _mm512_mul_ps(a6, vis)); _mm512_storeu_ps(dst + 112, _mm512_mul_ps(a7, vis));
    }
  }
  double dt_g = so4_now_s() - t0;
  e->t_conv_gqa += dt_g;
  e->t_gqa      += dt_g;
}

void so4_engine_d1_forward(void* handle, const float* emb_in, int M, int state_len,
                           const int* question_ids, const int* slot_positions, int n_slots,
                           float* slot_logits_out, float* hidden_out) {
  so4_engine_t* e = (so4_engine_t*)handle;
  if (!e || !emb_in || M <= 0 || M > e->max_seq || e->head_dim != 128) return;

  const int* orig_bt = e->active_bt;
  int orig_pos = e->pos;
  e->active_bt = NULL;
  e->pos = 0;

  int H = e->H, nH = e->n_heads;
  int ck1 = e->conv_k > 1 ? e->conv_k - 1 : 1;
  memset(e->conv_states, 0, (size_t)e->n_layers * ck1 * H * sizeof(float));

  float*    h_all    = (float*)aligned_alloc(64, ((size_t)M * H * sizeof(float) + 63) & ~(size_t)63);
  float*    bH_all   = (float*)aligned_alloc(64, ((size_t)M * H * sizeof(float) + 63) & ~(size_t)63);
  uint32_t* q_all_bf = (uint32_t*)aligned_alloc(64, ((size_t)M * nH * 64 * sizeof(uint32_t) + 63) & ~(size_t)63);
  float*    g_all    = (float*)aligned_alloc(64, ((size_t)M * nH * sizeof(float) + 63) & ~(size_t)63);
  memcpy(h_all, emb_in, (size_t)M * H * sizeof(float));

  int c512 = (M > 256 && (e->layers[0].w13.pf512_exec != NULL || (e->has_i8_pf512 && e->turbo_i8_enabled))) ? 1 : 0;
  int c_i8 = (c512 && e->has_i8_pf512 && e->turbo_i8_enabled) ? 1 : 0;
  int chunk_sz = c512 ? 512 : 256;
  int n_chunks = (M + chunk_sz - 1) / chunk_sz;
  float sx[512];

  if (c_i8) so4_deq_start(e, &e->layers[0].op_in, 0);

  for (int l = 0; l < e->n_layers; ++l) {
    const so4_layer_t* L = &e->layers[l];
    const so4_lin_t* next_l_op_in = (l + 1 < e->n_layers) ? &e->layers[l + 1].op_in : NULL;
    int sp_in  = c_i8 ? so4_lin_pf_split_active(e, &L->op_in)  : 0;
    int sp_out = c_i8 ? so4_lin_pf_split_active(e, &L->op_out) : 0;
    int sp_w13 = c_i8 ? so4_lin_pf_split_active(e, &L->w13)    : 0;

    // 1. op_in + Conv / Sliding-Attn (causal) OR Full-Attn (bidirectional `set`!)
    if (L->layer_type == 2 && question_ids != NULL) {
      for (int c = 0; c < n_chunks; ++c) {
        int m_off = c * chunk_sz;
        int Mc = M - m_off; if (Mc > chunk_sz) Mc = chunk_sz;
        float* h_c = h_all + (size_t)m_off * H;
        int wait_c = (c == 0) ? 1 : 0;
        const so4_lin_t* nxt = (c == 0) ? &L->op_out : NULL;
        if (L->gate_proj) {
          #pragma omp parallel for schedule(static)
          for (int m = 0; m < Mc; ++m) so4_rmsnorm_row(h_c + (size_t)m * H, L->op_norm, e->h_norm + (size_t)m * H, H, e->eps);
          so4_pf_prep_x(e, e->h_norm, NULL, L->op_in.su, Mc, H, c512, c_i8, sp_in, sx);
        } else {
          so4_pf_prep_x(e, h_c, L->op_norm, L->op_in.su, Mc, H, c512, c_i8, sp_in, sx);
        }
        so4_pf_dispatch_and_unpack(e, &L->op_in, sx, Mc, c512, c_i8, 0, wait_c, nxt, e->y_pf, e->buf_op_in, NULL, NULL);
        so4_d1_pack_full_qkv(e, l, e->buf_op_in, e->h_norm, Mc, m_off, q_all_bf, g_all);
      }
      so4_d1_run_set_full_attn(e, l, q_all_bf, g_all, M, state_len, question_ids, bH_all);
    } else {
      for (int c = 0; c < n_chunks; ++c) {
        int m_off = c * chunk_sz;
        int Mc = M - m_off; if (Mc > chunk_sz) Mc = chunk_sz;
        float* h_c = h_all + (size_t)m_off * H;
        float* bH_c = bH_all + (size_t)m_off * H;
        int wait_c = (c == 0) ? 1 : 0;
        const so4_lin_t* nxt = (c == 0) ? &L->op_out : NULL;
        if (L->layer_type == 0) {
          so4_pf_prep_x(e, h_c, L->op_norm, L->op_in.su, Mc, H, c512, c_i8, sp_in, sx);
          so4_pf_dispatch_and_unpack(e, &L->op_in, sx, Mc, c512, c_i8, 0, wait_c, nxt, e->y_pf, e->buf_op_in, NULL, NULL);
          so4_run_conv(e, l, e->buf_op_in, bH_c, Mc, 0);
        } else {
          if (L->gate_proj) {
            #pragma omp parallel for schedule(static)
            for (int m = 0; m < Mc; ++m) so4_rmsnorm_row(h_c + (size_t)m * H, L->op_norm, e->h_norm + (size_t)m * H, H, e->eps);
            so4_pf_prep_x(e, e->h_norm, NULL, L->op_in.su, Mc, H, c512, c_i8, sp_in, sx);
          } else {
            so4_pf_prep_x(e, h_c, L->op_norm, L->op_in.su, Mc, H, c512, c_i8, sp_in, sx);
          }
          so4_pf_dispatch_and_unpack(e, &L->op_in, sx, Mc, c512, c_i8, 0, wait_c, nxt, e->y_pf, e->buf_op_in, NULL, NULL);
          so4_run_gqa(e, l, e->buf_op_in, e->h_norm, bH_c, Mc, m_off);
        }
      }
    }

    // 2. op_out + post_op_norm + residual
    for (int c = 0; c < n_chunks; ++c) {
      int m_off = c * chunk_sz;
      int Mc = M - m_off; if (Mc > chunk_sz) Mc = chunk_sz;
      float* h_c = h_all + (size_t)m_off * H;
      float* bH_c = bH_all + (size_t)m_off * H;
      so4_pf_prep_x(e, bH_c, NULL, L->op_out.su, Mc, H, c512, c_i8, sp_out, sx);
      so4_pf_dispatch_and_unpack(e, &L->op_out, sx, Mc, c512, c_i8, 1, (c == 0) ? 1 : 0, (c == 0) ? &L->w13 : NULL,
                                 e->y_pf, bH_c, e->use_sandwich ? L->post_op_norm : NULL, h_c);
    }

    // 3. Zero-buf_I Mega-Fused FFN (w13 -> w2) + post_ffn_norm + residual
    for (int c = 0; c < n_chunks; ++c) {
      int m_off = c * chunk_sz;
      int Mc = M - m_off; if (Mc > chunk_sz) Mc = chunk_sz;
      float* h_c = h_all + (size_t)m_off * H;
      float* bH_c = bH_all + (size_t)m_off * H;
      so4_pf_prep_x(e, h_c, L->ffn_norm, L->w13.su, Mc, H, c512, c_i8, sp_w13, sx);
      so4_pf_w13_to_w2_megafused(e, &L->w13, &L->w2, e->use_sandwich ? L->post_ffn_norm : NULL, sx, Mc,
                                 c512, c_i8, (c == 0) ? 1 : 0, (c == 0) ? 1 : 0,
                                 (c == n_chunks - 1) ? next_l_op_in : NULL,
                                 h_c, bH_c);
    }
  }

  // Final emb_norm across all M tokens (into hidden_out if requested) + lm_head ONLY at slot_positions!
  #pragma omp parallel for schedule(static)
  for (int m = 0; m < M; ++m) {
    float* dst = hidden_out ? (hidden_out + (size_t)m * H) : (bH_all + (size_t)m * H);
    so4_rmsnorm_row(h_all + (size_t)m * H, e->emb_norm, dst, H, e->eps);
  }
  const float* normed_all = hidden_out ? hidden_out : bH_all;

  if (e->lm_head.dec_exec && slot_positions && n_slots > 0 && slot_logits_out) {
    SO4_ALIGNED(64) float slot_h[8 * 4096] ;
    for (int s0 = 0; s0 < n_slots; s0 += 8) {
      int cs = n_slots - s0; if (cs > 8) cs = 8;
      for (int k = 0; k < cs; ++k) {
        int pos = slot_positions[s0 + k];
        if (pos < 0) pos = 0;
        if (pos >= M) pos = M - 1;
        memcpy(slot_h + (size_t)k * H, normed_all + (size_t)pos * H, (size_t)H * sizeof(float));
      }
      so4_dec_lm_head(e, slot_h, cs, slot_logits_out + (size_t)s0 * e->vocab_pad, NULL);
    }
  }

  free(h_all);
  free(bH_all);
  free(q_all_bf);
  free(g_all);
  e->active_bt = orig_bt;
  e->pos = orig_pos;
}
