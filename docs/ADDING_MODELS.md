# Supporting Other Models (Beyond LFM3)

`htr-xdna-server` ships with pre-compiled AIE2P kernels and ready-to-run checkpoints for the **LFM3 family** (`LFM3-Omni-2B`, `LFM3-1.7B`, `d1-Omni-2B`). However, the **`SO4-3.00` codec**, **AIE2P GEMM kernel generators**, **paged INT8/BF16 KV cache**, **radix prefix cache**, and **continuous batching scheduler** are general-purpose linear-algebra building blocks that can run other dense LLMs on AMD XDNA2 NPUs.

This guide walks through the three tiers of bringing up a non-shipped model, from zero-code drop-in to full architecture bring-up.

---

## Quick Decision Matrix

| Tier | Model Family | What You Need to Do | Effort |
|---|---|---|---|
| **Tier 1: Drop-In** | Other LFM3 / LFM2-style GQA + ShortConv hybrids matching bundled `(N, K)` shapes (`D=2048`, `I=7680`, `QKV=3072`) | Quantize with `htr-quantize-xdna` -> launch with `--model-dir` | **~5 minutes, 0 code** |
| **Tier 2: New Shapes, Same Ops** | LFM3 / LFM2 hybrids or pure-Transformer GQA models (SwiGLU + RMSNorm + RoPE + QK-norm, e.g. **Qwen3**, **Olmo-2**) with different `D` / `I` / `V` | Quantize with `htr-quantize-xdna` -> compile `.xdna` kernels for the model's `(N, K)` shapes with `kernels/generators/` -> launch with `--model-dir` | **~15 minutes, 0–20 LOC** |
| **Tier 3: Architecture Extensions** | Models without QK-norm (**Llama-3**, **Mistral**, **SmolLM2**), models with QKV bias (**Qwen2.5**), GeGLU (**Gemma-3**), or new vision/audio towers | Same as Tier 2 + small targeted edits in `src/lfm3_so4_engine.c`, `src/so4_runner.py`, and `src/chat_protocol.py` | **~1–2 hours** |

---

## Hardware & Alignment Constraints to Check First

Before quantizing a new model, check its `config.json` against the AIE2P 32-core array tiling rules:

1. **Matrix alignment (`N % 512 == 0`, `K % 256 == 0`):**
   - The 8-column x 4-row AIE2P array processes `512` output rows (`8 cols x 64 rows`) and `256` input cols (`4 rows x 64 cols`) per tile pass.
   - `htr-quantize-xdna` already auto-pads `lm_head` (`vocab_size`) up to a multiple of `512` with zero rows.
   - For hidden/FFN matrices:
     - **Naturally aligned examples:**
       - `D=2048` (LFM3, Qwen3-1.7B/4B, Llama-3.2-1B), `D=2560` (Qwen3-4B), `D=3072` (Llama-3.2-3B), `D=4096` (Llama-3.1-8B, Qwen3-8B, Mistral-7B)
       - `I=6144`, `I=7680`, `I=8192`, `I=9216`, `I=9728` (pad to `10240`), `I=10240`, `I=12288`, `I=14336`
     - **If `I` or `QKV` is not a multiple of `512`/`256`** (for example, `I=8192` is aligned, whereas `I=5632` is `22*256` and `2*I=11264` is `22*512` — BOTH aligned! Whereas `I=6144` is exact, and `QKV = (H + 2*H_kv)*Dh` needs to be a multiple of `512`): pad the output rows of `W_qkv` / `W_13` (and matching input cols of `W_2`) with zero rows/cols during export.
2. **Attention head dimension (`head_dim`):**
   - `src/lfm3_so4_engine.c` has AVX-512 BF16/INT8 paged attention fast paths tuned for `head_dim == 64` and `head_dim == 128` (covering virtually all 1B–14B models including Qwen3, Llama-3, Mistral, Gemma-3, SmolLM2).
3. **Memory budget on Strix Halo:**
   - At `3.000 BPW` (`0.375 bytes/param`), a dense `4B` model takes **~1.5 GB** in `weights_so4.bin` and an `8B` model takes **~3.0 GB**, leaving >100 GB of unified memory free for your iGPU / ROCm workload!

---

## Step 1: Quantize Your Model with `HawgAuto/HTR`

The `SO4-3.00` quantizer lives in [`HawgAuto/HTR`](https://github.com/HawgAuto/HTR) (`htr/xdna_so4.py`, CLI `htr-quantize-xdna`). It runs **100% on CPU** (zero GPU touch) and already recognizes both LFM3 keys (`operator_norm`, `feed_forward.w1/w2/w3`, `layer_types`) and standard Hugging Face Transformer keys (`input_layernorm`, `post_attention_layernorm`, `mlp.gate_proj/up_proj/down_proj`, `q_norm`/`k_norm`, defaulting `layer_types` to all `full_attention`).

```bash
# 1. Install the HTR quantizer
git clone https://github.com/HawgAuto/HTR.git
cd HTR
pip install --no-build-isolation --no-deps .

# 2. Quantize any aligned dense checkpoint (CPU-only, ~1.3 GiB peak RAM)
htr-quantize-xdna \
  --model /path/to/MyModel-BF16 \
  --out /path/to/MyModel-HTR-SO4 \
  --calib /path/to/wiki.train.raw \
  --n-seq 16 --seq-len 256 --beta 0.5 \
  --export-unified
```

The output directory is a self-contained checkpoint containing:
- `weights_so4.bin`, `manifest_so4.json`, `params_so4.npz`, `embed_tokens.bf16.bin`, `lut_vldb4x32.bin`, `codebook_i8.npy`
- `config.json`, `tokenizer.json`, `tokenizer_config.json` (plus `omni_mm.safetensors` if multimodal)

---

## Step 2: Check Required `(N, K)` Shapes & Compile Any Missing `.xdna` Kernels

Inspect the unique matrix shapes in your newly generated `manifest_so4.json` and compare them against `kernels/so4/` and `kernels/i8/`:

```bash
python3 - /path/to/MyModel-HTR-SO4/manifest_so4.json <<'PYEOF'
import json, os, sys
m = json.load(open(sys.argv[1]))
shapes = sorted({tuple(v["shape"]) for v in m["matrices"].values()})
print("Unique (N, K) shapes in manifest:")
for N, K in shapes:
    dec = f"kernels/so4/so4_dec32_{N}x{K}.xdna"
    pf  = f"kernels/so4/so4_pf512_{N}x{K}.xdna"
    i8  = f"kernels/i8/i8_pf512_128_{N}x{K}.xdna"
    print(f"  ({N:6d}, {K:5d})  dec={os.path.exists(dec)}  pf512={os.path.exists(pf)}  i8_128={os.path.exists(i8)}")
PYEOF
```

For any `(N, K)` shape marked `False`, generate and compile the AIE2P kernel using `hrx-loom`'s `loom-compile` and the bundled generators in `kernels/generators/`:

```bash
# Example: compile decode + prefill kernels for a new shape (e.g. N=4096, K=2048).
# Generators take positional arguments: <N> <K> [<srs_shift>] <out_prefix>.
# 1. Decode kernel (M=1..8, 32 tiles) -> kernels/so4/so4_dec32_<N>x<K>.xdna
python3 kernels/generators/gen_so4_decode_32t.py 4096 2048 kernels/so4/so4_dec32_4096x2048

# 2. SO4 prefill kernel (M=256; used as the automatic fallback when pf512 is absent)
#    -> kernels/so4/so4_pf256_<N>x<K>.xdna
python3 kernels/generators/gen_so4_prefill_m256.py 4096 2048 5 kernels/so4/so4_pf256_4096x2048

# 3. Turbo I8 prefill kernel (only for the i8 fast path; SO4 is enough for a first bring-up)
#    -> kernels/i8/i8_pf512_128_<N>x<K>.xdna
python3 kernels/generators/gen_i8_prefill_128.py <N> <K> <sh_acc> <sh_out> <out_prefix>
```

> **Tip:** `pf256` is a correct (slower) fallback and is selected automatically when no `pf512`
> kernel is present. The M=512 v2 generator imports `gen_so4_prefill_m512.py`, which is not
> shipped in this tree, so `pf256` is the supported path unless you add that module.
> Compiling a full model's unique `(N, K)` shapes typically takes ~60–120 seconds total on CPU
> and produces ~2–5 MB of reusable `.xdna` ELFs.

---

## Step 3: Launch Directly with `--model-dir`

Once `manifest_so4.json` and the `.xdna` kernels for its shapes exist, boot the OpenAI server directly against your directory:

```bash
python3 openai_server.py \
  --model-dir /path/to/MyModel-HTR-SO4 \
  --kv-dtype int8 \
  --port 8098
```

`--model-dir` automatically registers your checkpoint in the scheduler, detects `config.json` / `tokenizer.json`, and serves it at `POST /v1/chat/completions` and `POST /v1/completions`!

---

## Step 4: Checklist for Tier 3 Architecture Variations

If your model differs from LFM3's operator set, here are the exact places in the codebase to wire it in:

| Feature | Where to Edit | Notes |
|---|---|---|
| **Pure-Transformer (no ShortConv layers)** | Already handled! | `so4_runner.py` defaults `layer_types` to `["full_attention"] * n_layers`; `lfm3_so4_engine.c` skips conv buffers cleanly when all layers are attention. |
| **No QK-Norm (Llama-3 / Mistral / SmolLM2 / Spark)** | Already handled! | Pass `NULL` for `q_norm` / `k_norm`; `so4_rmsnorm_row_opt` skips the per-head RMSNorm when the weight pointer is `NULL`. |
| **Attention QKV Bias (Qwen2.5)** | `htr/xdna_so4.py` + `src/lfm3_so4_engine.c` | Save `L{i}.qkv_bias` into `params_so4.npz` and add it right after the `qkv` GEMM before RoPE. |
| **GeGLU Activation (Gemma-3 / Spark)** | Already handled! | Set `hidden_act: "gelu"` in `config.json`; the quantizer writes `mlp_act` into `manifest_so4.json`; the engine dispatches exact-erf AVX-512 GELU (`so4_mlp_act_avx512`) in all three FFN epilogues. |
| **Slice / Partial RoPE (Spark)** | Already handled! | Set the model's `rope_parameters`; the quantizer auto-detects `Spark*` and writes `rope_style: "slice"` plus per-layer `rope_rot`. `so4_engine_set_model_cfg` forwards both to the FP32 GQA fallback. |
| **`head_dim == 256` (Spark)** | Already handled (FP32 fallback) | The BF16/INT8 paged-attention fast paths require `head_dim == 128`; other head dims use `so4_run_gqa_ex`, which is correct but slower. GEMM kernels are independent of head dim. |
| **Chat Template / Stop Tokens / Tool Parser** | `src/chat_protocol.py` | Add a formatter branch for `<|begin_of_text|>` (Llama-3) or `<|im_start|>` (Qwen3 uses ChatML, very close to LFM3!). |
| **New Vision / Audio Encoders** | `src/omni_runtime.py` | Runs 100% on CPU BF16 via PyTorch, completely decoupled from the NPU C engine. Any encoder returning `[N_tokens, H]` float32 embeddings plugs straight into `so4_engine_prefill_slot(..., embed_override)`. |

---

## Example: Spark-X2.6 (1.7B / 4B)

Spark-X2.6 is a Llama-style GQA transformer with three Tier-3 features, all handled by the
existing flags above:

- **GeGLU** (`hidden_act="gelu"`, exact erf) instead of SwiGLU.
- **Slice partial RoPE**: three `sliding_attention` layers with full-width rotary (`theta=1e4`)
  followed by one `full_attention` layer whose rotary covers `0.25 * head_dim` (`theta=5e6`),
  repeating.
- **Per-head sigmoid output gate** (`g_proj`), fused `q_k_v_proj`, tied embeddings,
  `head_dim=256`, no QK-norm.

The quantizer recognizes `Spark2_5ForCausalLM` and writes `mlp_act="gelu"`,
`rope_style="slice"`, and per-layer `rope_rot` into `manifest_so4.json`; the engine applies
them through `so4_engine_set_model_cfg`. No further code changes are needed.

**Spark-X2.6-1.7B** (`D=2048`, `I=6656`, 28 layers, 8/2 heads, `Dh=256`, `V=131072`):
`qkv 3072x2048`, `o_proj 2048x2048`, `w13 13312x2048`, `w2 2048x6656`, `lm_head 131072x2048`.
Bundled in `kernels/so4/`: `so4_dec32_{3072x2048,2048x2048,13312x2048,2048x6656,131072x2048}.xdna`
and `so4_pf256_{13312x2048,2048x6656}.xdna` (the `3072x2048`/`2048x2048` pf256 kernels already exist).

**Spark-X2.6-4B** (`D=2560`, `I=10240`, 36 layers, 16/4 heads, `Dh=256`, `V=131072`):
`qkv 6144x2560`, `o_proj 2560x4096`, `w13 20480x2560`, `w2 2560x10240`, `lm_head 131072x2560`.
Note: `N=2560` gives an **odd** number of 512-row passes; the decode generator currently
asserts an even pass count, so pad those output rows (or extend the generator) before compiling.

Validate decode-only with the direct runner (no prefill `pf512` needed):

```bash
python3 src/so4_runner.py \
  --model /path/to/Spark-X2.6-1.7B-HTR-SO4 \
  --tokenizer /path/to/Spark-X2.6-1.7B-HTR-SO4 \
  --kernels kernels/so4
```

`head_dim=256` uses the FP32 `so4_run_gqa_ex` fallback, so decode is slower than the
`Dh=128` LFM3 fast path; the `Dh==256` BF16/INT8 paged path is a follow-up.

---

## Contributing New Model Support

PRs adding kernel shapes, model presets in `src/engine_scheduler.py`, or chat-template adapters in `src/chat_protocol.py` are very welcome! If you publish a quantized checkpoint on Hugging Face, tag it with `htr-so4` and link back to `HawgAuto/htr-xdna-server`.
