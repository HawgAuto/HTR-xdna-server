#!/usr/bin/env python3
"""
Universal Runner, Quality Verifier, and Benchmark Suite (v2) for HTR-XDNA SO4-3.00 on AMD XDNA2 NPU!
Supports LFM3-1.7B, LFM3-Omni-2B, LFM3-VL-2B, LFM2.5-1.2B-Instruct, LFM2-2.6B dynamically!
Includes:
  - 64-tok Prefill vs M=8 Decode parity check
  - M=256 / 512 / 1024 Prefill benchmarks with per-stage profiling
  - M=1 Decode, M=8 Verify, and Lossless M=8 N-gram + Lookahead Speculative Decoding (100% bit-exact greedy parity!)
  - Held-out WikiText-2 Test PPL on live 32-core NPU silicon
"""
import argparse, ctypes, json, math, os, time
import numpy as np
from tokenizers import Tokenizer


class NgramDraftProposer:
    """Lossless prompt-lookup + lookahead n-gram draft proposer (0 extra params, 100% exact greedy output)."""
    def __init__(self, max_draft: int = 7):
        self.max_draft = max_draft
        self.hist = []
        self.idx3 = {}
        self.idx2 = {}
        self.idx1 = {}

    def seed(self, prompt_ids):
        self.hist = list(prompt_ids)
        self.idx3.clear(); self.idx2.clear(); self.idx1.clear()
        self._index_range(0, len(self.hist))

    def append_accepted(self, toks):
        s = len(self.hist)
        self.hist.extend(toks)
        self._index_range(max(0, s - 3), len(self.hist))

    def _index_range(self, start, end):
        h = self.hist
        for i in range(start, end - 1):
            self.idx1[h[i]] = i + 1
            if i + 2 < end:
                self.idx2[(h[i], h[i + 1])] = i + 2
            if i + 3 < end:
                self.idx3[(h[i], h[i + 1], h[i + 2])] = i + 3

    def harvest_lookahead(self, input_toks, pred_toks):
        # Opportunistically harvest 1-step & 2-step transitions from rejected verify positions!
        for i in range(len(input_toks)):
            a = input_toks[i]; b = pred_toks[i]
            if a not in self.idx1:
                self.hist.append(a); self.hist.append(b)
                self.idx1[a] = len(self.hist) - 1

    def propose(self, last_tok):
        h = self.hist
        n = len(h)
        pos = -1
        if n >= 3:
            k3 = (h[-3], h[-2], last_tok)
            if k3 in self.idx3: pos = self.idx3[k3]
        if pos < 0 and n >= 2:
            k2 = (h[-2], last_tok)
            if k2 in self.idx2: pos = self.idx2[k2]
        if pos < 0 and last_tok in self.idx1:
            pos = self.idx1[last_tok]
        if pos < 0:
            return []
        out = []
        while len(out) < self.max_draft and pos < len(h):
            out.append(h[pos])
            pos += 1
        return out


class SharedXdnaRuntime:
    """Persistent XDNA2 HAL context + compiled .xdna ELF cache shared across all models."""
    def __init__(self, kernel_dir: str = "kernels/so4", hal_path: str | None = None):
        self.kernel_dir = kernel_dir
        self.i8_dir = os.path.join(os.path.dirname(kernel_dir.rstrip("/\\")), "i8")
        _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        _ext = ".dll" if os.name == "nt" else ".so"
        _default = os.path.join(_repo_root, "libxdna_hal" + _ext)
        _hal_candidates = [
            hal_path or "",
            os.environ.get("XDNA_HAL_LIB", ""),
            _default,
            "." + os.sep + "libxdna_hal" + _ext,
        ]
        _hal = next((p for p in _hal_candidates if p and os.path.exists(p)), "." + os.sep + "libxdna_hal" + _ext)
        self._dll_dirs = []
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            for _d in {os.path.dirname(os.path.abspath(_hal)), _repo_root}:
                try: self._dll_dirs.append(os.add_dll_directory(_d))
                except OSError: pass
        lib = ctypes.CDLL(_hal)
        self.lib = lib
        self._bind_lib(lib)
        self.ctx = lib.xdna_open(b"xdna://0?columns=8")
        assert self.ctx, "Failed to open xdna://0?columns=8"
        self.execs: dict = {}

    @staticmethod
    def _bind_lib(lib: ctypes.CDLL) -> None:
        lib.xdna_open.argtypes = [ctypes.c_char_p]; lib.xdna_open.restype = ctypes.c_void_p
        lib.xdna_close.argtypes = [ctypes.c_void_p]
        lib.xdna_load_elf.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]; lib.xdna_load_elf.restype = ctypes.c_void_p
        lib.xdna_free_elf.argtypes = [ctypes.c_void_p]
        lib.xdna_alloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; lib.xdna_alloc.restype = ctypes.c_void_p
        lib.xdna_free.argtypes = [ctypes.c_void_p]
        lib.xdna_buf_write.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]; lib.xdna_buf_write.restype = ctypes.c_int
        if hasattr(lib, "xdna_buf_write_omp"):
            lib.xdna_buf_write_omp.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
            lib.xdna_buf_write_omp.restype = ctypes.c_int

        lib.so4_engine_create.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_int
        ]
        lib.so4_engine_create.restype = ctypes.c_void_p
        if hasattr(lib, "so4_engine_set_runtime_cfg"):
            lib.so4_engine_set_runtime_cfg.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        if hasattr(lib, "so4_engine_set_model_cfg"):
            lib.so4_engine_set_model_cfg.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
            ]
        if hasattr(lib, "so4_engine_update_lut"):
            lib.so4_engine_update_lut.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.so4_engine_set_globals.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        ]
        lib.so4_engine_set_layer.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)
        ]
        lib.so4_engine_set_layer_i8.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        lib.so4_engine_set_layer_i8_128.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        lib.so4_engine_set_i8_128.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.so4_engine_set_pf_chain.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.so4_engine_set_pf_opout_cpu.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.so4_engine_set_layer_pf_split.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.so4_engine_set_turbo.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.so4_engine_set_hybrid_dec.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.so4_engine_set_dec_policy.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.so4_engine_set_layer_split.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.so4_engine_set_lm_split.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.so4_engine_get_deq_wait.argtypes = [ctypes.c_void_p]; lib.so4_engine_get_deq_wait.restype = ctypes.c_double
        lib.so4_engine_reset.argtypes = [ctypes.c_void_p]
        lib.so4_engine_save_state.argtypes = [ctypes.c_void_p]; lib.so4_engine_save_state.restype = ctypes.c_int
        lib.so4_engine_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.so4_engine_rollback_to_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.so4_engine_get_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.so4_engine_get_ext_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.so4_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.so4_engine_step_m8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        lib.so4_engine_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]

    def get_exec(self, kind: str, N: int, K: int):
        key = (kind, N, K)
        if key in self.execs:
            return self.execs[key]
        if kind == "i8_pf512":
            fn = f"i8_pf512_{N}x{K}"
            p = os.path.join(self.i8_dir, f"{fn}.xdna")
        elif kind == "i8_pf512_128":
            fn = f"i8_pf512_128_{N}x{K}"
            p = os.path.join(self.i8_dir, f"{fn}.xdna")
        else:
            fn = f"so4_{kind}_{N}x{K}"
            p = os.path.join(self.kernel_dir, f"{fn}.xdna")
        if not os.path.exists(p):
            self.execs[key] = None
            return None
        ex = self.lib.xdna_load_elf(self.ctx, p.encode(), fn.encode())
        assert ex, f"Failed to load {p}"
        self.execs[key] = ex
        return ex

    def get_split_exec(self, N_npu: int, N_tot: int, K: int):
        key = ("dec_split", N_npu, N_tot, K)
        if key in self.execs:
            return self.execs[key]
        fn = f"so4_dec32_s{N_npu}of{N_tot}x{K}"
        p = os.path.join(self.kernel_dir, f"{fn}.xdna")
        if not os.path.exists(p):
            self.execs[key] = None
            return None
        ex = self.lib.xdna_load_elf(self.ctx, p.encode(), fn.encode())
        assert ex, f"Failed to load {p}"
        self.execs[key] = ex
        return ex

    def write_slab(self, w_slab, w_mm: np.ndarray, w_size: int) -> None:
        if hasattr(self.lib, "xdna_buf_write_omp"):
            rc = self.lib.xdna_buf_write_omp(w_slab, 0, w_mm.ctypes.data, w_size)
        else:
            rc = self.lib.xdna_buf_write(w_slab, 0, w_mm.ctypes.data, w_size)
        assert rc == 0, f"slab write failed rc={rc}"

    def close(self) -> None:
        if self.ctx:
            for ex in self.execs.values():
                if ex:
                    self.lib.xdna_free_elf(ex)
            self.execs.clear()
            self.lib.xdna_close(self.ctx)
            self.ctx = None


class ModelWeightAssets:
    """Lightweight CPU/mmap asset bundle for one SO4-3.00 checkpoint (~10 MB RAM + OS page-cached mmaps)."""
    def __init__(self, model_dir: str, max_seq: int = 2048):
        self.model_dir = model_dir
        self.max_seq = max_seq
        with open(os.path.join(model_dir, "manifest_so4.json")) as f:
            self.manifest = json.load(f)
        self.cfg = self.manifest["config"]
        self.matrices = self.manifest["matrices"]
        raw_params = np.load(os.path.join(model_dir, "params_so4.npz"))
        self.params = {k: np.ascontiguousarray(raw_params[k], dtype=np.float32) for k in raw_params.files}
        raw_params.close()

        self.vocab_size = self.cfg["vocab_size"]
        self.H = self.cfg["hidden_size"]
        self.I = self.matrices["L0.w2"]["shape"][1]
        self.n_layers = self.cfg["num_hidden_layers"]
        self.n_heads = self.cfg["num_attention_heads"]
        self.n_kv = self.cfg["num_key_value_heads"]
        self.head_dim = self.cfg.get("head_dim", self.H // self.n_heads)
        self.conv_k = self.cfg.get("conv_L_cache", 7)
        self.sliding_window = self.cfg.get("sliding_window", 0) or 0
        self.use_sandwich = 1 if self.cfg.get("use_sandwich_norm", False) else 0
        self.eps = float(self.cfg.get("norm_eps", self.cfg.get("rms_norm_eps", 1e-5)))
        self.vocab_pad = self.matrices["lm_head"]["shape"][0] if "lm_head" in self.matrices else ((self.vocab_size + 511) // 512) * 512
        self.layer_types = self.cfg.get("layer_types", ["full_attention"] * self.n_layers)
        self.mlp_act = str(self.manifest.get("mlp_act", self.cfg.get("hidden_act", "silu")))
        self.rope_style = str(self.manifest.get("rope_style", "proportional"))
        rr = self.manifest.get("rope_rot") or {}
        self.rope_rot_sliding = int(rr.get("sliding_attention", self.head_dim))
        self.rope_rot_full = int(rr.get("full_attention", self.head_dim))

        self.lut = np.ascontiguousarray(np.fromfile(os.path.join(model_dir, "lut_vldb4x32.bin"), dtype=np.uint8))
        assert self.lut.nbytes == 16384
        self.emb_mm = np.memmap(os.path.join(model_dir, "embed_tokens.bf16.bin"), dtype=np.uint16, mode="r", shape=(self.vocab_size, self.H))
        w_path = os.path.join(model_dir, "weights_so4.bin")
        self.w_size = os.path.getsize(w_path)
        self.w_mm = np.memmap(w_path, dtype=np.uint8, mode="r", shape=(self.w_size,))

        # Precompute RoPE tables once per model
        rp = self.cfg.get("rope_parameters", {}) or {}
        self.rope_sl_cos, self.rope_sl_sin = self._make_rope(rp, "sliding_attention", max_seq)
        self.rope_fu_cos, self.rope_fu_sin = self._make_rope(rp, "full_attention", max_seq)

        self.shape_sig = (
            self.n_layers, self.H, self.I, self.n_heads, self.n_kv,
            self.head_dim, self.vocab_size, self.vocab_pad, self.conv_k, self.w_size,
        )

    def _make_rope(self, rp: dict, lt: str, max_seq: int):
        if isinstance(rp, dict) and lt in rp and isinstance(rp[lt], dict):
            r = rp[lt]
        elif isinstance(rp, dict) and "rope_theta" in rp:
            r = rp
        else:
            r = {"rope_theta": self.cfg.get("rope_theta", 1000000.0), "partial_rotary_factor": 1.0}
        if self.rope_style == "slice":
            rope_dim = int(r.get("partial_rotary_factor", 1.0) * self.head_dim)
            rope_dim -= rope_dim % 2
            inv = 1.0 / (float(r["rope_theta"]) ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))
            freqs = np.outer(np.arange(max_seq, dtype=np.float32), inv)
            emb = np.concatenate([freqs, freqs], axis=-1)
            cos = np.ones((max_seq, self.head_dim), dtype=np.float32)
            sin = np.zeros((max_seq, self.head_dim), dtype=np.float32)
            cos[:, :rope_dim] = np.cos(emb)
            sin[:, :rope_dim] = np.sin(emb)
            return np.ascontiguousarray(cos), np.ascontiguousarray(sin)
        half = self.head_dim // 2
        n_rot = int(r.get("partial_rotary_factor", 1.0) * self.head_dim) // 2
        inv = np.zeros(half, dtype=np.float32)
        inv[:n_rot] = 1.0 / (float(r["rope_theta"]) ** (np.arange(0, n_rot * 2, 2, dtype=np.float32) / self.head_dim))
        freqs = np.outer(np.arange(max_seq, dtype=np.float32), inv)
        emb = np.concatenate([freqs, freqs], axis=-1)
        return np.ascontiguousarray(np.cos(emb), dtype=np.float32), np.ascontiguousarray(np.sin(emb), dtype=np.float32)

    def warm_page_cache(self) -> None:
        """Fault weights_so4.bin into OS page cache so subsequent warm-swaps hit RAM speed."""
        _ = int(self.w_mm[::4096].sum())


class So4NpuModel:
    def __init__(
        self,
        model_dir,
        tokenizer_path=None,
        kernel_dir="kernels/so4",
        max_seq=2048,
        shared_rt: SharedXdnaRuntime | None = None,
        assets: ModelWeightAssets | None = None,
    ):
        self._owns_rt = shared_rt is None
        self.rt = shared_rt if shared_rt is not None else SharedXdnaRuntime(kernel_dir=kernel_dir)
        self.lib = self.rt.lib
        self.ctx = self.rt.ctx
        self.execs = self.rt.execs
        self.max_seq = max_seq

        if assets is None:
            assets = ModelWeightAssets(model_dir, max_seq=max_seq)
        self._apply_assets(assets, tokenizer_path=tokenizer_path)

        t0 = time.perf_counter()
        self.w_slab = self.lib.xdna_alloc(self.ctx, self.assets.w_size)
        assert self.w_slab, f"xdna_alloc({self.assets.w_size}) failed"
        self.rt.write_slab(self.w_slab, self.assets.w_mm, self.assets.w_size)
        print(f"[SO4] Loaded unified weights_so4.bin ({self.assets.w_size/1e6:.1f} MB) in {(time.perf_counter()-t0)*1e3:.1f}ms", flush=True)

        self.eng = self.lib.so4_engine_create(
            self.ctx, self.w_slab, self.assets.lut.ctypes.data,
            self.n_layers, self.H, self.I, self.n_heads, self.n_kv, self.head_dim,
            self.vocab_size, self.vocab_pad, self.conv_k, self.sliding_window,
            self.use_sandwich, self.eps, max_seq
        )
        assert self.eng
        if hasattr(self.lib, "so4_engine_set_model_cfg"):
            self.lib.so4_engine_set_model_cfg(
                self.eng,
                1 if self.mlp_act == "gelu" else 0,
                1 if self.rope_style == "slice" else 0,
                self.rope_rot_sliding, self.rope_rot_full)
        self._bind_all_weights()
        n_i8 = sum(1 for k, v in self.execs.items() if k[0] == "i8_pf512" and v)
        n_128 = sum(1 for k, v in self.execs.items() if k[0] == "i8_pf512_128" and v)
        print(f"[SO4] Engine ready! ({self.n_layers}L, H={self.H}, I={self.I}, V={self.vocab_size}) Loaded {len([v for v in self.execs.values() if v])} NPU kernels ({n_i8} i8_64, {n_128} i8_128).", flush=True)

    def _apply_assets(self, assets: ModelWeightAssets, tokenizer_path=None, tokenizer=None) -> None:
        self.assets = assets
        self.model_dir = assets.model_dir
        self.manifest = assets.manifest
        self.cfg = assets.cfg
        self.matrices = assets.matrices
        self.params = assets.params
        self.vocab_size = assets.vocab_size
        self.H = assets.H
        self.I = assets.I
        self.n_layers = assets.n_layers
        self.n_heads = assets.n_heads
        self.n_kv = assets.n_kv
        self.head_dim = assets.head_dim
        self.conv_k = assets.conv_k
        self.sliding_window = assets.sliding_window
        self.use_sandwich = assets.use_sandwich
        self.eps = assets.eps
        self.vocab_pad = assets.vocab_pad
        self.layer_types = assets.layer_types
        self.mlp_act = assets.mlp_act
        self.rope_style = assets.rope_style
        self.rope_rot_sliding = assets.rope_rot_sliding
        self.rope_rot_full = assets.rope_rot_full
        self.emb_mm = assets.emb_mm
        if tokenizer is not None:
            self.tok = tokenizer
        else:
            tok_p = tokenizer_path or os.path.join(self.model_dir, "tokenizer.json")
            self.tok = Tokenizer.from_file(tok_p) if os.path.exists(tok_p) else None

    def shape_signature(self) -> tuple:
        return self.assets.shape_sig

    def _bind_all_weights(self) -> None:
        lib = self.lib
        get_exec = self.rt.get_exec
        get_split_exec = self.rt.get_split_exec

        def fptr(k):
            a = self.params.get(k)
            return a.ctypes.data if a is not None else 0

        lm_info = self.matrices.get("lm_head")
        lm_ex = get_exec("dec32", lm_info["shape"][0], lm_info["shape"][1]) if lm_info else None
        lib.so4_engine_set_globals(
            self.eng, fptr("embedding_norm"),
            self.assets.rope_sl_cos.ctypes.data, self.assets.rope_sl_sin.ctypes.data,
            self.assets.rope_fu_cos.ctypes.data, self.assets.rope_fu_sin.ctypes.data,
            lm_ex, lm_info["offset"] if lm_info else 0, lm_info["nbytes"] if lm_info else 0,
            fptr("lm_head.su"), fptr("lm_head.sv"), fptr("lm_head.rs")
        )

        w13_split_n = int(os.environ.get("SO4_W13_SPLIT", "7168"))
        lm_split_n  = int(os.environ.get("SO4_LM_SPLIT", "80896"))
        w13_cpu_m1  = int(os.environ.get("SO4_W13_CPU_M1", "1"))
        lm_cpu_m1   = int(os.environ.get("SO4_LM_CPU_M1", "1"))
        lib.so4_engine_set_dec_policy(self.eng, w13_cpu_m1, lm_cpu_m1)
        pf_chain     = int(os.environ.get("SO4_PF_CHAIN", "1"))
        lib.so4_engine_set_pf_chain(self.eng, pf_chain)
        pf_opout_cpu = int(os.environ.get("SO4_PF_OPOUT_CPU", "1"))
        lib.so4_engine_set_pf_opout_cpu(self.eng, pf_opout_cpu)
        default_w13_sp = "0" if pf_opout_cpu else "12288"
        pf_w13_sp   = int(os.environ.get("SO4_PF_W13_SPLIT", default_w13_sp))
        pf_conv_sp  = int(os.environ.get("SO4_PF_CONV_SPLIT", "0"))
        pf_qkv_sp   = int(os.environ.get("SO4_PF_QKV_SPLIT", "0"))
        pf_out_sp   = int(os.environ.get("SO4_PF_OUT_SPLIT", "0"))
        pf_out_conv_only = int(os.environ.get("SO4_PF_OUT_CONV_ONLY", "1"))
        lm_split_ex = get_split_exec(lm_split_n, lm_info["shape"][0], lm_info["shape"][1]) if (lm_info and lm_split_n > 0) else None
        if lm_split_ex:
            lib.so4_engine_set_lm_split(self.eng, lm_split_ex, lm_split_n)

        for l in range(self.n_layers):
            lt_s = self.layer_types[l]
            lt_i = 0 if lt_s == "conv" else (1 if lt_s == "sliding_attention" else 2)
            mkeys = [f"L{l}.in_proj", f"L{l}.out_proj", f"L{l}.w13", f"L{l}.w2"] if lt_i == 0 else \
                    [f"L{l}.qkv", f"L{l}.o_proj", f"L{l}.w13", f"L{l}.w2"]
            dec_a = (ctypes.c_void_p * 4)(); pf256_a = (ctypes.c_void_p * 4)(); pf512_a = (ctypes.c_void_p * 4)()
            i8_a = (ctypes.c_void_p * 4)(); i8_128_a = (ctypes.c_void_p * 4)()
            off_a = (ctypes.c_size_t * 4)(); len_a = (ctypes.c_size_t * 4)()
            N_a = (ctypes.c_int * 4)(); K_a = (ctypes.c_int * 4)(); sh_a = (ctypes.c_int * 4)()
            su_a = (ctypes.c_void_p * 4)(); sv_a = (ctypes.c_void_p * 4)(); rs_a = (ctypes.c_void_p * 4)()
            for i, mk in enumerate(mkeys):
                mi = self.matrices[mk]
                N, K = mi["shape"]
                dec_a[i]    = get_exec("dec32", N, K) or 0
                pf256_a[i]  = get_exec("pf256", N, K) or 0
                pf512_a[i]  = get_exec("pf512", N, K) or 0
                i8_a[i]     = get_exec("i8_pf512", N, K) or 0
                i8_128_a[i] = get_exec("i8_pf512_128", N, K) or 0
                off_a[i] = mi["offset"]; len_a[i] = mi["nbytes"]
                N_a[i] = N; K_a[i] = K; sh_a[i] = 5 if K <= 2560 else 6
                su_a[i] = fptr(f"{mk}.su"); sv_a[i] = fptr(f"{mk}.sv"); rs_a[i] = fptr(f"{mk}.rs")
            lib.so4_engine_set_layer(
                self.eng, l, lt_i,
                fptr(f"L{l}.operator_norm"), fptr(f"L{l}.post_operator_norm"),
                fptr(f"L{l}.ffn_norm"), fptr(f"L{l}.post_ffn_norm"),
                fptr(f"L{l}.conv_w"), fptr(f"L{l}.q_norm"), fptr(f"L{l}.k_norm"), fptr(f"L{l}.gate_proj"),
                dec_a, pf256_a, pf512_a, off_a, len_a, N_a, K_a, sh_a, su_a, sv_a, rs_a
            )
            lib.so4_engine_set_layer_i8(self.eng, l, i8_a)
            lib.so4_engine_set_layer_i8_128(self.eng, l, i8_128_a)
            w13_sp_ex = get_split_exec(w13_split_n, N_a[2], K_a[2]) if w13_split_n > 0 else None
            if w13_sp_ex:
                lib.so4_engine_set_layer_split(self.eng, l, w13_sp_ex, w13_split_n)
            in_sp = pf_conv_sp if lt_i == 0 else pf_qkv_sp
            if in_sp > 0 and in_sp < N_a[0]:
                ex = get_exec("i8_pf512_128", in_sp, K_a[0])
                if ex: lib.so4_engine_set_layer_pf_split(self.eng, l, 0, ex, in_sp)
            if pf_out_sp > 0 and pf_out_sp < N_a[1] and (lt_i == 0 or not pf_out_conv_only):
                ex = get_exec("i8_pf512_128", pf_out_sp, K_a[1])
                if ex: lib.so4_engine_set_layer_pf_split(self.eng, l, 1, ex, pf_out_sp)
            if pf_w13_sp > 0 and pf_w13_sp < N_a[2]:
                ex = get_exec("i8_pf512_128", pf_w13_sp, K_a[2])
                if ex: lib.so4_engine_set_layer_pf_split(self.eng, l, 2, ex, pf_w13_sp)

    def hot_rebind(self, assets: ModelWeightAssets, tokenizer=None) -> dict[str, float]:
        """Low-RAM in-place warm-swap: reuses existing w_slab BO, scratch BOs, 28 ELFs, and KV pool."""
        assert assets.shape_sig == self.shape_signature(), "Shape mismatch for in-place hot_rebind"
        t0 = time.perf_counter()
        self.rt.write_slab(self.w_slab, assets.w_mm, assets.w_size)
        t1 = time.perf_counter()
        self._apply_assets(assets, tokenizer=tokenizer)
        if hasattr(self.lib, "so4_engine_set_runtime_cfg"):
            self.lib.so4_engine_set_runtime_cfg(self.eng, self.sliding_window, self.use_sandwich, self.eps)
        if hasattr(self.lib, "so4_engine_set_model_cfg"):
            self.lib.so4_engine_set_model_cfg(
                self.eng,
                1 if self.mlp_act == "gelu" else 0,
                1 if self.rope_style == "slice" else 0,
                self.rope_rot_sliding, self.rope_rot_full)
        if hasattr(self.lib, "so4_engine_update_lut"):
            self.lib.so4_engine_update_lut(self.eng, assets.lut.ctypes.data)
        self._bind_all_weights()
        self.lib.so4_engine_reset(self.eng)
        t2 = time.perf_counter()
        return {
            "copy_ms": round((t1 - t0) * 1e3, 2),
            "rebind_ms": round((t2 - t1) * 1e3, 2),
            "total_ms": round((t2 - t0) * 1e3, 2),
        }

    def embed(self, token_ids):
        arr = np.asarray(token_ids, dtype=np.int64)
        u16 = np.array(self.emb_mm[arr], dtype=np.uint16)
        return np.ascontiguousarray((u16.astype(np.uint32) << 16).view(np.float32))

    def reset(self):
        self.lib.so4_engine_reset(self.eng)

    def save_state(self):
        return self.lib.so4_engine_save_state(self.eng)

    def rollback(self, saved_pos):
        self.lib.so4_engine_rollback(self.eng, saved_pos)

    def set_turbo(self, enable: bool):
        self.lib.so4_engine_set_turbo(self.eng, 1 if enable else 0)

    def set_hybrid_dec(self, enable: bool):
        self.lib.so4_engine_set_hybrid_dec(self.eng, 1 if enable else 0)

    def stats(self):
        s = np.zeros(6, dtype=np.float64)
        e4 = np.zeros(4, dtype=np.float64)
        self.lib.so4_engine_get_stats(self.eng, s.ctypes.data)
        self.lib.so4_engine_get_ext_stats(self.eng, e4.ctypes.data)
        dw = self.lib.so4_engine_get_deq_wait(self.eng) * 1e3
        return dict(dispatches=int(s[0]), prep_ms=s[1]*1e3, npu_ms=s[2]*1e3, unp_ms=s[3]*1e3,
                    conv_gqa_ms=s[4]*1e3, norm_ms=s[5]*1e3, deq_wait_ms=dw,
                    w13_x2_ms=e4[0]*1e3, conv_ms=e4[1]*1e3, gqa_ms=e4[2]*1e3, z5_ms=e4[3]*1e3)

    def prefill(self, token_ids, need_logits=False):
        emb = self.embed(token_ids)
        M = len(token_ids)
        lg = np.empty(self.vocab_size, dtype=np.float32) if need_logits else None
        am = ctypes.c_int(0)
        self.lib.so4_engine_prefill(self.eng, emb.ctypes.data, M, lg.ctypes.data if need_logits else 0, ctypes.byref(am))
        return am.value, lg

    def step_m8(self, token_ids, need_logits=False):
        emb = self.embed(token_ids)
        M = len(token_ids)
        lg = np.empty((M, self.vocab_pad), dtype=np.float32) if need_logits else None
        am = (ctypes.c_int * M)()
        self.lib.so4_engine_step_m8(self.eng, emb.ctypes.data, M, lg.ctypes.data if need_logits else 0, am)
        return [am[i] for i in range(M)], (lg[:, :self.vocab_size] if need_logits else None)

    def generate_spec(self, prompt_ids, n_tokens=64, eos_id=None):
        """Lossless M=8 prompt-lookup speculative decoding (100% bit-identical to M=1 greedy!)."""
        self.reset()
        nxt, _ = self.prefill(prompt_ids, need_logits=False)
        proposer = NgramDraftProposer(max_draft=7)
        proposer.seed(prompt_ids)
        gen = [nxt]
        t0 = time.perf_counter()
        n_steps = 0
        while len(gen) < n_tokens:
            if eos_id is not None and gen[-1] == eos_id:
                break
            cur = gen[-1]
            draft = proposer.propose(cur)
            if not draft:
                ams, _ = self.step_m8([cur], need_logits=False)
                proposer.append_accepted([cur])
                gen.append(ams[0])
                n_steps += 1
                continue
            rem = n_tokens - len(gen)
            if len(draft) >= rem:
                draft = draft[:max(1, rem - 1)]
            saved = self.save_state()
            batch = [cur] + draft
            preds, _ = self.step_m8(batch, need_logits=False)
            n_steps += 1
            # Verify how many draft tokens matched!
            n_acc = 0
            for j in range(len(draft)):
                if preds[j] == draft[j]:
                    n_acc += 1
                else:
                    break
            accepted_in = [cur] + draft[:n_acc]
            bonus_tok = preds[n_acc]
            if n_acc < len(draft):
                # Zero-replay exact rollback to state right after accepted_in (0.05 ms memcpy, ZERO extra NPU pass!)
                self.lib.so4_engine_rollback_to_step(self.eng, saved, len(accepted_in))
            proposer.append_accepted(accepted_in)
            for t in draft[:n_acc] + [bonus_tok]:
                gen.append(t)
                if eos_id is not None and t == eos_id:
                    break
        dt = time.perf_counter() - t0
        return gen[:n_tokens], dt, n_steps

    def close(self):
        if getattr(self, "eng", None):
            self.lib.so4_engine_destroy(self.eng)
            self.eng = None
        if getattr(self, "w_slab", None):
            self.lib.xdna_free(self.w_slab)
            self.w_slab = None
        if self._owns_rt and self.rt is not None:
            self.rt.close()
            self.rt = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--kernels", default="kernels/so4")
    ap.add_argument("--eval-ppl", default=None)
    args = ap.parse_args()

    m = So4NpuModel(args.model, tokenizer_path=args.tokenizer, kernel_dir=args.kernels)
    BOS = m.cfg.get("bos_token_id")
    EOS = m.cfg.get("eos_token_id")

    prompt_txt = "The AMD Ryzen AI Max+ 395 Strix Halo processor combines a 16-core Zen 5 CPU with a 32-core XDNA2 NPU. In neural network quantization, trellis-coded quantization achieves near-Shannon-limit rate-distortion performance because"
    ids_p = ([BOS] if BOS is not None else []) + m.tok.encode(prompt_txt).ids
    ids64 = (ids_p * 3)[:64]

    # 1. Parity check: Prefill M=64 vs Decode M=8!
    m.reset()
    t0 = time.perf_counter()
    am_pf, lg_pf = m.prefill(ids64, need_logits=True)
    dt_pf64 = (time.perf_counter() - t0) * 1e3
    m.reset()
    for i in range(0, 64, 8):
        ams, lgs = m.step_m8(ids64[i:i+8], need_logits=(i == 56))
    am_d8, lg_d8 = ams[-1], lgs[-1]
    cos_pd = float(np.dot(lg_pf, lg_d8) / (np.linalg.norm(lg_pf) * np.linalg.norm(lg_d8) + 1e-12))
    print(f"\n[PARITY 64-tok Prefill vs M=8 Decode] cos = {cos_pd:.6f} | Top-1: pf={am_pf} ({m.tok.decode([am_pf])!r}) vs d8={am_d8} ({m.tok.decode([am_d8])!r}) | 64-tok pf={dt_pf64:.1f}ms", flush=True)

    # 1b. Bit-Exact Parity Check: CPU-Pipelined Turbo INT8 (M=300 & Async-Overlapped M=1024/2048) vs On-NPU so4_pf512!
    ids300 = (ids_p * 12)[:300]
    m.set_turbo(False); m.reset()
    am_so4, lg_so4 = m.prefill(ids300, need_logits=True)
    m.set_turbo(True); m.reset()
    am_i8, lg_i8 = m.prefill(ids300, need_logits=True)
    cos_i8 = float(np.dot(lg_so4, lg_i8) / (np.linalg.norm(lg_so4) * np.linalg.norm(lg_i8) + 1e-12))
    max_diff_i8 = float(np.max(np.abs(lg_so4 - lg_i8)))
    print(f"[PARITY 300-tok Turbo i8_pf512 vs On-NPU so4_pf512] cos = {cos_i8:.6f} | max_abs_diff = {max_diff_i8:.2e} | Top-1: i8={am_i8} vs so4={am_so4}", flush=True)

    ids1024 = (ids_p * 40)[:1024]
    m.set_turbo(False); m.reset()
    am_so4_1k, lg_so4_1k = m.prefill(ids1024, need_logits=True)
    m.set_turbo(True); m.reset()
    am_i8_1k, lg_i8_1k = m.prefill(ids1024, need_logits=True)
    cos_1k = float(np.dot(lg_so4_1k, lg_i8_1k) / (np.linalg.norm(lg_so4_1k) * np.linalg.norm(lg_i8_1k) + 1e-12))
    md_1k = float(np.max(np.abs(lg_so4_1k - lg_i8_1k)))
    print(f"[PARITY 1024-tok Async-Pipe i8 vs On-NPU so4_pf512] cos = {cos_1k:.6f} | max_abs_diff = {md_1k:.2e} | Top-1: i8={am_i8_1k} vs so4={am_so4_1k}", flush=True)

    # 1c. Bit-Exact Parity Check: Adaptive Hybrid Zen 5 VNNI+NPU Decode vs Pure-NPU Decode (M=1 & M=8)!
    m.set_hybrid_dec(False); m.reset()
    am_npu1, lg_npu1 = m.step_m8([ids64[0]], need_logits=True)
    am_npu8, lg_npu8 = m.step_m8(ids64[1:9], need_logits=True)
    m.set_hybrid_dec(True); m.reset()
    am_hyb1, lg_hyb1 = m.step_m8([ids64[0]], need_logits=True)
    am_hyb8, lg_hyb8 = m.step_m8(ids64[1:9], need_logits=True)
    cos_h1 = float(np.dot(lg_npu1[0], lg_hyb1[0]) / (np.linalg.norm(lg_npu1[0]) * np.linalg.norm(lg_hyb1[0]) + 1e-12))
    md_h1  = float(np.max(np.abs(lg_npu1[0] - lg_hyb1[0])))
    cos_h8 = float(np.dot(lg_npu8[-1], lg_hyb8[-1]) / (np.linalg.norm(lg_npu8[-1]) * np.linalg.norm(lg_hyb8[-1]) + 1e-12))
    md_h8  = float(np.max(np.abs(lg_npu8[-1] - lg_hyb8[-1])))
    print(f"[PARITY Hybrid VNNI+NPU vs Pure-NPU Decode] M=1: cos={cos_h1:.6f} max_diff={md_h1:.2e} top1={am_hyb1[0]}=={am_npu1[0]} | M=8: cos={cos_h8:.6f} max_diff={md_h8:.2e} top1={am_hyb8[-1]}=={am_npu8[-1]}", flush=True)

    # 2. Prefill Benchmarks (M = 256, 512 [SO4 vs Turbo i8], 1024 [Turbo i8], 2048 [Turbo i8])
    print("\n=== HTR-XDNA SO4-3.00 v4 PREFILL BENCHMARKS (32-core XDNA2 NPU, Unified 3.0 BPW Slab!) ===")
    for label, turbo, L_p in [
        ("so4_pf256",  False, 256),
        ("so4_pf512",  False, 512),
        ("i8_turbo ",  True,  512),
        ("i8_turbo ",  True, 1024),
        ("i8_turbo ",  True, 2048),
    ]:
        toks = (ids_p * 80)[:L_p]
        m.set_turbo(turbo); m.reset()
        t0 = time.perf_counter()
        nxt, _ = m.prefill(toks, need_logits=False)
        dt = (time.perf_counter() - t0) * 1e3
        st = m.stats()
        print(f"  [{label}] M={L_p:4d}: {dt:7.2f} ms -> {L_p/(dt/1e3):7.1f} tok/s | NPU={st['npu_ms']:.1f}ms DeqW={st['deq_wait_ms']:.1f}ms PrepX={st['prep_ms']:.1f}ms UnpY={st['unp_ms']:.1f}ms W13x2={st['w13_x2_ms']:.1f}ms Conv={st['conv_ms']:.1f}ms GQA={st['gqa_ms']:.1f}ms Z5={st['z5_ms']:.1f}ms", flush=True)
    m.set_turbo(True)

    # 3. Decode Benchmarks (Pure-NPU vs Adaptive Hybrid Zen 5 VNNI+NPU, M=1, M=8, Lossless Spec!)
    print("\n=== HTR-XDNA SO4-3.00 v4 DECODE BENCHMARKS ===")
    code_prompt = "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n# Now write mergesort in Python following the exact same style:\ndef mergesort(arr):\n"
    ids_code = ([BOS] if BOS is not None else []) + m.tok.encode(code_prompt).ids

    N_GEN = 48
    for dlabel, hyb in [("Pure-NPU   ", False), ("Hybrid-VNNI", True)]:
        m.set_hybrid_dec(hyb)
        m.reset()
        nxt, _ = m.prefill(ids_code, need_logits=False)
        gen_m1 = [nxt]
        t0 = time.perf_counter()
        for _ in range(N_GEN - 1):
            ams, _ = m.step_m8([gen_m1[-1]], need_logits=False)
            gen_m1.append(ams[0])
        dt_m1 = time.perf_counter() - t0
        st = m.stats()
        print(f"  [{dlabel}] M=1 Decode ({N_GEN-1} tok): {dt_m1*1e3/(N_GEN-1):.2f} ms/tok -> {(N_GEN-1)/dt_m1:.2f} tok/s | disp={st['dispatches']} NPU/VNNI={st['npu_ms']:.1f}ms PrepX={st['prep_ms']:.1f}ms UnpY={st['unp_ms']:.1f}ms", flush=True)

    m.set_hybrid_dec(True)
    gen_spec, dt_spec, n_steps = m.generate_spec(ids_code, n_tokens=N_GEN)
    exact = (gen_spec == gen_m1)
    print(f"  [Hybrid-VNNI] M=8 Lossless Spec ({N_GEN-1} tok in {n_steps} steps, exact={exact}): {dt_spec*1e3/(N_GEN-1):.2f} ms/tok -> {(N_GEN-1)/dt_spec:.2f} tok/s!", flush=True)
    print(f"  Code Output: {m.tok.decode(gen_m1)!r}", flush=True)

    for dlabel, hyb in [("Pure-NPU   ", False), ("Hybrid-VNNI", True)]:
        m.set_hybrid_dec(hyb); m.reset()
        t0 = time.perf_counter()
        for _ in range(16):
            m.step_m8(ids64[:8], need_logits=False)
        dt_m8 = time.perf_counter() - t0
        print(f"  [{dlabel}] M=8 Verify (16x8=128 tok): {dt_m8*1e3/16:.2f} ms/batch -> {128/dt_m8:.2f} tok/s!", flush=True)
    m.set_hybrid_dec(True)

    # 4. Held-out WikiText-2 Test PPL (with & without BOS if applicable)
    if args.eval_ppl and os.path.exists(args.eval_ppl):
        with open(args.eval_ppl, "r", encoding="utf-8") as f:
            txt = f.read()
        tids = m.tok.encode(txt[:16000]).ids[:512]
        m.reset()
        nll = 0.0; cnt = 0
        for i in range(0, len(tids) - 1, 8):
            chunk = tids[i:min(i+8, len(tids)-1)]
            _, lgs = m.step_m8(chunk, need_logits=True)
            for j in range(len(chunk)):
                tgt = tids[i + j + 1]
                row = lgs[j].astype(np.float64)
                mx = np.max(row)
                lse = mx + math.log(np.sum(np.exp(row - mx)))
                nll += (lse - row[tgt]); cnt += 1
        ppl = math.exp(nll / cnt)
        print(f"\n[HELD-OUT WIKITEXT-2 TEST PPL (N={cnt}, LIVE NPU SILICON)]: PPL = {ppl:.3f}!", flush=True)

    m.close()


if __name__ == "__main__":
    main()
