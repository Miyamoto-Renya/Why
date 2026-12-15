"""StreamBlockNCA-Zero(k2) Cross-Backend (CUDA + ROCm) JIT Triton Optimizer for Why?.

Directly loads and executes all 18 vendored Triton kernels from
`pretrain/stream-block-nca/triton_kernels/` at runtime via `triton.jit` (no AOT
`.hsaco` lock-in), supporting:
  - Both NVIDIA CUDA (via runtime libdevice shim) and AMD ROCm HIP
  - TorchTitan-style 3D Packed MoE tensors (`w1_EFD`, `w2_EDF`, `w3_EFD`) via 2D views
  - Exact SPEC.md ParamKind routing (`Vector1D`, `Core2D`, `Embed2D`) & CFL check
  - Exact Philox-4x32-10 bit-level FP16/BF16 Stochastic Rounding & on-GPU NaN guard
  - Optional PyTorch backward streaming hooks (`attach_streaming_hooks`) that update
    each parameter immediately as its gradient finishes and free `p.grad = None`
"""

from __future__ import annotations

import math
import sys
import types
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from why.config import VENDOR_PATHS


def _fnv1a_32(name: str) -> int:
    """Exact SPEC.md §4.1 FNV-1a 32-bit parameter seed."""
    h = 0x811C9DC5
    for b in name.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def _load_vendored_triton_kernels():
    """Import vendored `stream-block-nca/triton_kernels` with cross-backend CUDA/HIP libdevice shim."""
    repo_root = VENDOR_PATHS["stream_block_nca"]
    if not (repo_root / "triton_kernels").exists():
        raise ImportError(f"Vendored stream-block-nca triton_kernels not found at {repo_root}")

    # On NVIDIA CUDA, alias `triton.language.extra.hip.libdevice` -> CUDA libdevice
    # without modifying a single byte of the vendored repository!
    if torch.version.hip is None:
        try:
            from triton.language.extra.cuda import libdevice as cuda_libdevice  # type: ignore
        except ImportError:
            from triton.language.extra import libdevice as cuda_libdevice  # type: ignore

        shim_mod = types.ModuleType("triton.language.extra.hip")
        shim_mod.libdevice = cuda_libdevice  # type: ignore[attr-defined]
        sys.modules["triton.language.extra.hip"] = shim_mod

    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from triton_kernels import core2d, depth, embed2d, vector1d  # type: ignore

    return core2d, embed2d, vector1d, depth


@dataclass
class StreamBlockNCAConfig:
    """SPEC.md §3 locked configuration with strict CFL stability validation."""

    lr: float = 3.5e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-16
    adam_eps: float = 1e-8
    per_param_rms_clip: float = 0.05
    rms_clip: float = 1.0
    loss_scale: float = 1.0
    nca_every: int = 2
    beta_u: float = 0.9
    beta_rho: float = 0.85
    beta_e: float = 0.9
    alpha_sp: float = 0.20
    alpha_dep: float = 0.15
    nca_decay: float = 0.08
    w_rho: float = 0.45
    w_u: float = 0.15
    w_depth: float = 0.25
    hier_var_weight: float = 0.50
    delta_max: float = 0.50
    gain_log_clamp: float = 1.5
    seed: int = 0x53424E3020260001

    def __post_init__(self) -> None:
        if self.alpha_sp + self.alpha_dep > 0.5 + 1e-7:
            raise ValueError(
                f"CFL STABILITY VIOLATION: alpha_sp ({self.alpha_sp}) + alpha_dep ({self.alpha_dep}) > 0.5"
            )
        if self.nca_every < 1:
            raise ValueError("nca_every must be >= 1")


@dataclass
class _ParamSlotState:
    slot: int
    name: str
    param: nn.Parameter
    kind: str               # "Vector1D" | "Core2D" | "Embed2D"
    m: int
    n: int
    param_seed: int
    # Persistent GPU state buffers
    r: Optional[torch.Tensor] = None
    c: Optional[torch.Tensor] = None
    u: Optional[torch.Tensor] = None
    rho: Optional[torch.Tensor] = None
    gamma: Optional[torch.Tensor] = None
    gain_grid: Optional[torch.Tensor] = None
    h_prev: Optional[torch.Tensor] = None
    m_buf: Optional[torch.Tensor] = None
    v_buf: Optional[torch.Tensor] = None


class StreamBlockNCAZero:
    """Streaming GPU Optimizer wrapping vendored StreamBlockNCA-Zero(k2) Triton kernels."""

    def __init__(
        self,
        named_parameters: Iterable[Tuple[str, nn.Parameter]],
        cfg: Optional[StreamBlockNCAConfig] = None,
    ):
        self.cfg = cfg or StreamBlockNCAConfig()
        self._core2d, self._embed2d, self._vector1d, self._depth = _load_vendored_triton_kernels()

        named_list = [(n, p) for n, p in named_parameters if p.requires_grad]
        if not named_list:
            raise ValueError("StreamBlockNCAZero received no trainable parameters.")

        self.device = named_list[0][1].device
        if self.device.type != "cuda":
            raise RuntimeError("StreamBlockNCAZero Triton kernels require a CUDA/ROCm GPU device.")

        num_p = len(named_list)
        # Per-slot optimizer scalar arrays (24 bytes/param)
        self.param_step = torch.zeros(num_p, dtype=torch.int32, device=self.device)
        self.layer_e = torch.zeros(num_p, dtype=torch.float32, device=self.device)
        self.layer_e_init = torch.zeros(num_p, dtype=torch.int32, device=self.device)
        self.layer_gamma_bar = torch.zeros(num_p, dtype=torch.float32, device=self.device)
        self.layer_de = torch.zeros(num_p, dtype=torch.float32, device=self.device)
        self.layer_dg = torch.zeros(num_p, dtype=torch.float32, device=self.device)

        # Shared scratch buffers (reused across all params -> 0 per-param scratch overhead)
        self._scalars = torch.zeros(8, dtype=torch.float32, device=self.device)
        self._nonfinite = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._scratch: Dict[str, torch.Tensor] = {}

        self.slots: List[_ParamSlotState] = []
        self._param_to_slot: Dict[int, _ParamSlotState] = {}
        self._hook_handles: List[torch.utils.hooks.RemovableHandle] = []

        max_m = 1
        max_n = 1
        max_br = 1
        max_bc = 1
        max_nblk = 1

        for slot_idx, (name, p) in enumerate(named_list):
            if p.ndim <= 1:
                m, n = 1, p.numel()
            elif p.ndim == 2:
                m, n = p.shape[0], p.shape[1]
            else:
                # 3D Packed MoE tensor (E, out, in) -> contiguous 2D view (E*out, in)
                m, n = p.numel() // p.shape[-1], p.shape[-1]

            mn_min, mn_max = min(m, n), max(m, n)
            if mn_min < 64:
                kind = "Vector1D"
            elif mn_max <= 16384:
                kind = "Core2D"
            else:
                kind = "Embed2D"

            st = _ParamSlotState(
                slot=slot_idx,
                name=name,
                param=p,
                kind=kind,
                m=m,
                n=n,
                param_seed=_fnv1a_32(name),
            )

            if kind == "Vector1D":
                st.m_buf = torch.zeros(m * n, dtype=torch.float32, device=self.device)
                st.v_buf = torch.zeros(m * n, dtype=torch.float32, device=self.device)
            elif kind == "Embed2D":
                st.r = torch.zeros(m, dtype=torch.float32, device=self.device)
                st.c = torch.zeros(n, dtype=torch.float32, device=self.device)
                max_m = max(max_m, m)
                max_n = max(max_n, n)
            else:  # Core2D
                br = (m + 63) // 64
                bc = (n + 63) // 64
                nblk = br * bc
                st.r = torch.zeros(m, dtype=torch.float32, device=self.device)
                st.c = torch.zeros(n, dtype=torch.float32, device=self.device)
                st.u = torch.zeros(nblk, dtype=torch.float32, device=self.device)
                st.rho = torch.zeros(nblk, dtype=torch.float32, device=self.device)
                st.gamma = torch.zeros(nblk, dtype=torch.float32, device=self.device)
                st.gain_grid = torch.ones(nblk, dtype=torch.float32, device=self.device)
                st.h_prev = torch.zeros(nblk * 8, dtype=torch.float32, device=self.device)
                max_m = max(max_m, m)
                max_n = max(max_n, n)
                max_br = max(max_br, br)
                max_bc = max(max_bc, bc)
                max_nblk = max(max_nblk, nblk)

            self.slots.append(st)
            self._param_to_slot[id(p)] = st

        # Allocate shared scratch buffers sized to the single largest tensor
        self._scratch["r_cur"] = torch.empty(max_m, dtype=torch.float32, device=self.device)
        self._scratch["c_cur"] = torch.empty(max_n, dtype=torch.float32, device=self.device)
        self._scratch["inv_r"] = torch.empty(max_m, dtype=torch.float32, device=self.device)
        self._scratch["inv_c"] = torch.empty(max_n, dtype=torch.float32, device=self.device)
        self._scratch["g2_blk"] = torch.empty(max_nblk, dtype=torch.float32, device=self.device)
        self._scratch["c_blk"] = torch.empty(max_nblk, dtype=torch.float32, device=self.device)
        self._scratch["h_cur"] = torch.empty(max_nblk * 8, dtype=torch.float32, device=self.device)
        self._scratch["r_blk"] = torch.empty(max_br, dtype=torch.float32, device=self.device)
        self._scratch["c_blk_mom"] = torch.empty(max_bc, dtype=torch.float32, device=self.device)
        self._scratch["gamma_tmp"] = torch.empty(max_nblk, dtype=torch.float32, device=self.device)

        # Build inter-layer depth chain across Core2D parameters
        core_slots = [s.slot for s in self.slots if s.kind == "Core2D"]
        if len(core_slots) >= 2:
            cur = core_slots
            prv = [core_slots[0]] + core_slots[:-1]
            nxt = core_slots[1:] + [core_slots[-1]]
            self._chain_cur = torch.tensor(cur, dtype=torch.int32, device=self.device)
            self._chain_prev = torch.tensor(prv, dtype=torch.int32, device=self.device)
            self._chain_next = torch.tensor(nxt, dtype=torch.int32, device=self.device)
        else:
            self._chain_cur = None

    def persistent_state_bytes(self) -> int:
        """Exact persistent optimizer state footprint in bytes (SPEC.md §2.2)."""
        total = (
            self.param_step.numel() * 4
            + self.layer_e.numel() * 4
            + self.layer_e_init.numel() * 4
            + self.layer_gamma_bar.numel() * 4
            + self.layer_de.numel() * 4
            + self.layer_dg.numel() * 4
        )
        for st in self.slots:
            for buf in (st.r, st.c, st.u, st.rho, st.gamma, st.gain_grid, st.h_prev, st.m_buf, st.v_buf):
                if buf is not None:
                    total += buf.numel() * buf.element_size()
        return total

    def zero_grad(self, set_to_none: bool = True) -> None:
        for st in self.slots:
            if set_to_none:
                st.param.grad = None
            elif st.param.grad is not None:
                st.param.grad.zero_()

    @torch.no_grad()
    def step_param(self, st: _ParamSlotState, grad: torch.Tensor) -> None:
        """Execute vendored Triton kernel(s) for a single parameter tensor."""
        p = st.param
        w = p.data.contiguous()
        g = grad.contiguous()
        if g.dtype != w.dtype:
            g = g.to(w.dtype)

        dtype_suffix = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}[w.dtype]
        inv_ls = 1.0 / self.cfg.loss_scale

        if st.kind == "Vector1D":
            k_fn = getattr(self._vector1d, f"sbn_adamw_1d_{dtype_suffix}")
            k_fn[(1,)](
                w, g, st.m_buf, st.v_buf, self.param_step,
                st.slot, st.m * st.n,
                self.cfg.lr, self.cfg.beta1, self.cfg.beta2, self.cfg.adam_eps,
                self.cfg.per_param_rms_clip, inv_ls,
                st.param_seed, self.cfg.seed,
                BLOCK_1D=1024,
            )
            return

        m, n = st.m, st.n
        br, bc = (m + 63) // 64, (n + 63) // 64
        r_cur = self._scratch["r_cur"][:m]
        c_cur = self._scratch["c_cur"][:n]
        inv_r = self._scratch["inv_r"][:m]
        inv_c = self._scratch["inv_c"][:n]
        r_cur.zero_()
        c_cur.zero_()
        self._scalars.zero_()
        self._nonfinite.zero_()

        if st.kind == "Embed2D":
            p1 = getattr(self._embed2d, f"sbn_embed_pass1_{dtype_suffix}")
            p1[(br, bc)](
                g, r_cur, c_cur, self._scalars, self._nonfinite,
                m, n, inv_ls,
                BLOCK_M=64, BLOCK_N=64,
            )
            self._embed2d.sbn_embed_pass2[(1,)](
                st.r, st.c, r_cur, c_cur, inv_r, inv_c,
                self._scalars, self._nonfinite, self.param_step,
                st.slot, m, n,
                self.cfg.beta2, self.cfg.eps, self.cfg.per_param_rms_clip, self.cfg.rms_clip,
                CHUNK=1024,
            )
            p3 = getattr(self._embed2d, f"sbn_embed_apply_{dtype_suffix}")
            p3[(br, bc)](
                w, g, inv_r, inv_c, self._scalars, self._nonfinite, self.param_step,
                st.slot, m, n,
                self.cfg.lr, self.cfg.weight_decay, inv_ls,
                st.param_seed, self.cfg.seed,
                BLOCK_M=64, BLOCK_N=64,
            )
            return

        # Core2D: Full 3-pass StreamBlockNCA-Zero(k2)
        nblk = br * bc
        g2_blk = self._scratch["g2_blk"][:nblk]
        c_blk = self._scratch["c_blk"][:nblk]
        h_cur = self._scratch["h_cur"][: nblk * 8]
        r_blk = self._scratch["r_blk"][:br]
        c_blk_mom = self._scratch["c_blk_mom"][:bc]
        gamma_tmp = self._scratch["gamma_tmp"][:nblk]

        p1 = getattr(self._core2d, f"sbn_pass1_stats_sketch_{dtype_suffix}")
        p1[(br, bc)](
            g, w, r_cur, c_cur, g2_blk, c_blk,
            st.h_prev, h_cur, self._scalars, self._nonfinite, self.param_step,
            st.slot, m, n, self.cfg.nca_every, st.param_seed, inv_ls,
            BLOCK_M=64, BLOCK_N=64,
        )
        self._core2d.sbn_pass2_moments_nca[(1,)](
            st.r, st.c, st.u, st.rho, st.gamma, st.gain_grid, st.h_prev,
            r_cur, c_cur, inv_r, inv_c, g2_blk, c_blk, h_cur,
            r_blk, c_blk_mom, gamma_tmp, self._scalars, self._nonfinite, self.param_step,
            self.layer_e, self.layer_e_init, self.layer_gamma_bar, self.layer_de, self.layer_dg,
            st.slot, m, n, self.cfg.nca_every,
            self.cfg.beta2, self.cfg.eps, self.cfg.per_param_rms_clip, self.cfg.rms_clip,
            self.cfg.beta_u, self.cfg.beta_rho, self.cfg.beta_e,
            self.cfg.alpha_sp, self.cfg.alpha_dep, self.cfg.nca_decay,
            self.cfg.w_rho, self.cfg.w_u, self.cfg.w_depth, self.cfg.hier_var_weight,
            self.cfg.delta_max, self.cfg.gain_log_clamp,
            CHUNK=1024,
        )
        p3 = getattr(self._core2d, f"sbn_pass3_apply_sr_{dtype_suffix}")
        p3[(br, bc)](
            w, g, inv_r, inv_c, st.gain_grid, self._scalars, self._nonfinite, self.param_step,
            st.slot, m, n,
            self.cfg.lr, self.cfg.weight_decay, inv_ls,
            st.param_seed, self.cfg.seed,
            BLOCK_M=64, BLOCK_N=64,
        )

    @torch.no_grad()
    def finalize_step(self) -> None:
        """Zero-sync GPU update of 1D inter-layer Neumann depth Laplacians."""
        if self._chain_cur is not None:
            n_entries = self._chain_cur.numel()
            grid = ((n_entries + 63) // 64,)
            self._depth.sbn_depth_laplacian[grid](
                self._chain_cur, self._chain_prev, self._chain_next,
                self.layer_e, self.layer_e_init, self.layer_gamma_bar,
                self.layer_de, self.layer_dg, n_entries,
                BLOCK=64,
            )

    @torch.no_grad()
    def step(self) -> None:
        """Standard step() over all accumulated gradients, freeing each grad immediately."""
        for st in self.slots:
            if st.param.grad is not None:
                self.step_param(st, st.param.grad)
                st.param.grad = None
        self.finalize_step()

    def attach_streaming_hooks(self) -> None:
        """Attach PyTorch post-accumulate-grad hooks for true layer-by-layer streaming VRAM savings."""
        self.detach_streaming_hooks()

        def _make_hook(st_ref: _ParamSlotState):
            def _hook(p: nn.Parameter) -> None:
                if p.grad is not None:
                    self.step_param(st_ref, p.grad)
                    p.grad = None
            return _hook

        for st in self.slots:
            h = st.param.register_post_accumulate_grad_hook(_make_hook(st))
            self._hook_handles.append(h)

    def detach_streaming_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
