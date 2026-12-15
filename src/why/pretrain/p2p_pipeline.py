"""Real Multi-Process / Cross-Machine TCP 1F1B Pipeline Parallelism Worker.

Zero shared memory between stages: each LogicalSlot runs in an independent OS
process (or separate physical machine) exchanging 1-byte FP8/INT8 quantized
Forward Activations and Backward Gradients over real TCP sockets (`!Q` framing).

Supports OS-level `SIGKILL` (`kill -9`) churn recovery via `safetensors` slot
checkpoint hot-swapping.
"""

from __future__ import annotations

import pickle
import socket
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from why.config import WhyConfig, load_config
from why.model.slots import (
    LogicalSlot,
    compute_why_loss,
    dequantize_activation,
    load_slot_checkpoint,
    quantize_activation,
    save_slot_checkpoint,
)
from why.pretrain.runner import _make_optimizer
from why.pretrain.tcp_transport import tcp_recv_frame, tcp_send_frame


def _pack_qtensor(t: torch.Tensor, quant_mode: str = "fp8") -> Dict[str, Any]:
    q = quantize_activation(t.detach(), mode=quant_mode)
    # Cast float8 to uint8 view for portable pickle/TCP serialization across Python/torch builds
    raw_u8 = q.data.view(torch.uint8).cpu().numpy() if q.is_fp8 else q.data.cpu().numpy()
    return {
        "u8": raw_u8,
        "scale": float(q.scale.item()),
        "is_fp8": q.is_fp8,
        "dtype": str(t.dtype),
        "nbytes": q.nbytes,
    }


def _unpack_qtensor(pkt: Dict[str, Any], device: torch.device) -> torch.Tensor:
    import numpy as np

    arr = pkt["u8"]
    if pkt["is_fp8"] and hasattr(torch, "float8_e4m3fn"):
        t_q = torch.from_numpy(np.array(arr, copy=True)).to(device).view(torch.float8_e4m3fn)
        return (t_q.float() * pkt["scale"]).to(torch.float32)
    t_q = torch.from_numpy(np.array(arr, copy=True)).to(device)
    return (t_q.float() * pkt["scale"]).to(torch.float32)


def run_stage_worker_process(
    *,
    cfg_path: str,
    slot_id: int,
    listen_host: str,
    listen_port: int,
    next_addr: Optional[Tuple[str, int]],
    ckpt_path: str,
    load_from_ckpt: bool,
    ready_queue: Any,
    use_cuda: bool = True,
    lr: float = 3e-3,
) -> None:
    """Independent OS process hosting ONE LogicalSlot (`slot_id >= 1`) over real TCP."""
    cfg = load_config(cfg_path)
    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(42 + slot_id)

    slot = LogicalSlot(slot_id, cfg.model).to(device)
    if load_from_ckpt and Path(ckpt_path).exists():
        load_slot_checkpoint(slot, ckpt_path, device=device)
    slot.train()

    opt = _make_optimizer(slot, lr=lr, opt_name=cfg.pretrain.optimizer)
    quant_mode = cfg.pretrain.parallelism.activation_quantization
    dtype = torch.bfloat16 if (cfg.pretrain.precision == "bf16" and device.type == "cuda") else torch.float32

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((listen_host, listen_port))
    srv.listen(8)
    bound_host, bound_port = srv.getsockname()
    ready_queue.put({"slot_id": slot_id, "host": bound_host, "port": bound_port, "pid": __import__("os").getpid()})

    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                msg = pickle.loads(tcp_recv_frame(conn))
                cmd = msg.get("cmd")
                if cmd == "shutdown":
                    tcp_send_frame(conn, pickle.dumps({"ok": True}))
                    break
                if cmd == "update_next":
                    next_addr = tuple(msg["next_addr"])
                    tcp_send_frame(conn, pickle.dumps({"ok": True}))
                    continue
                if cmd != "step":
                    tcp_send_frame(conn, pickle.dumps({"error": f"unknown cmd {cmd}"}))
                    continue

                # Decode incoming quantized activation from previous stage
                h_in = _unpack_qtensor(msg["act"], device=device).requires_grad_(True)
                tokens_t = (
                    torch.tensor(msg["tokens"], dtype=torch.long, device=device)
                    if msg.get("tokens") is not None
                    else None
                )

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                    out, mtp_logits = slot(
                        h_in,
                        tokens=tokens_t if slot.is_last else None,
                        use_checkpoint=False,
                    )

                if slot.is_last:
                    assert tokens_t is not None
                    loss, main_loss, mtp_loss = compute_why_loss(
                        out, mtp_logits, tokens_t, mtp_loss_scale=cfg.model.mtp_loss_scale
                    )
                    loss.backward()
                    opt.step()
                    for m in slot.modules():
                        if hasattr(m, "update_aux_free_bias"):
                            m.update_aux_free_bias()
                    save_slot_checkpoint(slot, ckpt_path)

                    grad_pkt = _pack_qtensor(h_in.grad, quant_mode=quant_mode)
                    tcp_send_frame(
                        conn,
                        pickle.dumps(
                            {
                                "ok": True,
                                "grad": grad_pkt,
                                "total_loss": float(loss.detach().item()),
                                "main_loss": main_loss,
                                "mtp_loss": mtp_loss,
                                "wire_bytes": msg["act"]["nbytes"] + grad_pkt["nbytes"],
                            }
                        ),
                    )
                else:
                    assert next_addr is not None
                    fwd_pkt = _pack_qtensor(out, quant_mode=quant_mode)
                    with socket.create_connection(next_addr, timeout=30.0) as down:
                        tcp_send_frame(
                            down,
                            pickle.dumps({"cmd": "step", "act": fwd_pkt, "tokens": msg.get("tokens")}),
                        )
                        down_resp = pickle.loads(tcp_recv_frame(down))

                    grad_out = _unpack_qtensor(down_resp["grad"], device=device).to(out.dtype)
                    out.backward(grad_out)
                    opt.step()
                    for m in slot.modules():
                        if hasattr(m, "update_aux_free_bias"):
                            m.update_aux_free_bias()
                    save_slot_checkpoint(slot, ckpt_path)

                    grad_pkt = _pack_qtensor(h_in.grad, quant_mode=quant_mode)
                    tcp_send_frame(
                        conn,
                        pickle.dumps(
                            {
                                "ok": True,
                                "grad": grad_pkt,
                                "total_loss": down_resp["total_loss"],
                                "main_loss": down_resp["main_loss"],
                                "mtp_loss": down_resp["mtp_loss"],
                                "wire_bytes": msg["act"]["nbytes"] + grad_pkt["nbytes"] + down_resp["wire_bytes"],
                            }
                        ),
                    )
    finally:
        srv.close()


def run_stage0_step_over_tcp(
    stage0_slot: LogicalSlot,
    stage0_opt: Any,
    tokens: torch.Tensor,
    next_addr: Tuple[str, int],
    cfg: WhyConfig,
) -> Dict[str, Any]:
    """Execute Stage 0 forward -> TCP to Stage 1..N-1 -> receive grad -> Stage 0 backward & step."""
    device = tokens.device
    quant_mode = cfg.pretrain.parallelism.activation_quantization
    dtype = torch.bfloat16 if (cfg.pretrain.precision == "bf16" and device.type == "cuda") else torch.float32

    stage0_opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
        h_out, _ = stage0_slot(tokens, use_checkpoint=False)

    fwd_pkt = _pack_qtensor(h_out, quant_mode=quant_mode)
    with socket.create_connection(next_addr, timeout=30.0) as down:
        tcp_send_frame(
            down,
            pickle.dumps({"cmd": "step", "act": fwd_pkt, "tokens": tokens.detach().cpu().tolist()}),
        )
        resp = pickle.loads(tcp_recv_frame(down))

    grad_out = _unpack_qtensor(resp["grad"], device=device).to(h_out.dtype)
    h_out.backward(grad_out)
    stage0_opt.step()
    for m in stage0_slot.modules():
        if hasattr(m, "update_aux_free_bias"):
            m.update_aux_free_bias()

    return {
        "total_loss": resp["total_loss"],
        "main_loss": resp["main_loss"],
        "mtp_loss": resp["mtp_loss"],
        "wire_bytes": resp["wire_bytes"],
    }
