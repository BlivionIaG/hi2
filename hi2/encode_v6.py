# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v6.0 encoder: ``outer_svh`` + ``A8``-aware asymmetric Block-LDLQ (``GPTAQ``),
``gfx1030`` Bitonic Top-128 HIP Viterbi (with CPU fallback), ``plain6``/``plain8`` GPTQ,
and closed-form ``post_ldlq_sv``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .encode_v5 import (
    cold_expert_threshold_v5,
    damping_for_name_v5,
    is_rot_out_allowed_v5,
    transform_sigma_v5,
)
from .format_v6 import (
    DEFAULT_CB3_A,
    DEFAULT_CB3_B,
    DEFAULT_CB4_A,
    DEFAULT_CB4_B,
    PROFILES_V6,
    SUPPORTED_ROT_IN_V6,
    SUPPORTED_ROT_OUT_V6,
    TILE_H_V6,
    TILE_W_V6,
    U24_K0,
    U24_K1,
    HI2V6Tensor,
    V6CodeSpec,
    _decode_u24_tile_batch_v6,
    code_spec_v6,
    pack_plain6_tiles_v6,
    pack_plain7_tiles_v6,
    pack_plain8_tiles_v6,
    scale_cb3_table,
    select_v6_code_plan,
)
from .hip_ext import get_viterbi_v6
from .moe import is_moe_w13_name
from .transform import SEED_COL, SEED_ROW, rot_1d, rot_rows_1d, unrot_rows_1d
from .numerics import high_precision

_K0_CACHE: dict[torch.device, torch.Tensor] = {}
_K1_CACHE: dict[torch.device, torch.Tensor] = {}


def validate_rot_out_v6(name: str, rows: int, rot_out: int) -> None:
    if rot_out not in SUPPORTED_ROT_OUT_V6:
        raise ValueError(f"rot_out must be in {SUPPORTED_ROT_OUT_V6}, got {rot_out}")
    if rot_out == 1:
        return
    if not is_rot_out_allowed_v5(name):
        raise ValueError(
            f"{name}: rot_out={rot_out} is forbidden outside w2/down_proj and o_proj/out_proj"
        )
    if rows <= 0 or rows % rot_out:
        raise ValueError(
            f"{name}: R={rows} must be a positive multiple of rot_out={rot_out}"
        )


def resolve_role_rot_v6(
    name: str, *, rot_in: int = 128, rot_out: int = 1
) -> tuple[int, int]:
    """Resolve effective ``(rot_in, rot_out)`` enforcing ``!w13`` unrotated-output guardrail."""
    eff_in = int(rot_in)
    if eff_in not in SUPPORTED_ROT_IN_V6:
        raise ValueError(f"rot_in must be in {SUPPORTED_ROT_IN_V6}, got {eff_in}")
    eff_out = int(rot_out) if (int(rot_out) > 1 and is_rot_out_allowed_v5(name)) else 1
    if is_moe_w13_name(name) and eff_out != 1:
        raise ValueError(f"{name}: MoE w13 must keep rot_out=1")
    return eff_in, eff_out


def prepare_hessian_inv_v6(hess: torch.Tensor, damp_frac: float = 0.01) -> torch.Tensor:
    """Compute the upper-triangular Cholesky factor of the damped inverse Hessian.

    Uses float64 where available.  Apple MPS has no float64, so the same solve
    runs in float32 there; the damping ladder below still guards conditioning.
    """
    k = hess.shape[0]
    prec = high_precision(hess.device)
    h64 = 0.5 * (hess.to(prec) + hess.to(prec).T)
    diag_mean = h64.diag().mean().clamp(min=1e-6)
    eye = torch.eye(k, dtype=prec, device=hess.device)
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
        h_reg = h64 + (damp_frac * mult * diag_mean) * eye
        try:
            l_inv = torch.linalg.cholesky(h_reg)
            h_inv = torch.cholesky_inverse(l_inv)
            return torch.linalg.cholesky(0.5 * (h_inv + h_inv.T), upper=True)
        except RuntimeError:
            continue
    raise RuntimeError(
        f"Cholesky failed even with heavy damping on shape {tuple(hess.shape)}"
    )


@dataclass(frozen=True)
class PreparedHessianV6:
    """Reusable Cholesky, Block-LDLQ Schur matrices, and GPTAQ cross-term cache."""

    h64_f32: torch.Tensor
    u_hinv: torch.Tensor
    p_g_blocks: tuple[torch.Tensor, ...]
    gptaq_mat: torch.Tensor | None = None


def prepare_hessian_bundle_v6(
    h_q_rot: torch.Tensor,
    *,
    damp_frac: float = 0.01,
    g_cq_rot: torch.Tensor | None = None,
    asym_damp_frac: float = 0.05,
) -> PreparedHessianV6:
    """Precompute damped Cholesky, Block-LDLQ Schur blocks, and optional GPTAQ matrix."""
    k = int(h_q_rot.shape[0])
    prec = high_precision(h_q_rot.device)
    h64 = h_q_rot.to(dtype=prec)
    u_hinv = prepare_hessian_inv_v6(h64, damp_frac=damp_frac)
    p_blocks = tuple(
        torch.linalg.solve_triangular(
            u_hinv[g0 : g0 + TILE_W_V6, g0 : g0 + TILE_W_V6],
            u_hinv[g0 : g0 + TILE_W_V6, g0 + TILE_W_V6 :],
            upper=True,
        )
        for g0 in range(0, k - TILE_W_V6, TILE_W_V6)
    )
    gptaq_mat: torch.Tensor | None = None
    if g_cq_rot is not None:
        g64 = g_cq_rot.to(device=h64.device, dtype=high_precision(h64.device))
        u_asym = prepare_hessian_inv_v6(h64, damp_frac=asym_damp_frac)
        h_inv_reg = u_asym.T @ u_asym
        gptaq_mat = (g64 - h64) @ h_inv_reg
    return PreparedHessianV6(
        h64_f32=h64.to(torch.float32),
        u_hinv=u_hinv,
        p_g_blocks=p_blocks,
        gptaq_mat=gptaq_mat,
    )


def _eval_u24_step_cpu(
    spec: V6CodeSpec,
    win: torch.Tensor,  # [M, ...] uint24 in int64
    p: int,
    y: torch.Tensor,  # [M, 4] float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized CPU step cost and 4x8-bit fine selector for beam Viterbi."""
    dev = win.device
    a = (win * U24_K0[p]) & 0xFFFFFFFF
    fam = spec.fam
    fb = spec.f_bits
    delta = spec.delta

    if fam == 0:
        hi = (a >> 4) & 0x0F0F0F0F
        lo = a & 0x0F0F0F0F
        c_s = torch.stack(
            [((hi >> (8 * v)) & 0xFF) - ((lo >> (8 * v)) & 0xFF) for v in range(4)],
            dim=-1,
        ).to(torch.float32)
    elif fam == 1:
        b = (win * U24_K1[p]) & 0xFFFFFFFF
        pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
        neg = (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)
        c_s = torch.stack(
            [((pos >> (8 * v)) & 0xFF) - ((neg >> (8 * v)) & 0xFF) for v in range(4)],
            dim=-1,
        ).to(torch.float32)
    elif fam == 2:
        cw = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
        c_s = torch.stack([((cw >> (8 * v)) & 0xFF) - 21 for v in range(4)], dim=-1).to(
            torch.float32
        )
        # q2z uses offset bias 0..3 with factor +4
        yb = y.unsqueeze(1) - c_s
        f = torch.round(yb * 0.25).clamp(0, 3).to(torch.int64)
        tot = (c_s + 4.0 * f.float()).clamp(-127.0, 127.0)
        err = ((tot - y.unsqueeze(1)) ** 2).sum(dim=-1)
        fpack = f[..., 0] | (f[..., 1] << 8) | (f[..., 2] << 16) | (f[..., 3] << 24)
        return err, fpack
    elif fam == 3:
        ca = torch.tensor(
            scale_cb3_table(DEFAULT_CB3_A, spec.cb_pct), dtype=torch.float32, device=dev
        )
        cb = torch.tensor(
            scale_cb3_table(DEFAULT_CB3_B, spec.cb_pct), dtype=torch.float32, device=dev
        )
        cols = []
        for v in range(4):
            bk = (a >> (8 * v)) & 0xFF
            cols.append(ca[(bk >> 5) & 7] + cb[(bk >> 1) & 7])
        c_s = torch.stack(cols, dim=-1)
    else:
        ca4 = torch.tensor(DEFAULT_CB4_A, dtype=torch.float32, device=dev)
        cb4 = torch.tensor(DEFAULT_CB4_B, dtype=torch.float32, device=dev)
        cols = []
        for v in range(4):
            bk = (a >> (8 * v)) & 0xFF
            cols.append(ca4[(bk >> 4) & 15] + cb4[bk & 15])
        c_s = torch.stack(cols, dim=-1)

    yv = y.unsqueeze(1)  # [M, 1, 4]
    if fb == 0:
        err = ((c_s - yv) ** 2).sum(dim=-1)
        return err, torch.zeros_like(err, dtype=torch.int64)
    if fb == 1:
        f = (yv > c_s).to(torch.int64)
        tot = (c_s + float(delta) * (2 * f - 1).float()).clamp(-127.0, 127.0)
        err = ((tot - yv) ** 2).sum(dim=-1)
        fpack = f[..., 0] | (f[..., 1] << 8) | (f[..., 2] << 16) | (f[..., 3] << 24)
        return err, fpack
    if fb == 2:
        f = (
            torch.round(((yv - c_s) / (2.0 * float(delta))) + 1.5)
            .clamp(0, 3)
            .to(torch.int64)
        )
        tot = (c_s + float(delta) * (2 * f - 3).float()).clamp(-127.0, 127.0)
        err = ((tot - yv) ** 2).sum(dim=-1)
        fpack = f[..., 0] | (f[..., 1] << 8) | (f[..., 2] << 16) | (f[..., 3] << 24)
        return err, fpack

    fmax = (1 << fb) - 1
    bias = 1 << (fb - 1)
    f = (torch.round((yv - c_s) / float(delta)) + bias).clamp(0, fmax).to(torch.int64)
    tot = (c_s + float(delta) * (f - bias).float()).clamp(-127.0, 127.0)
    err = ((tot - yv) ** 2).sum(dim=-1)
    fpack = f[..., 0] | (f[..., 1] << 8) | (f[..., 2] << 16) | (f[..., 3] << 24)
    return err, fpack


def _pack_u24_words_cpu(
    spec: V6CodeSpec, win_branch: torch.Tensor, win_fpack: torch.Tensor
) -> torch.Tensor:
    """Pack ``[M, 64]`` branch codes + fine bytes into ``[M, n_words] int32``."""
    m = win_branch.shape[0]
    ks_c = spec.ks_c
    wc = (64 * ks_c + 31) // 32
    bc = 64 * ks_c
    words = torch.zeros((m, spec.n_words), dtype=torch.int64, device=win_branch.device)

    for w_idx in range(wc):
        wval = torch.zeros(m, dtype=torch.int64, device=win_branch.device)
        for bit in range(32):
            pos = w_idx * 32 + bit
            if pos >= bc:
                break
            st_idx, j = divmod(pos, ks_c)
            b = (win_branch[:, st_idx] >> (ks_c - 1 - j)) & 1
            wval |= b << (31 - bit)
        words[:, w_idx] = wval

    fb = spec.f_bits
    if fb == 1:
        for fw_idx in range(8):
            wval = torch.zeros(m, dtype=torch.int64, device=win_branch.device)
            for s in range(8):
                wval |= (win_fpack[:, fw_idx * 8 + s] & 0x01010101) << s
            words[:, wc + fw_idx] = wval
    elif fb == 2:
        for fw_idx in range(16):
            wval = torch.zeros(m, dtype=torch.int64, device=win_branch.device)
            for s in range(4):
                wval |= (win_fpack[:, fw_idx * 4 + s] & 0x03030303) << (2 * s)
            words[:, wc + fw_idx] = wval
    elif fb == 4:
        for fw_idx in range(32):
            words[:, wc + fw_idx] = (win_fpack[:, 2 * fw_idx] & 0x0F0F0F0F) | (
                (win_fpack[:, 2 * fw_idx + 1] & 0x0F0F0F0F) << 4
            )
    elif fb in (3, 5):
        n_grp_words = fb
        fmask = (1 << fb) - 1
        for grp in range(8):
            w_grp = [torch.zeros(m, dtype=torch.int64, device=win_branch.device) for _ in range(n_grp_words)]
            for k_step in range(8):
                fw = win_fpack[:, grp * 8 + k_step]
                bit_off = k_step * fb
                ib = bit_off >> 3
                sb = bit_off & 7
                lo_b = min(fb, 8 - sb)
                w_grp[ib] |= ((fw & (fmask * 0x01010101)) << sb) & (
                    ((1 << lo_b) - 1) << sb
                ) * 0x01010101
                if lo_b < fb:
                    hi_m = ((1 << (fb - lo_b)) - 1) * 0x01010101
                    w_grp[ib + 1] |= ((fw & (fmask * 0x01010101)) >> lo_b) & hi_m
            for j in range(n_grp_words):
                words[:, wc + grp * n_grp_words + j] = w_grp[j]

    return torch.where(words >= (1 << 31), words - (1 << 32), words).to(torch.int32)


def _cpu_encode_u24_tiles(
    spec: V6CodeSpec, targets: torch.Tensor, *, beam: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized tail-biting beam Viterbi (CPU or Metal/MPS)."""
    dev = targets.device if targets.device.type != "cpu" else torch.device("cpu")
    t_cpu = targets.detach().to(dev).float()
    m = t_cpu.shape[0]
    ks_c = spec.ks_c
    m_bits = 24 - ks_c
    state_mask = (1 << m_bits) - 1
    n_close = (m_bits + ks_c - 1) // ks_c
    bc = 64 * ks_c
    n_branches = 1 << ks_c
    y_steps = t_cpu.reshape(m, 64, 4)

    s0 = torch.zeros(m, dtype=torch.int64, device=dev)
    win_br = torch.zeros((m, 64), dtype=torch.int64, device=dev)
    win_fp = torch.zeros((m, 64), dtype=torch.int64, device=dev)

    for p_idx in range(2):
        cur_cost = torch.full((m, beam), 1e30, dtype=torch.float32, device=dev)
        cur_cost[:, 0] = 0.0
        cur_state = s0[:, None].expand(m, beam).clone()
        hist_prev = torch.zeros((m, 64, beam), dtype=torch.int64, device=dev)
        hist_br = torch.zeros((m, 64, beam), dtype=torch.int64, device=dev)
        hist_fp = torch.zeros((m, 64, beam), dtype=torch.int64, device=dev)

        for t in range(64):
            req_mask = 0
            req_val = torch.zeros(m, dtype=torch.int64, device=dev)
            if p_idx == 1 and t >= 64 - n_close:
                for j in range(ks_c):
                    pos = t * ks_c + j
                    if pos >= bc - m_bits:
                        s0_bit = bc - 1 - pos
                        b_bit = 1 << (ks_c - 1 - j)
                        req_mask |= b_bit
                        req_val |= ((s0 >> s0_bit) & 1) * b_bit

            n_prev = 1 if t == 0 else beam
            ps = cur_state[:, :n_prev]  # [M, P]
            pc = cur_cost[:, :n_prev]  # [M, P]

            # Evaluate branches cleanly (chunked when ks_c > 8 to bound CPU RAM)
            b_chunk = min(n_branches, 256)
            cand_cost_list = []
            cand_st_list = []
            cand_prev_list = []
            cand_br_list = []
            cand_fp_list = []
            for b0 in range(0, n_branches, b_chunk):
                b_vec = torch.arange(b0, b0 + b_chunk, dtype=torch.int64, device=dev)
                win = ((ps[:, :, None] << ks_c) | b_vec[None, None, :]) & 0xFFFFFF
                win_flat = win.reshape(m, -1)
                step_err, step_fp = _eval_u24_step_cpu(
                    spec, win_flat, t & 3, y_steps[:, t, :]
                )
                tot = (pc[:, :, None] + step_err.reshape(m, n_prev, b_chunk)).reshape(
                    m, -1
                )
                if req_mask:
                    ok = (b_vec[None, :] & req_mask) == req_val[:, None]
                    ok_full = ok[:, None, :].expand(m, n_prev, b_chunk).reshape(m, -1)
                    tot = torch.where(ok_full, tot, torch.tensor(1e30, device=dev))

                k_keep = min(beam, tot.shape[1])
                top_c, top_i = torch.topk(tot, k=k_keep, dim=1, largest=False)
                prev_idx = top_i // b_chunk
                br_idx = b0 + (top_i % b_chunk)
                cand_cost_list.append(top_c)
                cand_st_list.append(win_flat.gather(1, top_i) & state_mask)
                cand_prev_list.append(prev_idx)
                cand_br_list.append(br_idx)
                cand_fp_list.append(step_fp.gather(1, top_i))

            all_c = torch.cat(cand_cost_list, dim=1)
            all_st = torch.cat(cand_st_list, dim=1)
            all_prev = torch.cat(cand_prev_list, dim=1)
            all_br = torch.cat(cand_br_list, dim=1)
            all_fp = torch.cat(cand_fp_list, dim=1)

            # Deduplicate identical states before keeping top beam
            order = torch.argsort(all_c, dim=1)
            st_sorted = all_st.gather(1, order)
            c_sorted = all_c.gather(1, order)
            # Mark duplicates using pairwise eq on beam candidates
            dup = torch.zeros_like(st_sorted, dtype=torch.bool)
            if st_sorted.shape[1] > 1:
                eq = st_sorted[:, :, None] == st_sorted[:, None, :]
                lower = torch.tril(eq, diagonal=-1)
                dup = lower.any(dim=-1)
            c_dedup = torch.where(dup, torch.tensor(1e30, device=dev), c_sorted)
            top_c2, top_i2 = torch.topk(c_dedup, k=beam, dim=1, largest=False)
            pick = order.gather(1, top_i2)

            cur_cost = top_c2
            cur_state = all_st.gather(1, pick)
            hist_prev[:, t, :] = all_prev.gather(1, pick)
            hist_br[:, t, :] = all_br.gather(1, pick)
            hist_fp[:, t, :] = all_fp.gather(1, pick)

        if p_idx == 0:
            s0 = cur_state[:, 0] & state_mask
        else:
            cur = torch.zeros(m, dtype=torch.int64, device=dev)
            m_arange = torch.arange(m, dtype=torch.int64, device=dev)
            for t in range(63, -1, -1):
                win_br[:, t] = hist_br[m_arange, t, cur]
                win_fp[:, t] = hist_fp[m_arange, t, cur]
                cur = hist_prev[m_arange, t, cur]

    words_i32 = _pack_u24_words_cpu(spec, win_br, win_fp)
    q_i8 = _decode_u24_tile_batch_v6(spec, words_i32)
    return q_i8, words_i32


def encode_u24_tiles_v6(
    spec: V6CodeSpec, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``[M, 256] float32`` scaled targets to ``(q_i8 [M, 256], words [M, W])``."""
    m = targets.shape[0]
    if m == 0:
        dev = targets.device
        return (
            torch.empty((0, 256), dtype=torch.int8, device=dev),
            torch.empty((0, spec.n_words), dtype=torch.int32, device=dev),
        )
    ext = get_viterbi_v6() if (targets.is_cuda and spec.fam <= 4) else None
    if ext is not None:
        q_i8 = torch.empty((m, 256), dtype=torch.int8, device=targets.device)
        words = torch.empty((m, spec.n_words), dtype=torch.int32, device=targets.device)
        ext.viterbi_encode_v6(
            spec.hip_mode_id, targets.contiguous().float(), q_i8, words
        )
        return q_i8, words
    if targets.device.type == "mps":
        return _cpu_encode_u24_tiles(spec, targets)
    q_cpu, w_cpu = _cpu_encode_u24_tiles(spec, targets)
    return q_cpu.to(targets.device), w_cpu.to(targets.device)


def allocate_v6_codes(
    w_hf: torch.Tensor,
    h_diag: torch.Tensor | None,
    *,
    target_bpw: float,
    profile: str = "fast",
    use_sensitivity: bool = True,
    force_code_name: str | None = None,
) -> torch.Tensor:
    """Allocate per-row-tile ``code_id[n_rt, n_kt]`` (uniform across ``K`` per row-tile)."""
    if profile not in PROFILES_V6:
        raise ValueError(f"v6_profile must be in {PROFILES_V6}, got {profile!r}")
    r, k = w_hf.shape
    n_rt = r // TILE_H_V6
    n_kt = k // TILE_W_V6

    if force_code_name is not None:
        cid = code_spec_v6(force_code_name).code_id
        return torch.full((n_rt, n_kt), cid, dtype=torch.uint8)

    plan = select_v6_code_plan(float(target_bpw), profile=profile)
    low_id = code_spec_v6(plan["low_code"]).code_id
    high_id = code_spec_v6(plan["high_code"]).code_id
    frac = float(plan["high_frac"])

    if low_id == high_id or frac <= 0.0 or n_rt <= 1:
        pick_id = high_id if frac >= 0.5 else low_id
        return torch.full((n_rt, n_kt), pick_id, dtype=torch.uint8)

    n_high = max(0, min(n_rt, int(round(frac * n_rt))))
    out = torch.full((n_rt, n_kt), low_id, dtype=torch.uint8)
    if n_high > 0:
        if use_sensitivity:
            wf = w_hf.detach().float()
            if h_diag is not None:
                hd = h_diag.to(device=wf.device, dtype=torch.float32).clamp_min(1e-8)
                e_row = (wf * wf * hd[None, :]).sum(dim=1)
            else:
                e_row = (wf * wf).sum(dim=1)
            e_rt = e_row.reshape(n_rt, TILE_H_V6).mean(dim=1)
            high_rts = torch.topk(e_rt, k=n_high, largest=True).indices.cpu()
        else:
            high_rts = torch.arange(n_high, dtype=torch.long)
        out[high_rts, :] = high_id
    return out


# Measured rate anchors for the continuous 2.0-8.0 planner
# (docs/format-spec-v6.md sections 2-3): fast = lowest decode cost, max = lowest
# measured KL at that rate. Any intermediate bpw is a per-strip mix of anchors;
# plain6/plain7 are dominated by the p-sum families and stay out of "max".
V62_RATE_ANCHORS: tuple[tuple[float, tuple[str, ...], tuple[str, ...]], ...] = (
    (2.00, ("u24_tri_k2",), ("u24_p3sum_k2",)),
    (2.50, ("u24_tri_f1_k2p5_d6",), ("u24_tri_k2p5",)),
    (2.75, ("u24_tri_f1_k2p75_d4",), ("u24_p3sum_k2p75",)),
    (3.00, ("u24_tri_f1_k3_d3",), ("u24_p4sum_k3",)),
    (3.25, ("u24_p4sum_k3p25",), ("u24_p3sum_k3p25",)),
    (3.50, ("u24_ih4s_k3p5",), ("u24_ih4s_k3p5_d3",)),
    (3.75, ("u24_p3sum_k3p75",), ("u24_p4sum_k3p25",)),
    (4.00, ("u24_tri_f2_k4_d2",), ("u24_q2z_k4",)),
    (4.25, ("u24_tri_f2_k4p25_d2",), ("u24_p4sum_k4p25",)),
    (5.00, ("u24_p3sum_f3",), ("u24_p4sum_f3",)),
    (5.25, ("u24_p3sum_f3_k5p25",), ("u24_p4sum_f3_k5p25",)),
    (6.00, ("u24_p3sum_f4",), ("u24_p4sum_f4",)),
    (7.00, ("u24_p3sum_f5",), ("u24_p4sum_f5",)),
    (8.00, ("plain8",), ("plain8",)),
)


def plan_codec_names(
    target_bpw: float, *, window: float = 0.5, max_anchors: int = 4
) -> tuple[str, ...]:
    """Candidate codecs for a continuous code-bpw target in [2.0, 8.0].

    Anchors are the measured wire points; any intermediate rate is reached by
    per-strip mixing, so this only selects the nearest anchors (always the
    nearest below and above) within ``window`` bpw, capped at ``max_anchors``
    to bound encode cost.
    """
    t = float(target_bpw)
    pts = sorted(V62_RATE_ANCHORS, key=lambda p: p[0])
    below = max((p for p in pts if p[0] <= t), default=pts[0], key=lambda p: p[0])
    above = min((p for p in pts if p[0] >= t), default=pts[-1], key=lambda p: p[0])
    picked: list[tuple[float, tuple[str, ...], tuple[str, ...]]] = []
    seen: set[float] = set()
    # The bracketing anchors are always included: a target between sparse
    # high-rate anchors (e.g. 7.5 between 7.0 and 8.0) needs both endpoints.
    for point in (below, above):
        if point[0] not in seen:
            picked.append(point)
            seen.add(point[0])
    for point in sorted(pts, key=lambda p: abs(p[0] - t)):
        if len(picked) >= max_anchors:
            break
        if point[0] in seen or abs(point[0] - t) > window:
            continue
        picked.append(point)
        seen.add(point[0])
    chosen: set[str] = set()
    for point in picked:
        chosen.update(point[1])
        chosen.update(point[2])
    return tuple(sorted(chosen, key=lambda n: (code_spec_v6(n).bpw, n)))


_V62_CANDIDATES = (
    "u24_tri_k1p5",
    "u24_tri_k2",
    "u24_tri_k2p5",
    "u24_tri_f1_k2p5_d6",
    "u24_tri_f1_k2p75_d4",
    "u24_p3sum_k2",
)


def allocate_v6_codes_v62(
    w_hf: torch.Tensor,
    h_diag: torch.Tensor | None,
    *,
    target_bpw: float,
    profile: str = "fast",
    use_sensitivity: bool = True,
    force_code_name: str | None = None,
    candidates: tuple[str, ...] | None = None,
) -> torch.Tensor:
    """v6.2 per-strip rate allocation from measured encoding error.

    Each 16-row strip receives one codec, uniform across ``K``, so the
    serving ``row_nbits`` GEMM is unchanged. Candidate codecs are encoded
    for real with the same Viterbi as the final encode, and a Lagrangian
    sweep selects the per-strip codec whose measured Hessian-weighted error
    is lowest at the requested average code bpw.
    """
    r, k = w_hf.shape
    n_rt, n_kt = r // TILE_H_V6, k // TILE_W_V6
    # 7.0-8.0: plain8 uses a per-row scale convention that the u24 error
    # model does not describe, so mix it rate-first: allocate at the 7.0
    # anchors, then promote the highest-std strips to plain8.
    _names = list(candidates) if candidates is not None else list(
        plan_codec_names(float(target_bpw))
    )
    _plain = tuple(n for n in _names if code_spec_v6(n).fam == 6)
    if float(target_bpw) > 7.0 and _plain:
        rest = tuple(n for n in _names if n not in _plain)
        base = allocate_v6_codes_v62(
            w_hf, h_diag, target_bpw=7.0, profile=profile,
            use_sensitivity=use_sensitivity,
            candidates=rest if rest else ("u24_p3sum_f5",),
        )
        frac = min(1.0, (float(target_bpw) - 7.0))
        n_up = int(round(frac * n_rt))
        if n_up:
            bid = code_spec_v6(_plain[0]).code_id
            strip_std = w_hf.detach().float().std(dim=1).reshape(n_rt, TILE_H_V6).mean(dim=1)
            order = torch.argsort(strip_std, descending=True)
            base = base.clone()
            base[order[:n_up], :] = bid
        return base
    if force_code_name is not None:
        cid = code_spec_v6(force_code_name).code_id
        return torch.full((n_rt, n_kt), cid, dtype=torch.uint8)

    plan = select_v6_code_plan(float(target_bpw), profile=profile)
    names = (
        list(candidates)
        if candidates is not None
        else list(plan_codec_names(float(target_bpw)))
    )
    for name in (plan["low_code"], plan["high_code"]):
        if name not in names:
            names.append(name)
    seen: set[int] = set()
    specs: list[V6CodeSpec] = []
    for name in names:
        spec = code_spec_v6(name)
        # fam > 4 (plain) uses its own scale convention; plain8 is mixed
        # rate-first in the 7.0-8.0 segment below, not error-selected here.
        if spec.fam <= 4 and spec.n_words > 0 and spec.code_id not in seen:
            seen.add(spec.code_id)
            specs.append(spec)
    if not specs:
        raise ValueError("v6.2: no usable candidate codecs")

    dev = w_hf.device
    wf = w_hf.detach().to(torch.float32)
    row_std = wf.std(dim=1).clamp_min(1e-6)
    hw: torch.Tensor | None = None
    if h_diag is not None and use_sensitivity:
        hw = h_diag.to(device=dev, dtype=torch.float32).clamp_min(0.0).sqrt()

    w_norm = wf / row_std[:, None]
    errs: list[torch.Tensor] = []
    for spec in specs:
        g = spec.default_g
        sig = spec.sigma_c
        tgt = w_norm * (sig / g)
        # One Viterbi launch for the whole tensor instead of one per k-tile
        # (1.26x measured on a V620); tiles are independent, so identical bits.
        tiles = (
            tgt.reshape(n_rt, TILE_H_V6, n_kt, TILE_W_V6)
            .permute(0, 2, 1, 3)
            .reshape(n_rt * n_kt, TILE_H_V6 * TILE_W_V6)
            .contiguous()
        )
        q, _ = encode_u24_tiles_v6(spec, tiles)
        q = (
            q.reshape(n_rt, n_kt, TILE_H_V6, TILE_W_V6)
            .permute(0, 2, 1, 3)
            .reshape(r, k)
        )
        recon = q.to(torch.float32) * (g / sig) * row_std[:, None]
        d = wf - recon
        if hw is not None:
            d = d * hw[None, :]
        errs.append((d * d).reshape(n_rt, TILE_H_V6 * k).sum(dim=1))
    err = torch.stack(errs)  # [C, n_rt]
    bpw = torch.tensor([s.bpw for s in specs], dtype=high_precision(dev), device=dev)
    cids = torch.tensor([s.code_id for s in specs], dtype=torch.uint8, device=dev)

    if n_rt == 1 or float((bpw.max() - bpw.min()).item()) < 1e-9:
        # Budget-safe: the best codec that does not exceed the target.
        feasible = bpw <= float(target_bpw) + 1e-9
        if bool(feasible.any()):
            pick = int(bpw.masked_fill(~feasible, float("-inf")).argmax().item())
        else:
            pick = int(bpw.argmin().item())
        return torch.full((n_rt, n_kt), int(cids[pick].item()), dtype=torch.uint8)

    e_scale = (err.max() - err.min()).clamp_min(1e-12)
    b_scale = (bpw.max() - bpw.min()).clamp_min(1e-12)
    lams = e_scale / b_scale * torch.logspace(
        -3.0, 3.0, 129, device=dev, dtype=high_precision(dev)
    )
    best_score = float("inf")
    best_pick: torch.Tensor | None = None
    for lam in lams:
        cost = err.to(high_precision(dev)) + lam * bpw[:, None]
        pick = cost.argmin(dim=0)  # [n_rt]
        mbpw = float(bpw[pick].mean().item())
        score = abs(mbpw - float(target_bpw))
        if score < best_score:
            best_score = score
            best_pick = pick
    assert best_pick is not None

    # The Lagrangian sweep minimises |mean - target|, so it can land above the
    # budget when the per-strip error ratios are similar (codec switching is
    # all-or-nothing).  Make the budget hard: keep the sweep result and swap
    # whole strips along the cheapest error-per-bit direction until the mean
    # is at or below the requested code bpw.
    def _budget_adjust(pick: torch.Tensor) -> torch.Tensor:
        r = pick.shape[0]
        idx = torch.arange(r, device=dev)
        mean = float(bpw[pick].mean().item())
        for _ in range(4):
            cur_b = bpw[pick]
            cur_e = err[pick, idx]
            if mean > target_bpw + 1e-6:
                save = cur_b[None, :] - bpw[:, None]
                pen = err - cur_e[None, :]
                ok = save > 1e-9
                ratio = torch.where(
                    ok, pen / save.clamp_min(1e-9), torch.full_like(save, float("inf"))
                )
                best = ratio.argmin(dim=0)
                step_s = save[best, idx]
                order = torch.argsort(ratio[best, idx])
                need = (mean - target_bpw) * r
                cum = torch.cumsum(step_s[order], 0)
                k = min(r, int(torch.searchsorted(cum, need).item()) + 1)
                pick = pick.clone()
                pick[order[:k]] = best[order[:k]]
            elif mean < target_bpw - 1e-6:
                add = bpw[:, None] - cur_b[None, :]
                gain = cur_e[None, :] - err
                ok = add > 1e-9
                ratio = torch.where(
                    ok, gain / add.clamp_min(1e-9), torch.full_like(add, float("-inf"))
                )
                best = ratio.argmax(dim=0)
                step_a = add[best, idx]
                order = torch.argsort(ratio[best, idx], descending=True)
                budget = (target_bpw - mean) * r
                cum = torch.cumsum(step_a[order], 0)
                k = min(r, int(torch.searchsorted(cum, budget, right=True).item()))
                if k > 0:
                    pick = pick.clone()
                    pick[order[:k]] = best[order[:k]]
            else:
                break
            new_mean = float(bpw[pick].mean().item())
            if new_mean <= target_bpw + 1e-6 and (target_bpw - new_mean) < 0.05:
                break
            if abs(new_mean - mean) < 1e-9:
                break
            mean = new_mean
        return pick

    row_cids = cids[_budget_adjust(best_pick)]  # [n_rt]
    return row_cids[:, None].repeat(1, n_kt)


def _encode_plain_slab(
    spec: V6CodeSpec,
    w_slab: torch.Tensor,  # [M_r, 16] float32
    u_gg: torch.Tensor | None,  # [16, 16] float64
    scale_r: torch.Tensor,  # [M_r] float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scalar column-by-column GPTQ inside 16-col slab for ``plain6``/``plain7``/``plain8``."""
    qmax = 31 if spec.fam == 5 else (63 if spec.fam == 7 else 127)
    m_r = w_slab.shape[0]
    w_work = w_slab.clone()
    q_slab = torch.empty((m_r, 16), dtype=torch.int8, device=w_slab.device)
    safe_sc = scale_r.clamp_min(1e-30)
    prec = high_precision(w_slab.device)

    for i in range(16):
        col = w_work[:, i]
        qi = torch.round(col / safe_sc).clamp(-qmax, qmax)
        qi = torch.where(scale_r <= 0, torch.zeros_like(qi), qi)
        q_slab[:, i] = qi.to(torch.int8)
        if u_gg is not None and i + 1 < 16:
            wq = qi * scale_r
            u_ii = u_gg[i, i].clamp(min=1e-12)
            e_col = (col.to(prec) - wq.to(prec)) / u_ii
            w_work[:, i + 1 :] -= (e_col[:, None] * u_gg[i : i + 1, i + 1 :]).to(
                torch.float32
            )

    tiles = q_slab.reshape(m_r // TILE_H_V6, 256)
    words = (
        pack_plain6_tiles_v6(tiles)
        if spec.fam == 5
        else (
            pack_plain7_tiles_v6(tiles)
            if spec.fam == 7
            else pack_plain8_tiles_v6(tiles)
        )
    )
    return q_slab, words


@torch.no_grad()
def encode_matrix_v6(
    w_hf: torch.Tensor,
    h_q_rot: torch.Tensor | None,
    *,
    g_cq_rot: torch.Tensor | None = None,
    tile_codes: torch.Tensor | None = None,
    code_name: str = "u24_tri_f1_k3_d3",
    rot_in: int = 128,
    rot_out: int = 1,
    outer_svh: bool = True,
    use_gptaq: bool = True,
    damp_frac: float = 0.01,
    asym_damp_frac: float = 0.05,
    col_seed: int = SEED_COL,
    row_seed: int = SEED_ROW,
    col_off: int = 0,
    row_off: int = 0,
    blk_k: int | None = None,
    prepared_hess: PreparedHessianV6 | None = None,
) -> HI2V6Tensor:
    """Encode ``w_hf[R, K]`` into ``HI2V6Tensor`` via ``outer_svh + GPTAQ + Block-LDLQ + Viterbi``."""
    r, k = w_hf.shape
    if r <= 0 or r % TILE_H_V6 or k <= 0 or k % TILE_W_V6 or k % rot_in:
        raise ValueError(f"Unsupported shape {(r, k)} for rot_in={rot_in}")
    if blk_k is not None:
        blk_k = int(blk_k)
        if blk_k <= 0 or blk_k % rot_in != 0 or k % blk_k != 0:
            raise ValueError(
                f"blk_k={blk_k} must be a positive multiple of rot_in={rot_in} dividing K={k}"
            )
    dev = w_hf.device
    prec = high_precision(dev)
    n_rt = r // TILE_H_V6
    n_kt = k // TILE_W_V6

    if tile_codes is None:
        cid = code_spec_v6(code_name).code_id
        tile_codes = torch.full((n_rt, n_kt), cid, dtype=torch.uint8, device=dev)
    else:
        tile_codes = tile_codes.to(device=dev, dtype=torch.uint8)
        if tile_codes.shape != (n_rt, n_kt):
            raise ValueError(
                f"tile_codes shape {tuple(tile_codes.shape)} != {(n_rt, n_kt)}"
            )

    # Ensure each row-tile is uniform across K so single row_scale per row is exact.
    if not bool((tile_codes == tile_codes[:, :1]).all()):
        raise ValueError(
            "tile_codes must be uniform across columns within each 16-row tile"
        )
    rt_cids = tile_codes[:, 0]  # [n_rt]
    row_cids = torch.repeat_interleave(rt_cids, TILE_H_V6)  # [R]

    w_f32 = w_hf.detach().to(torch.float32)
    svh_init = w_f32.std(dim=1).clamp(min=1e-6)
    w_in_rot = rot_1d(w_f32, col_seed=col_seed, col_off=col_off, tile=rot_in)
    if outer_svh:
        w_rot_base = rot_1d(
            w_f32 / svh_init[:, None], col_seed=col_seed, col_off=col_off, tile=rot_in
        )
    else:
        w_rot_base = w_in_rot
    if rot_out > 1:
        w_rot_base = rot_rows_1d(
            w_rot_base, row_seed=row_seed, row_off=row_off, tile=rot_out
        )

    u_hinv: torch.Tensor | None = None
    h_f32: torch.Tensor | None = None
    p_blocks: tuple[torch.Tensor, ...] | None = None
    w_target = w_rot_base.clone()
    if prepared_hess is not None:
        u_hinv = prepared_hess.u_hinv
        h_f32 = prepared_hess.h64_f32
        p_blocks = prepared_hess.p_g_blocks
        if use_gptaq and prepared_hess.gptaq_mat is not None:
            corr = (w_rot_base.to(prec) @ prepared_hess.gptaq_mat).to(
                torch.float32
            )
            c_norm = float(corr.norm().item())
            w_norm = float(w_rot_base.norm().item())
            if c_norm > 0.25 * w_norm and c_norm > 0.0:
                corr = corr * (0.25 * w_norm / c_norm)
            w_target = w_rot_base + 0.5 * corr
    elif h_q_rot is not None:
        h64 = h_q_rot.to(device=dev, dtype=prec)
        h_f32 = h64.to(torch.float32)
        u_hinv = prepare_hessian_inv_v6(h64, damp_frac=damp_frac)
        if use_gptaq and g_cq_rot is not None:
            g64 = g_cq_rot.to(device=dev, dtype=prec)
            u_asym = prepare_hessian_inv_v6(h64, damp_frac=asym_damp_frac)
            h_inv_reg = u_asym.T @ u_asym
            corr = (w_rot_base.to(prec) @ ((g64 - h64) @ h_inv_reg)).to(
                torch.float32
            )
            c_norm = float(corr.norm().item())
            w_norm = float(w_rot_base.norm().item())
            if c_norm > 0.25 * w_norm and c_norm > 0.0:
                corr = corr * (0.25 * w_norm / c_norm)
            w_target = w_rot_base + 0.5 * corr

    unique_cids = sorted({int(x) for x in rt_cids.tolist()})
    rel_blk_f16: torch.Tensor | None = None
    rel_blk_f32: torch.Tensor | None = None
    if blk_k is not None:
        n_bk = k // blk_k
        w_target_blk = w_target.reshape(r, n_bk, blk_k)
        blk_raw = torch.empty((r, n_bk), dtype=torch.float32, device=dev)
        for cid in unique_cids:
            spec = code_spec_v6(cid)
            row_mask = row_cids == cid
            if spec.fam in (5, 6, 7):
                qmax = 31.0 if spec.fam == 5 else (63.0 if spec.fam == 7 else 127.0)
                clip = 0.98 if spec.fam == 5 else (0.99 if spec.fam == 7 else 1.00)
                blk_raw[row_mask] = (
                    w_target_blk[row_mask].abs().amax(dim=2) * clip
                ).clamp(min=1e-12) / qmax
            else:
                blk_raw[row_mask] = w_target_blk[row_mask].std(dim=2).clamp(min=1e-6)
        if outer_svh and rot_out > 1:
            base_r = torch.ones_like(svh_init)
        else:
            base_r = blk_raw.mean(dim=1).clamp(min=1e-12)
        rel_blk_f16 = (blk_raw / base_r[:, None]).clamp(1e-4, 65504.0).to(torch.float16)
        rel_blk_f32 = rel_blk_f16.to(torch.float32)
        w_norm_blk = (w_target_blk / rel_blk_f32[:, :, None]).reshape(r, k)
    else:
        w_norm_blk = w_target

    # Determine per-row inner_scale using 5-pt g_scale probe for u24 or clip ratio for plain6/7/8.
    row_std = (
        torch.ones_like(svh_init)
        if outer_svh and (blk_k is None or rot_out > 1)
        else w_norm_blk.std(dim=1).clamp(min=1e-6)
    )
    inner_scale = torch.empty(r, dtype=torch.float32, device=dev)
    codec_mult = torch.empty(r, dtype=torch.float32, device=dev)

    for cid in unique_cids:
        spec = code_spec_v6(cid)
        rt_idx = torch.nonzero(rt_cids == cid, as_tuple=False).reshape(-1)
        row_mask = row_cids == cid
        if spec.fam in (5, 6, 7):
            if blk_k is not None:
                sc_r = (
                    torch.ones(int(row_mask.sum()), dtype=torch.float32, device=dev)
                    if (outer_svh and rot_out > 1)
                    else base_r[row_mask]
                )
            else:
                qmax = 31.0 if spec.fam == 5 else (63.0 if spec.fam == 7 else 127.0)
                clip = 0.98 if spec.fam == 5 else (0.99 if spec.fam == 7 else 1.00)
                amax_r = (w_norm_blk[row_mask].abs().amax(dim=1) * clip).clamp(
                    min=1e-12
                )
                sc_r = amax_r / qmax
            inner_scale[row_mask] = sc_r
            codec_mult[row_mask] = sc_r
        else:
            cand_g = [spec.default_g * f for f in (0.85, 0.93, 1.00, 1.07, 1.15)]
            n_probe = min(int(rt_idx.numel()), 32)
            probe_rows = torch.cat(
                [
                    torch.arange(int(rt) * 16, (int(rt) + 1) * 16, device=dev)
                    for rt in rt_idx[:n_probe]
                ]
            )
            probe_w = (w_norm_blk[probe_rows, :16] / row_std[probe_rows, None]).reshape(
                n_probe, 256
            )
            best_g = spec.default_g
            best_mse = float("inf")
            for g in cand_g:
                tgt = probe_w * (spec.sigma_c / g)
                q_p, _ = encode_u24_tiles_v6(spec, tgt)
                recon = q_p.to(torch.float32) * (g / spec.sigma_c)
                mse = float(((probe_w - recon) ** 2).mean().item())
                if mse < best_mse:
                    best_mse = mse
                    best_g = g
            inner_scale[row_mask] = row_std[row_mask] * (best_g / spec.sigma_c)
            codec_mult[row_mask] = best_g / spec.sigma_c

    # Solve 16-column slabs with Block-LDLQ error propagation
    w_work = w_target.clone()
    q_i8_full = torch.empty((r, k), dtype=torch.int8, device=dev)

    if len(unique_cids) == 1:
        spec = code_spec_v6(unique_cids[0])
        words_kt = torch.empty(
            (n_kt, n_rt, spec.n_words), dtype=torch.int32, device=dev
        )
        for kt in range(n_kt):
            g0 = kt * TILE_W_V6
            g1 = g0 + TILE_W_V6
            w_slab = w_work[:, g0:g1]
            u_gg = u_hinv[g0:g1, g0:g1] if u_hinv is not None else None
            slab_scale = (
                inner_scale * rel_blk_f32[:, g0 // blk_k]
                if rel_blk_f32 is not None and blk_k is not None
                else inner_scale
            )
            if spec.fam in (5, 6, 7):
                q_slab, words_c = _encode_plain_slab(spec, w_slab, u_gg, slab_scale)
            else:
                tgt = (w_slab / slab_scale[:, None]).reshape(n_rt, 256)
                q_tiles, words_c = encode_u24_tiles_v6(spec, tgt)
                q_slab = q_tiles.reshape(r, TILE_W_V6)
            words_kt[kt] = words_c
            q_i8_full[:, g0:g1] = q_slab
            if u_hinv is not None and g1 < k:
                w_hat = q_slab.to(torch.float32) * slab_scale[:, None]
                e_g_block = (w_slab - w_hat).to(prec)
                p_g = (
                    p_blocks[kt]
                    if p_blocks is not None
                    else torch.linalg.solve_triangular(
                        u_hinv[g0:g1, g0:g1], u_hinv[g0:g1, g1:], upper=True
                    )
                )
                w_work[:, g1:] -= (e_g_block @ p_g).to(torch.float32)
        codes_cpu = words_kt.permute(1, 0, 2).reshape(-1).to(torch.int32).cpu()
        tile_off_cpu = torch.arange(
            0, (n_rt * n_kt + 1) * spec.n_words, spec.n_words, dtype=torch.int32
        )
    else:
        tile_words_grid: list[list[torch.Tensor | None]] = [
            [None] * n_kt for _ in range(n_rt)
        ]

        for kt in range(n_kt):
            g0 = kt * TILE_W_V6
            g1 = g0 + TILE_W_V6
            w_slab = w_work[:, g0:g1]
            q_slab = torch.empty((r, TILE_W_V6), dtype=torch.int8, device=dev)
            e_g_block = (
                torch.zeros((r, TILE_W_V6), dtype=prec, device=dev)
                if (u_hinv is not None and g1 < k)
                else None
            )
            u_gg = u_hinv[g0:g1, g0:g1] if u_hinv is not None else None
            slab_scale = (
                inner_scale * rel_blk_f32[:, g0 // blk_k]
                if rel_blk_f32 is not None and blk_k is not None
                else inner_scale
            )

            for cid in unique_cids:
                spec = code_spec_v6(cid)
                rt_idx = torch.nonzero(rt_cids == cid, as_tuple=False).reshape(-1)
                row_mask = row_cids == cid
                w_sub = w_slab[row_mask]
                sc_sub = slab_scale[row_mask]
                if spec.fam in (5, 6, 7):
                    qs, words_c = _encode_plain_slab(spec, w_sub, u_gg, sc_sub)
                else:
                    tgt = (w_sub / sc_sub[:, None]).reshape(int(rt_idx.numel()), 256)
                    q_tiles, words_c = encode_u24_tiles_v6(spec, tgt)
                    qs = q_tiles.reshape(-1, TILE_W_V6)
                q_slab[row_mask] = qs
                if e_g_block is not None:
                    w_hat = qs.to(torch.float32) * sc_sub[:, None]
                    e_g_block[row_mask] = (w_sub - w_hat).to(prec)

                for local_i, rt in enumerate(rt_idx.tolist()):
                    tile_words_grid[rt][kt] = words_c[local_i]

            q_i8_full[:, g0:g1] = q_slab
            if u_hinv is not None and g1 < k and e_g_block is not None:
                p_g = (
                    p_blocks[kt]
                    if p_blocks is not None
                    else torch.linalg.solve_triangular(
                        u_hinv[g0:g1, g0:g1], u_hinv[g0:g1, g1:], upper=True
                    )
                )
                w_work[:, g1:] -= (e_g_block @ p_g).to(torch.float32)

    # Closed-form post_ldlq_sv on full Hessian H_q_rot (or identity weights if h_f32 is None)
    scale_mat = (
        inner_scale[:, None] * torch.repeat_interleave(rel_blk_f32, blk_k, dim=1)
        if rel_blk_f32 is not None and blk_k is not None
        else inner_scale[:, None]
    )
    q_f = q_i8_full.to(torch.float32) * scale_mat
    if outer_svh:
        if rot_out > 1:
            q_blk = (
                q_i8_full.to(torch.float32)
                * torch.repeat_interleave(rel_blk_f32, blk_k, dim=1)
                if rel_blk_f32 is not None and blk_k is not None
                else q_i8_full.to(torch.float32)
            )
            ref_scale = codec_mult.mean().clamp(min=1e-12)
            a_unrot = (
                unrot_rows_1d(q_blk, row_seed=row_seed, row_off=row_off, tile=rot_out)
                * ref_scale
            )
            b_tgt = w_in_rot / svh_init[:, None]
            ah = (a_unrot @ h_f32) if h_f32 is not None else a_unrot
            num = (ah * b_tgt).sum(dim=1)
            den = (ah * a_unrot).sum(dim=1).clamp(min=1e-12)
            alpha = torch.clamp(num / den, 0.5, 2.0)
            eff_row_scale = svh_init * ref_scale * alpha
        else:
            a_unrot = q_f
            b_tgt = w_in_rot / svh_init[:, None]
            ah = (a_unrot @ h_f32) if h_f32 is not None else a_unrot
            num = (ah * b_tgt).sum(dim=1)
            den = (ah * a_unrot).sum(dim=1).clamp(min=1e-12)
            alpha = torch.clamp(num / den, 0.5, 2.0)
            eff_row_scale = svh_init * inner_scale * alpha
    else:
        a_mat = q_f
        ah = (a_mat @ h_f32) if h_f32 is not None else a_mat
        num = (ah * w_rot_base).sum(dim=1)
        den = (ah * a_mat).sum(dim=1).clamp(min=1e-12)
        alpha = torch.clamp(num / den, 0.5, 2.0)
        eff_row_scale = inner_scale * alpha

    if len(unique_cids) > 1:
        # Flatten tiles in (rt, kt) row-tile-major order into HI2V6Tensor
        flat_words: list[torch.Tensor] = []
        tile_off_list = [0]
        for rt in range(n_rt):
            for kt in range(n_kt):
                w_t = tile_words_grid[rt][kt]
                assert w_t is not None
                flat_words.append(w_t.reshape(-1))
                tile_off_list.append(tile_off_list[-1] + int(w_t.numel()))
        codes_cpu = torch.cat(flat_words).to(torch.int32).cpu()
        tile_off_cpu = torch.tensor(tile_off_list, dtype=torch.int32)

    return HI2V6Tensor(
        codes=codes_cpu,
        tile_off=tile_off_cpu,
        tile_code_id=tile_codes.reshape(-1).to(torch.uint8).cpu(),
        row_scale=eff_row_scale.to(torch.float32).cpu(),
        shape=(r, k),
        rot_in=rot_in,
        rot_out=rot_out,
        outer_svh=outer_svh,
        col_seed=col_seed,
        row_seed=row_seed,
        col_off=col_off,
        row_off=row_off,
        blk_scale=None if rel_blk_f16 is None else rel_blk_f16.cpu(),
        blk_k=0 if blk_k is None else int(blk_k),
    )


__all__ = [
    "PreparedHessianV6",
    "allocate_v6_codes",
    "allocate_v6_codes_v62",
    "cold_expert_threshold_v5",
    "damping_for_name_v5",
    "encode_matrix_v6",
    "encode_u24_tiles_v6",
    "is_rot_out_allowed_v5",
    "prepare_hessian_bundle_v6",
    "prepare_hessian_inv_v6",
    "resolve_role_rot_v6",
    "transform_sigma_v5",
    "validate_rot_out_v6",
]
