# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI4 TCQ: 16-level trellis-coded quantization for int4 ``v_dot8``.

Stored rate is **3 bits/weight** (1 branch bit + 2 level-in-subset bits);
the decoded output is a signed int4 code in ``[-8, 7]``, so the compute path
is unchanged (int4 scratchpad -> ``v_dot8_i32_i4``).

The 16 int4 levels ``-8..7`` are partitioned into 4 subsets by ``l mod 4``.
A rate-1/2 convolutional code maps the branch bit through the state to the
2-bit subset label (Ungerboeck set partitioning); the encoder runs Viterbi
over the state trellis, choosing the branch and the 2-bit level inside the
selected subset.  The decoder tracks the state from the branch bits and
reconstructs the int4 level from the subset + level index.
"""

from __future__ import annotations

import torch

# rate-1/2 convolutional codes (octal, taps 0..m) keyed by state count
_TCQ_CODES = {
    4: (0o5, 0o7),
    8: (0o13, 0o15),
    16: (0o23, 0o35),
    32: (0o53, 0o75),
    64: (0o133, 0o171),
}
_TCQ_MIN_STATES = 4


def _conv_out(q: torch.Tensor, b: torch.Tensor, g: int, m: int) -> torch.Tensor:
    o = (b & 1) if (g & 1) else torch.zeros_like(b)
    for j in range(1, m + 1):
        if (g >> j) & 1:
            o = o ^ ((q >> (j - 1)) & 1)
    return o


def _tables(
    n_states: int, device: torch.device, swap: bool = False
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Return ``(m, subset[S,2], sub_levels[4,4])``."""
    if n_states not in _TCQ_CODES:
        raise ValueError(
            f"n_states must be one of {sorted(_TCQ_CODES)}, got {n_states}"
        )
    m = n_states.bit_length() - 1
    g0, g1 = _TCQ_CODES[n_states]
    q = torch.arange(n_states, device=device, dtype=torch.int64)
    z = torch.zeros_like(q)
    one = torch.ones_like(q)
    o0 = torch.stack([_conv_out(q, z, g0, m), _conv_out(q, one, g0, m)], dim=1)
    o1 = torch.stack([_conv_out(q, z, g1, m), _conv_out(q, one, g1, m)], dim=1)
    sub = ((o1 << 1) | o0) if not swap else ((o0 << 1) | o1)
    k = torch.arange(4, device=device)
    s = torch.arange(4, device=device)
    sub_levels = (s[:, None] + 4 * k[None, :] - 8).to(torch.float32)
    return m, sub.to(torch.int64), sub_levels


@torch.no_grad()
def tcq_encode(
    x: torch.Tensor,
    n_states: int = 16,
    *,
    chunk: int = 512,
    return_stream: bool = False,
    swap: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Viterbi-encode ``x [R, K]`` (in level units) with 16-level TCQ.

    Returns int4 codes in ``[-8, 7]``; with ``return_stream`` also returns
    the 3-bit stream ``(branch, level2)`` of shape ``[R, K]`` each.
    """
    if x.ndim != 2:
        raise ValueError("x must be [R, K]")
    r, k = x.shape
    dev = x.device
    m, sub, sub_lv = _tables(n_states, dev, swap=swap)
    s_states = n_states
    qs = torch.arange(s_states, device=dev, dtype=torch.int64)
    q0 = qs >> 1
    q1 = q0 | (s_states >> 1)
    b_arr = qs & 1
    lv_state = sub_lv[sub]  # [S, 2, 4]

    out_q = torch.empty((r, k), dtype=torch.int8, device=dev)
    out_b = (
        torch.empty((r, k), dtype=torch.uint8, device=dev) if return_stream else None
    )
    out_k = (
        torch.empty((r, k), dtype=torch.uint8, device=dev) if return_stream else None
    )

    for start in range(0, r, chunk):
        stop = min(start + chunk, r)
        xc = x[start:stop].to(torch.float32)
        nb = stop - start
        ar = torch.arange(nb, device=dev)
        cost = torch.full((nb, s_states), float("inf"), device=dev)
        cost[:, 0] = 0.0
        choices = torch.empty((k, nb, s_states), dtype=torch.bool, device=dev)
        for t in range(k):
            xt = xc[:, t]
            d = (xt[:, None, None, None] - lv_state[None]) ** 2
            e = d.min(dim=3).values  # [B, S, 2]
            e0 = e[:, q0, b_arr]
            e1 = e[:, q1, b_arr]
            c0 = cost[:, q0] + e0
            c1 = cost[:, q1] + e1
            take1 = c1 < c0
            cost = torch.where(take1, c1, c0)
            choices[t] = take1

        q = cost.argmin(dim=1)
        for t in range(k - 1, -1, -1):
            pred = choices[t][ar, q].to(torch.int64)
            b_t = q & 1
            q_prev = (q >> 1) | (pred << (m - 1))
            s = sub[q_prev, b_t]
            lv = sub_lv[s]  # [B, 4]
            dd = (xc[:, t][:, None] - lv) ** 2
            kk = dd.argmin(dim=1)
            out_q[start + ar, t] = lv[ar, kk].to(torch.int8)
            if return_stream:
                out_b[start + ar, t] = b_t.to(torch.uint8)
                out_k[start + ar, t] = kk.to(torch.uint8)
            q = q_prev

    if return_stream:
        return out_q, out_b, out_k
    return out_q


@torch.no_grad()
def tcq_decode(
    branch: torch.Tensor,
    level2: torch.Tensor,
    n_states: int = 16,
    *,
    swap: bool = False,
) -> torch.Tensor:
    """Decode the 3-bit stream ``(branch, level2) [R, K]`` to int4 ``[-8, 7]``."""
    if branch.shape != level2.shape or branch.ndim != 2:
        raise ValueError("branch/level2 must be equal [R, K] tensors")
    r, k = branch.shape
    dev = branch.device
    m, sub, sub_lv = _tables(n_states, dev, swap=swap)
    mask = n_states - 1
    out = torch.empty((r, k), dtype=torch.int8, device=dev)
    q = torch.zeros(r, dtype=torch.int64, device=dev)
    ar = torch.arange(r, device=dev)
    for t in range(k):
        b_t = branch[:, t].to(torch.int64)
        s = sub[q, b_t]
        lv = sub_lv[s]
        out[:, t] = lv[ar, level2[:, t].to(torch.int64)].to(torch.int8)
        q = ((q << 1) | b_t) & mask
    return out


def tcq_bits_per_weight(n_states: int) -> float:
    """Stored stream bits per weight (3 for every supported state count)."""
    return 3.0
