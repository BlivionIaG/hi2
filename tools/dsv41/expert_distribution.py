#!/usr/bin/env python3
"""Discover a per-expert MoE bit-width distribution from calibration scores.

Input is a JSON score file produced by a routing/activation trace.  The solver
turns scores into per-expert widths subject to a target stored bpw, then emits
an auditable distribution and an optional tensor `bpw_map`.

Score schema (extra keys are ignored)::

    {
      "layers": {
        "0": {
          "experts": {
            "0": {"routing": 0.0123, "sensitivity": 1.8},
            "1": {"routing": 0.0007, "sensitivity": 0.9}
          }
        }
      }
    }

`routing` is the calibration gate mass (or top-k selection frequency).
`sensitivity` is a non-negative per-expert output/activation error proxy.
The score is `routing * sensitivity`; neither term is optional in a production
plan because routing frequency alone over-allocates generic hot experts.

The default ladder deliberately includes 3.5 bpw.  Widths 6 and 8 are opt-in:
at a 2.75-bpw target they are usually worse than spending the same bytes on
the 2.0/2.5/3.0 mass.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from collections import Counter
from pathlib import Path

DEFAULT_WIDTHS = (2.0, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0)

# The published 1214 EXL3 2.25 pack has 2.213 unweighted routed bpw and
# 2.767 routing-weighted expected read width.  We report both.
def _score(entry: dict, mode: str) -> float:
    routing = float(entry.get("routing", 1.0))
    sensitivity = float(entry.get("sensitivity", 1.0))
    if not math.isfinite(routing) or routing < 0.0:
        raise ValueError("routing must be finite and >= 0")
    if not math.isfinite(sensitivity) or sensitivity < 0.0:
        raise ValueError("sensitivity must be finite and >= 0")
    if mode == "routing*sensitivity":
        return routing * sensitivity
    if mode == "sensitivity":
        return sensitivity
    raise ValueError("unknown score mode: %s" % mode)


def load_scores(path: Path, score_mode: str) -> list[dict]:
    doc = json.loads(path.read_text())
    layers = doc.get("layers")
    if not isinstance(layers, dict):
        raise ValueError("scores need a top-level 'layers' object")
    out: list[dict] = []
    for layer_key, layer in layers.items():
        if not isinstance(layer, dict):
            raise ValueError("layer %r must be an object" % layer_key)
        experts = layer.get("experts", {})
        if not isinstance(experts, dict):
            raise ValueError("layer %r experts must be an object" % layer_key)
        for expert_key, entry in experts.items():
            if not isinstance(entry, dict):
                raise ValueError("expert %s/%s must be an object" % (layer_key, expert_key))
            out.append({
                "layer": int(layer_key),
                "expert": int(expert_key),
                "routing": float(entry.get("routing", 1.0)),
                "sensitivity": float(entry.get("sensitivity", 1.0)),
                "score": _score(entry, score_mode),
            })
    if not out:
        raise ValueError("score file has no experts")
    return out


def utility(score: float, width: float, base: float) -> float:
    """Concave quality proxy: more bits reduce error, but with diminishing return.

    `score` is a per-expert error/importance mass.  The exact constant is not
    important for allocation; the ordering and the curvature are.
    """
    return score * (1.0 - math.pow(2.0, -2.0 * (width - base)))


def allocate(rows: list[dict], widths: tuple[float, ...], target_bpw: float, route_cap: float | None) -> None:
    """Greedy marginal allocation under an average-bpw budget.

    Starts every expert at the smallest width, then upgrades the expert with the
    largest marginal utility per added bit.  The last upgrade may overshoot the
    budget by less than one width step; downgrade the lowest-gain expert until
    the average is <= target.
    """
    if not rows:
        raise ValueError("no experts")
    base = widths[0]
    if not (base <= target_bpw <= widths[-1]):
        raise ValueError("target_bpw must be inside the width ladder")

    for row in rows:
        row["width_index"] = 0
        row["width"] = base

    # Each heap entry is the next available upgrade for one expert.
    heap: list[tuple[float, int, int]] = []
    for i, row in enumerate(rows):
        if len(widths) > 1:
            gain = utility(row["score"], widths[1], base) - utility(row["score"], widths[0], base)
            heapq.heappush(heap, (-gain / (widths[1] - widths[0]), i, 1))

    budget = target_bpw * len(rows)
    used = base * len(rows)
    while heap:
        neg_gain, i, next_idx = heapq.heappop(heap)
        step = widths[next_idx] - widths[next_idx - 1]
        if used + step > budget:
            # Put it back; no later step can be smaller.
            heapq.heappush(heap, (neg_gain, i, next_idx))
            break
        row = rows[i]
        row["width_index"] = next_idx
        row["width"] = widths[next_idx]
        used += step
        if next_idx + 1 < len(widths):
            gain = utility(row["score"], widths[next_idx + 1], base) - utility(
                row["score"], widths[next_idx], base
            )
            heapq.heappush(
                heap,
                (-gain / (widths[next_idx + 1] - widths[next_idx]), i, next_idx + 1),
            )

    # Exact-ish repair: if the greedy loop left room, upgrade the best remaining
    # single step that still fits.  This handles a budget not divisible by the
    # width grid.
    if used + 1e-9 < budget:
        best = None
        for i, row in enumerate(rows):
            idx = row["width_index"]
            if idx + 1 >= len(widths):
                continue
            step = widths[idx + 1] - widths[idx]
            if used + step > budget + 1e-9:
                continue
            gain = utility(row["score"], widths[idx + 1], base) - utility(
                row["score"], widths[idx], base
            )
            candidate = (gain / step, i, idx + 1)
            if best is None or candidate[0] > best[0]:
                best = candidate
        if best is not None:
            _, i, idx = best
            used += widths[idx] - rows[i]["width"]
            rows[i]["width_index"] = idx
            rows[i]["width"] = widths[idx]

    # If the final step overshot, downgrade the smallest marginal-loss expert.
    while used > budget + 1e-9:
        best = None
        for i, row in enumerate(rows):
            idx = row["width_index"]
            if idx == 0:
                continue
            step = widths[idx] - widths[idx - 1]
            loss = utility(row["score"], widths[idx], base) - utility(
                row["score"], widths[idx - 1], base
            )
            candidate = (loss / step, i, idx - 1)
            if best is None or candidate[0] < best[0]:
                best = candidate
        if best is None:
            break
        _, i, idx = best
        used -= rows[i]["width"] - widths[idx]
        rows[i]["width_index"] = idx
        rows[i]["width"] = widths[idx]

    # Decode bandwidth is routing-weighted.  Downgrade hot experts when the
    # route-weighted width exceeds the cap, choosing the smallest quality loss
    # per route-weighted bit saved.
    if route_cap is not None:
        total_routing = sum(r["routing"] for r in rows) or 1.0
        route_width = sum(r["routing"] * r["width"] for r in rows) / total_routing
        while route_width > route_cap + 1e-9:
            best = None
            for i, row in enumerate(rows):
                idx = row["width_index"]
                if idx == 0:
                    continue
                step = widths[idx] - widths[idx - 1]
                loss = utility(row["score"], widths[idx], base) - utility(
                    row["score"], widths[idx - 1], base
                )
                route_saved = row["routing"] * step / total_routing
                if route_saved <= 0.0:
                    continue
                candidate = (loss / route_saved, i, idx - 1, route_saved)
                if best is None or candidate[0] < best[0]:
                    best = candidate
            if best is None:
                break
            _, i, idx, route_saved = best
            used -= rows[i]["width"] - widths[idx]
            route_width -= route_saved
            rows[i]["width_index"] = idx
            rows[i]["width"] = widths[idx]

        # Re-spend the freed total-bit budget on low-routing experts only, so
        # the route-weighted cap remains satisfied.
        while True:
            best = None
            for i, row in enumerate(rows):
                idx = row["width_index"]
                if idx + 1 >= len(widths):
                    continue
                step = widths[idx + 1] - widths[idx]
                if used + step > budget + 1e-9:
                    continue
                gain = utility(row["score"], widths[idx + 1], base) - utility(
                    row["score"], widths[idx], base
                )
                route_cost = row["routing"] * step / total_routing
                if route_width + route_cost > route_cap + 1e-9:
                    continue
                candidate = (gain / step, i, idx + 1, route_cost)
                if best is None or candidate[0] > best[0]:
                    best = candidate
            if best is None:
                break
            _, i, idx, route_cost = best
            used += widths[idx] - rows[i]["width"]
            route_width += route_cost
            rows[i]["width_index"] = idx
            rows[i]["width"] = widths[idx]


def summarize(rows: list[dict], target_bpw: float) -> dict:
    widths = Counter(row["width"] for row in rows)
    total = sum(row["routing"] for row in rows)
    route_weighted = (
        sum(row["routing"] * row["width"] for row in rows) / total if total > 0 else 0.0
    )
    mean = sum(row["width"] for row in rows) / len(rows)
    by_width = {}
    for width in widths:
        members = [row for row in rows if row["width"] == width]
        by_width[f"{width:g}"] = {
            "experts": len(members),
            "share": len(members) / len(rows),
            "routing_share": (
                sum(row["routing"] for row in members) / total if total > 0 else 0.0
            ),
        }
    return {
        "experts": len(rows),
        "target_bpw": target_bpw,
        "mean_bpw": mean,
        "routing_weighted_bpw": route_weighted,
        "distribution": {f"{w:g}": n for w, n in sorted(widths.items())},
        "routing_share_by_width": by_width,
    }


def emit_bpw_map(rows: list[dict], path: Path, template: str) -> None:
    lines = []
    triads = ("w1", "w2", "w3")
    for row in rows:
        for w in triads:
            name = template.format(layer=row["layer"], expert=row["expert"], w=w)
            lines.append(f"{name}={row['width']:g}")
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True, help="routing/sensitivity score JSON")
    ap.add_argument("--target-bpw", type=float, default=2.75)
    ap.add_argument("--route-cap", type=float, default=None,
                    help="routing-weighted bpw cap (default: 2.9 at 2.75)")
    ap.add_argument("--score-mode", choices=("sensitivity", "routing*sensitivity"),
                    default="sensitivity")
    ap.add_argument("--widths", default=",".join(str(w) for w in DEFAULT_WIDTHS))
    ap.add_argument("--min-bpw", type=float, default=None)
    ap.add_argument("--max-bpw", type=float, default=5.0)
    ap.add_argument("--out", type=Path, required=True, help="expert_plan.json")
    ap.add_argument("--bpw-map", type=Path, default=None, help="optional name=width map")
    ap.add_argument(
        "--name-template",
        default="model.layers.{layer}.ffn.experts.{expert}.{w}.weight",
    )
    args = ap.parse_args(argv)

    widths = tuple(sorted({float(x) for x in args.widths.split(",") if x.strip()}))
    if args.min_bpw is not None:
        widths = tuple(w for w in widths if w >= args.min_bpw)
    if args.max_bpw is not None:
        widths = tuple(w for w in widths if w <= args.max_bpw)
    if len(widths) < 2:
        raise ValueError("need at least two widths after filtering")

    rows = load_scores(args.scores, args.score_mode)
    route_cap = args.route_cap
    if route_cap is None:
        route_cap = min(widths[-1], args.target_bpw + 0.15)
    allocate(rows, widths, args.target_bpw, route_cap)
    summary = summarize(rows, args.target_bpw)
    for row in rows:
        row["score"] = round(row["score"], 9)
        row["width"] = float(row["width"])

    plan = {
        "schema": "hi2_expert_distribution_v1",
        "widths": list(widths),
        "summary": summary,
        "experts": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    if args.bpw_map is not None:
        emit_bpw_map(rows, args.bpw_map, args.name_template)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print("error: %s" % exc, file=sys.stderr)
        sys.exit(2)
