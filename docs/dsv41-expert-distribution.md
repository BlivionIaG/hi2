# MoE expert bit-width distribution discovery

The default MoE policy is **not uniform width**. It is a routing-weighted,
sensitivity-driven allocation over a discrete codec ladder. The goal is to
spend bytes where they reduce held-out output error, while keeping decode
bandwidth bounded by the routing-weighted width.

## Why 3.5 bpw is in the default ladder

`3.5` is a real quality step, not just a rounding artifact. It is the last
cheap step before `4.0`, and the v6 codec `u24_ih4s_k3p5_d3` is already
registered. At a `2.75` target, `3.5` is only `+0.75` bpw per expert; a
20–30 % share costs `0.15–0.225` average bpw, which must be paid for by
downgrading cold experts to `2.0–2.5`.

The default ladder is:

```text
2.0, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0
```

`6.0` and `8.0` are **opt-in**. They are useful at a `3.5+` average or for a
rare, strongly sensitive expert; they are not part of the `2.75` default.

## The discovery method

1. **Routing trace.** Run the base model over a domain-balanced calibration
   corpus and record, per layer and expert, the gate mass (or top-k selection
   frequency) and the routed token count.
2. **Sensitivity trace.** For each expert, record a non-negative error proxy:
   the layer-output MSE/KL increase when that expert's `w1/w2/w3` are
   perturbed, or a Hessian/activation-energy reduction. Use `w2` separately
   from `w1`/`w3` if the trace supports it.
3. **Score.** The allocator uses `sensitivity`, not raw routing frequency.
   Routing is the budget/constraint term: hot generic experts must not
   consume high widths and inflate decode bandwidth.
4. **Budget solve.** Start every expert at `2.0`; greedily buy the next width
   step with the best marginal quality gain per bit until the mean target is
   reached. Then enforce the routing-weighted cap by downgrading the expert
   with the smallest quality loss per route-weighted bit saved. Re-spend the
   freed mean budget only on low-routing experts.
5. **Emit.** Write `expert_plan.json` and, optionally, a `name=width` map for
   the current `bpw_map` input path.

The score file schema:

```json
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
```

## Command

```bash
python3 tools/dsv41/expert_distribution.py \
  --scores traces/dsv41-routing-sensitivity.json \
  --target-bpw 2.75 \
  --route-cap 2.90 \
  --out plans/dsv41-2.75-expert-plan.json \
  --bpw-map plans/dsv41-2.75-bpw-map.txt
```

Defaults:

- ladder: `2.0, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0`
- `--score-mode sensitivity`
- `--route-cap` defaults to `target_bpw + 0.15` (2.90 at 2.75)
- output includes both unweighted mean and routing-weighted bpw

The route-weighted number is the one that predicts decode bandwidth. The
unweighted mean is only the storage budget.

## Current integration status

The allocator emits a `bpw_map` and a structured plan. `quantize-model
--bpw-map FILE` now streams one codec per tensor (one expert matrix per entry)
and emits the union of used codecs in `requires`. The parallel merge still
assumes a uniform actual bpw, so a 543 GB sharded run needs the merge estimator
updated to read the per-group `bpw_map` before it can claim the distribution was
applied end to end.

Until that wiring lands, do not claim that a `2.75` body checkpoint used the
discovered distribution. The default ladder and solver are defined here so
the production encoder and the QAD pass share one policy.

## Acceptance gate

A distribution is accepted only when all of these are reported:

- unweighted mean bpw and routing-weighted bpw;
- share and routing share per width;
- held-out KL/top-1 on code, tools, multilingual and math;
- decode ITL and prefill TTFT versus uniform `2.75`;
- a route-shift check (re-evaluate the plan with the second calibration
  domain, not just the one used to fit).
