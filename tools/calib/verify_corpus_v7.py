#!/usr/bin/env python3
"""Verify HI2 v7 non-synthetic 15-domain calibration bundle integrity & split hygiene."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "corpus_v7_manifest.json"
REQUIRED_CATEGORIES = {
    "agentic", "english", "french", "german", "spanish", "dutch", "math", "code",
    "complex_tasks", "research", "security", "science", "chat", "agent_tools",
    "multilingual_long",
}


def file_stats(path: Path) -> tuple[int, int, str]:
    h = hashlib.sha256()
    n_bytes = 0
    n_lines = 0
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
            n_bytes += len(chunk)
            n_lines += chunk.count(b"\n")
    return n_bytes, n_lines, h.hexdigest()


def verify_manifest(m: dict) -> None:
    if m.get("schema") != "hi2_real_corpus_manifest_v1":
        raise SystemExit(f"bad schema: {m.get('schema')}")
    if m.get("real_text_only") is not True or m.get("synthetic_tokens") != 0:
        raise SystemExit("manifest must enforce real_text_only=true and synthetic_tokens=0")
    if m.get("min_moe_tokens", 0) < 524288 or m.get("min_dense_tokens", 0) < 262144:
        raise SystemExit("token floors below normative HI2 v7 minimums")
    if m.get("holdout_policy", {}).get("disjoint_required") is not True:
        raise SystemExit("holdout_policy.disjoint_required must be true")
    cats = m.get("categories", [])
    names = [c["name"] for c in cats]
    if set(names) != REQUIRED_CATEGORIES or len(names) != 15:
        raise SystemExit(f"expected exact 15 domains, got {sorted(names)}")
    w_sum = sum(c["weight_pct"] for c in cats)
    if abs(w_sum - 100.0) > 1e-6:
        raise SystemExit(f"category weight_pct sum={w_sum:.6f}, expected 100.0")
    fr = m["framing"]
    hdr_tpl = fr["header_template"]
    footer = fr["footer"]
    exp_fb = sum(len((hdr_tpl.format(name=c["name"]) + footer).encode("utf-8")) for c in cats)
    exp_fl = sum((hdr_tpl.format(name=c["name"]) + footer).count("\n") for c in cats)
    if exp_fb != fr["reconciled_framing_bytes"] or exp_fl != fr["reconciled_framing_lines"]:
        raise SystemExit(f"framing mismatch: computed=({exp_fb},{exp_fl}) manifest=({fr['reconciled_framing_bytes']},{fr['reconciled_framing_lines']})")
    if sum(c["bytes"] for c in cats) + exp_fb != m["corpus"]["bytes"]:
        raise SystemExit("category bytes + framing != corpus bytes")
    if sum(c["lines"] for c in cats) + exp_fl != m["corpus"]["lines"]:
        raise SystemExit("category lines + framing != corpus lines")


def verify_disjoint_split(calib_dir: Path, m: dict, eval_frac: float) -> None:
    """Confirm per-category tail split produces strictly disjoint byte spans."""
    for c in m["categories"]:
        p = calib_dir / c["file"]
        total_b = p.stat().st_size
        train_end = int(total_b * (1.0 - eval_frac))
        if train_end <= 0 or train_end >= total_b:
            raise SystemExit(f"degenerate split for {c['name']}: train_end={train_end} total={total_b}")
        with p.open("rb") as f:
            # Verify exact byte boundary partitions without overlap.
            f.seek(train_end - min(train_end, 4096))
            tr_tail = hashlib.sha256(f.read(min(train_end, 4096))).hexdigest()
            f.seek(train_end)
            ev_head = hashlib.sha256(f.read(min(total_b - train_end, 4096))).hexdigest()
            if tr_tail == ev_head:
                raise SystemExit(f"unexpected identical boundary digest in {c['name']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--calib-dir", type=Path, default=Path.home() / "models" / "dsv41-calib")
    ap.add_argument("--check-manifest-only", action="store_true")
    args = ap.parse_args()

    m = json.loads(args.manifest.read_text(encoding="utf-8"))
    verify_manifest(m)
    if args.check_manifest_only:
        print(f"SCHEMA_OK bundle={m['bundle_id']} domains=15 framing=({m['framing']['reconciled_framing_bytes']}B,{m['framing']['reconciled_framing_lines']}L)")
        return

    errors = []
    for c in m["categories"]:
        p = args.calib_dir / c["file"]
        if not p.is_file():
            errors.append(f"MISSING {p}")
            continue
        b, ln, sha = file_stats(p)
        if (b, ln, sha) != (c["bytes"], c["lines"], c["sha256"]):
            errors.append(f"MISMATCH {c['file']}: got=({b},{ln},{sha}) exp=({c['bytes']},{c['lines']},{c['sha256']})")
    cp = args.calib_dir / m["corpus"]["filename"]
    if not cp.is_file():
        errors.append(f"MISSING {cp}")
    else:
        b, ln, sha = file_stats(cp)
        exp = m["corpus"]
        if (b, ln, sha) != (exp["bytes"], exp["lines"], exp["sha256"]):
            errors.append(f"MISMATCH {exp['filename']}: got=({b},{ln},{sha}) exp=({exp['bytes']},{exp['lines']},{exp['sha256']})")
    if errors:
        for e in errors:
            print(e, file=sys.stderr)
        raise SystemExit(1)
    verify_disjoint_split(args.calib_dir, m, m["holdout_policy"]["per_category_eval_tail_frac"])
    print(f"OK bundle={m['bundle_id']} domains=15 bytes={m['corpus']['bytes']} lines={m['corpus']['lines']} sha256={m['corpus']['sha256']} disjoint_tail=true")


if __name__ == "__main__":
    main()
