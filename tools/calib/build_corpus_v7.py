#!/usr/bin/env python3
"""Deterministic builder for the HI2 v7 non-synthetic 15-domain calibration bundle.

Never commits raw corpus text or unredacted local transcripts to git.
Supports:
  - `--rebuild-from-categories`: deterministically assemble `corpus-curated-real.txt`
    from pre-staged `categories/*.txt` matching `corpus_v7_manifest.json`.
  - `--include-local <dir>`: include local source/session docs with secret redaction.
  - `--public-only`: omit non-public categories (produces a subset tagged `public_only`).
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "corpus_v7_manifest.json"

SECRET_PATTERNS = [
    re.compile(r"(gh[pousr]_[A-Za-z0-9_]{20,})"),
    re.compile(r"(hf_[A-Za-z0-9]{20,})"),
    re.compile(r"(sk-[A-Za-z0-9\-_]{20,})"),
    re.compile(r"(AKIA[0-9A-Z]{16})"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(authorization\s*[:=]\s*['\"]?bearer)\s+([^\s\"';,]+)"),
    re.compile(r"(?i)\b(bearer)\s+([A-Za-z0-9._~+/=-]{16,})"),
    re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?([A-Za-z0-9/+=_\-]{16,})['\"]?"),
]


def redact_secrets(text: str) -> tuple[str, int]:
    hits = 0
    out = text
    for pat in SECRET_PATTERNS:
        def _repl(m: re.Match) -> str:
            nonlocal hits
            hits += 1
            if m.lastindex and m.lastindex >= 2:
                return f"{m.group(1)}=[REDACTED]"
            return "[REDACTED]"
        out = pat.sub(_repl, out)
    return out, hits


def file_sha256(path: Path) -> tuple[int, int, str]:
    h = hashlib.sha256()
    n_bytes = 0
    n_lines = 0
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
            n_bytes += len(chunk)
            n_lines += chunk.count(b"\n")
    return n_bytes, n_lines, h.hexdigest()


def assemble_from_categories(
    calib_dir: Path,
    manifest: dict,
    out_path: Path,
    public_only: bool,
    redact_local: bool,
) -> dict:
    hdr_tpl = manifest["framing"]["header_template"]
    footer = manifest["framing"]["footer"].encode("utf-8")
    tmp = out_path.with_suffix(".tmp")
    redactions = 0
    included = []
    with tmp.open("wb") as out:
        for c in manifest["categories"]:
            if public_only and not c.get("public_source", False):
                continue
            src = calib_dir / c["file"]
            if not src.is_file():
                raise SystemExit(f"missing category file: {src}")
            if redact_local and not c.get("public_source", False):
                text = src.read_text(encoding="utf-8", errors="ignore")
                clean, n_red = redact_secrets(text)
                redactions += n_red
                payload = clean.encode("utf-8")
                out.write(hdr_tpl.format(name=c["name"]).encode("utf-8"))
                out.write(payload)
                out.write(footer)
            else:
                out.write(hdr_tpl.format(name=c["name"]).encode("utf-8"))
                with src.open("rb") as f:
                    while chunk := f.read(1024 * 1024):
                        out.write(chunk)
                out.write(footer)
            included.append(c["name"])
    tmp.replace(out_path)
    b, ln, sha = file_sha256(out_path)
    return {
        "out": str(out_path),
        "variant": "public_only" if public_only else "full",
        "categories": included,
        "bytes": b,
        "lines": ln,
        "sha256": sha,
        "redactions": redactions,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--calib-dir", type=Path, default=Path.home() / "models" / "dsv41-calib")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rebuild-from-categories", action="store_true")
    ap.add_argument("--include-local", action="store_true", help="include local non-public categories with secret redaction")
    ap.add_argument("--public-only", action="store_true", help="emit only public_source=true categories")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    out_path = args.out or (args.calib_dir / manifest["corpus"]["filename"])
    if args.public_only and args.include_local:
        raise SystemExit("cannot combine --public-only and --include-local")
    if not args.rebuild_from_categories and not args.include_local and not args.public_only:
        raise SystemExit("specify --rebuild-from-categories, --include-local, or --public-only")

    info = assemble_from_categories(
        args.calib_dir,
        manifest,
        out_path,
        public_only=args.public_only,
        redact_local=args.include_local,
    )
    if not args.public_only and not args.include_local:
        exp = manifest["corpus"]
        if (info["bytes"], info["lines"], info["sha256"]) != (exp["bytes"], exp["lines"], exp["sha256"]):
            raise SystemExit(
                f"REBUILD_MISMATCH got=({info['bytes']}, {info['lines']}, {info['sha256']}) "
                f"expected=({exp['bytes']}, {exp['lines']}, {exp['sha256']})"
            )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
