## Summary

<!-- 2-3 sentences: what changed and why. No hype, no filler, no prose walls. -->

## Schematic (optional)

<!-- Compact <= 78-col Unicode/ASCII box-drawing diagram in a ```text block for
     codec, pipeline, or QAD-flow changes. -->

```text
```

## Changes

- `path/to/file`: short factual summary of change

## Verification

<!-- Facts only — never invent numbers. Mark skipped/unrun checks explicitly. -->

- [ ] Reuses shared primitives / deduplicated (no copy-paste across models, arches, or hix2↔hi2)
- [ ] Same-PR doc sync done (QAD/recipe -> `docs/architecture.md` + `docs/qad.md`; docs cross-linked instead of duplicated)
- [ ] `zig build test --summary all` in `zig/tools/quantizer` passed (or note docs-only / skipped)
- [ ] Layer-wise real-text QAD `--report` JSON included (`--final-kl` NOT used; no synthetic calib text) — if checkpoint/recipe touched
- [ ] Full-vocab KL/PPL vs `BF16` + downstream `hix2` `64K–262K` needle check — if checkpoint/codec touched
- [ ] HF publish excludes `qad.json` / `qad_plan.json` — if publishing weights
- [ ] Preserves `Author:` / `Co-authored-by:` trailers and links/closes issue

<details>
<summary>Raw logs / receipts</summary>

```text
```

</details>
