#!/bin/sh
# Deterministically build tools/quality/heldout_corpus_50k.txt from
# repository documentation and C sources/headers.
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "${script_dir}/../.." && pwd)
out="${script_dir}/heldout_corpus_50k.txt"
per_file_cap=16384

export LC_ALL=C

tmp_body=$(mktemp "${TMPDIR:-/tmp}/hix2-heldout-body.XXXXXX")
tmp_list=$(mktemp "${TMPDIR:-/tmp}/hix2-heldout-list.XXXXXX")
trap 'rm -f "$tmp_body" "$tmp_list"' EXIT HUP INT TERM

# Sorted repository docs and C sources/headers, excluding VCS/build/cache
# artifacts and the tools/quality report/corpus directory itself.
(
  cd "$repo_root"
  find . \
    \( -path './.git' -o -path './.zig-cache' -o -path './zig-out' \
       -o -path './tools/quantizer/.zig-cache' \
       -o -path './tools/quantizer/zig-out' \
       -o -path './tools/quality' \
       -o -path './ebpf' \
       -o -path '*/__pycache__' \) -prune -o \
    -type f \( -iname '*.md' -o -iname '*.h' -o -iname '*.hpp' \
               -o -iname '*.c' -o -iname '*.cpp' \) -print
) | LC_ALL=C sort > "$tmp_list"

: > "$tmp_body"
while IFS= read -r file; do
  rel=${file#./}
  printf '===== BEGIN %s =====\n\n' "$rel" >> "$tmp_body"
  awk -v max="$per_file_cap" '
    BEGIN { used = 0; truncated = 0 }
    {
      if (truncated) next
      line_bytes = length($0) + 1
      if (used + line_bytes > max) {
        printf "... [truncated at %d bytes]\n", max
        truncated = 1
        next
      }
      print
      used += line_bytes
    }
  ' "$repo_root/$rel" >> "$tmp_body"
  printf '\n===== END %s =====\n\n' "$rel" >> "$tmp_body"
done < "$tmp_list"

# Drop duplicate blank-line-separated blocks; the first sorted path wins.
awk 'BEGIN { RS = ""; ORS = "\n\n" } !seen[$0]++' "$tmp_body" > "$out"

rm -f "$tmp_body" "$tmp_list"
trap - EXIT HUP INT TERM
wc -c "$out"
