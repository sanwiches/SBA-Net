#!/usr/bin/env bash
# Run only on the laboratory Linux server after reviewing the reported state.
set -euo pipefail
export GIT_OPTIONAL_LOCKS=0 GIT_TERMINAL_PROMPT=0
expected="${1:?Supply the complete published experiment commit SHA}"
[[ "$expected" =~ ^[0-9a-f]{40}$ ]] || { printf '%s\n' 'STOP: invalid experiment SHA' >&2; exit 1; }
base=/home/data2/XintongHu/SBA-Net
dest=/home/data2/XintongHu/SBA-Net-NAMLab-CAM
baseline=ef0a10717683a2781c04c575b3ef1fd894b10829
observed=647c1fbdfb0459cde758c45e8429a10aef0728f1
branch=experiment/namlab-pseudolabel-20261204
remote=git@github-sbanet:sanwiches/SBA-Net.git
[[ "$(readlink -f "$base")" == "$base" ]]
[[ "$(git -C "$base" rev-parse --show-toplevel)" == "$base" ]]
[[ "$(git -C "$base" rev-parse HEAD)" == "$observed" ]]
[[ "$(git -C "$base" rev-parse refs/heads/repro/s-eor-paper-corrected-baseline-20261203)" == "$baseline" ]]
if [[ -e "$dest" || -L "$dest" ]]; then
    printf '%s\n' 'STOP: destination exists; inspect it without overwriting' >&2
    exit 1
fi
if git -C "$(dirname "$base")" rev-parse --show-toplevel >/dev/null 2>&1; then
    printf '%s\n' 'STOP: parent belongs to another repository' >&2
    exit 1
fi
before="$(git -C "$base" status --porcelain=v1 -z --untracked-files=all | sha256sum)"
git clone --filter=blob:none --single-branch --branch "$branch" -- "$remote" "$dest"
[[ "$(git -C "$dest" rev-parse HEAD)" == "$expected" ]]
git -C "$dest" merge-base --is-ancestor "$baseline" HEAD
git -C "$dest" diff --exit-code "$baseline" HEAD -- core model config/config.py config/S-EOR.yaml
[[ "$(git -C "$base" rev-parse HEAD)" == "$observed" ]]
[[ "$(git -C "$base" status --porcelain=v1 -z --untracked-files=all | sha256sum)" == "$before" ]]
mkdir "$dest/results"
report="$dest/results/server_preflight_20261204.json"
(
    set -o noclobber
    python3 -B -X utf8 "$dest/tools/namlab/audit_server.py" "$base" --hash-artifacts > "$report"
)
printf 'SERVER_CHECKOUT_VERIFIED: %s\nREPORT: %s\n' "$dest" "$report"
cat "$report"
