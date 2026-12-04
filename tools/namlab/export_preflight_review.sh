#!/usr/bin/env bash
# Package only review metadata and panels; all target caches remain on the server.
set -eu
run=${1:?Usage: bash export_preflight_review.sh /absolute/path/to/preflight_run}
for name in status.json summary.json config.json per_image.json git_states.json visuals/index.json; do
  if [ ! -f "$run/$name" ]; then
    echo "Missing review file: $run/$name" >&2
    exit 1
  fi
done
review_zip=$(mktemp /tmp/sbanet_namlab_review_XXXXXX.zip)
python3 -m zipfile -c "$review_zip" \
  "$run/status.json" "$run/summary.json" "$run/config.json" \
  "$run/per_image.json" "$run/git_states.json" "$run/visuals"
printf 'REVIEW_PACKAGE: %s\n' "$review_zip"
sha256sum "$review_zip"
