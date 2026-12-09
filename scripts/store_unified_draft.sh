#!/usr/bin/env bash
# Save immutable candidate binaries to the existing draft, not to an old public release.
set -euo pipefail
platform="$1"
dir="$2"
case "$platform" in
  linux) suffix=linux_x86_64 ;;
  windows) suffix=win_amd64 ;;
  *) exit 2 ;;
esac
repo="$GITHUB_REPOSITORY"
release_id=470329009
release="$(gh api "repos/$repo/releases/$release_id")"
jq -e '.draft == true and .tag_name == "2.0.0-dev0"' <<< "$release" >/dev/null
mapfile -t wheels < <(find "$dir" -maxdepth 1 -type f -name "sindre_ext-*.whl")
[[ "${#wheels[@]}" -eq 1 ]]
wheel="${wheels[0]}"
name="$(basename "$wheel")"
[[ "$name" == *cp312-cp312-"$suffix".whl ]]
cd "$dir"
sha256sum "$name" > "SHA256SUMS-$platform.txt"
sha256sum -c "SHA256SUMS-$platform.txt"
for file in "$name" "SHA256SUMS-$platform.txt"; do
  digest="sha256:$(sha256sum "$file" | cut -d' ' -f1)"
  existing="$(gh api "repos/$repo/releases/$release_id/assets" --paginate --jq ".[] | select(.name == \"$file\") | .digest")"
  if [[ -n "$existing" ]]; then
    [[ "$existing" == "$digest" ]] || { echo "Refusing to overwrite different draft asset: $file"; exit 1; }
    echo "Already stored: $file"
    continue
  fi
  encoded="$(jq -rn --arg name "$file" '$name|@uri')"
  result="$(curl --fail-with-body --silent --show-error \
    -H "Authorization: Bearer $GH_TOKEN" -H "Content-Type: application/octet-stream" \
    --data-binary "@$file" "https://uploads.github.com/repos/$repo/releases/$release_id/assets?name=$encoded")"
  jq -e --arg digest "$digest" --arg name "$file" '.state=="uploaded" and .name==$name and .digest==$digest' <<< "$result" >/dev/null
  echo "Stored $file $digest"
done
