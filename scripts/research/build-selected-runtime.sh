#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    printf 'Usage: %s PINNED_LLAMA_CHECKOUT WORK_DIRECTORY [CMAKE_OPTIONS...]\n' "$0" >&2
    exit 2
fi

checkout=$(realpath "$1")
mkdir -p "$2"
work=$(realpath "$2")
shift 2
repo=$(cd "$(dirname "$0")/../.." && pwd)
revision=59b716523f1ba73be12a9f0f51eb4c072b7fa523
imatrix_patch="$repo/src/MagicQuant/NativeRuntime/imatrix-durable.patch"
selected_patch="$repo/scripts/research/llama-selected-fresh.patch"

# Build outside the supplied checkout. Explicit custom runtime configuration is
# required to use this binary with MagicQuant.
mkdir "$work/source"
git -C "$checkout" archive "$revision" | tar -x -C "$work/source"
(
    cd "$work/source"
    git apply --check "$imatrix_patch" "$selected_patch"
    git apply "$imatrix_patch" "$selected_patch"
)
cmake -S "$work/source" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF "$@"
cmake --build "$work/build" --target llama-perplexity llama-bench llama-cli llama-quantize llama-imatrix
printf '%s\n' "$revision" > "$work/runtime-revision.txt"
sha256sum "$imatrix_patch" "$selected_patch" > "$work/runtime-patches.sha256"
find "$work/build/bin" -maxdepth 1 -type f -print0 | sort -z | xargs -0 sha256sum > "$work/runtime-binaries.sha256"
