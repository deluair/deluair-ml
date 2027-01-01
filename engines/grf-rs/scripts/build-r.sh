#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p target
flags=(-shared -fPIC)
if [[ $(uname -s) == Darwin ]]; then flags=(-bundle -undefined dynamic_lookup); fi
include=$(Rscript --vanilla -e 'cat(R.home("include"))')
clang "${flags[@]}" -I"$include" bindings/bridge.c -o target/bridge.so
