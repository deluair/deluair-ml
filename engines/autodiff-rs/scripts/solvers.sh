#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Supply local rlibs for offline runs, or build the two pinned library revisions.
check_solver() {
    local name=$1 revision=$2 lib=$3
    local source="$PWD/target/$name"
    if [[ -z "$lib" ]]; then
        if [[ ! -d "$source/.git" ]]; then
            git init -q "$source"
        fi
        if [[ "$(git -C "$source" rev-parse --verify HEAD 2>/dev/null || true)" != "$revision" ]]; then
            git -C "$source" fetch --depth 1 "https://github.com/deluair/$name-rs.git" "$revision"
            git -C "$source" checkout --detach "$revision"
        fi
        cargo build --locked --release --manifest-path "$source/Cargo.toml" \
            --target-dir "$source/target" -p "$name-core"
        lib="$source/target/release/lib${name}_core.rlib"
    fi
    rustc -O -C lto=fat --edition 2024 "examples/$name.rs" -o "target/$name-example" \
        --extern autodiff_core=target/release/libautodiff_core.rlib \
        --extern "${name}_core=$lib"
    "target/$name-example"
}
check_solver nlpopt 7280a0568adba08af1c764b6d0c2d72257942abe "${NLPOPT_RLIB:-}"
check_solver odesde 75293d0542b1159e562875793ccfce669bad83f7 "${ODESDE_RLIB:-}"
