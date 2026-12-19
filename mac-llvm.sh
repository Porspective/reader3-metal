#!/bin/bash
# Run one command with a consistent Homebrew LLVM toolchain. No global changes.
# See the original build report and discussion at ScrollPrize/villa#2728.
set -eu
if [[ $(uname -s) != Darwin || $# -eq 0 ]]; then
    echo "Usage on macOS: bash mac-llvm.sh COMMAND [ARGS...]" >&2
    exit 2
fi
export HOMEBREW_PREFIX="$(brew --prefix)"
L="$(brew --prefix llvm)/bin"
for tool in clang clang++ llvm-ar llvm-ranlib llvm-nm; do
    if [[ ! -x "$L/$tool" ]]; then echo "Missing $L/$tool" >&2; exit 1; fi
done
export PATH="$L:$PATH" CC="$L/clang" CXX="$L/clang++"
export SDKROOT="$(xcrun --show-sdk-path)"
export CMAKE_ARGS="${CMAKE_ARGS:-} -DCMAKE_AR=$L/llvm-ar -DCMAKE_RANLIB=$L/llvm-ranlib -DCMAKE_C_COMPILER_AR=$L/llvm-ar -DCMAKE_C_COMPILER_RANLIB=$L/llvm-ranlib -DCMAKE_CXX_COMPILER_AR=$L/llvm-ar -DCMAKE_CXX_COMPILER_RANLIB=$L/llvm-ranlib -DCMAKE_NM=$L/llvm-nm"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
exec "$@"
