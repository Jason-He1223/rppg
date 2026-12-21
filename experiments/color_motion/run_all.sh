#!/usr/bin/env bash
# Rebuild from existing descriptor banks in the owner's private experiment directory.
set -euo pipefail
umask 077
if [ "$#" -ne 2 ]; then
    echo "Usage: bash run_all.sh PROJECT NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
project="$(cd "$1" && pwd -P)"
mkdir "$2"
out="$(cd "$2" && pwd -P)"
cd "$(dirname "$0")"
py="${PYTHON:-python3}"
extra=()
if [ "${COMPARE_ORIGINAL:-0}" = 1 ]; then extra+=(--compare-original); fi
run_one() {
    local name="$1"
    shift
    "$py" -B -u run.py train "$@" --project "$project" --out "$out/$name" "${extra[@]}" 2>&1 | tee "$out/$name.log"
}
run_one fav fav
run_one ff ff --ff-full
run_one clean clean
run_one clean80 clean --uniform
if [ "${CDF_DEVICE:-cuda}" = cuda ]; then
    run_one cdf cdf --gpu
else
    run_one cdf cdf
fi
echo "Completed runs in $out"
