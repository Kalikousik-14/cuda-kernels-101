#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
RESULTS_CSV="$SCRIPT_DIR/results/baseline.csv"
ARCH="sm_86"

BANDWIDTH_PEAK_GBPS=288
COMPUTE_PEAK_GFLOPS=9846

# kernel_dir:source_file:binary_name — add a line per new kernel.
# stdout needs one line per test case, roughly:
#   <label>=<value>  [tile=<N> | pad=<N>]  time=<ms> ms  <metric>=<value> [GB/s]  [correct=yes|no]
# metric has to be "bandwidth" or "GFLOPS" (case matters) — that's how the
# script picks which peak to check against. tile=<N> / pad=<N> are optional,
# only needed for kernels with more than one config (tile size, padding),
# so their rows don't overwrite each other in the CSV.
KERNELS=(
    "01-vector-add:vector_add.cu:vector_add"
    "02-matrix-mul-naive:matrix_mul_naive.cu:matrix_mul_naive"
    "03-matrix-mul-tiled:matrix_mul_tiled.cu:matrix_mul_tiled"
    "04-transpose-naive:transpose_naive.cu:transpose_naive"
    "05-transpose-coalesced:transpose_coalesced.cu:transpose_coalesced"
)

mkdir -p "$SCRIPT_DIR/results"
echo "kernel,size,time_ms,bandwidth_gbps_or_gflops,notes" > "$RESULTS_CSV"

for entry in "${KERNELS[@]}"; do
    IFS=':' read -r kernel_dir source_file binary_name <<< "$entry"
    kernel_path="$REPO_ROOT/kernels/$kernel_dir"

    echo "=== $kernel_dir ==="
    nvcc -arch="$ARCH" -O3 "$kernel_path/$source_file" -o "$kernel_path/$binary_name"

    output=$("$kernel_path/$binary_name")
    echo "$output"

    while IFS= read -r line; do
        [[ -z "$line" ]] && continue

        if [[ "$line" =~ ^[a-zA-Z]+=([0-9]+)[[:space:]]+(pad=([0-9]+)[[:space:]]+)?time=([0-9.]+)[[:space:]]*ms[[:space:]]+bandwidth=([0-9.]+)[[:space:]]*GB/s([[:space:]]+correct=([a-z]+))? ]]; then
            size="${BASH_REMATCH[1]}"
            pad="${BASH_REMATCH[3]}"
            time_ms="${BASH_REMATCH[4]}"
            metric="${BASH_REMATCH[5]}"
            correct="${BASH_REMATCH[7]:-n/a}"
            kernel_label="$binary_name"
            [[ -n "$pad" ]] && kernel_label="${binary_name}_pad${pad}"
            percent=$(awk "BEGIN { printf \"%.1f\", ($metric/$BANDWIDTH_PEAK_GBPS)*100 }")
            echo "$kernel_label,$size,$time_ms,$metric,${percent}% of ${BANDWIDTH_PEAK_GBPS} GB/s peak; correct=$correct" >> "$RESULTS_CSV"

        elif [[ "$line" =~ ^[a-zA-Z]+=([0-9]+)[[:space:]]+(tile=([0-9]+)[[:space:]]+)?time=([0-9.]+)[[:space:]]*ms[[:space:]]+GFLOPS=([0-9.]+)([[:space:]]+correct=([a-z]+))? ]]; then
            size="${BASH_REMATCH[1]}"
            tile="${BASH_REMATCH[3]}"
            time_ms="${BASH_REMATCH[4]}"
            metric="${BASH_REMATCH[5]}"
            correct="${BASH_REMATCH[7]:-n/a}"
            kernel_label="$binary_name"
            [[ -n "$tile" ]] && kernel_label="${binary_name}_tile${tile}"
            percent=$(awk "BEGIN { printf \"%.3f\", ($metric/$COMPUTE_PEAK_GFLOPS)*100 }")
            echo "$kernel_label,${size}x${size},$time_ms,$metric,${percent}% of ${COMPUTE_PEAK_GFLOPS} GFLOPS peak; correct=$correct" >> "$RESULTS_CSV"
        fi
    done <<< "$output"
done

echo
echo "Results written to $RESULTS_CSV"
