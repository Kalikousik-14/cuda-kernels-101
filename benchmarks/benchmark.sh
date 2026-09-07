#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
RESULTS_CSV="$SCRIPT_DIR/results/baseline.csv"
ARCH="sm_86"

BANDWIDTH_PEAK_GBPS=288
COMPUTE_PEAK_GFLOPS=9846

# Each entry: kernel_dir:source_file:binary_name
# To add a new kernel, add a line here. The kernel's stdout must print one
# line per test case in the form:
#   <sizeLabel>=<value>  time=<ms> ms  <metricName>=<value> [GB/s]  [correct=yes|no]
# where metricName is "bandwidth" or "GFLOPS" (case-sensitive) so this script
# knows which theoretical peak to compare against.
KERNELS=(
    "01-vector-add:vector_add.cu:vector_add"
    "02-matrix-mul-naive:matrix_mul_naive.cu:matrix_mul_naive"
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

        if [[ "$line" =~ ^[a-zA-Z]+=([0-9]+)[[:space:]]+time=([0-9.]+)[[:space:]]*ms[[:space:]]+bandwidth=([0-9.]+)[[:space:]]*GB/s([[:space:]]+correct=([a-z]+))? ]]; then
            size="${BASH_REMATCH[1]}"
            time_ms="${BASH_REMATCH[2]}"
            metric="${BASH_REMATCH[3]}"
            correct="${BASH_REMATCH[5]:-n/a}"
            percent=$(awk "BEGIN { printf \"%.1f\", ($metric/$BANDWIDTH_PEAK_GBPS)*100 }")
            echo "$binary_name,$size,$time_ms,$metric,${percent}% of ${BANDWIDTH_PEAK_GBPS} GB/s peak; correct=$correct" >> "$RESULTS_CSV"

        elif [[ "$line" =~ ^[a-zA-Z]+=([0-9]+)[[:space:]]+time=([0-9.]+)[[:space:]]*ms[[:space:]]+GFLOPS=([0-9.]+)([[:space:]]+correct=([a-z]+))? ]]; then
            size="${BASH_REMATCH[1]}"
            time_ms="${BASH_REMATCH[2]}"
            metric="${BASH_REMATCH[3]}"
            correct="${BASH_REMATCH[5]:-n/a}"
            percent=$(awk "BEGIN { printf \"%.3f\", ($metric/$COMPUTE_PEAK_GFLOPS)*100 }")
            echo "$binary_name,${size}x${size},$time_ms,$metric,${percent}% of ${COMPUTE_PEAK_GFLOPS} GFLOPS peak; correct=$correct" >> "$RESULTS_CSV"
        fi
    done <<< "$output"
done

echo
echo "Results written to $RESULTS_CSV"
