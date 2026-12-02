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
#   <label>=<value>  [<tag>=<N> ...]  time=<ms> ms  <metric>=<value> [GB/s]  [correct=yes|no]
# metric has to be "bandwidth" or "GFLOPS" (case matters) — that's how the
# script picks which peak to check against. <tag>=<N> pairs (tile=16, pad=1,
# streams=4, ...) are optional and get appended to the kernel name in the CSV
# (matrix_mul_tiled_tile16), so different configs don't overwrite each other.
KERNELS=(
    "01-vector-add:vector_add.cu:vector_add"
    "02-matrix-mul-naive:matrix_mul_naive.cu:matrix_mul_naive"
    "03-matrix-mul-tiled:matrix_mul_tiled.cu:matrix_mul_tiled"
    "04-transpose-naive:transpose_naive.cu:transpose_naive"
    "05-transpose-coalesced:transpose_coalesced.cu:transpose_coalesced"
    "06-parallel-sum-naive:parallel_sum_naive.cu:parallel_sum_naive"
    "07-parallel-sum-warp:parallel_sum_warp.cu:parallel_sum_warp"
    "08-histogram-atomic:histogram_atomic.cu:histogram_atomic"
    "09-softmax-1d:softmax_1d.cu:softmax_1d"
    "10-streamed-pipeline:streamed_pipeline.cu:streamed_pipeline"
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

        if [[ "$line" =~ ^[a-zA-Z]+=([0-9]+)[[:space:]]+(([a-zA-Z]+=[0-9]+[[:space:]]+)*)time=([0-9.]+)[[:space:]]*ms[[:space:]]+(bandwidth|GFLOPS)=([0-9.]+)[[:space:]]*(GB/s)?([[:space:]]+correct=([a-z]+))? ]]; then
            size="${BASH_REMATCH[1]}"
            tags="${BASH_REMATCH[2]}"
            time_ms="${BASH_REMATCH[4]}"
            metric_kind="${BASH_REMATCH[5]}"
            metric="${BASH_REMATCH[6]}"
            correct="${BASH_REMATCH[9]:-n/a}"

            kernel_label="$binary_name"
            for tag in $tags; do
                kernel_label="${kernel_label}_${tag%%=*}${tag#*=}"
            done

            if [[ "$metric_kind" == "bandwidth" ]]; then
                percent=$(awk "BEGIN { printf \"%.1f\", ($metric/$BANDWIDTH_PEAK_GBPS)*100 }")
                echo "$kernel_label,$size,$time_ms,$metric,${percent}% of ${BANDWIDTH_PEAK_GBPS} GB/s peak; correct=$correct" >> "$RESULTS_CSV"
            else
                percent=$(awk "BEGIN { printf \"%.3f\", ($metric/$COMPUTE_PEAK_GFLOPS)*100 }")
                echo "$kernel_label,${size}x${size},$time_ms,$metric,${percent}% of ${COMPUTE_PEAK_GFLOPS} GFLOPS peak; correct=$correct" >> "$RESULTS_CSV"
            fi
        fi
    done <<< "$output"
done

echo
echo "Results written to $RESULTS_CSV"
