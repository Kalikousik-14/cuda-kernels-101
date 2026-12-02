#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

const int blockSizeX = 256;
const int warpSize32 = 32;

__device__ float warpReduceSum(float value) {
    for (int offset = warpSize32 / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

template <int ElementsPerThread>
__global__ void parallelSumWarp(const float* input, float* result, int elementCount) {
    __shared__ float warpSums[blockSizeX / warpSize32];

    int blockStart = blockIdx.x * blockDim.x * ElementsPerThread;
    float sum = 0.0f;
    for (int i = 0; i < ElementsPerThread; ++i) {
        int globalIndex = blockStart + i * blockDim.x + threadIdx.x;
        if (globalIndex < elementCount) {
            sum += input[globalIndex];
        }
    }

    int lane = threadIdx.x % warpSize32;
    int warpId = threadIdx.x / warpSize32;

    sum = warpReduceSum(sum);
    if (lane == 0) {
        warpSums[warpId] = sum;
    }
    __syncthreads();

    if (warpId == 0) {
        sum = (lane < blockDim.x / warpSize32) ? warpSums[lane] : 0.0f;
        sum = warpReduceSum(sum);
        if (lane == 0) {
            atomicAdd(result, sum);
        }
    }
}

void checkCuda(cudaError_t status, const char* label) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", label, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

void fillRandom(float* data, int elementCount) {
    for (int i = 0; i < elementCount; ++i) {
        data[i] = static_cast<float>(rand() % 1000) * 0.001f;
    }
}

double cpuSum(const float* data, int elementCount) {
    double sum = 0.0;
    for (int i = 0; i < elementCount; ++i) {
        sum += data[i];
    }
    return sum;
}

template <int ElementsPerThread>
void runParallelSumWarp(int elementCount) {
    size_t byteCount = static_cast<size_t>(elementCount) * sizeof(float);

    float* hostInput = static_cast<float*>(malloc(byteCount));
    fillRandom(hostInput, elementCount);

    float* deviceInput;
    float* deviceResult;
    checkCuda(cudaMalloc(&deviceInput, byteCount), "cudaMalloc deviceInput");
    checkCuda(cudaMalloc(&deviceResult, sizeof(float)), "cudaMalloc deviceResult");
    checkCuda(cudaMemcpy(deviceInput, hostInput, byteCount, cudaMemcpyHostToDevice), "memcpy input");

    int elementsPerBlock = blockSizeX * ElementsPerThread;
    int gridSize = (elementCount + elementsPerBlock - 1) / elementsPerBlock;

    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "event create start");
    checkCuda(cudaEventCreate(&stop), "event create stop");

    checkCuda(cudaMemset(deviceResult, 0, sizeof(float)), "memset result");
    parallelSumWarp<ElementsPerThread><<<gridSize, blockSizeX>>>(deviceInput, deviceResult, elementCount);
    checkCuda(cudaDeviceSynchronize(), "warm-up sync");

    const int timedRuns = 20;
    checkCuda(cudaEventRecord(start), "event record start");
    for (int run = 0; run < timedRuns; ++run) {
        checkCuda(cudaMemsetAsync(deviceResult, 0, sizeof(float)), "memset result");
        parallelSumWarp<ElementsPerThread><<<gridSize, blockSizeX>>>(deviceInput, deviceResult, elementCount);
    }
    checkCuda(cudaEventRecord(stop), "event record stop");
    checkCuda(cudaEventSynchronize(stop), "event sync stop");

    float elapsedMs = 0.0f;
    checkCuda(cudaEventElapsedTime(&elapsedMs, start, stop), "event elapsed time");
    elapsedMs /= timedRuns;

    float gpuResult = 0.0f;
    checkCuda(cudaMemcpy(&gpuResult, deviceResult, sizeof(float), cudaMemcpyDeviceToHost), "memcpy result");

    double expected = cpuSum(hostInput, elementCount);
    bool correct = fabs(gpuResult - expected) <= 1e-4 * fabs(expected);
    double bandwidthGbps = (static_cast<double>(byteCount) / 1.0e9) / (elapsedMs / 1000.0);

    printf("elementCount=%d  elems=%d  time=%.4f ms  bandwidth=%.2f GB/s  correct=%s\n",
           elementCount, ElementsPerThread, elapsedMs, bandwidthGbps, correct ? "yes" : "no");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(deviceInput);
    cudaFree(deviceResult);
    free(hostInput);
}

int main() {
    runParallelSumWarp<1>(1 << 20);
    runParallelSumWarp<1>(1 << 24);
    runParallelSumWarp<1>(1 << 26);

    runParallelSumWarp<8>(1 << 20);
    runParallelSumWarp<8>(1 << 24);
    runParallelSumWarp<8>(1 << 26);
    return 0;
}
