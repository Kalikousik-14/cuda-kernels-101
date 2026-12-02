#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

const int blockSizeX = 256;

__global__ void parallelSumNaive(const float* input, float* result, int elementCount) {
    __shared__ float partialSums[blockSizeX];

    int globalIndex = blockIdx.x * blockDim.x + threadIdx.x;
    partialSums[threadIdx.x] = (globalIndex < elementCount) ? input[globalIndex] : 0.0f;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            partialSums[threadIdx.x] += partialSums[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, partialSums[0]);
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

void runParallelSumNaive(int elementCount) {
    size_t byteCount = static_cast<size_t>(elementCount) * sizeof(float);

    float* hostInput = static_cast<float*>(malloc(byteCount));
    fillRandom(hostInput, elementCount);

    float* deviceInput;
    float* deviceResult;
    checkCuda(cudaMalloc(&deviceInput, byteCount), "cudaMalloc deviceInput");
    checkCuda(cudaMalloc(&deviceResult, sizeof(float)), "cudaMalloc deviceResult");
    checkCuda(cudaMemcpy(deviceInput, hostInput, byteCount, cudaMemcpyHostToDevice), "memcpy input");

    int gridSize = (elementCount + blockSizeX - 1) / blockSizeX;

    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "event create start");
    checkCuda(cudaEventCreate(&stop), "event create stop");

    checkCuda(cudaMemset(deviceResult, 0, sizeof(float)), "memset result");
    parallelSumNaive<<<gridSize, blockSizeX>>>(deviceInput, deviceResult, elementCount);
    checkCuda(cudaDeviceSynchronize(), "warm-up sync");

    const int timedRuns = 20;
    checkCuda(cudaEventRecord(start), "event record start");
    for (int run = 0; run < timedRuns; ++run) {
        checkCuda(cudaMemsetAsync(deviceResult, 0, sizeof(float)), "memset result");
        parallelSumNaive<<<gridSize, blockSizeX>>>(deviceInput, deviceResult, elementCount);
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

    printf("elementCount=%d  time=%.4f ms  bandwidth=%.2f GB/s  correct=%s\n",
           elementCount, elapsedMs, bandwidthGbps, correct ? "yes" : "no");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(deviceInput);
    cudaFree(deviceResult);
    free(hostInput);
}

int main() {
    runParallelSumNaive(1 << 20);
    runParallelSumNaive(1 << 24);
    runParallelSumNaive(1 << 26);
    return 0;
}
