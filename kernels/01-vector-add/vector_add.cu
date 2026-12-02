#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

__global__ void vectorAdd(const float* inputA, const float* inputB, float* result, int elementCount) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elementCount) {
        result[i] = inputA[i] + inputB[i];
    }
}

void checkCuda(cudaError_t status, const char* label) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", label, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

void runVectorAdd(int elementCount) {
    size_t byteCount = static_cast<size_t>(elementCount) * sizeof(float);

    float* hostInputA = static_cast<float*>(malloc(byteCount));
    float* hostInputB = static_cast<float*>(malloc(byteCount));
    float* hostResult = static_cast<float*>(malloc(byteCount));

    for (int i = 0; i < elementCount; ++i) {
        hostInputA[i] = static_cast<float>(i % 1000) * 0.001f;
        hostInputB[i] = static_cast<float>((i * 7) % 1000) * 0.001f;
    }

    float* deviceInputA;
    float* deviceInputB;
    float* deviceResult;
    checkCuda(cudaMalloc(&deviceInputA, byteCount), "cudaMalloc deviceInputA");
    checkCuda(cudaMalloc(&deviceInputB, byteCount), "cudaMalloc deviceInputB");
    checkCuda(cudaMalloc(&deviceResult, byteCount), "cudaMalloc deviceResult");

    checkCuda(cudaMemcpy(deviceInputA, hostInputA, byteCount, cudaMemcpyHostToDevice), "memcpy A");
    checkCuda(cudaMemcpy(deviceInputB, hostInputB, byteCount, cudaMemcpyHostToDevice), "memcpy B");

    int blockSize = 256;
    int gridSize = (elementCount + blockSize - 1) / blockSize;

    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "event create start");
    checkCuda(cudaEventCreate(&stop), "event create stop");

    vectorAdd<<<gridSize, blockSize>>>(deviceInputA, deviceInputB, deviceResult, elementCount);
    checkCuda(cudaDeviceSynchronize(), "warm-up sync");

    const int timedRuns = 20;
    checkCuda(cudaEventRecord(start), "event record start");
    for (int run = 0; run < timedRuns; ++run) {
        vectorAdd<<<gridSize, blockSize>>>(deviceInputA, deviceInputB, deviceResult, elementCount);
    }
    checkCuda(cudaEventRecord(stop), "event record stop");
    checkCuda(cudaEventSynchronize(stop), "event sync stop");

    float elapsedMs = 0.0f;
    checkCuda(cudaEventElapsedTime(&elapsedMs, start, stop), "event elapsed time");
    elapsedMs /= timedRuns;

    checkCuda(cudaMemcpy(hostResult, deviceResult, byteCount, cudaMemcpyDeviceToHost), "memcpy result");

    bool correct = true;
    for (int i = 0; i < elementCount; ++i) {
        float expected = hostInputA[i] + hostInputB[i];
        if (fabsf(hostResult[i] - expected) > 1e-5f) {
            correct = false;
            break;
        }
    }

    double bytesMoved = 3.0 * static_cast<double>(byteCount);
    double bandwidthGbps = (bytesMoved / 1.0e9) / (elapsedMs / 1000.0);

    printf("elementCount=%d  time=%.4f ms  bandwidth=%.2f GB/s  correct=%s\n",
           elementCount, elapsedMs, bandwidthGbps, correct ? "yes" : "no");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(deviceInputA);
    cudaFree(deviceInputB);
    cudaFree(deviceResult);
    free(hostInputA);
    free(hostInputB);
    free(hostResult);
}

int main() {
    int sizesToTest[] = {1000000, 10000000, 100000000};
    for (int elementCount : sizesToTest) {
        runVectorAdd(elementCount);
    }
    return 0;
}
