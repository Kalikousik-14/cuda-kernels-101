#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

const int binCount = 256;
const int blockSizeX = 256;

__global__ void histogramGlobal(const unsigned char* input, unsigned int* bins, int elementCount) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elementCount; i += stride) {
        atomicAdd(&bins[input[i]], 1u);
    }
}

__global__ void histogramShared(const unsigned char* input, unsigned int* bins, int elementCount) {
    __shared__ unsigned int localBins[binCount];

    for (int b = threadIdx.x; b < binCount; b += blockDim.x) {
        localBins[b] = 0;
    }
    __syncthreads();

    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elementCount; i += stride) {
        atomicAdd(&localBins[input[i]], 1u);
    }
    __syncthreads();

    for (int b = threadIdx.x; b < binCount; b += blockDim.x) {
        if (localBins[b] > 0) {
            atomicAdd(&bins[b], localBins[b]);
        }
    }
}

void checkCuda(cudaError_t status, const char* label) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", label, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

void fillInput(unsigned char* data, int elementCount, bool skewed) {
    for (int i = 0; i < elementCount; ++i) {
        if (skewed) {
            data[i] = (rand() % 10 == 0) ? static_cast<unsigned char>(rand() % binCount) : 42;
        } else {
            data[i] = static_cast<unsigned char>(rand() % binCount);
        }
    }
}

bool verifyHistogram(const unsigned char* input, const unsigned int* bins, int elementCount) {
    unsigned int expected[binCount];
    memset(expected, 0, sizeof(expected));
    for (int i = 0; i < elementCount; ++i) {
        expected[input[i]]++;
    }
    for (int b = 0; b < binCount; ++b) {
        if (expected[b] != bins[b]) {
            printf("Mismatch at bin %d: expected %u, got %u\n", b, expected[b], bins[b]);
            return false;
        }
    }
    return true;
}

void runHistogram(int elementCount, bool useShared, bool skewed) {
    size_t inputBytes = static_cast<size_t>(elementCount);
    size_t binBytes = binCount * sizeof(unsigned int);

    unsigned char* hostInput = static_cast<unsigned char*>(malloc(inputBytes));
    unsigned int* hostBins = static_cast<unsigned int*>(malloc(binBytes));
    fillInput(hostInput, elementCount, skewed);

    unsigned char* deviceInput;
    unsigned int* deviceBins;
    checkCuda(cudaMalloc(&deviceInput, inputBytes), "cudaMalloc deviceInput");
    checkCuda(cudaMalloc(&deviceBins, binBytes), "cudaMalloc deviceBins");
    checkCuda(cudaMemcpy(deviceInput, hostInput, inputBytes, cudaMemcpyHostToDevice), "memcpy input");

    int smCount = 0;
    checkCuda(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, 0), "sm count");
    int gridSize = smCount * 8;

    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "event create start");
    checkCuda(cudaEventCreate(&stop), "event create stop");

    checkCuda(cudaMemset(deviceBins, 0, binBytes), "memset bins");
    if (useShared) {
        histogramShared<<<gridSize, blockSizeX>>>(deviceInput, deviceBins, elementCount);
    } else {
        histogramGlobal<<<gridSize, blockSizeX>>>(deviceInput, deviceBins, elementCount);
    }
    checkCuda(cudaDeviceSynchronize(), "warm-up sync");

    const int timedRuns = 20;
    checkCuda(cudaEventRecord(start), "event record start");
    for (int run = 0; run < timedRuns; ++run) {
        checkCuda(cudaMemsetAsync(deviceBins, 0, binBytes), "memset bins");
        if (useShared) {
            histogramShared<<<gridSize, blockSizeX>>>(deviceInput, deviceBins, elementCount);
        } else {
            histogramGlobal<<<gridSize, blockSizeX>>>(deviceInput, deviceBins, elementCount);
        }
    }
    checkCuda(cudaEventRecord(stop), "event record stop");
    checkCuda(cudaEventSynchronize(stop), "event sync stop");

    float elapsedMs = 0.0f;
    checkCuda(cudaEventElapsedTime(&elapsedMs, start, stop), "event elapsed time");
    elapsedMs /= timedRuns;

    checkCuda(cudaMemcpy(hostBins, deviceBins, binBytes, cudaMemcpyDeviceToHost), "memcpy bins");

    bool correct = verifyHistogram(hostInput, hostBins, elementCount);
    double bandwidthGbps = (static_cast<double>(inputBytes) / 1.0e9) / (elapsedMs / 1000.0);

    printf("elementCount=%d  shared=%d  skewed=%d  time=%.4f ms  bandwidth=%.2f GB/s  correct=%s\n",
           elementCount, useShared ? 1 : 0, skewed ? 1 : 0, elapsedMs, bandwidthGbps, correct ? "yes" : "no");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(deviceInput);
    cudaFree(deviceBins);
    free(hostInput);
    free(hostBins);
}

int main() {
    const int sizes[] = {1 << 24, 1 << 26};
    for (int skewed = 0; skewed <= 1; ++skewed) {
        for (int useShared = 0; useShared <= 1; ++useShared) {
            for (int size : sizes) {
                runHistogram(size, useShared == 1, skewed == 1);
            }
        }
    }
    return 0;
}
