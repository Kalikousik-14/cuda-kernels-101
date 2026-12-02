#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cfloat>
#include <cuda_runtime.h>

const int blockSizeX = 256;
const int warpSize32 = 32;

__device__ float warpReduceMax(float value) {
    for (int offset = warpSize32 / 2; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    }
    return value;
}

__device__ float warpReduceSum(float value) {
    for (int offset = warpSize32 / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__device__ void warpReduceOnline(float& maxValue, float& sumValue) {
    for (int offset = warpSize32 / 2; offset > 0; offset /= 2) {
        float otherMax = __shfl_down_sync(0xffffffff, maxValue, offset);
        float otherSum = __shfl_down_sync(0xffffffff, sumValue, offset);
        float newMax = fmaxf(maxValue, otherMax);
        sumValue = sumValue * expf(maxValue - newMax) + otherSum * expf(otherMax - newMax);
        maxValue = newMax;
    }
}

__device__ float blockReduceMax(float value, float* scratch) {
    int lane = threadIdx.x % warpSize32;
    int warpId = threadIdx.x / warpSize32;

    value = warpReduceMax(value);
    if (lane == 0) {
        scratch[warpId] = value;
    }
    __syncthreads();

    if (warpId == 0) {
        value = (lane < blockDim.x / warpSize32) ? scratch[lane] : -FLT_MAX;
        value = warpReduceMax(value);
        if (lane == 0) {
            scratch[0] = value;
        }
    }
    __syncthreads();
    float result = scratch[0];
    __syncthreads();
    return result;
}

__device__ float blockReduceSum(float value, float* scratch) {
    int lane = threadIdx.x % warpSize32;
    int warpId = threadIdx.x / warpSize32;

    value = warpReduceSum(value);
    if (lane == 0) {
        scratch[warpId] = value;
    }
    __syncthreads();

    if (warpId == 0) {
        value = (lane < blockDim.x / warpSize32) ? scratch[lane] : 0.0f;
        value = warpReduceSum(value);
        if (lane == 0) {
            scratch[0] = value;
        }
    }
    __syncthreads();
    float result = scratch[0];
    __syncthreads();
    return result;
}

__global__ void softmaxThreePass(const float* input, float* output, int cols) {
    __shared__ float scratch[blockSizeX / warpSize32];
    const float* rowIn = input + static_cast<size_t>(blockIdx.x) * cols;
    float* rowOut = output + static_cast<size_t>(blockIdx.x) * cols;

    float localMax = -FLT_MAX;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        localMax = fmaxf(localMax, rowIn[c]);
    }
    float rowMax = blockReduceMax(localMax, scratch);

    float localSum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        localSum += expf(rowIn[c] - rowMax);
    }
    float rowSum = blockReduceSum(localSum, scratch);

    float inverseSum = 1.0f / rowSum;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        rowOut[c] = expf(rowIn[c] - rowMax) * inverseSum;
    }
}

__global__ void softmaxOnline(const float* input, float* output, int cols) {
    __shared__ float scratchMax[blockSizeX / warpSize32];
    __shared__ float scratchSum[blockSizeX / warpSize32];
    const float* rowIn = input + static_cast<size_t>(blockIdx.x) * cols;
    float* rowOut = output + static_cast<size_t>(blockIdx.x) * cols;

    float localMax = -FLT_MAX;
    float localSum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float value = rowIn[c];
        float newMax = fmaxf(localMax, value);
        localSum = localSum * expf(localMax - newMax) + expf(value - newMax);
        localMax = newMax;
    }

    int lane = threadIdx.x % warpSize32;
    int warpId = threadIdx.x / warpSize32;

    warpReduceOnline(localMax, localSum);
    if (lane == 0) {
        scratchMax[warpId] = localMax;
        scratchSum[warpId] = localSum;
    }
    __syncthreads();

    if (warpId == 0) {
        bool active = lane < blockDim.x / warpSize32;
        localMax = active ? scratchMax[lane] : -FLT_MAX;
        localSum = active ? scratchSum[lane] : 0.0f;
        warpReduceOnline(localMax, localSum);
        if (lane == 0) {
            scratchMax[0] = localMax;
            scratchSum[0] = localSum;
        }
    }
    __syncthreads();

    float rowMax = scratchMax[0];
    float inverseSum = 1.0f / scratchSum[0];
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        rowOut[c] = expf(rowIn[c] - rowMax) * inverseSum;
    }
}

void checkCuda(cudaError_t status, const char* label) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", label, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

void fillRandom(float* data, size_t elementCount) {
    for (size_t i = 0; i < elementCount; ++i) {
        data[i] = static_cast<float>(rand() % 20000) * 0.01f;
    }
}

bool verifySoftmax(const float* input, const float* output, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* rowIn = input + static_cast<size_t>(r) * cols;
        const float* rowOut = output + static_cast<size_t>(r) * cols;

        double rowMax = rowIn[0];
        for (int c = 1; c < cols; ++c) {
            rowMax = fmax(rowMax, static_cast<double>(rowIn[c]));
        }
        double rowSum = 0.0;
        for (int c = 0; c < cols; ++c) {
            rowSum += exp(rowIn[c] - rowMax);
        }
        double outputSum = 0.0;
        for (int c = 0; c < cols; ++c) {
            double expected = exp(rowIn[c] - rowMax) / rowSum;
            if (!std::isfinite(rowOut[c]) || fabs(rowOut[c] - expected) > 1e-5 + 1e-3 * expected) {
                printf("Mismatch at row=%d col=%d: expected %g, got %g\n", r, c, expected, rowOut[c]);
                return false;
            }
            outputSum += rowOut[c];
        }
        if (fabs(outputSum - 1.0) > 1e-3) {
            printf("Row %d sums to %f, not 1\n", r, outputSum);
            return false;
        }
    }
    return true;
}

void runSoftmax(int rows, int cols, bool useOnline) {
    size_t elementCount = static_cast<size_t>(rows) * cols;
    size_t byteCount = elementCount * sizeof(float);

    float* hostInput = static_cast<float*>(malloc(byteCount));
    float* hostOutput = static_cast<float*>(malloc(byteCount));
    fillRandom(hostInput, elementCount);

    float* deviceInput;
    float* deviceOutput;
    checkCuda(cudaMalloc(&deviceInput, byteCount), "cudaMalloc deviceInput");
    checkCuda(cudaMalloc(&deviceOutput, byteCount), "cudaMalloc deviceOutput");
    checkCuda(cudaMemcpy(deviceInput, hostInput, byteCount, cudaMemcpyHostToDevice), "memcpy input");

    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "event create start");
    checkCuda(cudaEventCreate(&stop), "event create stop");

    if (useOnline) {
        softmaxOnline<<<rows, blockSizeX>>>(deviceInput, deviceOutput, cols);
    } else {
        softmaxThreePass<<<rows, blockSizeX>>>(deviceInput, deviceOutput, cols);
    }
    checkCuda(cudaDeviceSynchronize(), "warm-up sync");

    const int timedRuns = 20;
    checkCuda(cudaEventRecord(start), "event record start");
    for (int run = 0; run < timedRuns; ++run) {
        if (useOnline) {
            softmaxOnline<<<rows, blockSizeX>>>(deviceInput, deviceOutput, cols);
        } else {
            softmaxThreePass<<<rows, blockSizeX>>>(deviceInput, deviceOutput, cols);
        }
    }
    checkCuda(cudaEventRecord(stop), "event record stop");
    checkCuda(cudaEventSynchronize(stop), "event sync stop");

    float elapsedMs = 0.0f;
    checkCuda(cudaEventElapsedTime(&elapsedMs, start, stop), "event elapsed time");
    elapsedMs /= timedRuns;

    checkCuda(cudaMemcpy(hostOutput, deviceOutput, byteCount, cudaMemcpyDeviceToHost), "memcpy output");

    bool correct = verifySoftmax(hostInput, hostOutput, rows, cols);
    double bytesMoved = 2.0 * static_cast<double>(byteCount);
    double bandwidthGbps = (bytesMoved / 1.0e9) / (elapsedMs / 1000.0);

    printf("rows=%d  cols=%d  online=%d  time=%.4f ms  bandwidth=%.2f GB/s  correct=%s\n",
           rows, cols, useOnline ? 1 : 0, elapsedMs, bandwidthGbps, correct ? "yes" : "no");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);
    free(hostInput);
    free(hostOutput);
}

int main() {
    runSoftmax(4096, 1024, false);
    runSoftmax(1024, 32768, false);
    runSoftmax(4096, 1024, true);
    runSoftmax(1024, 32768, true);
    return 0;
}
