#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

const int blockSizeX = 256;
__global__ void polynomialKernel(const float* input, float* output, int elementCount, int polyIterations) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elementCount) {
        float x = input[i];
        float y = 0.0f;
        for (int k = 0; k < polyIterations; ++k) {
            y = y * x + 0.5f;
        }
        output[i] = y;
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
        data[i] = static_cast<float>(rand() % 1000) * 0.0009f;
    }
}

bool verifyOutput(const float* input, const float* output, int elementCount, int polyIterations) {
    for (int i = 0; i < elementCount; i += 101) {
        float y = 0.0f;
        for (int k = 0; k < polyIterations; ++k) {
            y = y * input[i] + 0.5f;
        }
        if (fabsf(y - output[i]) > 1e-4f * fmaxf(1.0f, fabsf(y))) {
            printf("Mismatch at %d: expected %f, got %f\n", i, y, output[i]);
            return false;
        }
    }
    return true;
}

void runPipeline(const float* hostInput, float* hostOutput, float* deviceInput, float* deviceOutput,
                 int elementCount, int polyIterations, cudaStream_t* streams, int streamCount) {
    int chunkSize = (elementCount + streamCount - 1) / streamCount;
    for (int s = 0; s < streamCount; ++s) {
        int offset = s * chunkSize;
        int count = (offset + chunkSize <= elementCount) ? chunkSize : elementCount - offset;
        if (count <= 0) {
            break;
        }
        size_t bytes = static_cast<size_t>(count) * sizeof(float);
        int gridSize = (count + blockSizeX - 1) / blockSizeX;

        checkCuda(cudaMemcpyAsync(deviceInput + offset, hostInput + offset, bytes,
                                  cudaMemcpyHostToDevice, streams[s]), "memcpy H2D");
        polynomialKernel<<<gridSize, blockSizeX, 0, streams[s]>>>(deviceInput + offset, deviceOutput + offset, count, polyIterations);
        checkCuda(cudaMemcpyAsync(hostOutput + offset, deviceOutput + offset, bytes,
                                  cudaMemcpyDeviceToHost, streams[s]), "memcpy D2H");
    }
}

void runStreamedPipeline(int elementCount, int polyIterations, int streamCount) {
    size_t byteCount = static_cast<size_t>(elementCount) * sizeof(float);

    float* hostInput;
    float* hostOutput;
    checkCuda(cudaMallocHost(&hostInput, byteCount), "cudaMallocHost input");
    checkCuda(cudaMallocHost(&hostOutput, byteCount), "cudaMallocHost output");
    fillRandom(hostInput, elementCount);

    float* deviceInput;
    float* deviceOutput;
    checkCuda(cudaMalloc(&deviceInput, byteCount), "cudaMalloc deviceInput");
    checkCuda(cudaMalloc(&deviceOutput, byteCount), "cudaMalloc deviceOutput");

    cudaStream_t* streams = static_cast<cudaStream_t*>(malloc(streamCount * sizeof(cudaStream_t)));
    for (int s = 0; s < streamCount; ++s) {
        checkCuda(cudaStreamCreate(&streams[s]), "stream create");
    }

    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "event create start");
    checkCuda(cudaEventCreate(&stop), "event create stop");

    runPipeline(hostInput, hostOutput, deviceInput, deviceOutput, elementCount, polyIterations, streams, streamCount);
    checkCuda(cudaDeviceSynchronize(), "warm-up sync");

    const int timedRuns = 5;
    checkCuda(cudaEventRecord(start), "event record start");
    for (int run = 0; run < timedRuns; ++run) {
        runPipeline(hostInput, hostOutput, deviceInput, deviceOutput, elementCount, polyIterations, streams, streamCount);
        checkCuda(cudaDeviceSynchronize(), "run sync");
    }
    checkCuda(cudaEventRecord(stop), "event record stop");
    checkCuda(cudaEventSynchronize(stop), "event sync stop");

    float elapsedMs = 0.0f;
    checkCuda(cudaEventElapsedTime(&elapsedMs, start, stop), "event elapsed time");
    elapsedMs /= timedRuns;

    bool correct = verifyOutput(hostInput, hostOutput, elementCount, polyIterations);
    double bytesMoved = 2.0 * static_cast<double>(byteCount);
    double bandwidthGbps = (bytesMoved / 1.0e9) / (elapsedMs / 1000.0);

    printf("size=%d  iters=%d  streams=%d  time=%.4f ms  bandwidth=%.2f GB/s  correct=%s\n",
           elementCount, polyIterations, streamCount, elapsedMs, bandwidthGbps, correct ? "yes" : "no");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    for (int s = 0; s < streamCount; ++s) {
        cudaStreamDestroy(streams[s]);
    }
    free(streams);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);
    cudaFreeHost(hostInput);
    cudaFreeHost(hostOutput);
}

int main() {
    cudaDeviceProp prop;
    checkCuda(cudaGetDeviceProperties(&prop, 0), "device properties");
    printf("device: %s  asyncEngineCount: %d\n", prop.name, prop.asyncEngineCount);

    const int elementCount = 1 << 25;
    const int iterationCounts[] = {64, 4096};
    const int streamCounts[] = {1, 2, 4, 8};
    for (int polyIterations : iterationCounts) {
        for (int streamCount : streamCounts) {
            runStreamedPipeline(elementCount, polyIterations, streamCount);
        }
    }
    return 0;
}
