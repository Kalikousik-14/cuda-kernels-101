#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

template <int TileSize, int Pad>
__global__ void transposeCoalesced(const float* input, float* output, int width, int height) {
    __shared__ float tile[TileSize][TileSize + Pad];

    int x = blockIdx.x * TileSize + threadIdx.x;
    int y = blockIdx.y * TileSize + threadIdx.y;
    if (x < width && y < height) {
        tile[threadIdx.y][threadIdx.x] = input[y * width + x];
    }

    __syncthreads();

    x = blockIdx.y * TileSize + threadIdx.x;
    y = blockIdx.x * TileSize + threadIdx.y;
    if (x < height && y < width) {
        output[y * height + x] = tile[threadIdx.x][threadIdx.y];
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

bool verifyTranspose(const float* input, const float* output, int width, int height) {
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            if (output[col * height + row] != input[row * width + col]) {
                printf("Mismatch at row=%d col=%d\n", row, col);
                return false;
            }
        }
    }
    return true;
}

template <int TileSize, int Pad>
void runTransposeCoalesced(int matrixSize, bool checkCorrectness) {
    int width = matrixSize;
    int height = matrixSize;
    size_t elementCount = static_cast<size_t>(width) * height;
    size_t byteCount = elementCount * sizeof(float);

    float* hostInput = static_cast<float*>(malloc(byteCount));
    float* hostOutput = static_cast<float*>(malloc(byteCount));

    fillRandom(hostInput, static_cast<int>(elementCount));

    float* deviceInput;
    float* deviceOutput;
    checkCuda(cudaMalloc(&deviceInput, byteCount), "cudaMalloc deviceInput");
    checkCuda(cudaMalloc(&deviceOutput, byteCount), "cudaMalloc deviceOutput");

    checkCuda(cudaMemcpy(deviceInput, hostInput, byteCount, cudaMemcpyHostToDevice), "memcpy input");

    dim3 blockSize(TileSize, TileSize);
    dim3 gridSize((width + TileSize - 1) / TileSize,
                  (height + TileSize - 1) / TileSize);

    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "event create start");
    checkCuda(cudaEventCreate(&stop), "event create stop");

    transposeCoalesced<TileSize, Pad><<<gridSize, blockSize>>>(deviceInput, deviceOutput, width, height);
    checkCuda(cudaDeviceSynchronize(), "warm-up sync");

    const int timedRuns = 20;
    checkCuda(cudaEventRecord(start), "event record start");
    for (int run = 0; run < timedRuns; ++run) {
        transposeCoalesced<TileSize, Pad><<<gridSize, blockSize>>>(deviceInput, deviceOutput, width, height);
    }
    checkCuda(cudaEventRecord(stop), "event record stop");
    checkCuda(cudaEventSynchronize(stop), "event sync stop");

    float elapsedMs = 0.0f;
    checkCuda(cudaEventElapsedTime(&elapsedMs, start, stop), "event elapsed time");
    elapsedMs /= timedRuns;

    checkCuda(cudaMemcpy(hostOutput, deviceOutput, byteCount, cudaMemcpyDeviceToHost), "memcpy result");

    double bytesMoved = 2.0 * static_cast<double>(byteCount);
    double bandwidthGbps = (bytesMoved / 1.0e9) / (elapsedMs / 1000.0);

    if (checkCorrectness) {
        bool correct = verifyTranspose(hostInput, hostOutput, width, height);
        printf("size=%d  pad=%d  time=%.4f ms  bandwidth=%.2f GB/s  correct=%s\n",
               matrixSize, Pad, elapsedMs, bandwidthGbps, correct ? "yes" : "no");
    } else {
        printf("size=%d  pad=%d  time=%.4f ms  bandwidth=%.2f GB/s\n",
               matrixSize, Pad, elapsedMs, bandwidthGbps);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);
    free(hostInput);
    free(hostOutput);
}

int main() {
    runTransposeCoalesced<32, 1>(256, true);
    runTransposeCoalesced<32, 1>(4096, false);
    runTransposeCoalesced<32, 1>(8192, false);

    runTransposeCoalesced<32, 0>(256, true);
    runTransposeCoalesced<32, 0>(4096, false);
    runTransposeCoalesced<32, 0>(8192, false);

    return 0;
}
