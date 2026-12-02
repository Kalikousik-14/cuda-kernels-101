#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

template <int TileSize>
__global__ void matrixMulTiled(const float* matrixA, const float* matrixB, float* matrixResult, int matrixSize) {
    __shared__ float tileA[TileSize][TileSize];
    __shared__ float tileB[TileSize][TileSize];

    int row = blockIdx.y * TileSize + threadIdx.y;
    int col = blockIdx.x * TileSize + threadIdx.x;

    float sum = 0.0f;
    int tileCount = (matrixSize + TileSize - 1) / TileSize;

    for (int t = 0; t < tileCount; ++t) {
        int tiledCol = t * TileSize + threadIdx.x;
        int tiledRow = t * TileSize + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] = (row < matrixSize && tiledCol < matrixSize)
            ? matrixA[row * matrixSize + tiledCol] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] = (tiledRow < matrixSize && col < matrixSize)
            ? matrixB[tiledRow * matrixSize + col] : 0.0f;

        __syncthreads();

        for (int k = 0; k < TileSize; ++k) {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < matrixSize && col < matrixSize) {
        matrixResult[row * matrixSize + col] = sum;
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
        data[i] = static_cast<float>(rand() % 100) * 0.01f;
    }
}

bool verifyAgainstCpu(const float* matrixA, const float* matrixB, const float* matrixResult, int matrixSize) {
    for (int row = 0; row < matrixSize; ++row) {
        for (int col = 0; col < matrixSize; ++col) {
            float expected = 0.0f;
            for (int k = 0; k < matrixSize; ++k) {
                expected += matrixA[row * matrixSize + k] * matrixB[k * matrixSize + col];
            }
            float actual = matrixResult[row * matrixSize + col];
            if (fabsf(actual - expected) > 1e-2f) {
                printf("Mismatch at (%d, %d): expected %f, got %f\n", row, col, expected, actual);
                return false;
            }
        }
    }
    return true;
}

template <int TileSize>
void runMatrixMulTiled(int matrixSize, bool checkAgainstCpu) {
    size_t elementCount = static_cast<size_t>(matrixSize) * matrixSize;
    size_t byteCount = elementCount * sizeof(float);

    float* hostMatrixA = static_cast<float*>(malloc(byteCount));
    float* hostMatrixB = static_cast<float*>(malloc(byteCount));
    float* hostResult = static_cast<float*>(malloc(byteCount));

    fillRandom(hostMatrixA, static_cast<int>(elementCount));
    fillRandom(hostMatrixB, static_cast<int>(elementCount));

    float* deviceMatrixA;
    float* deviceMatrixB;
    float* deviceResult;
    checkCuda(cudaMalloc(&deviceMatrixA, byteCount), "cudaMalloc deviceMatrixA");
    checkCuda(cudaMalloc(&deviceMatrixB, byteCount), "cudaMalloc deviceMatrixB");
    checkCuda(cudaMalloc(&deviceResult, byteCount), "cudaMalloc deviceResult");

    checkCuda(cudaMemcpy(deviceMatrixA, hostMatrixA, byteCount, cudaMemcpyHostToDevice), "memcpy A");
    checkCuda(cudaMemcpy(deviceMatrixB, hostMatrixB, byteCount, cudaMemcpyHostToDevice), "memcpy B");

    dim3 blockSize(TileSize, TileSize);
    dim3 gridSize((matrixSize + TileSize - 1) / TileSize,
                  (matrixSize + TileSize - 1) / TileSize);

    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "event create start");
    checkCuda(cudaEventCreate(&stop), "event create stop");

    matrixMulTiled<TileSize><<<gridSize, blockSize>>>(deviceMatrixA, deviceMatrixB, deviceResult, matrixSize);
    checkCuda(cudaDeviceSynchronize(), "warm-up sync");

    const int timedRuns = 20;
    checkCuda(cudaEventRecord(start), "event record start");
    for (int run = 0; run < timedRuns; ++run) {
        matrixMulTiled<TileSize><<<gridSize, blockSize>>>(deviceMatrixA, deviceMatrixB, deviceResult, matrixSize);
    }
    checkCuda(cudaEventRecord(stop), "event record stop");
    checkCuda(cudaEventSynchronize(stop), "event sync stop");

    float elapsedMs = 0.0f;
    checkCuda(cudaEventElapsedTime(&elapsedMs, start, stop), "event elapsed time");
    elapsedMs /= timedRuns;

    checkCuda(cudaMemcpy(hostResult, deviceResult, byteCount, cudaMemcpyDeviceToHost), "memcpy result");

    double flopCount = 2.0 * static_cast<double>(matrixSize) * matrixSize * matrixSize;
    double gflops = (flopCount / 1.0e9) / (elapsedMs / 1000.0);

    if (checkAgainstCpu) {
        bool correct = verifyAgainstCpu(hostMatrixA, hostMatrixB, hostResult, matrixSize);
        printf("matrixSize=%d  tile=%d  time=%.4f ms  GFLOPS=%.2f  correct=%s\n",
               matrixSize, TileSize, elapsedMs, gflops, correct ? "yes" : "no");
    } else {
        printf("matrixSize=%d  tile=%d  time=%.4f ms  GFLOPS=%.2f\n",
               matrixSize, TileSize, elapsedMs, gflops);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(deviceMatrixA);
    cudaFree(deviceMatrixB);
    cudaFree(deviceResult);
    free(hostMatrixA);
    free(hostMatrixB);
    free(hostResult);
}

int main() {
    runMatrixMulTiled<16>(256, true);
    runMatrixMulTiled<16>(1024, false);
    runMatrixMulTiled<16>(2048, false);

    runMatrixMulTiled<32>(256, true);
    runMatrixMulTiled<32>(1024, false);
    runMatrixMulTiled<32>(2048, false);

    return 0;
}
