#include <iostream>
#include <cuda_runtime.h>

// CUDA kernel: один потік рахує один елемент результату
__global__ void matVecKernel(const float* A, const float* x, float* y, int N, int M) {
    int row = blockIdx.x * blockDim.x + threadIdx.x; // індекс рядка

    if (row < N) {
        float sum = 0.0f;
        for (int j = 0; j < M; j++) {
            sum += A[row * M + j] * x[j];
        }
        y[row] = sum;
    }
}

int main() {
    const int N = 4; // рядки
    const int M = 3; // стовпці

    float A[N * M] = {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
        1, 1, 1
    };

    float x[M] = { 1, 2, 3 };
    float y[N];

    float *dA, *dx, *dy;

    cudaMalloc(&dA, N * M * sizeof(float));
    cudaMalloc(&dx, M * sizeof(float));
    cudaMalloc(&dy, N * sizeof(float));

    cudaMemcpy(dA, A, N * M * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x, M * sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    matVecKernel<<<blocks, threads>>>(dA, dx, dy, N, M);
    cudaDeviceSynchronize();

    cudaMemcpy(y, dy, N * sizeof(float), cudaMemcpyDeviceToHost);

    for (int i = 0; i < N; i++)
        std::cout << "y[" << i << "] = " << y[i] << std::endl;

    cudaFree(dA);
    cudaFree(dx);
    cudaFree(dy);

    return 0;
}
