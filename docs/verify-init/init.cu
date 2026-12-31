#include <cstdio>
#include <cuda_runtime.h>

extern "C" __global__ void produce(unsigned *x, bool omit) {
    const unsigned i = threadIdx.x;
    if (!omit || i != 31) x[i] = 2 * i;
}

extern "C" __global__ void sign_consumer(const unsigned *x, unsigned *y) {
    const unsigned i = threadIdx.x;
    y[i] = x[i] + 1;
}

#define TRY(expr) do { if ((expr) != cudaSuccess) return 2; } while (0)

int main(int argc, char **) {
    const bool omit = argc > 1;
    unsigned *x = nullptr, *y = nullptr, out[32];
    TRY(cudaMalloc(&x, sizeof(out)));
    TRY(cudaMalloc(&y, sizeof(out)));
    produce<<<1, 32>>>(x, omit);
    TRY(cudaGetLastError());
    sign_consumer<<<1, 32>>>(x, y);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(out, y, sizeof(out), cudaMemcpyDeviceToHost));
    TRY(cudaFree(y));
    TRY(cudaFree(x));
    for (int i=0; i<32 - int(omit); ++i) {
        if (out[i] != 2u * i + 1u) return 3;
    }
    std::puts(omit ? "31 initialized words match" : "32 initialized words match");
    return 0;
}
