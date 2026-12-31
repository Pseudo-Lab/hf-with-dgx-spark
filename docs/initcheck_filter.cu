// A complete CUDA writer followed by a host copy and a second writer.
// Isolate initcheck filtering. No Python, PyTorch, or model kernels.
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <cstdint>

constexpr int count = 1152;
using word = std::uint32_t;
extern "C" __global__ void fill_words(word *p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) p[i] = 19u + 17u * i;
}
extern "C" __global__ void fill_more(word *q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) q[i] = 38u + 34u * i;
}

static bool ok(cudaError_t rc) {
    if (rc == cudaSuccess) return true;
    std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(rc));
    return false;
}
int main() {
    word *p = nullptr;
    word *q = nullptr;
    std::array<word, count> host{};
    static_assert(sizeof(host) == 4608);
    if (!ok(cudaMalloc(&p, sizeof(host))) || !ok(cudaMalloc(&q, sizeof(host)))) return 2;
    fill_words<<<9, 128>>>(p);
    if (!ok(cudaGetLastError()) ||
        !ok(cudaMemcpy(host.data(), p, sizeof(host), cudaMemcpyDeviceToHost))) return 3;
    for (int i = 0; i < count; ++i)
        if (host[i] != 19u + 17u * i) return 4;
    fill_more<<<9, 128>>>(q);
    if (!ok(cudaGetLastError()) ||
        !ok(cudaMemcpy(host.data(), q, sizeof(host), cudaMemcpyDeviceToHost))) return 5;
    for (int i = 0; i < count; ++i)
        if (host[i] != 38u + 34u * i) return 6;
    if (!ok(cudaFree(p)) || !ok(cudaFree(q))) return 7;
    std::puts("verified 1152 first and 1152 second values");
    return 0;
}
