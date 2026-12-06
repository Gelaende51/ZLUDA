#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
__global__ void fill(float *out, unsigned int n) {
    extern __shared__ float sh[];
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) sh[i] = (float)i;
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) out[i] = sh[i];
}
int main(int argc, char **argv) {
    unsigned int bytes = argc > 1 ? (unsigned)atoi(argv[1]) : 61440;
    cudaError_t e = cudaFuncSetAttribute(fill, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    cudaFuncAttributes a; cudaFuncGetAttributes(&a, fill);
    printf("set %u -> %s; attr reports %d\n", bytes, cudaGetErrorString(e), a.maxDynamicSharedSizeBytes);
    float *out = NULL; cudaMallocManaged(&out, bytes);
    unsigned n = bytes / 4;
    void *args[] = {(void*)&out, (void*)&n};
    e = cudaLaunchKernel((void*)fill, dim3(1), dim3(256), args, bytes, 0);
    printf("launch %u -> %s\n", bytes, cudaGetErrorString(e));
    cudaDeviceSynchronize();
    int ok = 1;
    for (unsigned i = 0; i < bytes/4; i++) if (out[i] != (float)i) { ok = 0; break; }
    printf("verify %s\n", ok ? "OK" : "BAD");
    return 0;
}
