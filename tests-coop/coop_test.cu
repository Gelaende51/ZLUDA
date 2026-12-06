// Tests for ZLUDA cooperative launch, cuLaunchKernelEx and dynamic shared memory.
// Build: nvcc -ccbin g++ -arch=compute_61 -code=compute_61 coop_test.cu -o coop_test
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
            bad++;                                                             \
        }                                                                      \
    } while (0)

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            printf("FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,        \
                   cudaGetErrorString(err_));                                  \
            bad++;                                                             \
        }                                                                      \
    } while (0)

namespace cg = cooperative_groups;

static int bad = 0;

__device__ unsigned int g_arrive_count = 0;
__device__ unsigned int g_generation = 0;

// Sense-reversing grid-wide barrier. Every block must be resident, so the
// kernel has to be launched cooperatively.
__device__ __forceinline__ void grid_sync(unsigned int nblocks) {
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        __threadfence();
        unsigned int generation = *((volatile unsigned int *)&g_generation);
        unsigned int ticket = atomicAdd(&g_arrive_count, 1u);
        if (ticket == nblocks - 1) {
            g_arrive_count = 0;
            __threadfence();
            *((volatile unsigned int *)&g_generation) = generation + 1;
        } else {
            while (*((volatile unsigned int *)&g_generation) == generation) {
            }
        }
        __threadfence();
    }
    __syncthreads();
}

// Two-phase reduction: every block sums its slice, a grid-wide barrier, then
// block 0 adds the per-block partial sums.
__global__ void reduce_blocks(const float *in, float *partial, float *out,
                              unsigned int n, unsigned int nblocks) {
    float sum = 0.0f;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        sum += in[i];
    }
    // reduce within the block
    __shared__ float warp_sums[32];
    float v = sum;
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    if ((threadIdx.x & 31) == 0)
        warp_sums[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float w = (threadIdx.x < (blockDim.x + 31) / 32) ? warp_sums[threadIdx.x] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            w += __shfl_down_sync(0xffffffff, w, offset);
        if (threadIdx.x == 0)
            partial[blockIdx.x] = w;
    }
    grid_sync(nblocks);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int i = 0; i < nblocks; i++)
            total += partial[i];
        *out = total;
    }
}


// Real cooperative_groups grid barrier: every block bumps the counter, then
// the whole grid syncs, 100 times. The host expects 100 * gridDim.x.
__global__ void cg_counter(unsigned int *counter) {
    cg::grid_group grid = cg::this_grid();
    for (int i = 0; i < 100; i++) {
        if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
            atomicAdd(counter, 1u);
        grid.sync();
    }
}

// Two-phase reduction using cg::this_grid().sync().
__global__ void cg_reduce(const float *in, float *partial, float *out,
                          unsigned int n) {
    cg::grid_group grid = cg::this_grid();
    float sum = 0.0f;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        sum += in[i];
    __shared__ float warp_sums[32];
    float v = sum;
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    if ((threadIdx.x & 31) == 0)
        warp_sums[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float w = (threadIdx.x < (blockDim.x + 31) / 32) ? warp_sums[threadIdx.x] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            w += __shfl_down_sync(0xffffffff, w, offset);
        if (threadIdx.x == 0)
            partial[blockIdx.x] = w;
    }
    grid.sync();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int i = 0; i < gridDim.x; i++)
            total += partial[i];
        *out = total;
    }
}

// Plain kernels for the programmatic stream serialization test.
__global__ void write_then_read(float *buf, unsigned int n) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        buf[i] = 2.0f * (float)i + 1.0f;
}

__global__ void then_double(float *buf, unsigned int n) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        buf[i] = 2.0f * buf[i];
}

// Dynamic shared memory kernel: fills all of extern __shared__, then reads it
// back into the caller's buffer.
__global__ void smem_roundtrip(float *out, unsigned int n) {
    extern __shared__ float sh[];
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x)
        sh[i] = (float)(i * 2u + 1u);
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x)
        out[i] = sh[i];
}

int main(void) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    int cooperative = 0, optin = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    printf("device %d: cooperativeLaunch=%d maxSharedMemoryPerBlockOptin=%d\n", device,
           cooperative, optin);
    CHECK(cooperative == 1);
    CHECK(optin >= 61440);

    cudaFuncAttributes attrs;
    CUDA_CHECK(cudaFuncGetAttributes(&attrs, reduce_blocks));
    printf("reduce_blocks: ptxVersion=%d binaryVersion=%d maxThreadsPerBlock=%d "
           "sharedSizeBytes=%zu maxDynamicSharedSizeBytes=%d\n",
           attrs.ptxVersion, attrs.binaryVersion, attrs.maxThreadsPerBlock,
           (size_t)attrs.sharedSizeBytes, attrs.maxDynamicSharedSizeBytes);
    CHECK(attrs.ptxVersion == 61);

    // ---------------- (a) cudaLaunchCooperativeKernel ----------------
    {
        const unsigned int n = 100000, nblocks = 2, nthreads = 64;
        float *in = NULL, *partial = NULL, *out = NULL;
        CUDA_CHECK(cudaMallocManaged(&in, n * sizeof(float)));
        CUDA_CHECK(cudaMallocManaged(&partial, nblocks * sizeof(float)));
        CUDA_CHECK(cudaMallocManaged(&out, sizeof(float)));
        double expected = 0.0;
        for (unsigned int i = 0; i < n; i++) {
            in[i] = (float)((int)(i % 17) - 8);
            expected += in[i];
        }
        *out = -1234.0f;
        void *args[] = {(void *)&in, (void *)&partial, (void *)&out, (void *)&n,
                        (void *)&nblocks};
        CUDA_CHECK(cudaLaunchCooperativeKernel((void *)reduce_blocks,
                                               dim3(nblocks), dim3(nthreads), args,
                                               0, NULL));
        CUDA_CHECK(cudaDeviceSynchronize());
        double got = *out;
        printf("(a) cooperative launch: sum %.1f expected %.1f\n", got, expected);
        CHECK(fabs(got - expected) < 1e-3 * (fabs(expected) + 1.0));
        CUDA_CHECK(cudaFree(in));
        CUDA_CHECK(cudaFree(partial));
        CUDA_CHECK(cudaFree(out));
    }

    // ---------------- (b1) cudaLaunchKernelEx cooperative ----------------
    {
        const unsigned int n = 100000, nblocks = 2, nthreads = 64;
        float *in = NULL, *partial = NULL, *out = NULL;
        CUDA_CHECK(cudaMallocManaged(&in, n * sizeof(float)));
        CUDA_CHECK(cudaMallocManaged(&partial, nblocks * sizeof(float)));
        CUDA_CHECK(cudaMallocManaged(&out, sizeof(float)));
        double expected = 0.0;
        for (unsigned int i = 0; i < n; i++) {
            in[i] = (float)((int)(i % 13) - 6);
            expected += in[i];
        }
        *out = -1234.0f;
        cudaLaunchConfig_t config = {};
        config.gridDim = dim3(nblocks);
        config.blockDim = dim3(nthreads);
        config.dynamicSmemBytes = 0;
        config.stream = NULL;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeCooperative;
        attr[0].val.cooperative = 1;
        config.attrs = attr;
        config.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&config, reduce_blocks, in, partial, out, n,
                                       nblocks));
        CUDA_CHECK(cudaDeviceSynchronize());
        double got = *out;
        printf("(b1) cudaLaunchKernelEx cooperative: sum %.1f expected %.1f\n", got,
               expected);
        CHECK(fabs(got - expected) < 1e-3 * (fabs(expected) + 1.0));
        CUDA_CHECK(cudaFree(in));
        CUDA_CHECK(cudaFree(partial));
        CUDA_CHECK(cudaFree(out));
    }

    // ---------------- (b2) programmatic stream serialization ----------------
    {
        const unsigned int n = 4096;
        float *buf = NULL;
        CUDA_CHECK(cudaMallocManaged(&buf, n * sizeof(float)));
        for (unsigned int i = 0; i < n; i++)
            buf[i] = -1.0f;
        cudaLaunchConfig_t config = {};
        config.gridDim = dim3(4);
        config.blockDim = dim3(128);
        config.dynamicSmemBytes = 0;
        config.stream = NULL;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        config.attrs = attr;
        config.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&config, write_then_read, buf, n));
        CUDA_CHECK(cudaLaunchKernelEx(&config, then_double, buf, n));
        CUDA_CHECK(cudaDeviceSynchronize());
        int ok = 1;
        for (unsigned int i = 0; i < n; i++) {
            float want = 4.0f * (float)i + 2.0f;
            if (buf[i] != want)
                ok = 0;
        }
        printf("(b2) cudaLaunchKernelEx programmatic stream serialization: %s\n",
               ok ? "OK" : "BAD");
        CHECK(ok);
        CUDA_CHECK(cudaFree(buf));
    }

    // ---------------- (c) 60 KiB dynamic shared memory ----------------
    {
        const unsigned int smem_bytes = 61440;
        const unsigned int n = smem_bytes / sizeof(float);
        cudaError_t err =
            cudaFuncSetAttribute(smem_roundtrip, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)smem_bytes);
        printf("(c) cudaFuncSetAttribute(%u) -> %s\n", smem_bytes, cudaGetErrorString(err));
        CHECK(err == cudaSuccess);
        cudaFuncAttributes sattrs;
        CUDA_CHECK(cudaFuncGetAttributes(&sattrs, smem_roundtrip));
        printf("(c) smem_roundtrip maxDynamicSharedSizeBytes=%d\n",
               sattrs.maxDynamicSharedSizeBytes);
        CHECK(sattrs.maxDynamicSharedSizeBytes == (int)smem_bytes);

        float *out = NULL;
        CUDA_CHECK(cudaMallocManaged(&out, n * sizeof(float)));
        for (unsigned int i = 0; i < n; i++)
            out[i] = -1.0f;
        void *sargs[] = {(void *)&out, (void *)&n};
        err = cudaLaunchKernel((void *)smem_roundtrip, dim3(1), dim3(256), sargs, smem_bytes,
                               0);
        printf("(c) launch with %u bytes dynamic smem -> %s\n", smem_bytes,
               cudaGetErrorString(err));
        CHECK(err == cudaSuccess);
        CUDA_CHECK(cudaDeviceSynchronize());
        int ok = 1;
        for (unsigned int i = 0; i < n; i++) {
            if (out[i] != (float)(i * 2u + 1u)) {
                ok = 0;
                if (i < 8)
                    printf("(c) out[%u]=%f\n", i, out[i]);
            }
        }
        printf("(c) 60 KiB shared memory roundtrip: %s\n", ok ? "OK" : "BAD");
        CHECK(ok);
        CUDA_CHECK(cudaFree(out));
    }


    // ---------------- (d) cooperative_groups::this_grid().sync() ----------------
    {
        cudaStream_t s1 = NULL, s2 = NULL;
        CUDA_CHECK(cudaStreamCreate(&s1));
        CUDA_CHECK(cudaStreamCreate(&s2));

        // 100 grid syncs on stream 1, launched with cudaLaunchCooperativeKernel.
        {
            const unsigned int nblocks = 2, nthreads = 64;
            unsigned int *counter = NULL;
            CUDA_CHECK(cudaMallocManaged(&counter, sizeof(unsigned int)));
            *counter = 0;
            void *args[] = {(void *)&counter};
            CUDA_CHECK(cudaLaunchCooperativeKernel((void *)cg_counter, dim3(nblocks),
                                                   dim3(nthreads), args, 0, s1));
            CUDA_CHECK(cudaStreamSynchronize(s1));
            printf("(d) cg grid.sync x100, cooperative launch: counter=%u expected=%u\n",
                   *counter, 100u * nblocks);
            CHECK(*counter == 100u * nblocks);
            CUDA_CHECK(cudaFree(counter));
        }

        // Same, on stream 2 with cudaLaunchKernelEx and 3 blocks.
        {
            const unsigned int nblocks = 3, nthreads = 64;
            unsigned int *counter = NULL;
            CUDA_CHECK(cudaMallocManaged(&counter, sizeof(unsigned int)));
            *counter = 0;
            cudaLaunchConfig_t config = {};
            config.gridDim = dim3(nblocks);
            config.blockDim = dim3(nthreads);
            config.dynamicSmemBytes = 0;
            config.stream = s2;
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeCooperative;
            attr[0].val.cooperative = 1;
            config.attrs = attr;
            config.numAttrs = 1;
            CUDA_CHECK(cudaLaunchKernelEx(&config, cg_counter, counter));
            CUDA_CHECK(cudaStreamSynchronize(s2));
            printf("(d) cg grid.sync x100, cudaLaunchKernelEx: counter=%u expected=%u\n",
                   *counter, 100u * nblocks);
            CHECK(*counter == 100u * nblocks);
            CUDA_CHECK(cudaFree(counter));
        }

        // Reuse stream 1's workspace with a two-phase cg reduction.
        {
            const unsigned int n = 100000, nblocks = 4, nthreads = 64;
            float *in = NULL, *partial = NULL, *out = NULL;
            CUDA_CHECK(cudaMallocManaged(&in, n * sizeof(float)));
            CUDA_CHECK(cudaMallocManaged(&partial, nblocks * sizeof(float)));
            CUDA_CHECK(cudaMallocManaged(&out, sizeof(float)));
            double expected = 0.0;
            for (unsigned int i = 0; i < n; i++) {
                in[i] = (float)((int)(i % 11) - 5);
                expected += in[i];
            }
            *out = -1234.0f;
            void *args[] = {(void *)&in, (void *)&partial, (void *)&out, (void *)&n};
            CUDA_CHECK(cudaLaunchCooperativeKernel((void *)cg_reduce, dim3(nblocks),
                                                   dim3(nthreads), args, 0, s1));
            CUDA_CHECK(cudaStreamSynchronize(s1));
            double got = *out;
            printf("(d) cg two-phase reduction: sum %.1f expected %.1f\n", got, expected);
            CHECK(fabs(got - expected) < 1e-3 * (fabs(expected) + 1.0));
            CUDA_CHECK(cudaFree(in));
            CUDA_CHECK(cudaFree(partial));
            CUDA_CHECK(cudaFree(out));
        }

        // Destroying the streams frees their grid workspaces.
        CUDA_CHECK(cudaStreamDestroy(s1));
        CUDA_CHECK(cudaStreamDestroy(s2));
    }

    printf(bad ? "RESULT: %d FAILURES\n" : "RESULT: OK\n", bad);
    return bad != 0;
}
