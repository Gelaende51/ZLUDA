# Cooperative launch / grid sync tests

Build (CUDA 11.8, compute_61 PTX so ZLUDA translates it):

    /home/niemand/cuda-11.8-toolkit/opt/cuda/bin/nvcc \
        -ccbin /home/niemand/gcc11/usr/bin/g++ \
        -arch=compute_61 -code=compute_61 coop_test.cu -o coop_test

Run against the local ZLUDA build:

    LD_LIBRARY_PATH=/home/niemand/zluda-gfx90c/target/release \
    LD_PRELOAD=/usr/lib/libsqlite3.so.0:/usr/lib/liblz4.so.1:/usr/lib/libzstd.so.1 \
        ./coop_test

`cg_probe.cu`/`cg_probe.ptx` are a minimal `cooperative_groups::this_grid().sync()`
reproducer. `coop_test.cu` also covers `cudaLaunchCooperativeKernel`,
`cudaLaunchKernelEx` with the cooperative attribute, programmatic stream
serialization, and 60 KiB dynamic shared memory.

The kernel cache is keyed on PTX text only, so it must be cleared after
rebuilding ZLUDA or after changing the bundled `zluda_ptx_impl.bc`:

    mv ~/.cache/ZLUDA/ComputeCache/zluda.db ~/.cache/ZLUDA/ComputeCache/zluda.db.bak
