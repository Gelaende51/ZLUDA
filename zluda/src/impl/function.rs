use super::{stream, LiveCheck, ZludaObject};
use crate::{hip_call_cuda, r#impl::hipfix, r#impl::FromCuda};
use cuda_types::*;
use hip_common::CompilationMode;
use hip_runtime_sys::*;
use std::{
    ffi::c_void,
    ptr,
    sync::{
        atomic::{AtomicI32, Ordering},
        Mutex,
    },
};

const CU_LAUNCH_PARAM_BUFFER_POINTER: *mut c_void = 1 as *mut _;
const CU_LAUNCH_PARAM_BUFFER_SIZE: *mut c_void = 2 as *mut _;
const CU_LAUNCH_PARAM_END: *mut c_void = 0 as *mut _;
const HIP_LAUNCH_PARAM_END: *mut c_void = 3 as *mut _;

pub(crate) type Function = LiveCheck<FunctionData>;

impl ZludaObject for FunctionData {
    #[cfg(target_pointer_width = "64")]
    const LIVENESS_COOKIE: usize = 0x86b7301e5869d145;
    #[cfg(target_pointer_width = "32")]
    const LIVENESS_COOKIE: usize = 0x5cebb802;
    const LIVENESS_FAIL: CUresult = CUresult::CUDA_ERROR_INVALID_HANDLE;

    fn drop_with_result(&mut self, _by_owner: bool) -> Result<(), CUresult> {
        Ok(())
    }
}

pub(crate) struct FunctionData {
    pub(crate) base: hipFunction_t,
    pub(crate) module: hipModule_t,
    // Device address of __zluda_ptx_impl__grid_workspace in this function's
    // module, resolved on the first cooperative launch.
    pub(crate) grid_workspace_global: Mutex<Option<hipDeviceptr_t>>,
    pub(crate) ptx_version: u32,
    pub(crate) binary_version: u32,
    pub(crate) group_size: Option<(u32, u32)>,
    pub(crate) compilation_mode: CompilationMode,
    // Value passed to cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES),
    // -1 while it has not been set. HIP does not necessarily report it back after
    // hipFuncSetAttribute, so remember it ourselves.
    pub(crate) max_dynamic_shared_size_bytes: AtomicI32,
}

pub(crate) unsafe fn launch_kernel(
    f: *mut Function,
    grid_dim_x: ::std::os::raw::c_uint,
    grid_dim_y: ::std::os::raw::c_uint,
    grid_dim_z: ::std::os::raw::c_uint,
    block_dim_x: ::std::os::raw::c_uint,
    block_dim_y: ::std::os::raw::c_uint,
    block_dim_z: ::std::os::raw::c_uint,
    shared_mem_bytes: ::std::os::raw::c_uint,
    stream: *mut stream::Stream,
    kernel_params: *mut *mut ::std::os::raw::c_void,
    extra: *mut *mut ::std::os::raw::c_void,
    default_stream_per_thread: bool,
) -> Result<(), CUresult> {
    launch_kernel_inner(
        f,
        grid_dim_x,
        grid_dim_y,
        grid_dim_z,
        block_dim_x,
        block_dim_y,
        block_dim_z,
        shared_mem_bytes,
        stream,
        kernel_params,
        extra,
        default_stream_per_thread,
        false,
    )
}

pub(crate) unsafe fn launch_cooperative_kernel(
    f: *mut Function,
    grid_dim_x: ::std::os::raw::c_uint,
    grid_dim_y: ::std::os::raw::c_uint,
    grid_dim_z: ::std::os::raw::c_uint,
    block_dim_x: ::std::os::raw::c_uint,
    block_dim_y: ::std::os::raw::c_uint,
    block_dim_z: ::std::os::raw::c_uint,
    shared_mem_bytes: ::std::os::raw::c_uint,
    stream: *mut stream::Stream,
    kernel_params: *mut *mut ::std::os::raw::c_void,
    default_stream_per_thread: bool,
) -> Result<(), CUresult> {
    launch_kernel_inner(
        f,
        grid_dim_x,
        grid_dim_y,
        grid_dim_z,
        block_dim_x,
        block_dim_y,
        block_dim_z,
        shared_mem_bytes,
        stream,
        kernel_params,
        ptr::null_mut(),
        default_stream_per_thread,
        true,
    )
}

pub(crate) unsafe fn launch_kernel_ex(
    config: *const CUlaunchConfig,
    f: *mut Function,
    kernel_params: *mut *mut ::std::os::raw::c_void,
    extra: *mut *mut ::std::os::raw::c_void,
    default_stream_per_thread: bool,
) -> Result<(), CUresult> {
    if config == ptr::null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let config = &*config;
    if extra != ptr::null_mut() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if config.numAttrs != 0 && config.attrs == ptr::null_mut() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let mut cooperative = false;
    for i in 0..config.numAttrs as usize {
        let attribute = &*config.attrs.add(i);
        match attribute.id {
            CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_COOPERATIVE => {
                cooperative = attribute.value.cooperative != 0;
            }
            // AMD has no programmatic dependent launch. Plain stream ordering is
            // stricter than the relaxed ordering these attributes allow, so it is a
            // valid implementation of both.
            CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            | CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT => {}
            // Pure scheduling/performance hints
            CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_IGNORE
            | CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW
            | CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY
            | CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PRIORITY
            | CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP
            | CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN => {}
            // Clusters, launch completion events and device-updatable nodes change
            // semantics we cannot provide.
            _ => return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED),
        }
    }
    let hip_stream: *mut stream::Stream = FromCuda::from_cuda(config.hStream);
    launch_kernel_inner(
        f,
        config.gridDimX,
        config.gridDimY,
        config.gridDimZ,
        config.blockDimX,
        config.blockDimY,
        config.blockDimZ,
        config.sharedMemBytes,
        hip_stream,
        kernel_params,
        ptr::null_mut(),
        default_stream_per_thread,
        cooperative,
    )
}

// cooperative_groups::details::grid_workspace is { u32 wsSize; u32 barrier; }
// (driver_abi.h). Round it up to 16 bytes; the barrier only needs the second u32.
const GRID_WORKSPACE_SIZE: usize = 16;
const GRID_WORKSPACE_SYMBOL: &[u8] = b"__zluda_ptx_impl__grid_workspace\0";

// One grid-sync workspace per HIP stream. The cooperative groups barrier keeps
// its state there, so streams must not share one. Real streams free theirs when
// destroyed; default/per-thread streams are never destroyed through StreamData,
// so their workspace stays allocated until the process exits.
struct GridWorkspace {
    stream: usize,
    device: usize,
    // Host copy of the device address, written to the module global before
    // each cooperative launch. Boxed so an async copy never reads a stale stack
    // slot; the value never changes for a given stream.
    value: Box<u64>,
}

static GRID_WORKSPACES: Mutex<Vec<GridWorkspace>> = Mutex::new(Vec::new());

unsafe fn grid_workspace_for_stream(
    hip_stream: hipStream_t,
) -> Result<(hipDeviceptr_t, *mut u64), CUresult> {
    let mut workspaces = GRID_WORKSPACES
        .lock()
        .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)?;
    let key = hip_stream as usize;
    if let Some(index) = workspaces
        .iter()
        .position(|workspace| workspace.stream == key)
    {
        let workspace = &mut workspaces[index];
        return Ok((
            hipDeviceptr_t(workspace.device as *mut c_void),
            &mut *workspace.value as *mut u64,
        ));
    }
    let mut device: *mut c_void = ptr::null_mut();
    hip_call_cuda!(hipMalloc(&mut device, GRID_WORKSPACE_SIZE));
    hip_call_cuda!(hipMemsetAsync(device, 0, GRID_WORKSPACE_SIZE, hip_stream));
    let mut value = Box::new(device as usize as u64);
    let value_ptr = &mut *value as *mut u64;
    workspaces.push(GridWorkspace {
        stream: key,
        device: device as usize,
        value,
    });
    Ok((hipDeviceptr_t(device), value_ptr))
}

pub(crate) unsafe fn free_stream_grid_workspace(hip_stream: hipStream_t) {
    let workspace = {
        let mut workspaces = match GRID_WORKSPACES.lock() {
            Ok(workspaces) => workspaces,
            Err(_) => return,
        };
        match workspaces
            .iter()
            .position(|workspace| workspace.stream == hip_stream as usize)
        {
            Some(index) => workspaces.remove(index),
            None => return,
        }
    };
    let _ = hipFree(workspace.device as *mut c_void);
}

unsafe fn grid_workspace_global(function: &FunctionData) -> Result<hipDeviceptr_t, CUresult> {
    let mut cached = function
        .grid_workspace_global
        .lock()
        .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)?;
    if let Some(global) = *cached {
        return Ok(global);
    }
    let mut global = hipDeviceptr_t(ptr::null_mut());
    let mut bytes = 0usize;
    hip_call_cuda!(hipfix::module_get_global(
        &mut global,
        &mut bytes,
        function.module,
        GRID_WORKSPACE_SYMBOL.as_ptr() as *const ::std::os::raw::c_char
    ));
    *cached = Some(global);
    Ok(global)
}

unsafe fn launch_kernel_inner(
    f: *mut Function,
    grid_dim_x: ::std::os::raw::c_uint,
    grid_dim_y: ::std::os::raw::c_uint,
    grid_dim_z: ::std::os::raw::c_uint,
    block_dim_x: ::std::os::raw::c_uint,
    block_dim_y: ::std::os::raw::c_uint,
    mut block_dim_z: ::std::os::raw::c_uint,
    shared_mem_bytes: ::std::os::raw::c_uint,
    stream: *mut stream::Stream,
    kernel_params: *mut *mut ::std::os::raw::c_void,
    extra: *mut *mut ::std::os::raw::c_void,
    default_stream_per_thread: bool,
    cooperative: bool,
) -> Result<(), CUresult> {
    let hip_stream = hipfix::as_hip_stream_per_thread(stream, default_stream_per_thread)?;
    let function = LiveCheck::as_result(f)?;
    hipfix::validate_block_size(function, block_dim_x, block_dim_y, block_dim_z)?;
    if function.compilation_mode == CompilationMode::Wave32OnWave64 {
        block_dim_z *= 2;
    }
    if cooperative {
        if extra != ptr::null_mut() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        // cooperative_groups::this_grid().sync() reads the workspace pointer
        // from %envreg1/%envreg2, which sreg_envreg loads from this module
        // global. Publish this stream's workspace immediately before the
        // launch, ordered on the same stream.
        let (_, workspace_value) = grid_workspace_for_stream(hip_stream)?;
        let global = grid_workspace_global(function)?;
        hip_call_cuda!(hipMemcpyHtoDAsync(
            global,
            workspace_value as *mut c_void,
            std::mem::size_of::<u64>(),
            hip_stream,
        ));
        hip_call_cuda!(hipModuleLaunchCooperativeKernel(
            function.base,
            grid_dim_x,
            grid_dim_y,
            grid_dim_z,
            block_dim_x,
            block_dim_y,
            block_dim_z,
            shared_mem_bytes,
            hip_stream,
            kernel_params,
        ));
    } else if extra != ptr::null_mut() {
        if kernel_params != ptr::null_mut() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut extra_params = *(extra as *mut [*mut c_void; 5]);
        if extra_params[0] != CU_LAUNCH_PARAM_BUFFER_POINTER
            || extra_params[2] != CU_LAUNCH_PARAM_BUFFER_SIZE
            || extra_params[4] != CU_LAUNCH_PARAM_END
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        // CU_LAUNCH_PARAM_END is 0, while HIP_LAUNCH_PARAM_END is 3
        extra_params[4] = HIP_LAUNCH_PARAM_END;
        hip_call_cuda!(hipModuleLaunchKernel(
            function.base,
            grid_dim_x,
            grid_dim_y,
            grid_dim_z,
            block_dim_x,
            block_dim_y,
            block_dim_z,
            shared_mem_bytes,
            hip_stream,
            ptr::null_mut(),
            extra_params.as_mut_ptr(),
        ));
    } else {
        hip_call_cuda!(hipModuleLaunchKernel(
            function.base,
            grid_dim_x,
            grid_dim_y,
            grid_dim_z,
            block_dim_x,
            block_dim_y,
            block_dim_z,
            shared_mem_bytes,
            hip_stream,
            kernel_params,
            extra,
        ));
    }

    Ok(())
}

pub(crate) unsafe fn occupancy_max_potential_block_size(
    min_grid_size: *mut i32,
    block_size: *mut i32,
    func: *mut Function,
    _block_size_to_dynamic_smem_size: CUoccupancyB2DSize,
    dynamic_smem_size: usize,
    block_size_limit: i32,
) -> Result<(), CUresult> {
    if min_grid_size == ptr::null_mut() || block_size == ptr::null_mut() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let function = LiveCheck::as_result(func)?;
    hip_call_cuda!(hipModuleOccupancyMaxPotentialBlockSize(
        min_grid_size,
        block_size,
        function.base,
        dynamic_smem_size,
        block_size_limit
    ));
    hipfix::override_occupancy(function, min_grid_size, block_size);
    if function.compilation_mode == CompilationMode::Wave32OnWave64 {
        *block_size /= 2;
    }
    Ok(())
}

pub(crate) unsafe fn occupancy_max_potential_blocks_per_multiprocessor(
    num_blocks: *mut i32,
    func: *mut LiveCheck<FunctionData>,
    mut block_size: i32,
    dynamic_smem_size: usize,
    flags: u32,
) -> Result<(), CUresult> {
    let function = LiveCheck::as_result(func)?;
    if function.compilation_mode == CompilationMode::Wave32OnWave64 {
        block_size *= 2;
    }
    hip_call_cuda!(hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        num_blocks,
        function.base,
        block_size,
        dynamic_smem_size,
        flags,
    ));
    hipfix::occupancy_max_potential_blocks_per_multiprocessor(num_blocks);
    Ok(())
}

pub(crate) unsafe fn get_attribute(
    pi: *mut i32,
    attrib: hipFunction_attribute,
    func: *mut LiveCheck<FunctionData>,
) -> Result<(), CUresult> {
    let function = LiveCheck::as_result(func)?;

    match CUfunction_attribute(attrib.0) {
        CUfunction_attribute::CU_FUNC_ATTRIBUTE_PTX_VERSION => {
            *pi = function.ptx_version as i32;
            return Ok(());
        }
        CUfunction_attribute::CU_FUNC_ATTRIBUTE_BINARY_VERSION => {
            *pi = function.binary_version as i32;
            return Ok(());
        }
        CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT => {
            *pi = -1;
            return Ok(());
        }
        CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES => {
            let value = function
                .max_dynamic_shared_size_bytes
                .load(Ordering::Relaxed);
            if value >= 0 {
                *pi = value;
                return Ok(());
            }
        }
        CUfunction_attribute::CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET
        | CUfunction_attribute::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH
        | CUfunction_attribute::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT
        | CUfunction_attribute::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH
        | CUfunction_attribute::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
        | CUfunction_attribute::CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE => {
            *pi = 0;
            return Ok(());
        }
        _ => {}
    }
    hip_call_cuda!(hipFuncGetAttribute(pi, attrib, function.base));
    if attrib == hipFunction_attribute::HIP_FUNC_ATTRIBUTE_NUM_REGS {
        // For a completely empty kernel CUDA 11.8 returns 2 regs
        // HIP returns zero
        // Kokkos relies on this property being non-zero
        *pi = i32::max(*pi, 1);
    }
    if attrib == hipFunction_attribute::HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK {
        if function.compilation_mode == CompilationMode::Wave32OnWave64 {
            *pi /= 2;
        }
    }
    Ok(())
}

pub(crate) unsafe fn set_attribute(
    func: *mut LiveCheck<FunctionData>,
    attrib: hipFunction_attribute,
    requested_value: i32,
) -> Result<(), CUresult> {
    let function = LiveCheck::as_result(func)?;
    match attrib {
        // Required by xgboost and by any kernel that wants more than the 48 KiB
        // default dynamic shared memory (llama.cpp's flash attention needs this).
        hipFunction_attribute::HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES => {
            if requested_value < 0 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let mut device = 0;
            hip_call_cuda! { hipGetDevice(&mut device) };
            let mut device_limit = 0;
            hip_call_cuda! { hipDeviceGetAttribute(&mut device_limit, hipDeviceAttribute_t::hipDeviceAttributeMaxSharedMemoryPerBlock, device) };
            if requested_value > device_limit {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            hip_call_cuda! { hipFuncSetAttribute(function.base as *const c_void, hipFuncAttribute::hipFuncAttributeMaxDynamicSharedMemorySize, requested_value) };
            function
                .max_dynamic_shared_size_bytes
                .store(requested_value, Ordering::Relaxed);
            Ok(())
        }
        // Can't set attributes in HIP
        _ => Err(CUresult::CUDA_ERROR_NOT_SUPPORTED),
    }
}
