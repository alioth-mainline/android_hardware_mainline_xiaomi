//
// SPDX-FileCopyrightText: The LineageOS Project
// SPDX-License-Identifier: Apache-2.0
//

//! Optional runtime bridge to `/vendor/lib64/libclvk.so` (OpenCL 3.0 over
//! Vulkan / Mesa Turnip) for custom OpenCL C / SPIR-V kernels that are not
//! handled by the built-in CamX CPU fast-paths.
//!
//! When `libclvk.so` is absent on the device, `backend()` returns `None` and
//! `libOpenCL_cpu` operates purely on its existing CPU kernels with zero
//! overhead.

use std::collections::HashSet;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use crate::{
    cl_addressing_mode, cl_bool, cl_command_queue_properties, cl_context_properties,
    cl_device_info, cl_device_type, cl_filter_mode, cl_image_desc, cl_image_format, cl_int,
    cl_mem_flags, cl_program_build_info, cl_uint, _cl_kernel, _cl_mem, _cl_program, _cl_sampler,
    ANDROID_LOG_ERROR, ANDROID_LOG_WARN, CL_INVALID_KERNEL, CL_INVALID_PROGRAM, CL_INVALID_VALUE,
    CL_MEM_OBJECT_IMAGE2D, CL_SUCCESS, CL_TRUE,
};

const ANDROID_LOG_INFO: c_int = 4;

macro_rules! clvk_logd {
    ($($arg:tt)*) => {
        crate::log_msg(ANDROID_LOG_INFO, &format!($($arg)*))
    };
}

macro_rules! clvk_logw {
    ($($arg:tt)*) => {
        crate::log_msg(ANDROID_LOG_WARN, &format!($($arg)*))
    };
}

macro_rules! clvk_loge {
    ($($arg:tt)*) => {
        crate::log_msg(ANDROID_LOG_ERROR, &format!($($arg)*))
    };
}

const RTLD_LAZY: c_int = 0x0001;
const RTLD_LOCAL: c_int = 0x0000;
const CL_INVALID_BINARY: cl_int = -42;
const CL_MEM_READ_WRITE: cl_mem_flags = 1 << 0;
const CL_MEM_READ_ONLY: cl_mem_flags = 1 << 2;
const CL_PROGRAM_BUILD_LOG: cl_program_build_info = 0x1183;
const CL_DEVICE_TYPE_GPU: cl_device_type = 1 << 2;
const CL_DEVICE_TYPE_ALL: cl_device_type = 0xFFFF_FFFF;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type FnGetPlatformIDs =
    unsafe extern "C" fn(cl_uint, *mut *mut c_void, *mut cl_uint) -> cl_int;
type FnGetDeviceIDs =
    unsafe extern "C" fn(*mut c_void, cl_device_type, cl_uint, *mut *mut c_void, *mut cl_uint) -> cl_int;
type FnGetDeviceInfo = unsafe extern "C" fn(
    *mut c_void,
    cl_device_info,
    usize,
    *mut c_void,
    *mut usize,
) -> cl_int;
type FnCreateContext = unsafe extern "C" fn(
    *const cl_context_properties,
    cl_uint,
    *const *mut c_void,
    Option<unsafe extern "C" fn(*const c_char, *const c_void, usize, *mut c_void)>,
    *mut c_void,
    *mut cl_int,
) -> *mut c_void;
type FnCreateCommandQueue = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    cl_command_queue_properties,
    *mut cl_int,
) -> *mut c_void;
type FnCreateProgramWithSource = unsafe extern "C" fn(
    *mut c_void,
    cl_uint,
    *const *const c_char,
    *const usize,
    *mut cl_int,
) -> *mut c_void;
type FnCreateProgramWithBinary = unsafe extern "C" fn(
    *mut c_void,
    cl_uint,
    *const *mut c_void,
    *const usize,
    *const *const u8,
    *mut cl_int,
    *mut cl_int,
) -> *mut c_void;
type FnCreateProgramWithIL =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut cl_int) -> *mut c_void;
type FnBuildProgram = unsafe extern "C" fn(
    *mut c_void,
    cl_uint,
    *const *mut c_void,
    *const c_char,
    Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    *mut c_void,
) -> cl_int;
type FnGetProgramBuildInfo = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    cl_program_build_info,
    usize,
    *mut c_void,
    *mut usize,
) -> cl_int;
type FnReleaseProgram = unsafe extern "C" fn(*mut c_void) -> cl_int;
type FnCreateKernel =
    unsafe extern "C" fn(*mut c_void, *const c_char, *mut cl_int) -> *mut c_void;
type FnReleaseKernel = unsafe extern "C" fn(*mut c_void) -> cl_int;
type FnSetKernelArg =
    unsafe extern "C" fn(*mut c_void, cl_uint, usize, *const c_void) -> cl_int;
type FnGetKernelWorkGroupInfo = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    cl_uint,
    usize,
    *mut c_void,
    *mut usize,
) -> cl_int;
type FnCreateBuffer = unsafe extern "C" fn(
    *mut c_void,
    cl_mem_flags,
    usize,
    *mut c_void,
    *mut cl_int,
) -> *mut c_void;
type FnCreateImage = unsafe extern "C" fn(
    *mut c_void,
    cl_mem_flags,
    *const cl_image_format,
    *const cl_image_desc,
    *mut c_void,
    *mut cl_int,
) -> *mut c_void;
type FnReleaseMemObject = unsafe extern "C" fn(*mut c_void) -> cl_int;
type FnCreateSampler = unsafe extern "C" fn(
    *mut c_void,
    cl_bool,
    cl_addressing_mode,
    cl_filter_mode,
    *mut cl_int,
) -> *mut c_void;
type FnReleaseSampler = unsafe extern "C" fn(*mut c_void) -> cl_int;
type FnEnqueueWriteBuffer = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    cl_bool,
    usize,
    usize,
    *const c_void,
    cl_uint,
    *const *mut c_void,
    *mut *mut c_void,
) -> cl_int;
type FnEnqueueReadBuffer = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    cl_bool,
    usize,
    usize,
    *mut c_void,
    cl_uint,
    *const *mut c_void,
    *mut *mut c_void,
) -> cl_int;
type FnEnqueueWriteImage = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    cl_bool,
    *const usize,
    *const usize,
    usize,
    usize,
    *const c_void,
    cl_uint,
    *const *mut c_void,
    *mut *mut c_void,
) -> cl_int;
type FnEnqueueReadImage = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    cl_bool,
    *const usize,
    *const usize,
    usize,
    usize,
    *mut c_void,
    cl_uint,
    *const *mut c_void,
    *mut *mut c_void,
) -> cl_int;
type FnEnqueueNDRangeKernel = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    cl_uint,
    *const usize,
    *const usize,
    *const usize,
    cl_uint,
    *const *mut c_void,
    *mut *mut c_void,
) -> cl_int;
type FnFinish = unsafe extern "C" fn(*mut c_void) -> cl_int;

pub struct ClvkBackend {
    _lib: *mut c_void,
    device: *mut c_void,
    ctx: *mut c_void,
    queue: *mut c_void,
    dispatch_lock: Mutex<()>,

    get_device_info: FnGetDeviceInfo,
    create_program_with_source: FnCreateProgramWithSource,
    create_program_with_binary: Option<FnCreateProgramWithBinary>,
    create_program_with_il: Option<FnCreateProgramWithIL>,
    build_program: FnBuildProgram,
    get_program_build_info: FnGetProgramBuildInfo,
    release_program: FnReleaseProgram,
    create_kernel: FnCreateKernel,
    release_kernel: FnReleaseKernel,
    set_kernel_arg: FnSetKernelArg,
    get_kernel_work_group_info: FnGetKernelWorkGroupInfo,
    create_buffer: FnCreateBuffer,
    create_image: FnCreateImage,
    release_mem_object: FnReleaseMemObject,
    create_sampler: FnCreateSampler,
    release_sampler: FnReleaseSampler,
    enqueue_write_buffer: FnEnqueueWriteBuffer,
    enqueue_read_buffer: FnEnqueueReadBuffer,
    enqueue_write_image: FnEnqueueWriteImage,
    enqueue_read_image: FnEnqueueReadImage,
    enqueue_nd_range_kernel: FnEnqueueNDRangeKernel,
    finish: FnFinish,
}

// SAFETY: OpenCL handles in clvk are thread-safe, and GPU dispatches are
// serialized through `dispatch_lock`.
unsafe impl Send for ClvkBackend {}
unsafe impl Sync for ClvkBackend {}

static BACKEND: OnceLock<Option<ClvkBackend>> = OnceLock::new();
static LIVE_MEMS: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
static LIVE_SAMPLERS: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();

fn live_mems() -> &'static Mutex<HashSet<usize>> {
    LIVE_MEMS.get_or_init(|| Mutex::new(HashSet::new()))
}

fn live_samplers() -> &'static Mutex<HashSet<usize>> {
    LIVE_SAMPLERS.get_or_init(|| Mutex::new(HashSet::new()))
}

pub fn register_mem(ptr: *mut _cl_mem) {
    if let Ok(mut set) = live_mems().lock() {
        set.insert(ptr as usize);
    }
}

pub fn unregister_mem(ptr: *mut _cl_mem) {
    if let Ok(mut set) = live_mems().lock() {
        set.remove(&(ptr as usize));
    }
}

pub fn register_sampler(ptr: *mut _cl_sampler) {
    if let Ok(mut set) = live_samplers().lock() {
        set.insert(ptr as usize);
    }
}

pub fn unregister_sampler(ptr: *mut _cl_sampler) {
    if let Ok(mut set) = live_samplers().lock() {
        set.remove(&(ptr as usize));
    }
}

fn is_live_mem(addr: usize) -> bool {
    live_mems()
        .lock()
        .map(|set| set.contains(&addr))
        .unwrap_or(false)
}

fn is_live_sampler(addr: usize) -> bool {
    live_samplers()
        .lock()
        .map(|set| set.contains(&addr))
        .unwrap_or(false)
}

pub fn is_builtin_cpu_kernel(name: &str) -> bool {
    matches!(
        name,
        "copyImage"
            | "rotateImage"
            | "flipImage"
            | "boxfilter_single_plane"
            | "boxfilter_single_plane_twoops"
            | "ds4_single_plane"
            | "p010_to_pd10"
    )
}

unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &[u8]) -> Option<T> {
    let sym = unsafe { dlsym(lib, name.as_ptr().cast::<c_char>()) };
    if sym.is_null() {
        return None;
    }
    Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&sym) })
}

pub fn backend() -> Option<&'static ClvkBackend> {
    BACKEND
        .get_or_init(|| unsafe { init_backend() })
        .as_ref()
}

unsafe fn init_backend() -> Option<ClvkBackend> {
    const PATHS: [&[u8]; 3] = [
        b"/vendor/lib64/libclvk_alioth.so\0",
        b"/vendor/lib64/libclvk.so\0",
        b"libclvk_alioth.so\0",
    ];
    let mut lib = ptr::null_mut();
    for p in PATHS {
        lib = unsafe { dlopen(p.as_ptr().cast::<c_char>(), RTLD_LAZY | RTLD_LOCAL) };
        if !lib.is_null() {
            break;
        }
    }
    if lib.is_null() {
        let err = unsafe { dlerror() };
        let msg = if err.is_null() {
            "not found".to_string()
        } else {
            unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned()
        };
        clvk_logd!("clvk backend unavailable ({}), staying on CPU-only mode", msg);
        return None;
    }

    let get_platform_ids: FnGetPlatformIDs = unsafe { load_sym(lib, b"clGetPlatformIDs\0") }?;
    let get_device_ids: FnGetDeviceIDs = unsafe { load_sym(lib, b"clGetDeviceIDs\0") }?;
    let create_context: FnCreateContext = unsafe { load_sym(lib, b"clCreateContext\0") }?;
    let create_command_queue: FnCreateCommandQueue =
        unsafe { load_sym(lib, b"clCreateCommandQueue\0") }?;

    let mut platform = ptr::null_mut();
    let mut num_platforms: cl_uint = 0;
    let rc = unsafe { get_platform_ids(1, &mut platform, &mut num_platforms) };
    if rc != CL_SUCCESS || num_platforms == 0 || platform.is_null() {
        clvk_logw!("clvk: clGetPlatformIDs failed (rc={})", rc);
        return None;
    }

    let mut device = ptr::null_mut();
    let mut num_devices: cl_uint = 0;
    let mut rc =
        unsafe { get_device_ids(platform, CL_DEVICE_TYPE_GPU, 1, &mut device, &mut num_devices) };
    if rc != CL_SUCCESS || num_devices == 0 || device.is_null() {
        rc = unsafe {
            get_device_ids(platform, CL_DEVICE_TYPE_ALL, 1, &mut device, &mut num_devices)
        };
    }
    if rc != CL_SUCCESS || num_devices == 0 || device.is_null() {
        clvk_logw!("clvk: clGetDeviceIDs failed (rc={})", rc);
        return None;
    }

    let mut err: cl_int = CL_SUCCESS;
    let ctx = unsafe { create_context(ptr::null(), 1, &device, None, ptr::null_mut(), &mut err) };
    if ctx.is_null() || err != CL_SUCCESS {
        clvk_logw!("clvk: clCreateContext failed (err={})", err);
        return None;
    }

    let queue = unsafe { create_command_queue(ctx, device, 0, &mut err) };
    if queue.is_null() || err != CL_SUCCESS {
        clvk_logw!("clvk: clCreateCommandQueue failed (err={})", err);
        return None;
    }

    let backend = ClvkBackend {
        _lib: lib,
        device,
        ctx,
        queue,
        dispatch_lock: Mutex::new(()),
        get_device_info: unsafe { load_sym(lib, b"clGetDeviceInfo\0") }?,
        create_program_with_source: unsafe { load_sym(lib, b"clCreateProgramWithSource\0") }?,
        create_program_with_binary: unsafe { load_sym(lib, b"clCreateProgramWithBinary\0") },
        create_program_with_il: unsafe { load_sym(lib, b"clCreateProgramWithIL\0") },
        build_program: unsafe { load_sym(lib, b"clBuildProgram\0") }?,
        get_program_build_info: unsafe { load_sym(lib, b"clGetProgramBuildInfo\0") }?,
        release_program: unsafe { load_sym(lib, b"clReleaseProgram\0") }?,
        create_kernel: unsafe { load_sym(lib, b"clCreateKernel\0") }?,
        release_kernel: unsafe { load_sym(lib, b"clReleaseKernel\0") }?,
        set_kernel_arg: unsafe { load_sym(lib, b"clSetKernelArg\0") }?,
        get_kernel_work_group_info: unsafe { load_sym(lib, b"clGetKernelWorkGroupInfo\0") }?,
        create_buffer: unsafe { load_sym(lib, b"clCreateBuffer\0") }?,
        create_image: unsafe { load_sym(lib, b"clCreateImage\0") }?,
        release_mem_object: unsafe { load_sym(lib, b"clReleaseMemObject\0") }?,
        create_sampler: unsafe { load_sym(lib, b"clCreateSampler\0") }?,
        release_sampler: unsafe { load_sym(lib, b"clReleaseSampler\0") }?,
        enqueue_write_buffer: unsafe { load_sym(lib, b"clEnqueueWriteBuffer\0") }?,
        enqueue_read_buffer: unsafe { load_sym(lib, b"clEnqueueReadBuffer\0") }?,
        enqueue_write_image: unsafe { load_sym(lib, b"clEnqueueWriteImage\0") }?,
        enqueue_read_image: unsafe { load_sym(lib, b"clEnqueueReadImage\0") }?,
        enqueue_nd_range_kernel: unsafe { load_sym(lib, b"clEnqueueNDRangeKernel\0") }?,
        finish: unsafe { load_sym(lib, b"clFinish\0") }?,
    };

    clvk_logd!("clvk: initialized Turnip Vulkan OpenCL backend successfully");
    Some(backend)
}

fn sanitize_build_options(raw: &str) -> String {
    raw.split_whitespace()
        .filter(|tok| !tok.starts_with("-qcom") && !tok.starts_with("-cl-qcom"))
        .collect::<Vec<_>>()
        .join(" ")
}

impl ClvkBackend {
    pub unsafe fn get_device_info(
        &self,
        param: cl_device_info,
        value_size: usize,
        value: *mut c_void,
        size_ret: *mut usize,
    ) -> cl_int {
        unsafe { (self.get_device_info)(self.device, param, value_size, value, size_ret) }
    }

    unsafe fn build_vk_program(&self, vk_prog: *mut c_void, raw_options: &str) -> cl_int {
        let clean_opts = sanitize_build_options(raw_options);
        let opts_c = CString::new(clean_opts.as_str()).ok();
        let opts_ptr = opts_c.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        let rc = unsafe {
            (self.build_program)(vk_prog, 1, &self.device, opts_ptr, None, ptr::null_mut())
        };
        if rc != CL_SUCCESS {
            let mut log_len: usize = 0;
            unsafe {
                (self.get_program_build_info)(
                    vk_prog,
                    self.device,
                    CL_PROGRAM_BUILD_LOG,
                    0,
                    ptr::null_mut(),
                    &mut log_len,
                );
            }
            if log_len > 1 {
                let capped = log_len.min(16384);
                let mut log_buf = vec![0u8; capped];
                unsafe {
                    (self.get_program_build_info)(
                        vk_prog,
                        self.device,
                        CL_PROGRAM_BUILD_LOG,
                        capped,
                        log_buf.as_mut_ptr().cast::<c_void>(),
                        ptr::null_mut(),
                    );
                }
                let log_str = String::from_utf8_lossy(&log_buf);
                let preview: String = log_str.trim().chars().take(500).collect();
                clvk_loge!(
                    "clvk: clBuildProgram failed (rc={}, opts='{}'): {}",
                    rc,
                    clean_opts,
                    preview
                );
            } else {
                clvk_loge!("clvk: clBuildProgram failed (rc={}, opts='{}')", rc, clean_opts);
            }
        }
        rc
    }

    pub unsafe fn create_program_with_binary(
        &self,
        bin: &[u8],
    ) -> Result<*mut c_void, cl_int> {
        let Some(create_bin) = self.create_program_with_binary else {
            return Err(CL_INVALID_BINARY);
        };
        let len = bin.len();
        let ptr_bin = bin.as_ptr();
        let mut bin_status: cl_int = CL_SUCCESS;
        let mut err: cl_int = CL_SUCCESS;
        let vk_prog = unsafe {
            create_bin(
                self.ctx,
                1,
                &self.device,
                &len,
                &ptr_bin,
                &mut bin_status,
                &mut err,
            )
        };
        if vk_prog.is_null() || err != CL_SUCCESS || bin_status != CL_SUCCESS {
            clvk_logd!(
                "clvk: rejecting program binary (len={}, bin_status={}, err={})",
                len,
                bin_status,
                err
            );
            return Err(CL_INVALID_BINARY);
        }
        // Validate by building immediately; clvk defers binary parsing until clBuildProgram.
        let rc = unsafe { self.build_vk_program(vk_prog, "") };
        if rc != CL_SUCCESS {
            unsafe {
                (self.release_program)(vk_prog);
            }
            clvk_logd!(
                "clvk: binary failed build (len={}, rc={}), returning CL_INVALID_BINARY for source fallback",
                len,
                rc
            );
            return Err(CL_INVALID_BINARY);
        }
        Ok(vk_prog)
    }

    pub unsafe fn ensure_program(&self, prog: &mut _cl_program) -> Result<*mut c_void, cl_int> {
        if prog.vk_built && !prog.vk_program.is_null() {
            return Ok(prog.vk_program);
        }
        if prog.vk_program.is_null() {
            if prog.source.is_empty() || prog.is_binary {
                return Err(CL_INVALID_PROGRAM);
            }

            let mut err: cl_int = CL_SUCCESS;
            let vk_prog = if prog.is_il {
                let Some(create_il) = self.create_program_with_il else {
                    return Err(CL_INVALID_PROGRAM);
                };
                unsafe {
                    create_il(
                        self.ctx,
                        prog.source.as_ptr().cast::<c_void>(),
                        prog.source.len(),
                        &mut err,
                    )
                }
            } else {
                let src_ptr = prog.source.as_ptr().cast::<c_char>();
                let src_len = prog.source.len();
                unsafe {
                    (self.create_program_with_source)(self.ctx, 1, &src_ptr, &src_len, &mut err)
                }
            };

            if vk_prog.is_null() || err != CL_SUCCESS {
                clvk_logw!("clvk: create_program failed (is_il={}, err={})", prog.is_il, err);
                return Err(if err != CL_SUCCESS { err } else { CL_INVALID_PROGRAM });
            }
            prog.vk_program = vk_prog;
        }

        let rc = unsafe { self.build_vk_program(prog.vk_program, &prog.build_options) };
        if rc != CL_SUCCESS {
            unsafe {
                (self.release_program)(prog.vk_program);
            }
            prog.vk_program = ptr::null_mut();
            return Err(rc);
        }

        prog.vk_built = true;
        Ok(prog.vk_program)
    }

    pub unsafe fn create_kernel_for(
        &self,
        prog: &mut _cl_program,
        name: &str,
    ) -> Result<*mut c_void, cl_int> {
        let vk_prog = unsafe { self.ensure_program(prog)? };
        let cname = CString::new(name).map_err(|_| CL_INVALID_VALUE)?;
        let mut err: cl_int = CL_SUCCESS;
        let vk_k = unsafe { (self.create_kernel)(vk_prog, cname.as_ptr(), &mut err) };
        if vk_k.is_null() || err != CL_SUCCESS {
            clvk_logw!("clvk: clCreateKernel('{}') failed (err={})", name, err);
            return Err(if err != CL_SUCCESS { err } else { CL_INVALID_KERNEL });
        }
        Ok(vk_k)
    }

    pub unsafe fn release_program_handle(&self, vk_prog: *mut c_void) {
        if !vk_prog.is_null() {
            unsafe {
                (self.release_program)(vk_prog);
            }
        }
    }

    pub unsafe fn release_kernel_handle(&self, vk_k: *mut c_void) {
        if !vk_k.is_null() {
            unsafe {
                (self.release_kernel)(vk_k);
            }
        }
    }

    pub unsafe fn release_mem_handle(&self, vk_mem: *mut c_void) {
        if !vk_mem.is_null() {
            unsafe {
                (self.release_mem_object)(vk_mem);
            }
        }
    }

    pub unsafe fn release_sampler_handle(&self, vk_s: *mut c_void) {
        if !vk_s.is_null() {
            unsafe {
                (self.release_sampler)(vk_s);
            }
        }
    }

    pub unsafe fn get_kernel_work_group_info(
        &self,
        vk_k: *mut c_void,
        param_name: cl_uint,
        param_value_size: usize,
        param_value: *mut c_void,
        param_value_size_ret: *mut usize,
    ) -> cl_int {
        unsafe {
            (self.get_kernel_work_group_info)(
                vk_k,
                self.device,
                param_name,
                param_value_size,
                param_value,
                param_value_size_ret,
            )
        }
    }

    unsafe fn ensure_vk_mem(&self, mem: &mut _cl_mem) -> Result<*mut c_void, cl_int> {
        if !mem.vk_mem.is_null() {
            return Ok(mem.vk_mem);
        }
        let mut err: cl_int = CL_SUCCESS;
        let vk_mem = if mem.image {
            let desc = cl_image_desc {
                image_type: CL_MEM_OBJECT_IMAGE2D,
                image_width: mem.width.max(1),
                image_height: mem.height.max(1),
                image_depth: 1,
                image_array_size: 1,
                image_row_pitch: 0,
                image_slice_pitch: 0,
                num_mip_levels: 0,
                num_samples: 0,
                mem_object: ptr::null_mut(),
            };
            unsafe {
                (self.create_image)(
                    self.ctx,
                    CL_MEM_READ_WRITE,
                    &mem.format,
                    &desc,
                    ptr::null_mut(),
                    &mut err,
                )
            }
        } else {
            unsafe {
                (self.create_buffer)(
                    self.ctx,
                    CL_MEM_READ_WRITE,
                    mem.size.max(1),
                    ptr::null_mut(),
                    &mut err,
                )
            }
        };
        if vk_mem.is_null() || err != CL_SUCCESS {
            clvk_loge!(
                "clvk: create_{} failed (size={}, {}x{}, err={})",
                if mem.image { "image" } else { "buffer" },
                mem.size,
                mem.width,
                mem.height,
                err
            );
            return Err(if err != CL_SUCCESS { err } else { CL_INVALID_VALUE });
        }
        mem.vk_mem = vk_mem;
        Ok(vk_mem)
    }

    unsafe fn ensure_vk_sampler(&self, s: &mut _cl_sampler) -> Result<*mut c_void, cl_int> {
        if !s.vk_sampler.is_null() {
            return Ok(s.vk_sampler);
        }
        let mut err: cl_int = CL_SUCCESS;
        let vk_s = unsafe {
            (self.create_sampler)(self.ctx, s.normalized, s.addressing, s.filter, &mut err)
        };
        if vk_s.is_null() || err != CL_SUCCESS {
            return Err(if err != CL_SUCCESS { err } else { CL_INVALID_VALUE });
        }
        s.vk_sampler = vk_s;
        Ok(vk_s)
    }

    pub unsafe fn dispatch_kernel(
        &self,
        kern: &_cl_kernel,
        dims: cl_uint,
        global_offset: *const usize,
        global: *const usize,
        local: *const usize,
    ) -> cl_int {
        let vk_k = kern.vk_kernel;
        if vk_k.is_null() {
            return CL_INVALID_KERNEL;
        }
        let _guard = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut touched_mems: Vec<*mut _cl_mem> = Vec::new();

        for (&idx, arg) in &kern.args {
            if let Some(bytes) = &arg.data {
                if bytes.len() == std::mem::size_of::<usize>() {
                    let mut raw_ptr_bytes = [0u8; std::mem::size_of::<usize>()];
                    raw_ptr_bytes.copy_from_slice(bytes);
                    let addr = usize::from_ne_bytes(raw_ptr_bytes);
                    if addr != 0 && is_live_mem(addr) {
                        let mem_ptr = addr as *mut _cl_mem;
                        let mem = unsafe { &mut *mem_ptr };
                        let vk_mem = match unsafe { self.ensure_vk_mem(mem) } {
                            Ok(v) => v,
                            Err(e) => return e,
                        };
                        if !mem.base.is_null() {
                            let rc = if mem.image {
                                let origin = [0usize, 0, 0];
                                let region = [mem.width.max(1), mem.height.max(1), 1];
                                unsafe {
                                    (self.enqueue_write_image)(
                                        self.queue,
                                        vk_mem,
                                        CL_TRUE,
                                        origin.as_ptr(),
                                        region.as_ptr(),
                                        mem.row_pitch,
                                        0,
                                        mem.base.cast::<c_void>(),
                                        0,
                                        ptr::null(),
                                        ptr::null_mut(),
                                    )
                                }
                            } else if mem.size > 0 {
                                unsafe {
                                    (self.enqueue_write_buffer)(
                                        self.queue,
                                        vk_mem,
                                        CL_TRUE,
                                        0,
                                        mem.size,
                                        mem.base.cast::<c_void>(),
                                        0,
                                        ptr::null(),
                                        ptr::null_mut(),
                                    )
                                }
                            } else {
                                CL_SUCCESS
                            };
                            if rc != CL_SUCCESS {
                                clvk_loge!("clvk: host->gpu upload failed for arg {} (rc={})", idx, rc);
                                return rc;
                            }
                        }
                        let rc = unsafe {
                            (self.set_kernel_arg)(
                                vk_k,
                                idx,
                                std::mem::size_of::<*mut c_void>(),
                                (&vk_mem as *const *mut c_void).cast::<c_void>(),
                            )
                        };
                        if rc != CL_SUCCESS {
                            return rc;
                        }
                        if (mem.flags & CL_MEM_READ_ONLY) == 0 {
                            touched_mems.push(mem_ptr);
                        }
                        continue;
                    }
                    if addr != 0 && is_live_sampler(addr) {
                        let s_ptr = addr as *mut _cl_sampler;
                        let s = unsafe { &mut *s_ptr };
                        let vk_s = match unsafe { self.ensure_vk_sampler(s) } {
                            Ok(v) => v,
                            Err(e) => return e,
                        };
                        let rc = unsafe {
                            (self.set_kernel_arg)(
                                vk_k,
                                idx,
                                std::mem::size_of::<*mut c_void>(),
                                (&vk_s as *const *mut c_void).cast::<c_void>(),
                            )
                        };
                        if rc != CL_SUCCESS {
                            return rc;
                        }
                        continue;
                    }
                }
                let rc = unsafe {
                    (self.set_kernel_arg)(
                        vk_k,
                        idx,
                        bytes.len(),
                        bytes.as_ptr().cast::<c_void>(),
                    )
                };
                if rc != CL_SUCCESS {
                    return rc;
                }
            } else {
                // Local memory argument (value == NULL, size > 0).
                let rc = unsafe { (self.set_kernel_arg)(vk_k, idx, arg.size, ptr::null()) };
                if rc != CL_SUCCESS {
                    return rc;
                }
            }
        }

        let rc = unsafe {
            (self.enqueue_nd_range_kernel)(
                self.queue,
                vk_k,
                dims,
                global_offset,
                global,
                local,
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if rc != CL_SUCCESS {
            clvk_loge!("clvk: clEnqueueNDRangeKernel('{}') failed (rc={})", kern.name, rc);
            return rc;
        }
        let rc = unsafe { (self.finish)(self.queue) };
        if rc != CL_SUCCESS {
            return rc;
        }

        for mem_ptr in touched_mems {
            let mem = unsafe { &*mem_ptr };
            if mem.base.is_null() || mem.vk_mem.is_null() {
                continue;
            }
            let rc = if mem.image {
                let origin = [0usize, 0, 0];
                let region = [mem.width.max(1), mem.height.max(1), 1];
                unsafe {
                    (self.enqueue_read_image)(
                        self.queue,
                        mem.vk_mem,
                        CL_TRUE,
                        origin.as_ptr(),
                        region.as_ptr(),
                        mem.row_pitch,
                        0,
                        mem.base.cast::<c_void>(),
                        0,
                        ptr::null(),
                        ptr::null_mut(),
                    )
                }
            } else if mem.size > 0 {
                unsafe {
                    (self.enqueue_read_buffer)(
                        self.queue,
                        mem.vk_mem,
                        CL_TRUE,
                        0,
                        mem.size,
                        mem.base.cast::<c_void>(),
                        0,
                        ptr::null(),
                        ptr::null_mut(),
                    )
                }
            } else {
                CL_SUCCESS
            };
            if rc != CL_SUCCESS {
                clvk_loge!("clvk: gpu->host readback failed (rc={})", rc);
                return rc;
            }
        }
        CL_SUCCESS
    }
}
