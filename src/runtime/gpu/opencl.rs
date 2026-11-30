//! Real OpenCL compute layer (Proxicord Universal Compute Runtime — real
//! acceleration campaign).
//!
//! This module loads the system OpenCL loader (`OpenCL.dll` on Windows,
//! `libOpenCL.so.1` elsewhere), enumerates platforms and devices, and — when
//! a compute-capable device exists — creates a context + command queue and
//! JIT-compiles the PQ ADC scan kernel from embedded OpenCL C source, then
//! executes it on the device. Everything here is REAL execution: device
//! properties come from `clGetDeviceInfo`, kernel availability is proven by
//! an actual `clBuildProgram` + `clEnqueueNDRangeKernel`, and the timings the
//! calibration layer stores come from real kernel runs.
//!
//! Design rules:
//! - Zero hard dependency: if no loader exists, `enumerate_devices()` returns
//!   `[]` and `OpenClContext::init` returns `Err` — the runtime falls back to
//!   the golden CPU path transparently.
//! - The loader is loaded once per process (`OnceLock`); discovery is cached.
//! - No unsafe code escapes this module: every entry point is safe and
//!   returns `Result`/`Vec`, never panics on device quirks.
//! - `L2_GPU_DISABLE=1` skips OpenCL entirely (forces the CPU production
//!   path).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::Instant;

// ---------------------------------------------------------------------------
// OpenCL constants (Khronos opencl.h values; only the subset we use)
// ---------------------------------------------------------------------------

pub const CL_SUCCESS: i32 = 0;
pub const CL_DEVICE_NOT_FOUND: i32 = -1;
pub const CL_DEVICE_NOT_AVAILABLE: i32 = -2;
pub const CL_COMPILER_NOT_AVAILABLE: i32 = -3;
pub const CL_MEM_OBJECT_ALLOCATION_FAILURE: i32 = -4;
pub const CL_OUT_OF_RESOURCES: i32 = -5;
pub const CL_OUT_OF_HOST_MEMORY: i32 = -6;
pub const CL_INVALID_VALUE: i32 = -30;
pub const CL_BUILD_PROGRAM_FAILURE: i32 = -11;
pub const CL_INVALID_DEVICE: i32 = -33;
pub const CL_INVALID_KERNEL_NAME: i32 = -46;

// Khronos opencl.h: CPU=2, GPU=4, ACCELERATOR=8, DEFAULT=1 (OpenCL 1.x/2.x).
pub const CL_DEVICE_TYPE_DEFAULT: u64 = 1 << 0;
pub const CL_DEVICE_TYPE_CPU: u64 = 1 << 1;
pub const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
pub const CL_DEVICE_TYPE_ACCELERATOR: u64 = 1 << 3;

pub const CL_PLATFORM_NAME: u32 = 0x0902;
pub const CL_PLATFORM_VENDOR: u32 = 0x0903;
pub const CL_DEVICE_TYPE: u32 = 0x1000;
pub const CL_DEVICE_VENDOR_ID: u32 = 0x1001;
pub const CL_DEVICE_MAX_COMPUTE_UNITS: u32 = 0x1002;
pub const CL_DEVICE_MAX_CLOCK_FREQUENCY: u32 = 0x1003;
pub const CL_DEVICE_GLOBAL_MEM_SIZE: u32 = 0x101F;
pub const CL_DEVICE_NAME: u32 = 0x102B;
pub const CL_DEVICE_VENDOR: u32 = 0x102C;
pub const CL_DEVICE_EXTENSIONS: u32 = 0x1030;
pub const CL_DEVICE_HOST_UNIFIED_MEMORY: u32 = 0x1035;

pub const CL_CONTEXT_PLATFORM: usize = 0x1084;
pub const CL_MEM_READ_ONLY: u64 = 1 << 1;
pub const CL_MEM_WRITE_ONLY: u64 = 1 << 2;
pub const CL_MEM_READ_WRITE: u64 = 1 << 0;
pub const CL_TRUE: u32 = 1;
pub const CL_FALSE: u32 = 0;
pub const CL_QUEUE_PROFILING_ENABLE: u64 = 1 << 1;

pub const CL_PROGRAM_BUILD_STATUS: u32 = 0x1181;
pub const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;

// ---------------------------------------------------------------------------
// Library loading (Windows: LoadLibraryW; Unix: dlopen) — process-lifetime
// ---------------------------------------------------------------------------

struct LibHandle {
    #[cfg(windows)]
    module: isize,
    #[cfg(unix)]
    handle: *mut c_void,
}

// The unix handle is an opaque dlopen token: the loader is process-lifetime
// (nothing ever dlcloses it), and dlsym is thread-safe — the handle may be
// SHARED across threads (it lives in a `OnceLock` static below). Windows'
// HMODULE (isize) is trivially Send+Sync; the raw-pointer unix form needs the
// explicit opt-in. First unix-compile fix (the linux export lane).
#[cfg(unix)]
unsafe impl Send for LibHandle {}
#[cfg(unix)]
unsafe impl Sync for LibHandle {}

impl LibHandle {
    fn load(name: &str) -> Option<Self> {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
            let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
            let module = unsafe { LoadLibraryW(wide.as_ptr()) };
            if module == 0 {
                return None;
            }
            let _ = GetProcAddress;
            Some(LibHandle { module })
        }
        #[cfg(unix)]
        {
            extern "C" {
                fn dlopen(filename: *const std::ffi::c_char, flags: std::ffi::c_int)
                    -> *mut c_void;
            }
            const RTLD_NOW: std::ffi::c_int = 2;
            let cname = std::ffi::CString::new(name).ok()?;
            let handle = unsafe { dlopen(cname.as_ptr(), RTLD_NOW) };
            if handle.is_null() {
                return None;
            }
            Some(LibHandle { handle })
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = name;
            None
        }
    }

    fn sym(&self, name: &str) -> usize {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
            let cname = std::ffi::CString::new(name).ok().unwrap_or_default();
            let p = unsafe { GetProcAddress(self.module, cname.as_ptr() as *const u8) };
            p.map_or(0, |f| f as usize)
        }
        #[cfg(unix)]
        {
            extern "C" {
                fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
            }
            let cname = std::ffi::CString::new(name).ok().unwrap_or_default();
            unsafe { dlsym(self.handle, cname.as_ptr()) as usize }
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = name;
            0
        }
    }
}

/// Fetch one OpenCL entry point; `None` when the loader lacks it (older
/// drivers). Casting a pointer-sized integer to a fn pointer is sound when
/// the address came from `GetProcAddress`/`dlsym` for the exact signature.
unsafe fn sym<T>(lib: &LibHandle, name: &str) -> Option<T> {
    let addr = lib.sym(name);
    if addr == 0 {
        return None;
    }
    Some(std::mem::transmute_copy(&addr))
}

/// OpenCL error -> human text.
pub fn cl_strerror(code: i32) -> String {
    let known = match code {
        0 => "CL_SUCCESS",
        -1 => "CL_DEVICE_NOT_FOUND",
        -2 => "CL_DEVICE_NOT_AVAILABLE",
        -3 => "CL_COMPILER_NOT_AVAILABLE",
        -4 => "CL_MEM_OBJECT_ALLOCATION_FAILURE",
        -5 => "CL_OUT_OF_RESOURCES",
        -6 => "CL_OUT_OF_HOST_MEMORY",
        -7 => "CL_PROFILING_INFO_NOT_AVAILABLE",
        -8 => "CL_MEM_COPY_OVERLAP",
        -9 => "CL_IMAGE_FORMAT_MISMATCH",
        -10 => "CL_IMAGE_FORMAT_NOT_SUPPORTED",
        -11 => "CL_BUILD_PROGRAM_FAILURE",
        -12 => "CL_MAP_FAILURE",
        -13 => "CL_MISALIGNED_SUB_BUFFER_OFFSET",
        -14 => "CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST",
        -15 => "CL_COMPILE_PROGRAM_FAILURE",
        -16 => "CL_LINKER_NOT_AVAILABLE",
        -17 => "CL_LINK_PROGRAM_FAILURE",
        -18 => "CL_DEVICE_PARTITION_FAILED",
        -19 => "CL_KERNEL_ARG_INFO_NOT_AVAILABLE",
        -30 => "CL_INVALID_VALUE",
        -31 => "CL_INVALID_DEVICE_TYPE",
        -32 => "CL_INVALID_PLATFORM",
        -33 => "CL_INVALID_DEVICE",
        -34 => "CL_INVALID_CONTEXT",
        -35 => "CL_INVALID_QUEUE_PROPERTIES",
        -36 => "CL_INVALID_COMMAND_QUEUE",
        -37 => "CL_INVALID_HOST_PTR",
        -38 => "CL_INVALID_MEM_OBJECT",
        -39 => "CL_INVALID_IMAGE_FORMAT_DESCRIPTOR",
        -40 => "CL_INVALID_IMAGE_SIZE",
        -41 => "CL_INVALID_SAMPLER",
        -42 => "CL_INVALID_BINARY",
        -43 => "CL_INVALID_BUILD_OPTIONS",
        -44 => "CL_INVALID_PROGRAM",
        -45 => "CL_INVALID_PROGRAM_EXECUTABLE",
        -46 => "CL_INVALID_KERNEL_NAME",
        -47 => "CL_INVALID_KERNEL_DEFINITION",
        -48 => "CL_INVALID_KERNEL",
        -49 => "CL_INVALID_ARG_INDEX",
        -50 => "CL_INVALID_ARG_VALUE",
        -51 => "CL_INVALID_ARG_SIZE",
        -52 => "CL_INVALID_KERNEL_ARGS",
        -53 => "CL_INVALID_WORK_DIMENSION",
        -54 => "CL_INVALID_WORK_GROUP_SIZE",
        -55 => "CL_INVALID_WORK_ITEM_SIZE",
        -56 => "CL_INVALID_GLOBAL_OFFSET",
        -57 => "CL_INVALID_EVENT_WAIT_LIST",
        -58 => "CL_INVALID_EVENT",
        -59 => "CL_INVALID_OPERATION",
        -60 => "CL_INVALID_GL_OBJECT",
        -61 => "CL_INVALID_BUFFER_SIZE",
        -62 => "CL_INVALID_MIP_LEVEL",
        -63 => "CL_INVALID_GLOBAL_WORK_SIZE",
        -64 => "CL_INVALID_PROPERTY",
        -65 => "CL_INVALID_IMAGE_DESCRIPTOR",
        -66 => "CL_INVALID_COMPILER_OPTIONS",
        -67 => "CL_INVALID_LINKER_OPTIONS",
        -68 => "CL_INVALID_DEVICE_PARTITION_COUNT",
        _ => "CL_UNKNOWN_ERROR",
    };
    format!("{known} ({code})")
}

// ---------------------------------------------------------------------------
// Loader facade
// ---------------------------------------------------------------------------

/// The loaded OpenCL entry points (one per function we use).
struct OpenClLoader {
    _lib: LibHandle,
    get_platform_ids: unsafe extern "C" fn(u32, *mut usize, *mut u32) -> i32,
    get_platform_info: unsafe extern "C" fn(usize, u32, usize, *mut c_void, *mut usize) -> i32,
    get_device_ids: unsafe extern "C" fn(usize, u64, u32, *mut usize, *mut u32) -> i32,
    get_device_info: unsafe extern "C" fn(usize, u32, usize, *mut c_void, *mut usize) -> i32,
    create_context:
        unsafe extern "C" fn(*const usize, u32, *const usize, usize, usize, *mut i32) -> usize,
    create_command_queue_with_props:
        Option<unsafe extern "C" fn(usize, usize, *const u64, *mut i32) -> usize>,
    create_command_queue: Option<unsafe extern "C" fn(usize, usize, u64, *mut i32) -> usize>,
    create_program_with_source: unsafe extern "C" fn(
        usize,
        u32,
        *const *const std::ffi::c_char,
        *const usize,
        *mut i32,
    ) -> usize,
    build_program: unsafe extern "C" fn(
        usize,
        u32,
        *const usize,
        *const std::ffi::c_char,
        usize,
        usize,
    ) -> i32,
    get_program_build_info:
        unsafe extern "C" fn(usize, usize, u32, usize, *mut c_void, *mut usize) -> i32,
    create_kernel: unsafe extern "C" fn(usize, *const std::ffi::c_char, *mut i32) -> usize,
    set_kernel_arg: unsafe extern "C" fn(usize, u32, usize, *const c_void) -> i32,
    create_buffer: unsafe extern "C" fn(usize, u64, usize, *mut c_void, *mut i32) -> usize,
    enqueue_write_buffer: unsafe extern "C" fn(
        usize,
        usize,
        u32,
        usize,
        usize,
        *const c_void,
        u32,
        *const usize,
        *mut usize,
    ) -> i32,
    enqueue_read_buffer: unsafe extern "C" fn(
        usize,
        usize,
        u32,
        usize,
        usize,
        *mut c_void,
        u32,
        *const usize,
        *mut usize,
    ) -> i32,
    enqueue_ndrange_kernel: unsafe extern "C" fn(
        usize,
        usize,
        u32,
        *const usize,
        *const usize,
        *const usize,
        u32,
        *const usize,
        *mut usize,
    ) -> i32,
    finish: unsafe extern "C" fn(usize) -> i32,
    release_mem_object: unsafe extern "C" fn(usize) -> i32,
    release_program: unsafe extern "C" fn(usize) -> i32,
    release_kernel: unsafe extern "C" fn(usize) -> i32,
    release_command_queue: unsafe extern "C" fn(usize) -> i32,
    release_context: unsafe extern "C" fn(usize) -> i32,
}

/// Load the OpenCL loader once per process. `None` when the platform has no
/// OpenCL runtime (the normal answer on machines without GPU drivers).
fn loader() -> Option<&'static OpenClLoader> {
    static LOADER: OnceLock<Option<OpenClLoader>> = OnceLock::new();
    LOADER
        .get_or_init(|| {
            if std::env::var("L2_GPU_DISABLE")
                .map(|v| v == "1")
                .unwrap_or(false)
            {
                return None;
            }
            let lib = LibHandle::load("OpenCL.dll")
                .or_else(|| LibHandle::load("libOpenCL.so.1"))
                .or_else(|| LibHandle::load("libOpenCL.so"))?;
            // SAFETY: every symbol is fetched by exact name from the real
            // OpenCL loader; the cast is the documented way to obtain entry
            // points. Failure of any symbol means the loader is unusable.
            let get_platform_ids = unsafe { sym(&lib, "clGetPlatformIDs")? };
            let get_platform_info = unsafe { sym(&lib, "clGetPlatformInfo")? };
            let get_device_ids = unsafe { sym(&lib, "clGetDeviceIDs")? };
            let get_device_info = unsafe { sym(&lib, "clGetDeviceInfo")? };
            let create_context = unsafe { sym(&lib, "clCreateContext")? };
            let create_command_queue_with_props =
                unsafe { sym(&lib, "clCreateCommandQueueWithProperties") };
            let create_command_queue = unsafe { sym(&lib, "clCreateCommandQueue") };
            let create_program_with_source = unsafe { sym(&lib, "clCreateProgramWithSource")? };
            let build_program = unsafe { sym(&lib, "clBuildProgram")? };
            let get_program_build_info = unsafe { sym(&lib, "clGetProgramBuildInfo")? };
            let create_kernel = unsafe { sym(&lib, "clCreateKernel")? };
            let set_kernel_arg = unsafe { sym(&lib, "clSetKernelArg")? };
            let create_buffer = unsafe { sym(&lib, "clCreateBuffer")? };
            let enqueue_write_buffer = unsafe { sym(&lib, "clEnqueueWriteBuffer")? };
            let enqueue_read_buffer = unsafe { sym(&lib, "clEnqueueReadBuffer")? };
            let enqueue_ndrange_kernel = unsafe { sym(&lib, "clEnqueueNDRangeKernel")? };
            let finish = unsafe { sym(&lib, "clFinish")? };
            let release_mem_object = unsafe { sym(&lib, "clReleaseMemObject")? };
            let release_program = unsafe { sym(&lib, "clReleaseProgram")? };
            let release_kernel = unsafe { sym(&lib, "clReleaseKernel")? };
            let release_command_queue = unsafe { sym(&lib, "clReleaseCommandQueue")? };
            let release_context = unsafe { sym(&lib, "clReleaseContext")? };
            Some(OpenClLoader {
                _lib: lib,
                get_platform_ids,
                get_platform_info,
                get_device_ids,
                get_device_info,
                create_context,
                create_command_queue_with_props,
                create_command_queue,
                create_program_with_source,
                build_program,
                get_program_build_info,
                create_kernel,
                set_kernel_arg,
                create_buffer,
                enqueue_write_buffer,
                enqueue_read_buffer,
                enqueue_ndrange_kernel,
                finish,
                release_mem_object,
                release_program,
                release_kernel,
                release_command_queue,
                release_context,
            })
        })
        .as_ref()
}

// ---------------------------------------------------------------------------
// Safe wrappers
// ---------------------------------------------------------------------------

fn string_info<F>(f: &F) -> Result<String, String>
where
    // (param_value_size, param_value, param_value_size_ret) — the size is
    // passed explicitly so the fill call uses the buffer length, never the
    // (zero-initialized) return-size slot.
    F: Fn(usize, *mut c_void, *mut usize) -> i32,
{
    let mut size: usize = 0;
    let r = f(0, std::ptr::null_mut(), &mut size);
    if r != CL_SUCCESS || size == 0 {
        return Err(cl_strerror(r));
    }
    let mut buf = vec![0u8; size];
    let mut got: usize = 0;
    let r = f(size, buf.as_mut_ptr() as *mut c_void, &mut got);
    if r != CL_SUCCESS {
        return Err(cl_strerror(r));
    }
    // The string is NUL-terminated; trim trailing NULs and whitespace.
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    Ok(String::from_utf8_lossy(&buf[..end]).trim().to_string())
}

/// One enumerated OpenCL device with its real properties.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenClDevice {
    pub platform_id: usize,
    pub device_id: usize,
    pub platform_vendor: String,
    pub name: String,
    pub vendor: String,
    pub device_type: u64,
    pub max_compute_units: u64,
    pub clock_mhz: u64,
    pub global_mem_bytes: u64,
    pub unified_memory: bool,
}

impl OpenClDevice {
    /// A stable identity string for calibration/fingerprint binding.
    pub fn id_string(&self) -> String {
        format!(
            "opencl|{}|{}|{}|{}|{}|{}",
            self.vendor,
            self.name,
            self.device_type,
            self.max_compute_units,
            self.clock_mhz,
            self.unified_memory
        )
    }

    /// GPU or accelerator-class devices are compute targets; CPU-class OpenCL
    /// devices are ignored by the backend (the golden CPU path is faster).
    pub fn is_compute_device(&self) -> bool {
        self.device_type & (CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR) != 0
    }

    pub fn type_name(&self) -> &'static str {
        if self.device_type & CL_DEVICE_TYPE_GPU != 0 {
            "gpu"
        } else if self.device_type & CL_DEVICE_TYPE_ACCELERATOR != 0 {
            "accelerator"
        } else if self.device_type & CL_DEVICE_TYPE_CPU != 0 {
            "cpu"
        } else {
            "other"
        }
    }
}

/// Enumerate every OpenCL platform/device on the host (real `clGetDeviceInfo`
/// values, never estimates). Returns `[]` when there is no loader/device.
pub fn enumerate_devices() -> Vec<OpenClDevice> {
    let Some(l) = loader() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    // SAFETY: all calls below follow the OpenCL ABI exactly; every pointer is
    // sized correctly, and failure paths return early with no cleanup needed
    // for enumeration (no resources created).
    unsafe {
        let mut nplatforms: u32 = 0;
        if (l.get_platform_ids)(0, std::ptr::null_mut(), &mut nplatforms) != CL_SUCCESS
            || nplatforms == 0
        {
            return out;
        }
        let mut platforms = vec![0usize; nplatforms as usize];
        if (l.get_platform_ids)(nplatforms, platforms.as_mut_ptr(), &mut nplatforms) != CL_SUCCESS {
            return out;
        }
        for &platform in &platforms {
            let platform_vendor = string_info(&|sz, buf, size_ret| {
                (l.get_platform_info)(platform, CL_PLATFORM_VENDOR, sz, buf, size_ret)
            })
            .unwrap_or_default();
            let platform_name = string_info(&|sz, buf, size_ret| {
                (l.get_platform_info)(platform, CL_PLATFORM_NAME, sz, buf, size_ret)
            })
            .unwrap_or_default();
            let mut ndevs: u32 = 0;
            if (l.get_device_ids)(platform, u64::MAX, 0, std::ptr::null_mut(), &mut ndevs)
                != CL_SUCCESS
                || ndevs == 0
            {
                continue;
            }
            let mut devs = vec![0usize; ndevs as usize];
            if (l.get_device_ids)(platform, u64::MAX, ndevs, devs.as_mut_ptr(), &mut ndevs)
                != CL_SUCCESS
            {
                continue;
            }
            for &dev in &devs {
                let name = string_info(&|sz, buf, size_ret| {
                    (l.get_device_info)(dev, CL_DEVICE_NAME, sz, buf, size_ret)
                })
                .unwrap_or_default();
                let vendor = string_info(&|sz, buf, size_ret| {
                    (l.get_device_info)(dev, CL_DEVICE_VENDOR, sz, buf, size_ret)
                })
                .unwrap_or_default();
                let mut dev_type: u64 = 0;
                (l.get_device_info)(
                    dev,
                    CL_DEVICE_TYPE,
                    std::mem::size_of::<u64>(),
                    &mut dev_type as *mut u64 as *mut c_void,
                    std::ptr::null_mut(),
                );
                let mut units: u64 = 0;
                (l.get_device_info)(
                    dev,
                    CL_DEVICE_MAX_COMPUTE_UNITS,
                    std::mem::size_of::<u64>(),
                    &mut units as *mut u64 as *mut c_void,
                    std::ptr::null_mut(),
                );
                let mut clock: u64 = 0;
                (l.get_device_info)(
                    dev,
                    CL_DEVICE_MAX_CLOCK_FREQUENCY,
                    std::mem::size_of::<u64>(),
                    &mut clock as *mut u64 as *mut c_void,
                    std::ptr::null_mut(),
                );
                let mut mem: u64 = 0;
                (l.get_device_info)(
                    dev,
                    CL_DEVICE_GLOBAL_MEM_SIZE,
                    std::mem::size_of::<u64>(),
                    &mut mem as *mut u64 as *mut c_void,
                    std::ptr::null_mut(),
                );
                let mut unified: u32 = 0;
                (l.get_device_info)(
                    dev,
                    CL_DEVICE_HOST_UNIFIED_MEMORY,
                    std::mem::size_of::<u32>(),
                    &mut unified as *mut u32 as *mut c_void,
                    std::ptr::null_mut(),
                );
                out.push(OpenClDevice {
                    platform_id: platform,
                    device_id: dev,
                    platform_vendor: platform_vendor.clone(),
                    name,
                    vendor,
                    device_type: dev_type,
                    max_compute_units: units,
                    clock_mhz: clock,
                    global_mem_bytes: mem,
                    unified_memory: unified != 0,
                });
            }
            let _ = platform_name;
        }
    }
    out
}

/// The best compute device (GPU/accelerator with the most compute units, then
/// most memory) — the device the OpenCL backend targets. `None` when no
/// compute-capable device exists.
pub fn best_compute_device() -> Option<OpenClDevice> {
    enumerate_devices()
        .into_iter()
        .filter(|d| d.is_compute_device())
        .max_by(|a, b| {
            a.max_compute_units
                .cmp(&b.max_compute_units)
                .then(a.global_mem_bytes.cmp(&b.global_mem_bytes))
        })
}

// ---------------------------------------------------------------------------
// PQ scan kernel (OpenCL C, embedded — JIT-compiled by the device runtime)
// ---------------------------------------------------------------------------

/// PQ ADC scan over probed IVF lists with plane-major uniform-8-bit codes.
///
/// Semantics mirror `scan_planes_avx2` exactly, including the per-vector
/// accumulation order (a0 = planes 0,4,8,..; a1 = 1,5,9,..; a2 = 2,6,10,..;
/// a3 = 3,7,11,..; final `(a0+a1)+(a2+a3)`) so the produced distances are
/// bit-identical to the golden AVX2 path for vectors processed by the SIMD
/// lane (the scalar tail uses the same sequential order).
///
/// Layout (matches `IvfIndex`): `codes` is the flat `list_codes()` buffer;
/// list `l` occupies `[code_off[l], code_off[l]+nsub*len[l])` with plane `s`
/// at `code_off[l] + s*len[l]`. `ids` is the flat `list_ids()` buffer; list
/// `l`'s ids start at `id_off[l]`. `prefix` is the cumulative per-list size
/// (`prefix[0]=0`, `prefix[l+1]=prefix[l]+len[l]`).
pub const PQ_SCAN_SRC: &str = r#"
__kernel void pq_scan(
    __global const float* lut,
    __global const uchar* codes,
    __global const uint* code_off,
    __global const uint* lens,
    __global const uint* id_off,
    __global const uint* prefix,
    __global const uint* ids,
    __global float* out_dist,
    __global uint* out_id,
    int nsub,
    int nprobe)
{
    int gid = get_global_id(0);
    int lo = 0, hi = nprobe - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if ((int)prefix[mid + 1] <= gid) { lo = mid + 1; } else { hi = mid; }
    }
    int l = lo;
    int j = gid - (int)prefix[l];
    int L = (int)lens[l];
    int off = (int)code_off[l] + j;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int s = 0;
    for (; s + 4 <= nsub; s += 4) {
        a0 += lut[s * 256 + codes[off + s * L]];
        a1 += lut[(s + 1) * 256 + codes[off + (s + 1) * L]];
        a2 += lut[(s + 2) * 256 + codes[off + (s + 2) * L]];
        a3 += lut[(s + 3) * 256 + codes[off + (s + 3) * L]];
    }
    for (; s < nsub; s++) {
        a0 += lut[s * 256 + codes[off + s * L]];
    }
    out_dist[gid] = (a0 + a1) + (a2 + a3);
    out_id[gid] = ids[id_off[l] + j];
}
"#;

/// Batched PQ ADC scan: `nq` queries in ONE kernel launch. The index codes
/// and ids buffers are uploaded once per batch (amortized across queries);
/// each query contributes its own LUT slice `[q*nsub*256 .. (q+1)*nsub*256)`
/// and its own probe metadata. `q_offsets` is the cumulative scanned-vector
/// count (`q_offsets[0]=0`, `q_offsets[q+1]=q_offsets[q]+vecs(q)`), so global
/// work-item `gid` maps to (query q, local index j). Per-query metadata is
/// padded to `nprobe` slots with zero-length lists whose prefix entries equal
/// the query total, so the per-query list binary search never lands on a pad
/// slot. Distances follow the same AVX2 plane order as `pq_scan`.
pub const PQ_SCAN_BATCH_SRC: &str = r#"
__kernel void pq_scan_batch(
    __global const float* lut_batch,
    __global const uchar* codes,
    __global const uint* code_off,
    __global const uint* lens,
    __global const uint* id_off,
    __global const uint* prefix,
    __global const uint* q_offsets,
    __global const uint* ids,
    __global float* out_dist,
    __global uint* out_id,
    int nsub,
    int nprobe,
    int nq)
{
    int gid = get_global_id(0);
    int q = 0, lo = 0, hi = nq - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if ((int)q_offsets[mid] <= gid) { lo = mid; } else { hi = mid - 1; }
    }
    q = lo;
    int j = gid - (int)q_offsets[q];
    int base = q * (nprobe + 1);
    int l = 0;
    lo = 0; hi = nprobe - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if ((int)prefix[base + mid + 1] <= j) { lo = mid + 1; } else { hi = mid; }
    }
    l = lo;
    int jj = j - (int)prefix[base + l];
    int L = (int)lens[q * nprobe + l];
    int off = (int)code_off[q * nprobe + l] + jj;
    int lutbase = q * nsub * 256;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int s = 0;
    for (; s + 4 <= nsub; s += 4) {
        a0 += lut_batch[lutbase + s * 256 + codes[off + s * L]];
        a1 += lut_batch[lutbase + (s + 1) * 256 + codes[off + (s + 1) * L]];
        a2 += lut_batch[lutbase + (s + 2) * 256 + codes[off + (s + 2) * L]];
        a3 += lut_batch[lutbase + (s + 3) * 256 + codes[off + (s + 3) * L]];
    }
    for (; s < nsub; s++) {
        a0 += lut_batch[lutbase + s * 256 + codes[off + s * L]];
    }
    out_dist[gid] = (a0 + a1) + (a2 + a3);
    out_id[gid] = ids[id_off[q * nprobe + l] + jj];
}
"#;

// ---------------------------------------------------------------------------
// Context: context + queue + JIT program + persistent buffers
// ---------------------------------------------------------------------------

/// A live OpenCL execution context bound to one device, with the PQ scan
/// kernel built and a smoke test executed (kernels are proven, not assumed).
pub struct OpenClContext {
    pub device: OpenClDevice,
    context: usize,
    queue: usize,
    program: usize,
    kernel: usize,
    kernel_batch: usize,
    // Persistent device buffers (grown on demand) -> steady-state search is
    // allocation-free after warmup.
    lut_buf: usize,
    codes_buf: usize,
    code_off_buf: usize,
    lens_buf: usize,
    id_off_buf: usize,
    prefix_buf: usize,
    ids_buf: usize,
    out_buf: usize,
    out2_buf: usize,
    q_off_buf: usize,
    lut_cap: usize,
    codes_cap: usize,
    code_off_cap: usize,
    lens_cap: usize,
    id_off_cap: usize,
    prefix_cap: usize,
    ids_cap: usize,
    out_cap: usize,
    out2_cap: usize,
    q_off_cap: usize,
    build_log: String,
}

impl OpenClContext {
    /// Create the context + queue and JIT-build the PQ scan kernel on
    /// `device`, then execute a 1-element smoke run to prove the kernels
    /// actually execute. `Err` carries the driver's build log when relevant.
    pub fn init(device: &OpenClDevice) -> Result<Self, String> {
        let l = loader().ok_or_else(|| "OpenCL loader not available".to_string())?;
        // SAFETY: ABI-correct OpenCL calls; all resources are owned by this
        // struct and released in Drop.
        unsafe {
            // Context bound to the device's platform.
            let props = [CL_CONTEXT_PLATFORM, device.platform_id, 0];
            let mut err: i32 = 0;
            let context = (l.create_context)(props.as_ptr(), 1, &device.device_id, 0, 0, &mut err);
            if err != CL_SUCCESS || context == 0 {
                return Err(format!("clCreateContext failed: {}", cl_strerror(err)));
            }
            // Queue: prefer properties API (OpenCL 2.0+), fall back to legacy.
            let mut queue: usize = 0;
            let props_q = [CL_QUEUE_PROFILING_ENABLE, 0];
            if let Some(f) = l.create_command_queue_with_props {
                let mut qerr: i32 = 0;
                queue = f(context, device.device_id, props_q.as_ptr(), &mut qerr);
                if qerr != CL_SUCCESS || queue == 0 {
                    queue = 0;
                }
            }
            if queue == 0 {
                let legacy = l
                    .create_command_queue
                    .ok_or_else(|| "no clCreateCommandQueue entry point".to_string())?;
                let mut qerr: i32 = 0;
                queue = legacy(
                    context,
                    device.device_id,
                    CL_QUEUE_PROFILING_ENABLE,
                    &mut qerr,
                );
                if qerr != CL_SUCCESS || queue == 0 {
                    let _ = (l.release_context)(context);
                    return Err(format!(
                        "clCreateCommandQueue failed: {}",
                        cl_strerror(qerr)
                    ));
                }
            }
            // Program from source + JIT build. Both entry points (single-query
            // `pq_scan` and batched `pq_scan_batch`) live in ONE program so a
            // single clBuildProgram compiles them together.
            let combined = format!("{}\n{}\n", PQ_SCAN_SRC, PQ_SCAN_BATCH_SRC);
            let src = std::ffi::CString::new(combined)
                .map_err(|_| "kernel source contains NUL".to_string())?;
            let mut perr: i32 = 0;
            let program = (l.create_program_with_source)(
                context,
                1,
                &(src.as_ptr()),
                std::ptr::null(),
                &mut perr,
            );
            if perr != CL_SUCCESS || program == 0 {
                let _ = (l.release_command_queue)(queue);
                let _ = (l.release_context)(context);
                return Err(format!(
                    "clCreateProgramWithSource failed: {}",
                    cl_strerror(perr)
                ));
            }
            let berr = (l.build_program)(program, 1, &device.device_id, std::ptr::null(), 0, 0);
            let mut build_log = String::new();
            if berr != CL_SUCCESS {
                build_log = string_info(&|sz, buf, size_ret| {
                    (l.get_program_build_info)(
                        program,
                        device.device_id,
                        CL_PROGRAM_BUILD_LOG,
                        sz,
                        buf,
                        size_ret,
                    )
                })
                .unwrap_or_default();
                let _ = (l.release_program)(program);
                let _ = (l.release_command_queue)(queue);
                let _ = (l.release_context)(context);
                return Err(format!(
                    "clBuildProgram failed: {} — log: {}",
                    cl_strerror(berr),
                    build_log
                ));
            }
            let kname = std::ffi::CString::new("pq_scan").unwrap();
            let mut kerr: i32 = 0;
            let kernel = (l.create_kernel)(program, kname.as_ptr(), &mut kerr);
            if kerr != CL_SUCCESS || kernel == 0 {
                let _ = (l.release_program)(program);
                let _ = (l.release_command_queue)(queue);
                let _ = (l.release_context)(context);
                return Err(format!(
                    "clCreateKernel(pq_scan) failed: {}",
                    cl_strerror(kerr)
                ));
            }
            // Batched PQ-scan kernel (same program, second entry point).
            let kname_batch = std::ffi::CString::new("pq_scan_batch").unwrap();
            let mut kerr_b: i32 = 0;
            let kernel_batch = (l.create_kernel)(program, kname_batch.as_ptr(), &mut kerr_b);
            if kerr_b != CL_SUCCESS || kernel_batch == 0 {
                let _ = (l.release_kernel)(kernel);
                let _ = (l.release_program)(program);
                let _ = (l.release_command_queue)(queue);
                let _ = (l.release_context)(context);
                return Err(format!(
                    "clCreateKernel(pq_scan_batch) failed: {}",
                    cl_strerror(kerr_b)
                ));
            }
            let mut ctx = OpenClContext {
                device: device.clone(),
                context,
                queue,
                program,
                kernel,
                kernel_batch,
                lut_buf: 0,
                codes_buf: 0,
                code_off_buf: 0,
                lens_buf: 0,
                id_off_buf: 0,
                prefix_buf: 0,
                ids_buf: 0,
                out_buf: 0,
                out2_buf: 0,
                q_off_buf: 0,
                lut_cap: 0,
                codes_cap: 0,
                code_off_cap: 0,
                lens_cap: 0,
                id_off_cap: 0,
                prefix_cap: 0,
                ids_cap: 0,
                out_cap: 0,
                out2_cap: 0,
                q_off_cap: 0,
                build_log,
            };
            // Smoke test: prove BOTH kernels actually execute on this device.
            let nsub = 4u32;
            let nprobe = 1u32;
            let n = 1usize;
            let mut lut = vec![0.0f32; (nsub * 256) as usize];
            lut[3 * 256 + 7] = 1.0;
            let codes = vec![7u8; 4];
            let code_off = vec![0u32];
            let lens = vec![1u32];
            let id_off = vec![0u32];
            let prefix = vec![0u32, 1];
            let ids = vec![42u32];
            let mut out_dist = vec![0.0f32; n];
            let mut out_id = vec![0u32; n];
            ctx.scan(
                &lut,
                &codes,
                &code_off,
                &lens,
                &id_off,
                &prefix,
                &ids,
                nsub,
                nprobe,
                &mut out_dist,
                &mut out_id,
            )?;
            if out_id[0] != 42 || (out_dist[0] - 1.0).abs() > 1e-6 {
                return Err(format!(
                    "OpenCL smoke test produced wrong result: id={} dist={}",
                    out_id[0], out_dist[0]
                ));
            }
            // Batched smoke: 2 queries x 1 list x 1 vector each. Query q's
            // LUT slice starts at q*nsub*256; plane s at +s*256.
            let lut_plane = (nsub as usize) * 256;
            let mut lut_batch = vec![0.0f32; 2 * lut_plane];
            lut_batch[3 * 256 + 7] = 1.0;
            lut_batch[lut_plane + 3 * 256 + 9] = 2.0;
            // Plane-major codes: list 0 = [0,0,0,7] (vec 0, plane 3 = 7),
            // list 1 = [0,0,0,9] (vec 1, plane 3 = 9).
            let codes_batch = vec![0u8, 0, 0, 7, 0, 0, 0, 9];
            let code_off_b = vec![0u32, 4];
            let lens_b = vec![1u32, 1];
            let id_off_b = vec![0u32, 1];
            let prefix_b = vec![0u32, 1, 0, 1];
            let q_off = vec![0u32, 1, 2];
            let ids_b = vec![42u32, 77];
            let mut out_b = vec![0.0f32; 2];
            let mut out_id_b = vec![0u32; 2];
            ctx.scan_batch(
                &lut_batch,
                &codes_batch,
                &code_off_b,
                &lens_b,
                &id_off_b,
                &prefix_b,
                &q_off,
                &ids_b,
                nsub,
                nprobe,
                2,
                &mut out_b,
                &mut out_id_b,
            )?;
            if out_id_b[0] != 42
                || out_id_b[1] != 77
                || (out_b[0] - 1.0).abs() > 1e-6
                || (out_b[1] - 2.0).abs() > 1e-6
            {
                return Err(format!(
                    "OpenCL batch smoke test produced wrong result: ids={:?} dists={:?}",
                    out_id_b, out_b
                ));
            }
            Ok(ctx)
        }
    }

    pub fn device_name(&self) -> &str {
        &self.device.name
    }

    pub fn build_log(&self) -> &str {
        &self.build_log
    }

    /// Grow a device buffer to at least `need` bytes; returns its handle.
    /// A free function so the caller can pass disjoint field borrows without
    /// fighting the borrow checker (`self.context` read + `&mut cap`).
    fn ensure_buffer(
        l: &OpenClLoader,
        context: usize,
        which: usize,
        need: usize,
        cap: &mut usize,
    ) -> Result<usize, String> {
        if which != 0 && need <= *cap {
            return Ok(which);
        }
        // SAFETY: ABI-correct buffer creation/release.
        //
        // Create the replacement BEFORE releasing the old buffer: the caller
        // keeps ownership of `which` until a valid successor exists, so a
        // failed growth (device OOM) leaves the context fully usable instead
        // of handing it a freed handle to enqueue writes into (use-after-free;
        // regression-tested by `failed_buffer_growth_keeps_context_usable`).
        // The only cost is that peak memory during a growth briefly holds
        // old + new buffer.
        unsafe {
            let mut err: i32 = 0;
            let buf = (l.create_buffer)(
                context,
                CL_MEM_READ_WRITE,
                need.max(64),
                std::ptr::null_mut(),
                &mut err,
            );
            if err != CL_SUCCESS || buf == 0 {
                return Err(format!("clCreateBuffer failed: {}", cl_strerror(err)));
            }
            if which != 0 {
                let _ = (l.release_mem_object)(which);
            }
            *cap = need.max(64);
            Ok(buf)
        }
    }

    /// Run the PQ scan for one query over `nprobe` lists (total `nvec`
    /// vectors). Persistent buffers are reused; allocation-free steady state.
    #[allow(clippy::too_many_arguments)] // mirrors the OpenCL kernel ABI 1:1
    pub fn scan(
        &mut self,
        lut: &[f32],
        codes: &[u8],
        code_off: &[u32],
        lens: &[u32],
        id_off: &[u32],
        prefix: &[u32],
        ids: &[u32],
        nsub: u32,
        nprobe: u32,
        out_dist: &mut [f32],
        out_id: &mut [u32],
    ) -> Result<(), String> {
        let nvec = out_dist.len();
        let l = loader().ok_or_else(|| "OpenCL loader gone".to_string())?;
        // SAFETY: ABI-correct enqueues; buffer handles are owned by self.
        unsafe {
            let lut_bytes = lut.len() * 4;
            self.lut_buf =
                Self::ensure_buffer(l, self.context, self.lut_buf, lut_bytes, &mut self.lut_cap)?;
            self.codes_buf = Self::ensure_buffer(
                l,
                self.context,
                self.codes_buf,
                codes.len(),
                &mut self.codes_cap,
            )?;
            let co_bytes = code_off.len() * 4;
            let lens_bytes = lens.len() * 4;
            let io_bytes = id_off.len() * 4;
            let px_bytes = prefix.len() * 4;
            self.code_off_buf = Self::ensure_buffer(
                l,
                self.context,
                self.code_off_buf,
                co_bytes,
                &mut self.code_off_cap,
            )?;
            self.lens_buf = Self::ensure_buffer(
                l,
                self.context,
                self.lens_buf,
                lens_bytes,
                &mut self.lens_cap,
            )?;
            self.id_off_buf = Self::ensure_buffer(
                l,
                self.context,
                self.id_off_buf,
                io_bytes,
                &mut self.id_off_cap,
            )?;
            self.prefix_buf = Self::ensure_buffer(
                l,
                self.context,
                self.prefix_buf,
                px_bytes,
                &mut self.prefix_cap,
            )?;
            self.ids_buf = Self::ensure_buffer(
                l,
                self.context,
                self.ids_buf,
                ids.len() * 4,
                &mut self.ids_cap,
            )?;
            let out_bytes = nvec * 4;
            self.out_buf =
                Self::ensure_buffer(l, self.context, self.out_buf, out_bytes, &mut self.out_cap)?;
            self.out2_buf = Self::ensure_buffer(
                l,
                self.context,
                self.out2_buf,
                out_bytes,
                &mut self.out2_cap,
            )?;
            let mut ev: usize = 0;
            let mut r = (l.enqueue_write_buffer)(
                self.queue,
                self.lut_buf,
                CL_TRUE,
                0,
                lut_bytes,
                lut.as_ptr() as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return Err(format!("write lut: {}", cl_strerror(r)));
            }
            r = (l.enqueue_write_buffer)(
                self.queue,
                self.codes_buf,
                CL_TRUE,
                0,
                codes.len(),
                codes.as_ptr() as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return Err(format!("write codes: {}", cl_strerror(r)));
            }
            for (buf, data) in [
                (self.code_off_buf, code_off),
                (self.lens_buf, lens),
                (self.id_off_buf, id_off),
                (self.prefix_buf, prefix),
            ] {
                r = (l.enqueue_write_buffer)(
                    self.queue,
                    buf,
                    CL_TRUE,
                    0,
                    data.len() * 4,
                    data.as_ptr() as *const c_void,
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                );
                if r != CL_SUCCESS {
                    return Err(format!("write meta: {}", cl_strerror(r)));
                }
            }
            r = (l.enqueue_write_buffer)(
                self.queue,
                self.ids_buf,
                CL_TRUE,
                0,
                ids.len() * 4,
                ids.as_ptr() as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return Err(format!("write ids: {}", cl_strerror(r)));
            }
            // Args: lut, codes, code_off, lens, id_off, prefix, ids, out_dist,
            // out_id, nsub, nprobe. clSetKernelArg for a cl_mem takes the
            // ADDRESS of the handle (never an offset into a buffer).
            let arg_handles = [
                self.lut_buf,
                self.codes_buf,
                self.code_off_buf,
                self.lens_buf,
                self.id_off_buf,
                self.prefix_buf,
                self.ids_buf,
                self.out_buf,
                self.out2_buf,
            ];
            for (arg, &handle) in arg_handles.iter().enumerate() {
                r = (l.set_kernel_arg)(
                    self.kernel,
                    arg as u32,
                    std::mem::size_of::<usize>(),
                    &handle as *const usize as *const c_void,
                );
                if r != CL_SUCCESS {
                    return Err(format!("set arg {arg}: {}", cl_strerror(r)));
                }
            }
            let mut arg: u32 = arg_handles.len() as u32;
            let nsub_v = nsub as i32;
            let nprobe_v = nprobe as i32;
            r = (l.set_kernel_arg)(
                self.kernel,
                arg,
                std::mem::size_of::<i32>(),
                &nsub_v as *const i32 as *const c_void,
            );
            if r != CL_SUCCESS {
                return Err(format!("set arg nsub: {}", cl_strerror(r)));
            }
            arg += 1;
            r = (l.set_kernel_arg)(
                self.kernel,
                arg,
                std::mem::size_of::<i32>(),
                &nprobe_v as *const i32 as *const c_void,
            );
            if r != CL_SUCCESS {
                return Err(format!("set arg nprobe: {}", cl_strerror(r)));
            }
            let global = [nvec];
            r = (l.enqueue_ndrange_kernel)(
                self.queue,
                self.kernel,
                1,
                std::ptr::null(),
                global.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                &mut ev,
            );
            if r != CL_SUCCESS {
                return Err(format!("ndrange: {}", cl_strerror(r)));
            }
            r = (l.finish)(self.queue);
            if r != CL_SUCCESS {
                return Err(format!("finish: {}", cl_strerror(r)));
            }
            r = (l.enqueue_read_buffer)(
                self.queue,
                self.out_buf,
                CL_TRUE,
                0,
                nvec * 4,
                out_dist.as_mut_ptr() as *mut c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return Err(format!("read dist: {}", cl_strerror(r)));
            }
            r = (l.enqueue_read_buffer)(
                self.queue,
                self.out2_buf,
                CL_TRUE,
                0,
                nvec * 4,
                out_id.as_mut_ptr() as *mut c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return Err(format!("read id: {}", cl_strerror(r)));
            }
            r = (l.finish)(self.queue);
            if r != CL_SUCCESS {
                return Err(format!("finish: {}", cl_strerror(r)));
            }
            Ok(())
        }
    }

    /// Run the batched PQ scan: `nq` queries in ONE kernel launch. `lut_batch`
    /// is the concatenation of per-query LUTs (`nq * nsub * 256` floats);
    /// `code_off`/`lens`/`id_off` are the concatenation of per-query probe
    /// metadata (each `nprobe` slots, zero-padded for queries with fewer
    /// lists); `prefix` is `nq * (nprobe + 1)` cumulative per-query prefixes;
    /// `q_off` is `nq + 1` cumulative scanned-vector counts; `codes`/`ids` are
    /// the FULL index buffers (uploaded once per batch, amortized).
    #[allow(clippy::too_many_arguments)] // mirrors the OpenCL kernel ABI 1:1
    pub fn scan_batch(
        &mut self,
        lut_batch: &[f32],
        codes: &[u8],
        code_off: &[u32],
        lens: &[u32],
        id_off: &[u32],
        prefix: &[u32],
        q_off: &[u32],
        ids: &[u32],
        nsub: u32,
        nprobe: u32,
        nq: u32,
        out_dist: &mut [f32],
        out_id: &mut [u32],
    ) -> Result<(), String> {
        let nvec = out_dist.len();
        let l = loader().ok_or_else(|| "OpenCL loader gone".to_string())?;
        // SAFETY: ABI-correct enqueues; buffer handles are owned by self.
        unsafe {
            let lut_bytes = lut_batch.len() * 4;
            self.lut_buf =
                Self::ensure_buffer(l, self.context, self.lut_buf, lut_bytes, &mut self.lut_cap)?;
            self.codes_buf = Self::ensure_buffer(
                l,
                self.context,
                self.codes_buf,
                codes.len(),
                &mut self.codes_cap,
            )?;
            let co_bytes = code_off.len() * 4;
            let lens_bytes = lens.len() * 4;
            let io_bytes = id_off.len() * 4;
            let px_bytes = prefix.len() * 4;
            let qo_bytes = q_off.len() * 4;
            self.code_off_buf = Self::ensure_buffer(
                l,
                self.context,
                self.code_off_buf,
                co_bytes,
                &mut self.code_off_cap,
            )?;
            self.lens_buf = Self::ensure_buffer(
                l,
                self.context,
                self.lens_buf,
                lens_bytes,
                &mut self.lens_cap,
            )?;
            self.id_off_buf = Self::ensure_buffer(
                l,
                self.context,
                self.id_off_buf,
                io_bytes,
                &mut self.id_off_cap,
            )?;
            self.prefix_buf = Self::ensure_buffer(
                l,
                self.context,
                self.prefix_buf,
                px_bytes,
                &mut self.prefix_cap,
            )?;
            self.q_off_buf = Self::ensure_buffer(
                l,
                self.context,
                self.q_off_buf,
                qo_bytes,
                &mut self.q_off_cap,
            )?;
            self.ids_buf = Self::ensure_buffer(
                l,
                self.context,
                self.ids_buf,
                ids.len() * 4,
                &mut self.ids_cap,
            )?;
            let out_bytes = nvec * 4;
            self.out_buf =
                Self::ensure_buffer(l, self.context, self.out_buf, out_bytes, &mut self.out_cap)?;
            self.out2_buf = Self::ensure_buffer(
                l,
                self.context,
                self.out2_buf,
                out_bytes,
                &mut self.out2_cap,
            )?;
            let mut r = (l.enqueue_write_buffer)(
                self.queue,
                self.lut_buf,
                CL_TRUE,
                0,
                lut_bytes,
                lut_batch.as_ptr() as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return Err(format!("write lut batch: {}", cl_strerror(r)));
            }
            r = (l.enqueue_write_buffer)(
                self.queue,
                self.codes_buf,
                CL_TRUE,
                0,
                codes.len(),
                codes.as_ptr() as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return Err(format!("write codes batch: {}", cl_strerror(r)));
            }
            for (buf, data) in [
                (self.code_off_buf, code_off),
                (self.lens_buf, lens),
                (self.id_off_buf, id_off),
                (self.prefix_buf, prefix),
                (self.q_off_buf, q_off),
            ] {
                r = (l.enqueue_write_buffer)(
                    self.queue,
                    buf,
                    CL_TRUE,
                    0,
                    data.len() * 4,
                    data.as_ptr() as *const c_void,
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                );
                if r != CL_SUCCESS {
                    return Err(format!("write meta batch: {}", cl_strerror(r)));
                }
            }
            r = (l.enqueue_write_buffer)(
                self.queue,
                self.ids_buf,
                CL_TRUE,
                0,
                ids.len() * 4,
                ids.as_ptr() as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return Err(format!("write ids batch: {}", cl_strerror(r)));
            }
            // Args: lut_batch, codes, code_off, lens, id_off, prefix, q_off,
            // ids, out_dist, out_id, nsub, nprobe, nq.
            let arg_handles = [
                self.lut_buf,
                self.codes_buf,
                self.code_off_buf,
                self.lens_buf,
                self.id_off_buf,
                self.prefix_buf,
                self.q_off_buf,
                self.ids_buf,
                self.out_buf,
                self.out2_buf,
            ];
            for (arg, &handle) in arg_handles.iter().enumerate() {
                r = (l.set_kernel_arg)(
                    self.kernel_batch,
                    arg as u32,
                    std::mem::size_of::<usize>(),
                    &handle as *const usize as *const c_void,
                );
                if r != CL_SUCCESS {
                    return Err(format!("set batch arg {arg}: {}", cl_strerror(r)));
                }
            }
            let mut arg: u32 = arg_handles.len() as u32;
            let nsub_v = nsub as i32;
            let nprobe_v = nprobe as i32;
            let nq_v = nq as i32;
            r = (l.set_kernel_arg)(
                self.kernel_batch,
                arg,
                std::mem::size_of::<i32>(),
                &nsub_v as *const i32 as *const c_void,
            );
            if r != CL_SUCCESS {
                return Err(format!("set batch arg nsub: {}", cl_strerror(r)));
            }
            arg += 1;
            r = (l.set_kernel_arg)(
                self.kernel_batch,
                arg,
                std::mem::size_of::<i32>(),
                &nprobe_v as *const i32 as *const c_void,
            );
            if r != CL_SUCCESS {
                return Err(format!("set batch arg nprobe: {}", cl_strerror(r)));
            }
            arg += 1;
            r = (l.set_kernel_arg)(
                self.kernel_batch,
                arg,
                std::mem::size_of::<i32>(),
                &nq_v as *const i32 as *const c_void,
            );
            if r != CL_SUCCESS {
                return Err(format!("set batch arg nq: {}", cl_strerror(r)));
            }
            let global = [nvec];
            let mut ev: usize = 0;
            r = (l.enqueue_ndrange_kernel)(
                self.queue,
                self.kernel_batch,
                1,
                std::ptr::null(),
                global.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                &mut ev,
            );
            if r != CL_SUCCESS {
                return Err(format!("ndrange batch: {}", cl_strerror(r)));
            }
            r = (l.finish)(self.queue);
            if r != CL_SUCCESS {
                return Err(format!("finish batch: {}", cl_strerror(r)));
            }
            r = (l.enqueue_read_buffer)(
                self.queue,
                self.out_buf,
                CL_TRUE,
                0,
                nvec * 4,
                out_dist.as_mut_ptr() as *mut c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return Err(format!("read dist batch: {}", cl_strerror(r)));
            }
            r = (l.enqueue_read_buffer)(
                self.queue,
                self.out2_buf,
                CL_TRUE,
                0,
                nvec * 4,
                out_id.as_mut_ptr() as *mut c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return Err(format!("read id batch: {}", cl_strerror(r)));
            }
            r = (l.finish)(self.queue);
            if r != CL_SUCCESS {
                return Err(format!("finish batch: {}", cl_strerror(r)));
            }
            Ok(())
        }
    }

    /// Fixed launch + fixed-overhead measurement (empty kernel, `iters` runs,
    /// average us). REAL device execution.
    pub fn measure_launch_us(&mut self, iters: usize) -> Result<f64, String> {
        let l = loader().ok_or_else(|| "OpenCL loader gone".to_string())?;
        // SAFETY: ABI-correct; a 1-element run of the already-built kernel.
        unsafe {
            let mut err: i32 = 0;
            let buf = (l.create_buffer)(
                self.context,
                CL_MEM_READ_WRITE,
                64,
                std::ptr::null_mut(),
                &mut err,
            );
            if err != CL_SUCCESS {
                return Err(cl_strerror(err));
            }
            let mut arg: u32 = 0;
            // Every arg is the SAME valid cl_mem (a launch-timing probe: the
            // kernel's overlapping writes are discarded). Handles only — never
            // pointer arithmetic on a cl_mem value.
            let args = [buf; 9];
            for (i, &handle) in args.iter().enumerate() {
                let r = (l.set_kernel_arg)(
                    self.kernel,
                    i as u32,
                    std::mem::size_of::<usize>(),
                    &handle as *const usize as *const c_void,
                );
                if r != CL_SUCCESS {
                    let _ = (l.release_mem_object)(buf);
                    return Err(cl_strerror(r));
                }
                arg += 1;
            }
            let z = 0i32;
            let r = (l.set_kernel_arg)(
                self.kernel,
                arg,
                std::mem::size_of::<i32>(),
                &z as *const i32 as *const c_void,
            );
            if r != CL_SUCCESS {
                let _ = (l.release_mem_object)(buf);
                return Err(cl_strerror(r));
            }
            let r = (l.set_kernel_arg)(
                self.kernel,
                arg + 1,
                std::mem::size_of::<i32>(),
                &z as *const i32 as *const c_void,
            );
            if r != CL_SUCCESS {
                let _ = (l.release_mem_object)(buf);
                return Err(cl_strerror(r));
            }
            let global = [1usize];
            // Warmup.
            let _ = (l.enqueue_ndrange_kernel)(
                self.queue,
                self.kernel,
                1,
                std::ptr::null(),
                global.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            let _ = (l.finish)(self.queue);
            let t0 = Instant::now();
            for _ in 0..iters {
                let r = (l.enqueue_ndrange_kernel)(
                    self.queue,
                    self.kernel,
                    1,
                    std::ptr::null(),
                    global.as_ptr(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                );
                if r != CL_SUCCESS {
                    let _ = (l.release_mem_object)(buf);
                    return Err(cl_strerror(r));
                }
                let _ = (l.finish)(self.queue);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let _ = (l.release_mem_object)(buf);
            Ok(us)
        }
    }

    /// Host<->device copy throughput: write+read `bytes` (default 1 MB),
    /// average us per MB. REAL transfer, not a model.
    pub fn measure_transfer_us_per_mb(
        &mut self,
        bytes: usize,
        iters: usize,
    ) -> Result<f64, String> {
        let l = loader().ok_or_else(|| "OpenCL loader gone".to_string())?;
        // SAFETY: ABI-correct; plain copy of a scratch buffer.
        unsafe {
            let mut err: i32 = 0;
            let buf = (l.create_buffer)(
                self.context,
                CL_MEM_READ_WRITE,
                bytes,
                std::ptr::null_mut(),
                &mut err,
            );
            if err != CL_SUCCESS {
                return Err(cl_strerror(err));
            }
            let host = vec![0u8; bytes];
            // Warmup.
            let _ = (l.enqueue_write_buffer)(
                self.queue,
                buf,
                CL_TRUE,
                0,
                bytes,
                host.as_ptr() as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            let _ = (l.enqueue_read_buffer)(
                self.queue,
                buf,
                CL_TRUE,
                0,
                bytes,
                host.as_ptr() as *mut c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            let _ = (l.finish)(self.queue);
            let t0 = Instant::now();
            for _ in 0..iters {
                let r = (l.enqueue_write_buffer)(
                    self.queue,
                    buf,
                    CL_TRUE,
                    0,
                    bytes,
                    host.as_ptr() as *const c_void,
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                );
                if r != CL_SUCCESS {
                    let _ = (l.release_mem_object)(buf);
                    return Err(cl_strerror(r));
                }
                let r = (l.enqueue_read_buffer)(
                    self.queue,
                    buf,
                    CL_TRUE,
                    0,
                    bytes,
                    host.as_ptr() as *mut c_void,
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                );
                if r != CL_SUCCESS {
                    let _ = (l.release_mem_object)(buf);
                    return Err(cl_strerror(r));
                }
                let _ = (l.finish)(self.queue);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let per_mb = us * (1024.0 * 1024.0) / bytes as f64;
            let _ = (l.release_mem_object)(buf);
            Ok(per_mb)
        }
    }

    /// Measure the real PQ-scan kernel throughput over `nvec` synthetic codes
    /// (nsub subquantizers), average us per 1000 vectors. REAL kernel run.
    pub fn measure_scan_us_per_kvec(
        &mut self,
        nvec: usize,
        nsub: u32,
        iters: usize,
    ) -> Result<f64, String> {
        let rng_lut: Vec<f32> = (0..nsub as usize * 256)
            .map(|i| (i % 97) as f32 * 0.01)
            .collect();
        let mut codes = vec![0u8; nvec * nsub as usize];
        for (i, c) in codes.iter_mut().enumerate() {
            *c = (i % 256) as u8;
        }
        let code_off = vec![0u32];
        let lens = vec![nvec as u32];
        let id_off = vec![0u32];
        let prefix = vec![0u32, nvec as u32];
        let ids: Vec<u32> = (0..nvec as u32).collect();
        let mut out_dist = vec![0.0f32; nvec];
        let mut out_id = vec![0u32; nvec];
        // Warmup + correctness sanity.
        self.scan(
            &rng_lut,
            &codes,
            &code_off,
            &lens,
            &id_off,
            &prefix,
            &ids,
            nsub,
            1,
            &mut out_dist,
            &mut out_id,
        )?;
        let t0 = Instant::now();
        for _ in 0..iters {
            self.scan(
                &rng_lut,
                &codes,
                &code_off,
                &lens,
                &id_off,
                &prefix,
                &ids,
                nsub,
                1,
                &mut out_dist,
                &mut out_id,
            )?;
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        Ok(us * 1000.0 / nvec as f64)
    }
}

impl Drop for OpenClContext {
    fn drop(&mut self) {
        if let Some(l) = loader() {
            // SAFETY: releasing owned handles; order is irrelevant.
            unsafe {
                for buf in [
                    self.lut_buf,
                    self.codes_buf,
                    self.code_off_buf,
                    self.lens_buf,
                    self.id_off_buf,
                    self.prefix_buf,
                    self.ids_buf,
                    self.out_buf,
                    self.out2_buf,
                    self.q_off_buf,
                ] {
                    if buf != 0 {
                        let _ = (l.release_mem_object)(buf);
                    }
                }
                let _ = (l.release_kernel)(self.kernel_batch);
                let _ = (l.release_kernel)(self.kernel);
                let _ = (l.release_program)(self.program);
                let _ = (l.release_command_queue)(self.queue);
                let _ = (l.release_context)(self.context);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn any_device() -> Option<OpenClDevice> {
        best_compute_device()
    }

    #[test]
    fn enumerate_never_panics() {
        // Must be total: no loader/device -> empty vec, never a panic.
        let devs = enumerate_devices();
        for d in &devs {
            assert!(!d.name.is_empty());
            assert!(d.max_compute_units > 0 || d.device_type == 0);
            assert!(!d.id_string().is_empty());
        }
        // If a device exists, a compute device may or may not; both fine.
        let _ = best_compute_device();
    }

    #[test]
    fn scan_matches_scalar_reference_on_device() {
        let Some(dev) = any_device() else {
            eprintln!("no OpenCL compute device — skipping device-gated test");
            return;
        };
        let mut ctx = OpenClContext::init(&dev).expect("context must build on the device");
        // Two lists, mixed lengths, known codes; compare vs a scalar reference
        // that mirrors the kernel exactly.
        let nsub = 4u32;
        let mut lut = vec![0.0f32; (nsub * 256) as usize];
        for s in 0..nsub as usize {
            for c in 0..256 {
                lut[s * 256 + c] = (s as f32) * 100.0 + (c as f32);
            }
        }
        let l0 = 3usize;
        let l1 = 2usize;
        let codes = vec![
            1u8, 2, 3, // list 0, plane 0
            4, 5, 6, // list 0, plane 1
            7, 8, 9, // list 0, plane 2
            10, 11, 12, // list 0, plane 3
            13, 14, // list 1, plane 0
            15, 16, // list 1, plane 1
            17, 18, // list 1, plane 2
            19, 20, // list 1, plane 3
        ];
        let code_off = vec![0u32, (nsub * l0 as u32)];
        let lens = vec![l0 as u32, l1 as u32];
        let id_off = vec![0u32, l0 as u32];
        let prefix = vec![0u32, l0 as u32, (l0 + l1) as u32];
        let ids = vec![100u32, 101, 102, 200, 201];
        let mut out_dist = vec![0.0f32; l0 + l1];
        let mut out_id = vec![0u32; l0 + l1];
        ctx.scan(
            &lut,
            &codes,
            &code_off,
            &lens,
            &id_off,
            &prefix,
            &ids,
            nsub,
            2,
            &mut out_dist,
            &mut out_id,
        )
        .expect("scan must run");
        // Scalar reference (same accumulation order).
        let mut ref_dist = vec![0.0f32; l0 + l1];
        for l in 0..2usize {
            let len = lens[l] as usize;
            for j in 0..len {
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let off = code_off[l] as usize + j;
                let mut s = 0usize;
                while s + 4 <= nsub as usize {
                    a0 += lut[s * 256 + codes[off + s * len] as usize];
                    a1 += lut[(s + 1) * 256 + codes[off + (s + 1) * len] as usize];
                    a2 += lut[(s + 2) * 256 + codes[off + (s + 2) * len] as usize];
                    a3 += lut[(s + 3) * 256 + codes[off + (s + 3) * len] as usize];
                    s += 4;
                }
                while s < nsub as usize {
                    a0 += lut[s * 256 + codes[off + s * len] as usize];
                    s += 1;
                }
                ref_dist[prefix[l] as usize + j] = (a0 + a1) + (a2 + a3);
            }
        }
        for i in 0..(l0 + l1) {
            assert!(
                (out_dist[i] - ref_dist[i]).abs() < 1e-3,
                "dist mismatch at {i}: gpu={} ref={}",
                out_dist[i],
                ref_dist[i]
            );
            assert_eq!(out_id[i], ids[i], "id mismatch at {i}");
        }
    }

    #[test]
    fn measurements_are_real_and_positive() {
        let Some(dev) = any_device() else {
            eprintln!("no OpenCL compute device — skipping device-gated test");
            return;
        };
        let mut ctx = OpenClContext::init(&dev).expect("context must build");
        let launch = ctx.measure_launch_us(20).unwrap();
        let xfer = ctx.measure_transfer_us_per_mb(1 << 20, 10).unwrap();
        let scan = ctx.measure_scan_us_per_kvec(50_000, 16, 5).unwrap();
        assert!(launch.is_finite() && launch > 0.0, "launch {launch}");
        assert!(xfer.is_finite() && xfer > 0.0, "xfer {xfer}");
        assert!(scan.is_finite() && scan > 0.0, "scan {scan}");
    }

    /// A failed buffer GROWTH (clCreateBuffer OOM) must leave the context
    /// usable: the previously allocated buffer stays owned and the next scan
    /// reuses it.
    ///
    /// Regression for the release-before-create ordering: `ensure_buffer`
    /// released the old buffer before allocating the replacement, so an
    /// allocation failure left the caller's field holding a FREED handle
    /// (the `?` propagates before the assignment) with an unchanged cap —
    /// the next scan's `need <= cap` fast path then wrote into the released
    /// `cl_mem` (undefined behavior / poisoned GPU context), and `Drop`
    /// released it a second time.
    #[test]
    fn failed_buffer_growth_keeps_context_usable() {
        let Some(dev) = any_device() else {
            eprintln!("no OpenCL compute device — skipping device-gated test");
            return;
        };
        let mut ctx = OpenClContext::init(&dev).expect("context must build on the device");
        // Populate the persistent buffers with one successful scan.
        let nsub = 4u32;
        let lut = vec![0.25f32; (nsub * 256) as usize];
        let codes = vec![0u8; 8];
        let code_off = vec![0u32];
        let lens = vec![8u32];
        let id_off = vec![0u32];
        let prefix = vec![0u32, 8u32];
        let ids: Vec<u32> = (0..8).collect();
        let mut out_dist = vec![0.0f32; 8];
        let mut out_id = vec![0u32; 8];
        ctx.scan(
            &lut,
            &codes,
            &code_off,
            &lens,
            &id_off,
            &prefix,
            &ids,
            nsub,
            1,
            &mut out_dist,
            &mut out_id,
        )
        .expect("baseline scan must run");
        // Force a growth failure exactly where production hits it (device OOM):
        // a request no device can satisfy must report an error, not corrupt state.
        let l = loader().expect("loader must be present");
        let res = OpenClContext::ensure_buffer(
            l,
            ctx.context,
            ctx.lut_buf,
            usize::MAX / 2,
            &mut ctx.lut_cap,
        );
        assert!(res.is_err(), "an unsatisfiable growth must report an error");
        // The context must still be usable afterwards: the previously
        // allocated buffer is still owned and still valid.
        ctx.scan(
            &lut,
            &codes,
            &code_off,
            &lens,
            &id_off,
            &prefix,
            &ids,
            nsub,
            1,
            &mut out_dist,
            &mut out_id,
        )
        .expect("context must stay usable after a failed buffer growth");
    }
}
