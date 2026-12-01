//! Native kernel ABI (Application Binary Interface).
//!
//! Defines the minimal, stable ABI between Rust orchestration and native
//! kernel implementations. The ABI explicitly specifies:
//!
//! - Argument layout: raw pointers, lengths, strides, dimensions, scalars
//! - Return values: result codes, output pointers
//! - Pointer ownership: Rust owns memory; assembly performs the hot operation
//! - Alignment: 64-byte aligned buffers preferred for SIMD
//! - Register preservation: callee-saved for x86_64 SysV ABI
//! - Calling convention: System V AMD64 ABI (Linux/macOS), Windows x64
//!
//! # Design Principles
//!
//! 1. **Primitive-only ABI**: Never pass complex Rust types into native code.
//! 2. **Fixed-width arguments**: All parameters are pointer/usize/f32/f64.
//! 3. **Output through pointers**: Results written to pre-allocated buffers.
//! 4. **Error via return code**: 0 = success, non-zero = error category.
//! 5. **ABI versioned**: Changes to the ABI increment `NATIVE_ABI_VERSION`.

/// Current native ABI version. Increment when the ABI changes.
pub const NATIVE_ABI_VERSION: u32 = 1;

/// Return code for successful operations.
pub const ABI_OK: i32 = 0;

/// Return code for invalid input (null pointer, zero length, etc.).
pub const ABI_ERR_INVALID_INPUT: i32 = 1;

/// Return code for alignment violations.
pub const ABI_ERR_ALIGNMENT: i32 = 2;

/// Return code for dimension mismatches.
pub const ABI_ERR_DIMENSION: i32 = 3;

/// Return code for buffer too small.
pub const ABI_ERR_BUFFER_SIZE: i32 = 4;

/// Return code for unsupported operation on current hardware.
pub const ABI_ERR_UNSUPPORTED: i32 = 5;

/// Return code for internal errors.
pub const ABI_ERR_INTERNAL: i32 = 6;

/// Preferred alignment for SIMD operations (bytes).
pub const SIMD_ALIGN: usize = 64;

/// Minimum alignment for AVX2 operations (bytes).
pub const AVX2_ALIGN: usize = 32;

/// Minimum alignment for SSE operations (bytes).
pub const SSE_ALIGN: usize = 16;

/// Validate that a pointer is non-null and properly aligned.
///
/// # Safety
/// Caller must ensure `ptr` is valid for at least `min_bytes` of reads.
#[inline(always)]
pub unsafe fn validate_ptr<T>(
    ptr: *const T,
    name: &str,
    align: usize,
) -> Result<(), i32> {
    if ptr.is_null() {
        eprintln!("ABI: null pointer for {name}");
        return Err(ABI_ERR_INVALID_INPUT);
    }
    if (ptr as usize) % align != 0 {
        eprintln!(
            "ABI: {name} ptr={:#x} not aligned to {align}",
            ptr as usize
        );
        return Err(ABI_ERR_ALIGNMENT);
    }
    Ok(())
}

/// Validate that a mutable pointer is non-null and properly aligned.
///
/// # Safety
/// Caller must ensure `ptr` is valid for at least `min_bytes` of writes.
#[inline(always)]
pub unsafe fn validate_ptr_mut<T>(
    ptr: *mut T,
    name: &str,
    align: usize,
) -> Result<(), i32> {
    if ptr.is_null() {
        eprintln!("ABI: null mutable pointer for {name}");
        return Err(ABI_ERR_INVALID_INPUT);
    }
    if (ptr as usize) % align != 0 {
        eprintln!(
            "ABI: {name} ptr={:#x} not aligned to {align}",
            ptr as usize
        );
        return Err(ABI_ERR_ALIGNMENT);
    }
    Ok(())
}

/// Validate dimension parameters.
#[inline(always)]
pub fn validate_dimensions(dim: usize, expected: usize) -> Result<(), i32> {
    if dim == 0 || dim != expected {
        eprintln!("ABI: dimension mismatch: got {dim}, expected {expected}");
        return Err(ABI_ERR_DIMENSION);
    }
    Ok(())
}

/// Validate that a buffer has sufficient capacity.
#[inline(always)]
pub fn validate_buffer_size(
    actual: usize,
    required: usize,
    name: &str,
) -> Result<(), i32> {
    if actual < required {
        eprintln!(
            "ABI: {name} buffer too small: {actual} < {required}"
        );
        return Err(ABI_ERR_BUFFER_SIZE);
    }
    Ok(())
}

/// Round up `value` to the nearest multiple of `alignment`.
#[inline(always)]
pub const fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) & !(alignment - 1)
}

/// Number of SIMD iterations needed for `count` elements with width `lanes`.
#[inline(always)]
pub const fn simd_iterations(count: usize, lanes: usize) -> usize {
    (count + lanes - 1) / lanes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_works() {
        assert_eq!(align_up(0, 32), 0);
        assert_eq!(align_up(1, 32), 32);
        assert_eq!(align_up(31, 32), 32);
        assert_eq!(align_up(32, 32), 32);
        assert_eq!(align_up(33, 32), 64);
        assert_eq!(align_up(64, 64), 64);
        assert_eq!(align_up(65, 64), 128);
    }

    #[test]
    fn simd_iterations_works() {
        assert_eq!(simd_iterations(0, 8), 0);
        assert_eq!(simd_iterations(1, 8), 1);
        assert_eq!(simd_iterations(8, 8), 1);
        assert_eq!(simd_iterations(9, 8), 2);
        assert_eq!(simd_iterations(128, 8), 16);
    }

    #[test]
    fn validate_dimensions_ok() {
        assert!(validate_dimensions(128, 128).is_ok());
        assert!(validate_dimensions(96, 96).is_ok());
    }

    #[test]
    fn validate_dimensions_err() {
        assert_eq!(validate_dimensions(0, 128), Err(ABI_ERR_DIMENSION));
        assert_eq!(validate_dimensions(64, 128), Err(ABI_ERR_DIMENSION));
    }

    #[test]
    fn validate_buffer_size_ok() {
        assert!(validate_buffer_size(128, 128, "test").is_ok());
        assert!(validate_buffer_size(256, 128, "test").is_ok());
    }

    #[test]
    fn validate_buffer_size_err() {
        assert_eq!(
            validate_buffer_size(64, 128, "test"),
            Err(ABI_ERR_BUFFER_SIZE)
        );
    }
}
