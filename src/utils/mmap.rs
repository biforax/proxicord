//! Read-only memory-mapped file shim (M8-P5 scale path).
//!
//! A minimal platform mapping of a read-only file view, using only
//! dependencies already present (windows-sys on Windows, libc on Unix) so the
//! engine's dependency-light contract holds. The mapping is immutable for its
//! lifetime and therefore safe to share across threads (the benchmark
//! loaders read rows concurrently).
//!
//! # Safety
//!
//! The view is read-only: the OS rejects any write to the mapping. The mapped
//! region is guaranteed alive until `unmap` (the `Drop` impl), so `as_bytes`
//! cannot dangle. Callers must not rely on the file being unchanged on disk
//! after open — page-in behavior is defined by the OS (a truncated file is
//! not an error on most platforms and reads beyond EOF as zeros; we therefore
//! validate against the file size at open time).

use std::fs::File;
use std::io;

#[derive(Debug)]
pub struct Mmap {
    ptr: *mut u8,
    len: usize,
    owned: Option<Vec<u8>>,
    // Keep the handle alive: on Windows the section handle is closed right
    // after mapping (the view stays valid), but holding the file prevents
    // surprise delete/truncate races while the view is live.
    _file: File,
}

// SAFETY: the mapped region is read-only and immutable; `as_bytes` hands out
// shared slices that are valid for the struct's lifetime. Concurrent shared
// access is the whole point of a read-only mapping.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    /// Map `file` read-only. The returned view covers `file`'s length at open
    /// time. `file` must be opened for read (the mapping is PAGE_READONLY /
    /// PROT_READ).
    pub fn map_readonly(file: File) -> io::Result<Self> {
        let len = file.metadata()?.len();
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cannot mmap an empty file",
            ));
        }
        if len > isize::MAX as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "file too large to map",
            ));
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
            use windows_sys::Win32::System::Memory::{
                CreateFileMappingW, MapViewOfFile, FILE_MAP_READ, PAGE_READONLY,
            };
            // windows-sys 0.52 models HANDLE as `isize`; std's RawHandle is a
            // `*mut c_void`, so the cast is required (both wrap the same value).
            let hfile = file.as_raw_handle() as isize;
            // SAFETY: `hfile` is a live, read-capable handle (File::open);
            // passing NULL security attrs and name gives an anonymous,
            // file-backed section sized to the file (0/0 = use file size).
            let section = unsafe {
                CreateFileMappingW(
                    hfile,
                    std::ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if section == INVALID_HANDLE_VALUE {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: the section is valid and file-backed; mapping it
            // read-only at offset 0 over its full size.
            let view = unsafe { MapViewOfFile(section, FILE_MAP_READ, 0, 0, len as usize) };
            // SAFETY: the section handle is no longer needed after the view
            // exists (closing it does not invalidate the view).
            unsafe {
                CloseHandle(section);
            }
            if view.Value.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr: view.Value as *mut u8,
                len: len as usize,
                owned: None,
                _file: file,
            })
        }
        #[cfg(all(not(target_os = "windows"), not(target_arch = "wasm32")))]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: mmap with PROT_READ over the file's length; the kernel
            // validates the range. MAP_SHARED lets concurrent processes see
            // the same pages (benchmark datasets are read-only by convention).
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len as libc::size_t,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr: ptr as *mut u8,
                len: len as usize,
                owned: None,
                _file: file,
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            use std::io::Read;
            let mut file = file;
            let mut bytes = Vec::with_capacity(len as usize);
            file.read_to_end(&mut bytes)?;
            let len = bytes.len();
            Ok(Self {
                ptr: std::ptr::null_mut(),
                len,
                owned: Some(bytes),
                _file: file,
            })
        }
    }

    /// Wrap an already-established raw view (the aniso lane's large-page
    /// section probe builds its section + view directly and hands the result
    /// to this shim so Drop/mapping semantics stay in one place).
    ///
    /// # Safety
    /// `ptr` must be a live `FILE_MAP_READ` view of at least `len` bytes that
    /// no other code will unmap; the shim takes ownership (its `Drop` calls
    /// `UnmapViewOfFile`). `file` is kept only to guard against truncation,
    /// mirroring `map_readonly`.
    pub unsafe fn from_raw_view(ptr: *mut u8, len: usize, file: File) -> Self {
        Self {
            ptr,
            len,
            owned: None,
            _file: file,
        }
    }

    /// Ask the OS to drop this mapping's resident pages, so a file-backed
    /// store that is read sparsely across many queries does not accumulate
    /// faulted pages in the process working set (measured at 1M x 96: a 366 MB
    /// exact store grows RSS by however much of it queries touch, with no
    /// upper bound). The mapping stays valid; the next read re-faults from the
    /// file. Returns false when the platform refused the hint (or does not
    /// support one), so callers can report an *unverified* eviction instead of
    /// assuming it happened.
    ///
    /// Linux/macOS: `madvise(MADV_DONTNEED)` — mapping-scoped, returns true.
    /// Windows: `OfferVirtualMemory` is tried first, but it refuses a
    /// file-mapped view (measured, 1M x 96 store: non-zero status), so the
    /// fallback trims the process working set instead — process-wide, which
    /// drops this mapping's idle pages along with everything else, and returns
    /// **false** because the eviction was not mapping-scoped.
    pub fn release_pages(&self) -> bool {
        #[cfg(target_os = "windows")]
        {
            use windows_sys::Win32::System::Memory::{OfferVirtualMemory, VmOfferPriorityVeryLow};
            // SAFETY: `ptr`/`len` describe the live view created in
            // `map_readonly`; the priority constant is a valid OFFER_PRIORITY.
            // STATUS_SUCCESS (0) means every page was offered.
            let status = unsafe {
                OfferVirtualMemory(
                    self.ptr as *mut std::ffi::c_void,
                    self.len,
                    VmOfferPriorityVeryLow,
                )
            };
            if status == 0 {
                return true;
            }
            // Measured: `OfferVirtualMemory` refuses a file-mapped view
            // (STATUS_INVALID_PARAMETER — the API only accepts private,
            // VirtualAlloc'ed memory), so Windows has no per-view eviction.
            // Fall back to trimming the process working set, which does drop
            // mapped pages that are not currently in use. Returns false because
            // the hint was not mapping-scoped — callers that report "pages
            // released" must say which mechanism ran.
            crate::utils::simd::trim_working_set();
            false
        }
        #[cfg(all(not(target_os = "windows"), not(target_arch = "wasm32")))]
        {
            // SAFETY: `ptr`/`len` are the live mapping's range (page aligned
            // by mmap's own contract); the advice is purely a hint.
            unsafe {
                libc::madvise(self.ptr as *mut libc::c_void, self.len, libc::MADV_DONTNEED) == 0
            }
        }
        #[cfg(target_arch = "wasm32")]
        false
    }

    pub fn as_bytes(&self) -> &[u8] {
        #[cfg(target_arch = "wasm32")]
        if let Some(bytes) = &self.owned {
            return bytes;
        }
        // SAFETY: the mapping is alive for `self` (Drop unmaps), and
        // `len` bytes starting at `ptr` are readable (mmap contract).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        {
            use windows_sys::Win32::System::Memory::{UnmapViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS};
            // SAFETY: `ptr` is a live view created in `map_readonly`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.ptr as *mut std::ffi::c_void,
                });
            }
        }
        #[cfg(all(not(target_os = "windows"), not(target_arch = "wasm32")))]
        {
            // SAFETY: `ptr`/`len` match the successful mmap in `map_readonly`.
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len as libc::size_t);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn map_readonly_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.bin");
        let bytes: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let f = File::open(&path).unwrap();
        let m = Mmap::map_readonly(f).unwrap();
        assert_eq!(m.as_bytes(), bytes.as_slice());
        assert_eq!(m.len(), bytes.len());
        drop(m);
        // The file stays readable and intact after unmap.
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
    }

    #[test]
    fn empty_file_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.bin");
        let mut f = File::create(&path).unwrap();
        f.flush().unwrap();
        drop(f);
        assert!(Mmap::map_readonly(File::open(&path).unwrap()).is_err());
    }
}
