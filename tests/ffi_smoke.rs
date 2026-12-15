//! ABI smoke test (P5): exercise the three exported C symbols through the
//! real dynamic library, not through the Rust API.
//!
//! Requires the cdylib to be built first:
//! ```bash
//! cargo build --release --lib          # -> target/release/proxicord.dll|.so|.dylib
//! cargo test --test ffi_smoke
//! ```
//!
//! Flow: build a tiny deterministic index through the Rust API, save it to a
//! temp file, `proxicord_open` it through the loaded library, search a corpus
//! point, assert the exact-NN-rank-1 result and clean error codes, close.

#[cfg(windows)]
use windows_sys::Win32::Foundation::GetLastError;
#[cfg(windows)]
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};

#[cfg(windows)]
type LibHandle = isize; // windows-sys 0.52 HMODULE

#[cfg(not(windows))]
#[derive(Clone, Copy)]
struct LibHandle(std::ptr::NonNull<()>);

// Symbols resolved at runtime.
#[cfg(windows)]
unsafe fn load_lib(path: &std::path::Path) -> Result<LibHandle, String> {
    let c = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    let h: LibHandle = LoadLibraryA(c.as_ptr() as *const u8);
    if h == 0 {
        return Err(format!("LoadLibraryA failed, GetLastError={}", unsafe {
            GetLastError()
        }));
    }
    Ok(h)
}

#[cfg(not(windows))]
unsafe fn load_lib(path: &std::path::Path) -> Result<LibHandle, String> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
    let h = libc::dlopen(c.as_ptr(), libc::RTLD_NOW);
    if h.is_null() {
        return Err("dlopen failed".into());
    }
    Ok(LibHandle(std::ptr::NonNull::new_unchecked(h.cast())))
}

#[cfg(windows)]
unsafe fn symbol(lib: LibHandle, name: &str) -> Result<*const (), String> {
    let c = std::ffi::CString::new(name).unwrap();
    let p = GetProcAddress(lib, c.as_ptr() as *const u8);
    let p = match p {
        Some(f) => f as *const (),
        None => return Err(format!("GetProcAddress({name}) failed")),
    };
    Ok(p)
}

#[cfg(not(windows))]
unsafe fn symbol(lib: LibHandle, name: &str) -> Result<*const (), String> {
    let c = std::ffi::CString::new(name).unwrap();
    let p = libc::dlsym(lib.0.as_ptr() as *mut std::ffi::c_void, c.as_ptr());
    if p.is_null() {
        return Err(format!("dlsym({name}) failed"));
    }
    Ok(p as *const ())
}

fn cdylib_path() -> std::path::PathBuf {
    let manifest = env!("CARGO_MANIFEST_DIR");
    #[cfg(target_os = "windows")]
    let name = "proxicord.dll";
    #[cfg(target_os = "macos")]
    let name = "libproxicord.dylib";
    #[cfg(all(unix, not(target_os = "macos")))]
    let name = "libproxicord.so";
    std::path::Path::new(manifest)
        .join("target/release")
        .join(name)
}

type OpenFn = unsafe extern "C" fn(*const std::os::raw::c_char) -> *mut ();
type SearchFn = unsafe extern "C" fn(*mut (), *const f32, i32, i32, *mut u32, *mut f32) -> i32;
type CloseFn = unsafe extern "C" fn(*mut ());

/// Tiny deterministic clustered corpus (same shape as the lib tests).
fn synthetic(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<f32> {
    use rand::Rng;
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mut out = vec![0.0f32; n * dim];
    for i in 0..n {
        let c = (i % clusters) as f32;
        let row = &mut out[i * dim..(i + 1) * dim];
        for cell in row.iter_mut().take(dim) {
            *cell = c * 10.0 + rng.gen::<f32>() * 0.8;
        }
    }
    out
}

#[test]
fn ffi_abi_open_search_close_roundtrip() {
    let lib_path = cdylib_path();
    if !lib_path.is_file() {
        panic!(
            "cdylib not found at {} — run `cargo build --release --lib` first, then this test",
            lib_path.display()
        );
    }
    unsafe {
        let lib = load_lib(&lib_path).expect("load cdylib");
        let open: OpenFn = std::mem::transmute(symbol(lib, "proxicord_open").unwrap());
        let search: SearchFn = std::mem::transmute(symbol(lib, "proxicord_search").unwrap());
        let close: CloseFn = std::mem::transmute(symbol(lib, "proxicord_close").unwrap());

        // 1. Build + save a tiny index through the Rust API.
        let dim = 16usize;
        let vectors = synthetic(500, dim, 8, 99);
        let mut cfg = proxicord::engines::config::L2Config::default();
        cfg.index.nlist = 32;
        cfg.index.train_sample = 300;
        cfg.index.kmeans_iters = 4;
        cfg.index.pq_iters = 4;
        let index = proxicord::engines::index::IvfIndex::build(
            &vectors,
            dim,
            &cfg,
            proxicord::engines::config::RerankPrecision::F32,
        )
        .expect("build");
        let tmp = tempfile::Builder::new()
            .prefix("proxicord_ffi_smoke")
            .suffix(".index")
            .tempdir()
            .expect("tmpdir");
        let index_file = tmp.path().join("smoke.index");
        let storage = proxicord::engines::storage::StorageEngine::new(Default::default());
        storage
            .save_index(&index, index_file.to_str().unwrap())
            .expect("save");

        // 2. Open through the ABI (UTF-8 path, NUL-terminated).
        let cpath = std::ffi::CString::new(index_file.to_str().unwrap()).unwrap();
        let handle = open(cpath.as_ptr());
        assert!(
            !handle.is_null(),
            "proxicord_open must return a handle for a valid index file"
        );

        // 3. Search an exact corpus point through the ABI: rank 1 = itself.
        let k = 10i32;
        let mut ids = [0u32; 10];
        let mut dists = [0f32; 10];
        let query = vectors[7 * dim..(7 + 1) * dim].as_ptr();
        let rc = search(
            handle,
            query,
            dim as i32,
            k,
            ids.as_mut_ptr(),
            dists.as_mut_ptr(),
        );
        assert_eq!(rc, k, "proxicord_search must write k results on success");
        assert_eq!(ids[0], 7, "exact corpus point must rank 1");
        assert!(
            dists[0].abs() < 1e-4,
            "self distance must be ~0, got {}",
            dists[0]
        );
        // Results unique + ascending by distance.
        for w in ids.windows(2) {
            assert_ne!(w[0], w[1], "results must be unique");
        }
        for w in dists.windows(2) {
            assert!(w[0] <= w[1], "distances must ascend");
        }

        // 4. Error codes: dim mismatch and null handle.
        let rc = search(
            handle,
            query,
            (dim + 1) as i32,
            k,
            ids.as_mut_ptr(),
            dists.as_mut_ptr(),
        );
        assert_eq!(rc, -2, "dim mismatch must return -2");
        let rc = search(
            std::ptr::null_mut(),
            query,
            dim as i32,
            k,
            ids.as_mut_ptr(),
            dists.as_mut_ptr(),
        );
        assert_eq!(rc, -1, "null handle must return -1");
        let rc = search(
            handle,
            query,
            dim as i32,
            0,
            ids.as_mut_ptr(),
            dists.as_mut_ptr(),
        );
        assert_eq!(rc, -4, "k <= 0 must return -4");

        // 5. Open failures: missing file + NULL path.
        let bad = std::ffi::CString::new("does-not-exist-12345.index").unwrap();
        assert!(
            open(bad.as_ptr()).is_null(),
            "missing file must return NULL"
        );
        assert!(
            open(std::ptr::null()).is_null(),
            "NULL path must return NULL"
        );

        // 6. Close (and a NULL close is a no-op).
        close(handle);
        close(std::ptr::null_mut());
    }
}
