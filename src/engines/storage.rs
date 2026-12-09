//! Storage Engine (blueprint §14).
//!
//! Persists the certified index (and the shadow buffer) to the filesystem with
//! a versioned, checksummed format so corrupted files are rejected on load
//! (blueprint §31.1 "Index Corruption -> Reload from storage").

use crate::core::interfaces::ShadowBuffer;
use crate::engines::config::StorageConfig;
use crate::engines::index::{IndexError, IvfIndex};

/// FNV-1a 64-bit checksum.
pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

/// Atomic file write: write to a `<name>.tmp-<pid>` sibling, then rename over
/// the target. `std::fs::rename` replaces an existing destination on both
/// Windows (MoveFileEx / MOVEFILE_REPLACE_EXISTING) and POSIX, so a crash
/// mid-write never leaves a truncated index behind (master spec section 15).
pub fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut tmp_name = path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_default();
    tmp_name.push(format!(".tmp-{}", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    std::fs::write(&tmp, bytes)?;
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

const MAGIC: &[u8; 8] = b"L2SPX001";
const SHADOW_MAGIC: &[u8; 8] = b"L2SHD001";
const TOMB_MAGIC: &[u8; 8] = b"L2STMB01";
/// v3: the index payload carries the coarse routing level (v2 files lack it
/// and are rejected; the coarse level changes routing to a cheap code scan).
/// v4: F16 rerank store is serialized as native u16 (2 bytes per element)
/// instead of u64 (8 bytes).  v3 files with F16 data are auto-detected and
/// loaded correctly via the 4× size heuristic in IvfIndex::from_bytes.
/// v5: the two-tier PQ section (spec §7.1) — appended after the v4 tail,
/// led by the `TT01` marker, and present ONLY when the index carries the
/// 4-bit filter tier. A no-two-tier v5 payload is byte-identical to v4, so
/// the append-only rule holds in both directions (v5 readers accept v3/v4;
/// pre-v5 binaries reject v5 files cleanly with `BadVersion(5)`).
const FORMAT_VERSION: u32 = 5;

#[derive(Debug)]
pub enum StorageError {
    Io(std::io::Error),
    Corrupt(String),
    BadVersion(u32),
    Index(IndexError),
}

impl std::fmt::Display for StorageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StorageError::Io(e) => write!(f, "storage io: {e}"),
            StorageError::Corrupt(m) => write!(f, "corrupt storage file: {m}"),
            StorageError::BadVersion(v) => write!(f, "unsupported format version: {v}"),
            StorageError::Index(e) => write!(f, "index: {e}"),
        }
    }
}

impl std::error::Error for StorageError {}

impl From<std::io::Error> for StorageError {
    fn from(e: std::io::Error) -> Self {
        StorageError::Io(e)
    }
}

pub struct StorageEngine {
    pub config: StorageConfig,
}

impl StorageEngine {
    pub fn new(config: StorageConfig) -> Self {
        Self { config }
    }

    /// Save the index as a versioned, checksummed file.
    pub fn save_index(&self, index: &IvfIndex, path: &str) -> Result<(), StorageError> {
        let payload = index.to_bytes();
        self.write_index_payload(&payload, path)
    }

    /// Save the ANN payload to the normal index file and its compressed exact
    /// rerank vectors to `<path>.rerank`, avoiding a corpus-sized index-file
    /// serialization allocation.
    pub fn save_index_file_backed(&self, index: &IvfIndex, path: &str) -> Result<(), StorageError> {
        let rerank_path = format!("{path}.rerank");
        let payload = index
            .to_bytes_file_backed(std::path::Path::new(&rerank_path))
            .map_err(StorageError::Index)?;
        self.write_index_payload(&payload, path)
    }

    fn write_index_payload(&self, payload: &[u8], path: &str) -> Result<(), StorageError> {
        let checksum = fnv1a64(payload);
        let mut w = crate::utils::byteio::ByteWriter::new(payload.len() + 32);
        w.bytes(MAGIC);
        w.u32(FORMAT_VERSION);
        w.u64(checksum);
        w.bytes(payload);
        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        write_atomic(std::path::Path::new(path), &w.into_vec())?;
        Ok(())
    }

    /// Load an index, mapping its rerank sidecar when the serialized payload
    /// declares one; legacy inline-rerank payloads remain supported.
    pub fn load_index(&self, path: &str) -> Result<IvfIndex, StorageError> {
        let bytes = std::fs::read(path)?;
        let payload = Self::index_payload(&bytes)?;
        let rerank_path = format!("{path}.rerank");
        IvfIndex::from_bytes_file_backed(payload, std::path::Path::new(&rerank_path))
            .map_err(StorageError::Index)
    }

    /// Load a complete, self-contained index file from memory.
    ///
    /// File-backed indexes with a separate `.rerank` sidecar must use
    /// [`Self::load_index`] because the sidecar is not present in `bytes`.
    pub fn load_index_from_bytes(&self, bytes: &[u8]) -> Result<IvfIndex, StorageError> {
        IvfIndex::from_bytes(Self::index_payload(bytes)?).map_err(StorageError::Index)
    }

    /// Persist hard-purge tombstones as a checksummed sidecar (`<index>.tomb`).
    /// A sidecar is only written when there are deletions; indexes saved
    /// before hard-purge existed simply have no sidecar.
    pub fn save_tombstones(
        &self,
        tombstones: &std::collections::BTreeSet<u32>,
        path: &str,
    ) -> Result<(), StorageError> {
        let mut payload = crate::utils::byteio::ByteWriter::new(8 + tombstones.len() * 4);
        payload.u64(tombstones.len() as u64);
        for &id in tombstones {
            payload.u32(id);
        }
        let payload = payload.into_vec();
        let checksum = fnv1a64(&payload);
        let mut w = crate::utils::byteio::ByteWriter::new(payload.len() + 24);
        w.bytes(TOMB_MAGIC);
        w.u32(FORMAT_VERSION);
        w.u64(checksum);
        w.bytes(&payload);
        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        write_atomic(std::path::Path::new(path), &w.into_vec())?;
        Ok(())
    }

    fn index_payload(bytes: &[u8]) -> Result<&[u8], StorageError> {
        if bytes.len() < 20 || &bytes[0..8] != MAGIC {
            return Err(StorageError::Corrupt("bad magic".into()));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != FORMAT_VERSION && version != 3 && version != 4 {
            return Err(StorageError::BadVersion(version));
        }
        let stored_checksum = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
        let payload = &bytes[20..];
        let actual = fnv1a64(payload);
        if actual != stored_checksum {
            return Err(StorageError::Corrupt(format!(
                "checksum mismatch (stored {stored_checksum:#x}, actual {actual:#x})"
            )));
        }
        Ok(payload)
    }

    /// Load tombstones; a missing sidecar means "no deletions" (backward
    /// compatible with indexes saved before hard-purge existed).
    pub fn load_tombstones(
        &self,
        path: &str,
    ) -> Result<std::collections::BTreeSet<u32>, StorageError> {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(std::collections::BTreeSet::new());
            }
            Err(e) => return Err(StorageError::Io(e)),
        };
        if bytes.len() < 20 || &bytes[0..8] != TOMB_MAGIC {
            return Err(StorageError::Corrupt("bad tombstone magic".into()));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != FORMAT_VERSION && version != 3 && version != 4 {
            return Err(StorageError::BadVersion(version));
        }
        let stored = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
        let payload = &bytes[20..];
        if fnv1a64(payload) != stored {
            return Err(StorageError::Corrupt("tombstone checksum mismatch".into()));
        }
        let mut r = crate::utils::byteio::ByteReader::new(payload);
        let n = r.u64().map_err(StorageError::Corrupt)? as usize;
        let mut out = std::collections::BTreeSet::new();
        for _ in 0..n {
            out.insert(r.u32().map_err(StorageError::Corrupt)?);
        }
        Ok(out)
    }

    pub fn save_shadow(&self, shadow: &ShadowBuffer, path: &str) -> Result<(), StorageError> {
        let mut w = crate::utils::byteio::ByteWriter::new(64 + shadow.added.len() * 4);
        w.bytes(SHADOW_MAGIC);
        w.u32(FORMAT_VERSION);
        let mut payload = crate::utils::byteio::ByteWriter::new(32 + shadow.added.len() * 4);
        payload.u32(shadow.dim as u32);
        payload.u64(shadow.added.len() as u64);
        payload.bytes(
            &shadow
                .added
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        payload.u64(shadow.added_ids.len() as u64);
        payload.bytes(
            &shadow
                .added_ids
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        payload.u32(shadow.next_id);
        let payload = payload.into_vec();
        w.u64(fnv1a64(&payload));
        w.bytes(&payload);
        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        write_atomic(std::path::Path::new(path), &w.into_vec())?;
        Ok(())
    }

    pub fn load_shadow(&self, path: &str) -> Result<ShadowBuffer, StorageError> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 20 || &bytes[0..8] != SHADOW_MAGIC {
            return Err(StorageError::Corrupt("bad shadow magic".into()));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != FORMAT_VERSION && version != 3 && version != 4 {
            return Err(StorageError::BadVersion(version));
        }
        let stored = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
        let payload = &bytes[20..];
        if fnv1a64(payload) != stored {
            return Err(StorageError::Corrupt("shadow checksum mismatch".into()));
        }
        let mut r = crate::utils::byteio::ByteReader::new(payload);
        let dim = r.u32().map_err(StorageError::Corrupt)? as usize;
        let n_added = r.u64().map_err(StorageError::Corrupt)? as usize;
        let added_bytes = r
            .bytes_len(n_added * dim * 4)
            .map_err(StorageError::Corrupt)?;
        let mut added = Vec::with_capacity(n_added * dim);
        for chunk in added_bytes.chunks_exact(4) {
            added.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let n_ids = r.u64().map_err(StorageError::Corrupt)? as usize;
        let id_bytes = r.bytes_len(n_ids * 4).map_err(StorageError::Corrupt)?;
        let mut added_ids = Vec::with_capacity(n_ids);
        for chunk in id_bytes.chunks_exact(4) {
            added_ids.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let next_id = r.u32().map_err(StorageError::Corrupt)?;
        Ok(ShadowBuffer {
            added,
            dim,
            added_ids,
            next_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::config::L2Config;
    use crate::engines::index::RerankPrecision;

    #[test]
    fn fnv_smoke() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_ne!(fnv1a64(b"a"), fnv1a64(b"b"));
    }

    #[test]
    fn file_backed_index_roundtrip_maps_rerank_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("file-backed.idx");
        let path_str = path.to_str().unwrap();
        let dim = 16;
        let n = 500;
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(17);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 8.0).collect();
        let mut cfg = L2Config::default();
        cfg.index.nlist = 32;
        cfg.index.train_sample = 300;
        cfg.index.kmeans_iters = 4;
        cfg.index.pq_iters = 4;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F16).unwrap();
        let engine = StorageEngine::new(StorageConfig::default());
        engine.save_index_file_backed(&index, path_str).unwrap();
        let loaded = engine.load_index(path_str).unwrap();
        assert!(loaded.rerank().is_file_backed());
        assert_eq!(loaded.rerank().resident_bytes(), 0);
        assert!(
            std::fs::metadata(format!("{path_str}.rerank"))
                .unwrap()
                .len()
                > n as u64
        );
        let query = vectors[91 * dim..92 * dim].to_vec();
        let expected = index.exact_search(&query, 10);
        let actual = loaded.exact_search(&query, 10);
        assert_eq!(actual.len(), expected.len());
        for (expected, actual) in expected.iter().zip(&actual) {
            assert_eq!(expected.0, actual.0);
            assert!((expected.1 - actual.1).abs() <= 2e-5);
        }

        drop(loaded);
        let mut corrupt_sidecar = std::fs::read(format!("{path_str}.rerank")).unwrap();
        let last = corrupt_sidecar.len() - 1;
        corrupt_sidecar[last] ^= 0x01;
        std::fs::write(format!("{path_str}.rerank"), corrupt_sidecar).unwrap();
        assert!(engine.load_index(path_str).is_err());
    }

    // ------------------------------------------------------------------
    // Storage v5 - two-tier roundtrip, byte-identical-when-off, version gate
    // ------------------------------------------------------------------

    fn two_tier_config() -> L2Config {
        let mut cfg = L2Config::default();
        cfg.opq.enabled = true;
        cfg.index.nlist = 32;
        cfg.index.train_sample = 800;
        cfg.index.kmeans_iters = 4;
        cfg.index.pq_iters = 4;
        cfg.quant.two_tier = true;
        cfg
    }

    /// A two-tier (v5) index saves, loads and queries identically; the file's
    /// version field is 5, and a PRE-v5 binary's version gate
    /// (`version != 4 && version != 3` -> BadVersion) rejects it cleanly -
    /// the R7 rollback guarantee, tested against the exact gate expression
    /// the old binaries ran (the old binary itself is not runnable here).
    #[test]
    fn two_tier_v5_roundtrip_and_version_gate() {
        let dim = 16;
        let n = 800;
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 8.0).collect();
        let mut cfg = two_tier_config();
        cfg.quant.two_tier_rerank_bits = 4;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::Auto).unwrap();
        assert!(index.filter_quant().is_some());
        assert_eq!(index.rerank_precision(), RerankPrecision::P4);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tt_v5.idx");
        let path_str = path.to_str().unwrap();
        let engine = StorageEngine::new(StorageConfig::default());
        engine.save_index(&index, path_str).unwrap();
        // Envelope version: the two-tier file is v5.
        let raw = std::fs::read(path_str).unwrap();
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        assert_eq!(version, 5, "two-tier files must carry FORMAT_VERSION 5");
        // Old-gate rejection: a pre-v5 binary (accepting only 3/4) refuses.
        let old_gate_accepts = version == 4 || version == 3;
        assert!(
            !old_gate_accepts,
            "pre-v5 binaries must reject v5 files (BadVersion)"
        );
        // Roundtrip: identical payload bytes and identical queries.
        let loaded = engine.load_index(path_str).unwrap();
        assert!(loaded.filter_quant().is_some());
        assert_eq!(loaded.ann_index_bytes(), index.ann_index_bytes());
        assert_eq!(loaded.filter_planes_bytes(), index.filter_planes_bytes());
        let q: Vec<f32> = (0..dim).map(|i| (i % 5) as f32).collect();
        let a = index.exact_search(&q, 5);
        let b = loaded.exact_search(&q, 5);
        assert_eq!(a, b);
        let re_saved = index.to_bytes();
        let _ = re_saved;
    }

    /// Byte-identical-when-off (spec 7.1): a no-two-tier v5 payload carries
    /// NO two-tier section - it ends exactly where the v4 payload ends - and
    /// a plain v5 file roundtrips through the same loader.
    #[test]
    fn plain_v5_payload_is_v4_shaped() {
        let dim = 16;
        let n = 500;
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 8.0).collect();
        let mut cfg = L2Config::default();
        cfg.opq.enabled = true;
        cfg.index.nlist = 32;
        cfg.index.train_sample = 400;
        cfg.index.kmeans_iters = 4;
        cfg.index.pq_iters = 4;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F16).unwrap();
        assert!(index.filter_quant().is_none());
        let payload = index.to_bytes();
        assert!(
            payload.windows(4).all(|w| w != b"TT01"),
            "no-two-tier payload must carry no TT01 marker"
        );
        // The payload parses fully (all bytes consumed = the v4-shaped tail).
        let parsed = IvfIndex::from_bytes(&payload).unwrap();
        assert!(parsed.filter_quant().is_none());
        // And the v5 envelope still loads through the storage engine.
        let dir = tempfile::tempdir().unwrap();
        let path_str = dir
            .path()
            .join("plain_v5.idx")
            .to_str()
            .unwrap()
            .to_string();
        let engine = StorageEngine::new(StorageConfig::default());
        engine.save_index(&index, &path_str).unwrap();
        let raw = std::fs::read(&path_str).unwrap();
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 5);
        let loaded = engine.load_index(&path_str).unwrap();
        let q: Vec<f32> = (0..dim).map(|i| (i % 3) as f32).collect();
        assert_eq!(index.exact_search(&q, 5), loaded.exact_search(&q, 5));
    }

    /// v5 file-backed save/load with the P4 grid inline and the packed
    /// payload in the sidecar (spec 7.1: the P4 scales stay inline, the code
    /// payload goes to the sidecar).
    #[test]
    fn two_tier_file_backed_roundtrip_keeps_grid_inline() {
        let dim = 16;
        let n = 600;
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 8.0).collect();
        let index =
            IvfIndex::build(&vectors, dim, &two_tier_config(), RerankPrecision::Auto).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path_str = dir.path().join("tt_fb.idx").to_str().unwrap().to_string();
        let engine = StorageEngine::new(StorageConfig::default());
        engine.save_index_file_backed(&index, &path_str).unwrap();
        let loaded = engine.load_index(&path_str).unwrap();
        assert!(loaded.rerank().is_file_backed());
        assert!(loaded.filter_quant().is_some());
        assert_eq!(loaded.rerank_precision(), RerankPrecision::P4);
        // The grid must have been injected from the inline payload.
        loaded.rerank().verify_pq_grid().unwrap();
        let q: Vec<f32> = (0..dim).map(|i| (i % 4) as f32).collect();
        let expected = index.exact_search(&q, 10);
        let actual = loaded.exact_search(&q, 10);
        for (e, a) in expected.iter().zip(&actual) {
            assert_eq!(e.0, a.0);
            assert!((e.1 - a.1).abs() <= 2e-5);
        }
        // The sidecar holds the packed payload (n * ceil(dim/2) bytes + 40).
        let sidecar = std::fs::metadata(format!("{path_str}.rerank"))
            .unwrap()
            .len();
        assert_eq!(sidecar as usize, 40 + n * dim.div_ceil(2));
    }

    #[test]
    fn index_roundtrip_and_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idx.bin");
        let path = path.to_str().unwrap();
        // Build a tiny index.
        let dim = 16;
        let n = 500;
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 8.0).collect();
        let mut cfg = L2Config::default();
        cfg.index.nlist = 32;
        cfg.index.train_sample = 300;
        cfg.index.kmeans_iters = 4;
        cfg.index.pq_iters = 4;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F16).unwrap();
        let engine = StorageEngine::new(StorageConfig::default());
        engine.save_index(&index, path).unwrap();
        let loaded = engine.load_index(path).unwrap();
        assert_eq!(loaded.n, index.n);
        assert_eq!(loaded.dim, index.dim);
        assert_eq!(loaded.nlist, index.nlist);
        assert_eq!(loaded.ann_index_bytes(), index.ann_index_bytes());
        // Same query must return the same top-1.
        let q: Vec<f32> = (0..dim).map(|i| (i % 5) as f32).collect();
        let a = index.exact_search(&q, 5);
        let b = loaded.exact_search(&q, 5);
        assert_eq!(a, b);
        // Corrupt a byte -> checksum must reject.
        let mut bytes = std::fs::read(path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(path, &bytes).unwrap();
        assert!(engine.load_index(path).is_err());
    }
}
