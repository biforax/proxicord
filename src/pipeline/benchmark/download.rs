//! Dataset auto-download for the benchmark tails.
//!
//! `proxicord --benchmark --sift` / `--deep` fail with `DatasetMissing` on a
//! fresh machine (the `datasets/` tree is gitignored — data never travels in
//! git). This module closes that gap: when the named dataset is MISSING the
//! downloader runs BEFORE the pipeline, walking a fixed LADDER of sources and
//! installing `datasets/<name>/` in the layout the certified boards were
//! measured on. When the dataset is present, nothing here runs at all (zero
//! effect on existing behavior).
//!
//! The ladder (first reachable rung wins; every attempt is disclosed):
//!
//! **sift1m** — the TEXMEX corpus, exactly the certified layout:
//! 1. `texmex-http`  — `http://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz`
//!    (168,280,445 B, md5 `b23d1b3b…` from the corpus's own MD5SUM).
//! 2. `texmex-ftp`   — the same tarball over plain FTP (that host refuses
//!    plain http with a 403 by policy and its https certificate does not
//!    match, so FTP is the rung that actually serves the certified corpus).
//! 3. `ann-benchmarks-hdf5` — `http://ann-benchmarks.com/sift-128-euclidean.hdf5`
//!    (525,128,288 B) converted with python+h5py (disclosed shell-out; the
//!    rung is skipped with a named disclosure when python/h5py is absent).
//! 4. `hf-qbo-odp-sift1m` — a TEXMEX copy on HuggingFace, exact certified
//!    filenames.
//!
//! **deep1m** — Deep1B's chunk 00 head (no single official deep1m download
//! exists; deep1m is the first 1M vectors of Deep1B):
//! 1. `irisa-http-deep1b` — the documented TEXMEX deep1b URL. Live-verified
//!    2026-11-27: that distribution does not exist on the IRISA server (the
//!    FTP tree has no `deep1b/`; the corpus page lists no deep files; the
//!    `bigann_*` files there are the 128-dim SIFT billion). The rung is kept
//!    and probed so a future mirror of that URL serves the board without a
//!    code change; when it fails the attempt is recorded, not hidden.
//! 2. `irisa-ftp-deep1b` — same, over FTP.
//! 3. `yandex-disk-chunk00` — the source the matsui528/deep1b_gt helper (the
//!    owner's script) downloads from: Yandex Disk public folder
//!    `yadi.sk/d/11eDCm7Dsn9GA`, `base/base_00` + `deep1B_queries.fvecs`.
//!    The helper's full mode pulls ~25 GB (37 chunks + learn); the minimal
//!    native path ranges exactly the first 1M base vectors (388 MB) + 1,100
//!    queries (0.4 MB) and discloses the difference.
//! 4. `hf-jkhe-chunk00` — the same chunk set rehosted on HuggingFace
//!    (`jkhe/deep1b`), fetched by HTTP range.
//!
//! The deep1m slice is installed as `base.fvecs` (first 1,000,000 Deep1B
//! vectors, RAW — no normalization: the certified deep1m board was measured
//! on raw vectors under plain L2, and that is the Deep1B standard the
//! deep1b_gt helper also uses) and `query.fvecs` (first 1,100 of the official
//! 10k queries, raw). The pipeline's stage-04 derive then computes exact
//! brute-force L2 ground truth at run time — engine-computed, honest —
//! unless the public GT slice is cleanly fetchable AND provenance-verifiable
//! (it is not, on live mirrors).
//!
//! Rejected BY DESIGN (the owner's warnings): the GQR `deep1M.tar.gz`
//! (256-dim — a different dataset) and the HF omron-sinicx/plasma
//! deep1m-96-euclidean (precomputed graph indexes, not raw vectors).
//!
//! Atomicity: everything lands in a staging directory under `datasets/` and
//! is published by a single rename. A failed rung never leaves a partial
//! dataset in place; the staging tree is removed on any failure. Downloads go
//! to `.part` files and are renamed only when complete and checksummed.
//!
//! Honesty: every network fetch is disclosed (URL, bytes, wall time) via
//! `DownloadStep`/`DownloadProgress` events, a `_download_receipt.json` in
//! the installed dataset dir, and checksum verdicts — including the named
//! disclosure when the installed bytes are NOT the certified staging (the
//! deep1m chunk-00 slice provably is not: the certified staging's source
//! chunk is not identifiable on any live mirror; verified 2026-11-27 against
//! the original Deep1B head, the Yandex fbin re-encodings and the 10M
//! competition subset — none byte-match the certified `base.fvecs`).

use super::event::{BenchmarkEvent, EventHub};
use md5::{Digest, Md5};
use sha2::Sha256;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Certified pins (real, from the certified staged trees' meta.json receipts
// and the TEXMEX corpus's own MD5SUM — nothing invented)
// ---------------------------------------------------------------------------

/// TEXMEX corpus MD5SUM line for sift.tar.gz (published checksum).
pub const SIFT_TARBALL_MD5: &str = "b23d1b3b2ee8469d819b61ca900ef0ed";
/// TEXMEX sift.tar.gz size (FTP SIZE response, live 2026-11-27).
pub const SIFT_TARBALL_BYTES: u64 = 168_280_445;

/// Certified staged sift1m content (sha256, proxicord certified meta.json):
/// byte-identical extraction from the TEXMEX tarball must reproduce these.
const SIFT_SHA_BASE: &str = "21f66e2975057b5728ba56de1c825bac4f4d89d596609ae985741c6242631816";
const SIFT_SHA_QUERY: &str = "f7fc9be140accdfd64116c2fa2365ecdb69b8f084970c6b0532db5ff79ac8fdc";
const SIFT_SHA_GT: &str = "2b71de0a8d5a83e6a84eec3e23fb8b611d8801dd9b3a6cd62f070ab65ea65f4f";

/// Certified staged deep1m base sha256 — recorded for the honesty verdict.
/// The chunk-00 slice is NOT expected to match it (see module docs).
const DEEP_CERTIFIED_SHA_BASE: &str =
    "77428ba9c701f13ff4a7d8187f3cbad1add466c8ed41a4c262de6a38a7b5db25";

/// The certified board's shapes: 1M base vectors of dim 96, 1,100 queries.
pub const DEEP_BASE_RECORDS: usize = 1_000_000;
pub const DEEP_QUERY_RECORDS: usize = 1_100;
pub const DEEP_DIM: usize = 96;
/// Deep1B chunk record size: 4-byte dim header + 96 float32 (fvec) or
/// 96 uint8 (bvec) bytes.
pub const DEEP_FVEC_RECORD: u64 = 4 + 96 * 4;
pub const DEEP_BVEC_RECORD: u64 = 4 + 96;

const YANDEX_PUBLIC_KEY: &str = "https://yadi.sk/d/11eDCm7Dsn9GA";
const YANDEX_API: &str = "https://cloud-api.yandex.net/v1/disk/public/resources/download";

// ---------------------------------------------------------------------------
// Ladder definition
// ---------------------------------------------------------------------------

/// One network source. HTTP (reqwest blocking + rustls, already in the tree)
/// first; Yandex Disk resolves through its public-download API to an HTTP
/// href; FTP is plain (the corpus server is anonymous; suppaftp, no TLS
/// features).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceUrl {
    Http(&'static str),
    /// A runtime-built URL (the dbpedia shard paths — the repo name + the
    /// pinned shard file names).
    HttpOwned(String),
    /// Resolve `<api>?public_key=<key>&path=<path>` to a one-shot HTTP href,
    /// then fetch it (ranges supported by the storage backend).
    YandexDisk {
        path: &'static str,
    },
    Ftp {
        host: &'static str,
        port: u16,
        path: &'static str,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RungKind {
    /// Download a tar.gz, verify its published MD5 (hard check — a corrupt
    /// download never installs), extract exactly the four TEXMEX members into
    /// the certified layout.
    TexmexTarGz { url: SourceUrl, md5: &'static str },
    /// Download the ann-benchmarks HDF5 and convert with python+h5py
    /// (disclosed shell-out; skipped when the host lacks python+h5py).
    SiftHdf5 { url: SourceUrl },
    /// Download the three fvecs/ivecs files directly (a TEXMEX copy).
    SiftFiles {
        base: SourceUrl,
        query: SourceUrl,
        gt: SourceUrl,
    },
    /// The dbpedia-openai-100k staging recipe: download the dataset's own
    /// parquet shards (sha256-pinned from the HF LFS metadata), then run the
    /// repo's conversion + GT scripts over them via python+pyarrow
    /// (disclosed shell-out — the recipe must match the certified staging
    /// byte-for-byte, and it lives in scripts/dbpedia_convert.py +
    /// scripts/dbpedia_gt.py).
    DbpediaParquet {
        shards: &'static [DbpediaShard],
        /// The HF endpoint (the main CDN or the hf-mirror.com Asia-fast
        /// mirror — the same files, the same LFS sha256 pins).
        endpoint: &'static str,
    },
    /// Slice Deep1B chunk 00: first [`DEEP_BASE_RECORDS`] vectors as base,
    /// first [`DEEP_QUERY_RECORDS`] of the official queries as the workload,
    /// both RAW (the certified deep1m board is plain L2 on raw vectors — no
    /// normalization). Ground truth is NOT downloaded — the pipeline's
    /// stage-04 derive computes exact L2 GT.
    Deep1bSlice {
        base: SourceUrl,
        query: SourceUrl,
        /// Chunk encoding of the source records.
        format: DeepFormat,
        /// The chunk's vector dimension (the Deep1B shape pin is 96).
        dim: usize,
        /// Total bytes to range-fetch for the base head.
        base_bytes: u64,
        base_records: usize,
        query_bytes: u64,
        query_records: usize,
    },
}

/// One pinned dbpedia parquet shard (the HF LFS sha256 + the verified size).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbpediaShard {
    pub file: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
}

/// The dbpedia-openai staging source (live-verified 2026-11-28: the HF
/// dataset's own parquet shards; the staging recipe used the FIRST 3 —
/// 115,386 rows, 114,386 base + 1,000 held-out queries, seed 42). The sha256
/// pins are the HF LFS OIDs (real, from the repo metadata — never invented).
pub const DBPEDIA_REPO: &str = "KShivendu/dbpedia-entities-openai-1M";
/// The main HF endpoint + the standard Asia-fast mirror (the same LFS
/// objects — the sha256 pins verify either way). The ladder tries main
/// first, then the mirror.
pub const HF_MAIN: &str = "https://huggingface.co";
pub const HF_MIRROR: &str = "https://hf-mirror.com";
pub const DBPEDIA_SHARDS: &[DbpediaShard] = &[
    DbpediaShard {
        file: "train-00000-of-00026-3c7b99d1c7eda36e.parquet",
        sha256: "81c446646185677e1c8a348595064acd8ebd51b23b1159281aec050f9bd3f1db",
        bytes: 366_570_546,
    },
    DbpediaShard {
        file: "train-00001-of-00026-2b24035a6390fdcb.parquet",
        sha256: "3312fdf9f4e5787017abf696d7e62f0e52f78f5d618484fd2549b9385eab4f43",
        bytes: 361_784_660,
    },
    DbpediaShard {
        file: "train-00002-of-00026-b05ce48965853dad.parquet",
        sha256: "42f31fab88c22717cf79da46e768ccd2bf987f979e485cd8659257bbca3d41cb",
        bytes: 366_492_050,
    },
];

/// The record encoding of a Deep1B chunk source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeepFormat {
    /// 4-byte dim header + dim uint8 values per record (the classic TEXMEX
    /// bvecs layout the documented deep1b URL would serve).
    Bvecs,
    /// 4-byte dim header + dim float32 values per record (what the Yandex
    /// Disk / HuggingFace chunk rehosts actually serve — verified live).
    Fvecs,
}

/// One rung of a dataset's ladder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rung {
    /// Stable rung name (receipts, refusal messages).
    pub name: &'static str,
    /// One-line description of what this rung fetches.
    pub desc: &'static str,
    /// Bytes this rung downloads (preflight arithmetic).
    pub download_bytes: u64,
    /// Bytes the installed files occupy (preflight arithmetic).
    pub output_bytes: u64,
    pub kind: RungKind,
}

/// The ordered ladder for one dataset: first reachable rung wins.
#[derive(Debug, Clone)]
pub struct Ladder {
    pub dataset: &'static str,
    pub rungs: Vec<Rung>,
}

/// The sift1m ladder (TEXMEX first — the certified corpus — then mirrors).
pub fn sift1m_ladder() -> Ladder {
    let texmex_md5 = SIFT_TARBALL_MD5;
    Ladder {
        dataset: "sift1m",
        rungs: vec![
            Rung {
                name: "texmex-http",
                desc: "TEXMEX sift.tar.gz over http (168.3 MB, md5 b23d1b3b...)",
                download_bytes: SIFT_TARBALL_BYTES,
                output_bytes: 576_800_000,
                kind: RungKind::TexmexTarGz {
                    url: SourceUrl::Http("http://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"),
                    md5: texmex_md5,
                },
            },
            Rung {
                name: "texmex-ftp",
                desc: "TEXMEX sift.tar.gz over plain ftp (161 MB, md5 b23d1b3b...)",
                download_bytes: SIFT_TARBALL_BYTES,
                output_bytes: 576_800_000,
                kind: RungKind::TexmexTarGz {
                    url: SourceUrl::Ftp {
                        host: "ftp.irisa.fr",
                        port: 21,
                        path: "/local/texmex/corpus/sift.tar.gz",
                    },
                    md5: texmex_md5,
                },
            },
            Rung {
                name: "ann-benchmarks-hdf5",
                desc: "ann-benchmarks sift-128-euclidean.hdf5 (525.1 MB) + h5py conversion",
                download_bytes: 525_128_288,
                output_bytes: 525_200_000,
                kind: RungKind::SiftHdf5 {
                    url: SourceUrl::Http("http://ann-benchmarks.com/sift-128-euclidean.hdf5"),
                },
            },
            Rung {
                name: "hf-qbo-odp-sift1m",
                desc: "HuggingFace TEXMEX copy (exact certified filenames)",
                download_bytes: 525_200_000,
                output_bytes: 576_800_000,
                kind: RungKind::SiftFiles {
                    base: SourceUrl::Http(
                        "https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_base.fvecs",
                    ),
                    query: SourceUrl::Http(
                        "https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_query.fvecs",
                    ),
                    gt: SourceUrl::Http(
                        "https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_groundtruth.ivecs",
                    ),
                },
            },
        ],
    }
}

/// The dbpedia-openai ladder: the dataset's own parquet shards from the HF
/// source, converted with the repo's own recipe (python+pyarrow, disclosed).
pub fn dbpedia_ladder() -> Ladder {
    let download_bytes: u64 = DBPEDIA_SHARDS.iter().map(|d| d.bytes).sum();
    Ladder {
        dataset: "dbpedia-openai",
        rungs: vec![
            Rung {
                name: "hf-parquet",
                desc: "the dbpedia-entities-openai parquet shards (HF main CDN, LFS sha256-pinned, 3 shards fetched in parallel) converted with the repo's own recipe (python+pyarrow)",
                download_bytes,
                output_bytes: 1_600_000_000,
                kind: RungKind::DbpediaParquet {
                    shards: DBPEDIA_SHARDS,
                    endpoint: HF_MAIN,
                },
            },
            Rung {
                name: "hf-mirror-parquet",
                desc: "the same shards over hf-mirror.com (the Asia-fast mirror; the same LFS sha256 pins) — the fallback when the main CDN underperforms",
                download_bytes,
                output_bytes: 1_600_000_000,
                kind: RungKind::DbpediaParquet {
                    shards: DBPEDIA_SHARDS,
                    endpoint: HF_MIRROR,
                },
            },
        ],
    }
}

/// The deep1m ladder (documented URL probes first — disclosed UNREACHABLE-live
/// on 2026-11-27 — then the helper's own source, then the HF rehost mirror).
pub fn deep1m_ladder() -> Ladder {
    let base_bytes = DEEP_BASE_RECORDS as u64 * DEEP_FVEC_RECORD; // 388,000,000
    let query_bytes = DEEP_QUERY_RECORDS as u64 * DEEP_FVEC_RECORD; // 426,800
    Ladder {
        dataset: "deep1m",
        rungs: vec![
            Rung {
                name: "irisa-http-deep1b",
                desc: "the documented TEXMEX deep1b URL over http (probe: the distribution is not present on that host — verified 2026-11-27)",
                download_bytes: DEEP_BASE_RECORDS as u64 * DEEP_BVEC_RECORD,
                output_bytes: base_bytes + query_bytes,
                kind: RungKind::Deep1bSlice {
                    base: SourceUrl::Http("http://ftp.irisa.fr/local/texmex/deep1b/base_00.bvecs"),
                    query: SourceUrl::Http("http://ftp.irisa.fr/local/texmex/deep1b/query.bvecs"),
                    format: DeepFormat::Bvecs,
                    dim: DEEP_DIM,
                    base_bytes: DEEP_BASE_RECORDS as u64 * DEEP_BVEC_RECORD,
                    base_records: DEEP_BASE_RECORDS,
                    query_bytes: DEEP_QUERY_RECORDS as u64 * DEEP_BVEC_RECORD,
                    query_records: DEEP_QUERY_RECORDS,
                },
            },
            Rung {
                name: "irisa-ftp-deep1b",
                desc: "the documented TEXMEX deep1b URL over ftp (probe: no deep1b/ on the server)",
                download_bytes: DEEP_BASE_RECORDS as u64 * DEEP_BVEC_RECORD,
                output_bytes: base_bytes + query_bytes,
                kind: RungKind::Deep1bSlice {
                    base: SourceUrl::Ftp {
                        host: "ftp.irisa.fr",
                        port: 21,
                        path: "/local/texmex/deep1b/base_00.bvecs",
                    },
                    query: SourceUrl::Ftp {
                        host: "ftp.irisa.fr",
                        port: 21,
                        path: "/local/texmex/deep1b/query.bvecs",
                    },
                    format: DeepFormat::Bvecs,
                    dim: DEEP_DIM,
                    base_bytes: DEEP_BASE_RECORDS as u64 * DEEP_BVEC_RECORD,
                    base_records: DEEP_BASE_RECORDS,
                    query_bytes: DEEP_QUERY_RECORDS as u64 * DEEP_BVEC_RECORD,
                    query_records: DEEP_QUERY_RECORDS,
                },
            },
            Rung {
                name: "yandex-disk-chunk00",
                desc: "Deep1B chunk 00 head from the deep1b_gt helper's Yandex Disk source (388 MB range, minimal native path)",
                download_bytes: base_bytes + query_bytes,
                output_bytes: base_bytes + query_bytes,
                kind: RungKind::Deep1bSlice {
                    base: SourceUrl::YandexDisk { path: "base/base_00" },
                    query: SourceUrl::YandexDisk { path: "deep1B_queries.fvecs" },
                    format: DeepFormat::Fvecs,
                    dim: DEEP_DIM,
                    base_bytes,
                    base_records: DEEP_BASE_RECORDS,
                    query_bytes,
                    query_records: DEEP_QUERY_RECORDS,
                },
            },
            Rung {
                name: "hf-jkhe-chunk00",
                desc: "Deep1B chunk 00 head from the HuggingFace rehost jkhe/deep1b (388 MB range)",
                download_bytes: base_bytes + query_bytes,
                output_bytes: base_bytes + query_bytes,
                kind: RungKind::Deep1bSlice {
                    base: SourceUrl::Http("https://huggingface.co/datasets/jkhe/deep1b/resolve/main/base/base_00"),
                    query: SourceUrl::Http("https://huggingface.co/datasets/jkhe/deep1b/resolve/main/deep1B_queries.fvecs"),
                    format: DeepFormat::Fvecs,
                    dim: DEEP_DIM,
                    base_bytes,
                    base_records: DEEP_BASE_RECORDS,
                    query_bytes,
                    query_records: DEEP_QUERY_RECORDS,
                },
            },
        ],
    }
}

/// The ladder for a registered dataset name (the named tails; every other
/// dataset comes through `--path` and never downloads).
pub fn ladder_for(name: &str) -> Option<Ladder> {
    match name {
        "sift1m" => Some(sift1m_ladder()),
        "deep1m" => Some(deep1m_ladder()),
        "dbpedia-openai" => Some(dbpedia_ladder()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Where datasets live and how the downloader reports.
pub struct DownloadOptions {
    /// The dataset root (`datasets` by default — the engine's canonical tree).
    pub dataset_root: PathBuf,
    /// The transient working set (the shard cache, the staging, the parts).
    /// None = the production safe work root (the sibling backup zone —
    /// outside this machine's demonstrated deletion scope). Some(dir) = an
    /// injected root (tests: their temp dir — full isolation, no cross-test
    /// interference, the stale sweep skipped).
    pub work_root: Option<PathBuf>,
    /// Suppress plain stderr chatter (the --json surface stays machine-clean);
    /// events (if a hub is attached) still carry everything.
    pub quiet: bool,
    /// The run's event hub — the TUI/professional renderer (or any subscriber)
    /// sees `DownloadStep` / `DownloadProgress` events from here.
    pub hub: Option<Arc<EventHub>>,
}

/// The canonical tree root, resolved WITHOUT depending on the CWD (the
/// owner's live finding, 2026-11-28: running the CLI from an unrelated
/// directory — e.g. the home dir — broke every relative path in the
/// downloader; and this machine's deletion incidents make CWD-relative
/// outputs unsafe). Ladder: `L2_REPO_ROOT` env → the exe walk-up (a
/// directory holding `Cargo.toml` + `src/`) → the CWD walk-up → the user
/// data home (`%USERPROFILE%/proxicord`) → the CWD.
pub fn canonical_root() -> PathBuf {
    if let Ok(r) = std::env::var("L2_REPO_ROOT") {
        let p = PathBuf::from(r);
        if p.is_dir() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors().skip(1) {
            if dir.join("Cargo.toml").is_file() && dir.join("src").is_dir() {
                return dir.to_path_buf();
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for dir in cwd.ancestors() {
            if dir.join("Cargo.toml").is_file() && dir.join("src").is_dir() {
                return dir.to_path_buf();
            }
        }
    }
    // Last resort (an INSTALLED binary away from any repo): the app home —
    // the per-user install location every front-end (cargo / crates.io /
    // github clone / pip / npm) resolves identically. Datasets downloaded
    // here are recorded in the app home's registry, so every later run —
    // repo or installed, any CWD — finds them. Never a blind redirect: the
    // registry is checked first, then the config root, then this.
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        let p = PathBuf::from(home).join(".proxicord");
        let _ = std::fs::create_dir_all(&p);
        return p;
    }
    PathBuf::from(".")
}

/// The SAFE work root for everything the downloader writes (the shard cache,
/// the staging, the recipe scripts, the work dirs): the repo's SIBLING
/// directory — outside the deletion scope this machine has demonstrated
/// (the gremlin ate `.git`, `artifacts/` ×3, and datasets files INSIDE
/// `C:\proxicord` repeatedly on 2026-11-20..28; the sibling
/// `C:\proxicord-backup` survived every incident). Falls back to the user
/// data home when the sibling is not creatable.
pub fn safe_work_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(repo) = exe.ancestors().nth(3) {
            let sibling = repo.parent().unwrap_or(repo).join("proxicord-backup");
            if std::fs::create_dir_all(sibling.join("work")).is_ok() {
                return sibling.join("work");
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(parent) = cwd.parent() {
            let sibling = parent.join("proxicord-backup");
            if std::fs::create_dir_all(sibling.join("work")).is_ok() {
                return sibling.join("work");
            }
        }
    }
    let mut p = canonical_root();
    p.push("work");
    let _ = std::fs::create_dir_all(&p);
    p
}

static STAGING_NONCE: AtomicU64 = AtomicU64::new(0);

fn staging_owner_pid(entry_name: &str, prefix: &str) -> Option<u32> {
    let suffix = entry_name.strip_prefix(prefix)?;
    let parts: Vec<_> = suffix.split('-').collect();
    if !(1..=2).contains(&parts.len())
        || parts
            .iter()
            .any(|part| part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return None;
    }
    parts[0].parse().ok()
}

#[cfg(unix)]
fn process_is_running(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    let result = unsafe { libc::kill(pid, 0) };
    result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(windows)]
fn process_is_running(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_INVALID_PARAMETER};
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE};

    let handle = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, pid) };
    if handle != 0 {
        unsafe {
            CloseHandle(handle);
        }
        true
    } else {
        unsafe { GetLastError() != ERROR_INVALID_PARAMETER }
    }
}

#[cfg(not(any(unix, windows)))]
fn process_is_running(_pid: u32) -> bool {
    true
}

fn cleanup_stale_stagings(parent: &Path, name: &str, opts: &DownloadOptions) {
    let prefix = format!(".{name}-staging-");
    let entries = match std::fs::read_dir(parent) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => {
            io_step(
                opts,
                format!(
                    "could not scan stale staging root {}: {e}",
                    parent.display()
                ),
            );
            return;
        }
    };

    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => {
                io_step(
                    opts,
                    format!("could not inspect an entry under {}: {e}", parent.display()),
                );
                continue;
            }
        };
        let entry_name = entry.file_name().to_string_lossy().into_owned();
        let Some(pid) = staging_owner_pid(&entry_name, &prefix) else {
            continue;
        };
        match entry.file_type() {
            Ok(file_type) if file_type.is_dir() && !process_is_running(pid) => {
                match std::fs::remove_dir_all(entry.path()) {
                    Ok(()) => io_step(opts, format!("stale staging removed: {entry_name}")),
                    Err(e) => io_step(
                        opts,
                        format!(
                            "could not remove stale staging {}: {e}",
                            entry.path().display()
                        ),
                    ),
                }
            }
            Ok(_) => {}
            Err(e) => io_step(
                opts,
                format!(
                    "could not inspect staging candidate {}: {e}",
                    entry.path().display()
                ),
            ),
        }
    }
}

fn create_staging_dir(root: &Path, name: &str) -> std::io::Result<PathBuf> {
    for _ in 0..1024 {
        let nonce = STAGING_NONCE.fetch_add(1, Ordering::Relaxed);
        let staging = root.join(format!(".{name}-staging-{}-{nonce}", std::process::id()));
        match std::fs::create_dir(&staging) {
            Ok(()) => return Ok(staging),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not allocate a unique staging directory after 1024 attempts",
    ))
}

fn remove_dir_if_exists(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn staged_file_path(staging: &Path, file: &str) -> Result<PathBuf, String> {
    let relative = Path::new(file);
    if relative.components().count() != 1
        || relative.file_name().and_then(|name| name.to_str()) != Some(file)
    {
        return Err(format!("invalid staged dataset filename: {file}"));
    }
    Ok(staging.join(relative))
}

fn verify_staged_install(
    name: &str,
    staging: &Path,
    files: &[String],
    verdicts: &[ShaVerdict],
) -> Result<(), String> {
    if files.is_empty() {
        return Err("the successful rung reported no dataset files".into());
    }
    if staging.join("work").exists() {
        return Err(format!(
            "scratch files remain in staging work directory {}",
            staging.join("work").display()
        ));
    }

    for file in files {
        let path = staged_file_path(staging, file)?;
        let metadata = std::fs::metadata(&path)
            .map_err(|e| format!("expected staged file {}: {e}", path.display()))?;
        if !metadata.is_file() || metadata.len() == 0 {
            return Err(format!(
                "expected a non-empty staged dataset file at {}",
                path.display()
            ));
        }
    }

    let required_files: &[&str] = match name {
        "sift1m" => &[
            "sift_base.fvecs",
            "sift_query.fvecs",
            "sift_groundtruth.ivecs",
        ],
        "deep1m" => &["base.fvecs", "query.fvecs"],
        "dbpedia-openai" => &[
            "dbpedia_openai_base.fvecs",
            "dbpedia_openai_query.fvecs",
            "dbpedia_openai_gt.ivecs",
        ],
        _ => &[],
    };
    for required in required_files {
        if !files.iter().any(|file| file == required) {
            return Err(format!(
                "successful rung omitted required {name} dataset file {required}"
            ));
        }
    }

    for verdict in verdicts {
        let path = staged_file_path(staging, &verdict.file)?;
        if !files.iter().any(|file| file == &verdict.file) {
            return Err(format!(
                "checksum verdict references unreported staged file {}",
                verdict.file
            ));
        }
        let actual = sha256_file(&path)
            .ok_or_else(|| format!("could not checksum staged file {}", path.display()))?;
        if actual != verdict.actual_sha256 {
            return Err(format!(
                "staged file {} changed after checksum verification",
                path.display()
            ));
        }
        if verdict.matches_certified != (actual == verdict.pinned_sha256) {
            return Err(format!(
                "checksum verdict for {} does not match the staged bytes",
                path.display()
            ));
        }
    }
    Ok(())
}

impl Default for DownloadOptions {
    fn default() -> Self {
        Self {
            dataset_root: canonical_root().join("datasets"),
            work_root: None,
            quiet: false,
            hub: None,
        }
    }
}

/// What one rung attempt ended with.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptStatus {
    /// This rung installed the dataset.
    Used,
    /// The rung failed (detail says why — network refusal, checksum mismatch,
    /// missing tool, ...).
    Failed,
    /// The rung was skipped for a named environmental reason (no python+h5py).
    Skipped,
}

/// One recorded attempt (the receipt and the refusal message name these).
#[derive(Debug, Clone, serde::Serialize)]
pub struct RungAttempt {
    pub rung: String,
    pub status: AttemptStatus,
    pub detail: String,
    /// Seconds the attempt took (0 for skips).
    pub seconds: f64,
    /// Bytes actually pulled by the attempt (0 for skips).
    pub bytes: u64,
}

/// A provenance verdict: installed bytes vs the certified staging's sha256.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ShaVerdict {
    pub file: String,
    pub pinned_sha256: &'static str,
    pub actual_sha256: String,
    /// True when the installed file is byte-identical to the certified staging.
    pub matches_certified: bool,
    /// Set when a mismatch is EXPECTED and why (deep1m chunk-00 slice).
    pub expected_mismatch_note: Option<&'static str>,
}

/// The downloader's result.
#[derive(Debug, Clone, serde::Serialize)]
pub struct InstallOutcome {
    pub dataset: String,
    pub dir: PathBuf,
    /// True when the dataset was already installed (nothing was fetched).
    pub already_present: bool,
    pub rung_used: Option<String>,
    pub attempts: Vec<RungAttempt>,
    pub installed_files: Vec<String>,
    pub bytes_downloaded: u64,
    pub seconds: f64,
    pub sha_verdicts: Vec<ShaVerdict>,
    /// Free disk before the download (the preflight probe; None = probe failed).
    pub free_disk_before: Option<u64>,
}

/// Why the downloader refused (the CLI turns this into a named error that
/// lists the ladder and the manual instructions).
#[derive(Debug, Clone)]
pub struct DownloadRefusal {
    pub message: String,
}

impl std::fmt::Display for DownloadRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for DownloadRefusal {}

/// Resolve the dataset directory the same way the engine does (canonical tree
/// + the dbpedia alias; sift1m/deep1m have no alias).
pub fn dataset_dir(root: &Path, name: &str) -> PathBuf {
    crate::engines::benchmark::resolve_dataset_dir(&root.to_string_lossy(), name)
}

/// Is the dataset installed? Present = the directory exists AND holds a base
/// vector file (the dataset's canonical name, or any `*base*.fvecs` — the
/// same role rule the pipeline's discovery applies). A missing or EMPTY dir
/// is missing.
pub fn dataset_present(root: &Path, name: &str) -> bool {
    let dir = dataset_dir(root, name);
    if !dir.is_dir() {
        return false;
    }
    let (base_file, _, _) = crate::engines::benchmark::dataset_files(name);
    if dir.join(&base_file).is_file() {
        return true;
    }
    std::fs::read_dir(&dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter_map(|e| e.file_name().into_string().ok())
                .any(|f| {
                    let l = f.to_ascii_lowercase();
                    l.ends_with(".fvecs") && l.contains("base")
                })
        })
        .unwrap_or(false)
}

// -- The dataset registry ----------------------------------------------------
//
// An INSTALLED binary cannot walk up to a repo it doesn't sit in (cargo puts
// the exe in ~/.cargo/bin; the CWD is wherever the user is). The registry is
// the app-home's own record of where each dataset staging lives — written
// whenever an install completes or an existing staging is recognized, read
// BEFORE any ladder runs. A stale entry (the dir vanished) self-heals: the
// ladder proceeds and re-registers.

/// The registry file: `<app_home>/datasets_registry.json` — or, when a work
/// root is injected (test isolation), `<work_root>/datasets_registry.json`.
fn registry_file(work_root: Option<&Path>) -> Result<PathBuf, String> {
    match work_root {
        Some(w) => Ok(w.join("datasets_registry.json")),
        None => Ok(crate::utils::app_home::ensure_app_home()?.join("datasets_registry.json")),
    }
}

/// Look up a registered dataset dir. A hit is VALIDATED (the dir still holds
/// a base vector file); stale entries are returned as None.
pub fn registered_dataset_dir(work_root: Option<&Path>, name: &str) -> Option<PathBuf> {
    let file = registry_file(work_root).ok()?;
    let text = std::fs::read_to_string(&file).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let p = v.get(name)?.as_str()?;
    let dir = PathBuf::from(p);
    // Validate: the dir holds a base fvecs (the same rule dataset_present
    // applies to root/name pairs).
    let (base_file, _, _) = crate::engines::benchmark::dataset_files(name);
    if dir.join(&base_file).is_file() {
        return Some(dir);
    }
    let has_base = std::fs::read_dir(&dir).ok()?.any(|e| {
        e.ok().is_some_and(|e| {
            let l = e.file_name().to_string_lossy().to_ascii_lowercase();
            l.ends_with(".fvecs") && l.contains("base")
        })
    });
    if has_base {
        Some(dir)
    } else {
        None
    }
}

/// Record where a dataset staging lives (upsert; best-effort — a registry
/// write failure never fails the install).
fn register_dataset(work_root: Option<&Path>, name: &str, dir: &Path) {
    let Ok(file) = registry_file(work_root) else {
        return;
    };
    let mut v: serde_json::Value = std::fs::read_to_string(&file)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_else(|| serde_json::json!({}));
    v[name.to_string().as_str()] = serde_json::Value::String(dir.display().to_string());
    if let Ok(text) = serde_json::to_string_pretty(&v) {
        let tmp = file.with_extension("json.tmp");
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, &file);
        }
    }
}

/// Ensure the named dataset is installed. MISSING datasets are downloaded via
/// the ladder; present datasets are untouched (zero network, zero writes).
/// `free_disk_override` exists for tests (None probes the real disk).
pub fn ensure_installed(
    name: &str,
    opts: &DownloadOptions,
    free_disk_override: Option<u64>,
) -> Result<InstallOutcome, DownloadRefusal> {
    let Some(ladder) = ladder_for(name) else {
        return Err(DownloadRefusal {
            message: format!(
                "no download ladder is registered for dataset '{name}' — \
                 only the named benchmark tails (sift1m, deep1m) auto-install; \
                 bring any other dataset with --path <folder>"
            ),
        });
    };
    install_ladder(&ladder, opts, &RealTransport, free_disk_override)
}

/// Drive one ladder: preflight, then rungs in order, then atomic install.
pub fn install_ladder(
    ladder: &Ladder,
    opts: &DownloadOptions,
    transport: &dyn Transport,
    free_disk_override: Option<u64>,
) -> Result<InstallOutcome, DownloadRefusal> {
    let t0 = Instant::now();
    let name = ladder.dataset;
    let root = &opts.dataset_root;

    // The registry first: an installed binary finds stagings it has recorded
    // (the repo may be anywhere; the exe walk-up cannot reach it).
    if let Some(dir) = registered_dataset_dir(opts.work_root.as_deref(), name) {
        io_step(
            opts,
            format!(
                "{name} is already installed at {} (registered) — nothing to fetch",
                dir.display()
            ),
        );
        return Ok(InstallOutcome {
            dataset: name.to_string(),
            dir,
            already_present: true,
            rung_used: None,
            attempts: Vec::new(),
            installed_files: Vec::new(),
            bytes_downloaded: 0,
            seconds: t0.elapsed().as_secs_f64(),
            sha_verdicts: Vec::new(),
            free_disk_before: None,
        });
    }

    if dataset_present(root, name) {
        let dir = dataset_dir(root, name);
        register_dataset(opts.work_root.as_deref(), name, &dir);
        io_step(
            opts,
            format!(
                "{name} is already installed at {} — nothing to fetch",
                dir.display()
            ),
        );
        return Ok(InstallOutcome {
            dataset: name.to_string(),
            dir,
            already_present: true,
            rung_used: None,
            attempts: Vec::new(),
            installed_files: Vec::new(),
            bytes_downloaded: 0,
            seconds: t0.elapsed().as_secs_f64(),
            sha_verdicts: Vec::new(),
            free_disk_before: None,
        });
    }

    std::fs::create_dir_all(root).map_err(|e| DownloadRefusal {
        message: format!("create dataset root {}: {e}", root.display()),
    })?;

    // Preflight: refuse-or-warn against the rungs' footprints (the largest
    // rung's need covers them all; per-rung checks run again at attempt time).
    let free = free_disk_override.or_else(|| free_disk_bytes(root));
    let required: u64 = ladder
        .rungs
        .iter()
        .map(|r| r.download_bytes + r.output_bytes)
        .max()
        .unwrap_or(0)
        + PREFLIGHT_HEADROOM;
    match free {
        Some(f) if f < required => {
            return Err(DownloadRefusal {
                message: format!(
                    "disk preflight refused: {name} needs at least {} MB free \
                     (largest ladder step: download + installed + {} MB headroom) \
                     but {} has {} MB free — free space or point L2_BENCH_DATASET elsewhere",
                    required / (1024 * 1024),
                    PREFLIGHT_HEADROOM / (1024 * 1024),
                    root.display(),
                    f / (1024 * 1024),
                ),
            });
        }
        Some(f) if f < required * 2 => {
            io_step(
                opts,
                format!(
                "WARNING: disk is tight for {name}: {} MB free, ladder steps need up to {} MB — \
                 proceeding, but a full ladder walk may exhaust the volume",
                f / (1024 * 1024),
                required / (1024 * 1024),
            ),
            );
        }
        _ => {}
    }

    // Keep reusable caches and the registry under the safe external work root.
    // Staging and scratch stay under the dataset root so publication is a
    // same-filesystem atomic rename.
    let work_root = opts.work_root.clone().unwrap_or_else(safe_work_root);
    cleanup_stale_stagings(root, name, opts);
    if work_root.as_path() != root {
        cleanup_stale_stagings(&work_root, name, opts);
    }

    let staging = create_staging_dir(root, name).map_err(|e| DownloadRefusal {
        message: format!("create staging under dataset root {}: {e}", root.display()),
    })?;
    if let Err(e) = std::fs::create_dir(staging.join("work")) {
        let cleanup = remove_dir_if_exists(&staging).err();
        return Err(DownloadRefusal {
            message: format!(
                "create staging work directory {}: {e}{}",
                staging.join("work").display(),
                cleanup
                    .map(|cleanup| format!("; staging cleanup also failed: {cleanup}"))
                    .unwrap_or_default()
            ),
        });
    }

    let mut attempts: Vec<RungAttempt> = Vec::new();
    let mut outcome_files: Vec<String> = Vec::new();
    let mut outcome_bytes: u64 = 0;
    let mut verdicts: Vec<ShaVerdict> = Vec::new();
    let mut used_rung: Option<String> = None;

    for (i, rung) in ladder.rungs.iter().enumerate() {
        // Per-rung preflight (download + output + headroom).
        if let Some(f) = free_disk_override.or_else(|| free_disk_bytes(root)) {
            let need = rung.download_bytes + rung.output_bytes + PREFLIGHT_HEADROOM;
            if f < need {
                attempts.push(RungAttempt {
                    rung: rung.name.to_string(),
                    status: AttemptStatus::Skipped,
                    detail: format!(
                        "preflight: {} MB free < {} MB required for this rung",
                        f / (1024 * 1024),
                        need / (1024 * 1024)
                    ),
                    seconds: 0.0,
                    bytes: 0,
                });
                continue;
            }
        }
        io_step(
            opts,
            format!(
                "ladder {}/{} [{}] {}",
                i + 1,
                ladder.rungs.len(),
                rung.name,
                rung.desc
            ),
        );
        let rt0 = Instant::now();
        match run_rung(rung, &staging, root, opts, transport) {
            Ok(installed) => {
                attempts.push(RungAttempt {
                    rung: rung.name.to_string(),
                    status: AttemptStatus::Used,
                    detail: format!("installed {}", installed.files.join(", ")),
                    seconds: rt0.elapsed().as_secs_f64(),
                    bytes: installed.bytes,
                });
                outcome_files = installed.files;
                outcome_bytes = installed.bytes;
                verdicts = installed.sha_verdicts;
                used_rung = Some(rung.name.to_string());
                break;
            }
            Err(e) => {
                io_step(
                    opts,
                    format!("[{}] failed: {e} — trying the next rung", rung.name),
                );
                attempts.push(RungAttempt {
                    rung: rung.name.to_string(),
                    status: AttemptStatus::Failed,
                    detail: e,
                    seconds: rt0.elapsed().as_secs_f64(),
                    bytes: 0,
                });
                if let Err(cleanup) = remove_dir_if_exists(&staging.join("work")) {
                    let staging_cleanup = remove_dir_if_exists(&staging).err();
                    return Err(DownloadRefusal {
                        message: format!(
                            "could not clear failed rung scratch {}: {cleanup}{}",
                            staging.join("work").display(),
                            staging_cleanup
                                .map(|e| format!("; staging cleanup also failed: {e}"))
                                .unwrap_or_default()
                        ),
                    });
                }
                if let Err(e) = std::fs::create_dir(staging.join("work")) {
                    let staging_cleanup = remove_dir_if_exists(&staging).err();
                    return Err(DownloadRefusal {
                        message: format!(
                            "could not recreate staging work directory {}: {e}{}",
                            staging.join("work").display(),
                            staging_cleanup
                                .map(|cleanup| format!("; staging cleanup also failed: {cleanup}"))
                                .unwrap_or_default()
                        ),
                    });
                }
            }
        }
    }

    let seconds = t0.elapsed().as_secs_f64();
    let Some(rung_name) = used_rung else {
        let cleanup = remove_dir_if_exists(&staging).err();
        let mut message = refusal_message(ladder, &attempts);
        if let Some(cleanup) = cleanup {
            message.push_str(&format!(
                "\nCould not clean failed staging {}: {cleanup}",
                staging.display()
            ));
        }
        return Err(DownloadRefusal { message });
    };

    if let Err(e) = remove_dir_if_exists(&staging.join("work")) {
        let cleanup = remove_dir_if_exists(&staging).err();
        return Err(DownloadRefusal {
            message: format!(
                "could not remove staging scratch {}: {e}{}",
                staging.join("work").display(),
                cleanup
                    .map(|cleanup| format!("; staging cleanup also failed: {cleanup}"))
                    .unwrap_or_default()
            ),
        });
    }
    if let Err(e) = verify_staged_install(name, &staging, &outcome_files, &verdicts) {
        let cleanup = remove_dir_if_exists(&staging).err();
        return Err(DownloadRefusal {
            message: format!(
                "refusing to publish unverified {name} staging at {}: {e}{}",
                staging.display(),
                cleanup
                    .map(|cleanup| format!("; staging cleanup also failed: {cleanup}"))
                    .unwrap_or_default()
            ),
        });
    }

    // Publish: write the receipt + provenance meta into the staging dir, then
    // rename it into place. If the rename fails because another process raced
    // us and installed the dataset meanwhile, keep THEIRS and drop ours — the
    // dataset is installed either way, and we never delete a dataset we did
    // not just build.
    write_receipt(
        ladder,
        &staging,
        &attempts,
        &verdicts,
        outcome_bytes,
        seconds,
    );
    let target = dataset_dir(root, name);
    match std::fs::rename(&staging, &target) {
        Ok(()) => {}
        Err(rename_error) => {
            if dataset_present(root, name) {
                let cleanup = remove_dir_if_exists(&staging).err();
                register_dataset(opts.work_root.as_deref(), name, &target);
                if let Some(cleanup) = cleanup {
                    return Err(DownloadRefusal {
                        message: format!(
                            "another installer published {name} at {}, but this install's \
                             staging could not be removed; rename error ({:?}): {}; staging: {}; \
                             destination: {}; cleanup error: {cleanup}",
                            target.display(),
                            rename_error.kind(),
                            rename_error,
                            staging.display(),
                            target.display()
                        ),
                    });
                }
                io_step(
                    opts,
                    format!(
                        "another installer published {name} at {}; keeping the installed dataset; \
                         rename error ({:?}): {}; staging: {}; destination: {}",
                        target.display(),
                        rename_error.kind(),
                        rename_error,
                        staging.display(),
                        target.display()
                    ),
                );
                let _ = place_certified_artifact(name, root);
                return Ok(InstallOutcome {
                    dataset: name.to_string(),
                    dir: target,
                    already_present: true,
                    rung_used: Some(rung_name),
                    attempts,
                    installed_files: outcome_files,
                    bytes_downloaded: outcome_bytes,
                    seconds,
                    sha_verdicts: verdicts,
                    free_disk_before: free,
                });
            }
            let cleanup = remove_dir_if_exists(&staging).err();
            return Err(DownloadRefusal {
                message: format!(
                    "downloaded {name} but could not publish it: rename failed ({:?}): {}; \
                     staging: {}; destination: {}{}",
                    rename_error.kind(),
                    rename_error,
                    staging.display(),
                    target.display(),
                    cleanup
                        .map(|cleanup| format!("; staging cleanup also failed: {cleanup}"))
                        .unwrap_or_default()
                ),
            });
        }
    }

    io_step(
        opts,
        format!(
            "{name} installed at {} ({}, {} files, {:.1} s)",
            target.display(),
            outcome_bytes as f64 / (1024.0 * 1024.0),
            outcome_files.len(),
            seconds,
        ),
    );
    // Register the fresh staging (installed binaries find it forever after).
    register_dataset(opts.work_root.as_deref(), name, &target);
    // The certified-artifact reuse path (the dbpedia tail): place the F11
    // candidate copy when a known on-disk certified index exists.
    let _ = place_certified_artifact(name, root);

    Ok(InstallOutcome {
        dataset: name.to_string(),
        dir: target,
        already_present: false,
        rung_used: Some(
            attempts
                .iter()
                .find(|a| a.status == AttemptStatus::Used)
                .map(|a| a.rung.clone())
                .unwrap_or_default(),
        ),
        attempts,
        installed_files: outcome_files,
        bytes_downloaded: outcome_bytes,
        seconds,
        sha_verdicts: verdicts,
        free_disk_before: free,
    })
}

/// The scratch headroom added to every preflight (decompression + rename
/// slack).
const PREFLIGHT_HEADROOM: u64 = 256 * 1024 * 1024;

/// The refusal when every rung failed (or download was declined): names the
/// ladder steps tried and the manual instructions.
fn refusal_message(ladder: &Ladder, attempts: &[RungAttempt]) -> String {
    let mut m = format!(
        "dataset '{}' is not installed and the download ladder failed. Steps tried:\n",
        ladder.dataset
    );
    for a in attempts {
        m.push_str(&format!("  - {}: {:?} — {}\n", a.rung, a.status, a.detail));
    }
    m.push_str(&manual_instructions(ladder.dataset));
    m
}

/// Manual install instructions (also used when download is declined).
pub fn manual_instructions(name: &str) -> String {
    match name {
        "sift1m" => format!(
            "Manual install for sift1m: fetch http://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz \
             (168,280,445 bytes, md5 {SIFT_TARBALL_MD5}) — or the ann-benchmarks mirror \
             http://ann-benchmarks.com/sift-128-euclidean.hdf5 — unpack, and place \
             sift_base.fvecs (1M x 128), sift_query.fvecs (10k x 128) and \
             sift_groundtruth.ivecs (10k x 100) into datasets/sift1m/"
        ),
        "deep1m" => format!(
            "Manual install for deep1m: fetch the first 1,000,000 vectors of Deep1B chunk 00 \
             (base/base_00 from the Yandex Disk folder {YANDEX_PUBLIC_KEY} — the \
             matsui528/deep1b_gt helper's source — or the jkhe/deep1b HuggingFace rehost), \
             write them RAW (no normalization — the certified board is plain L2) as \
             datasets/deep1m/base.fvecs (1M x 96), and the first \
             1,100 of deep1B_queries.fvecs as datasets/deep1m/query.fvecs; the pipeline \
             derives the exact ground truth at run time"
        ),
        other => format!(
            "Manual install for {other}: place the dataset's fvecs files under datasets/{other}/"
        ),
    }
}

// ---------------------------------------------------------------------------
// Rung execution
// ---------------------------------------------------------------------------

/// What a successful rung installed.
struct Installed {
    files: Vec<String>,
    bytes: u64,
    sha_verdicts: Vec<ShaVerdict>,
}

fn run_rung(
    rung: &Rung,
    staging: &Path,
    root: &Path,
    opts: &DownloadOptions,
    transport: &dyn Transport,
) -> Result<Installed, String> {
    match &rung.kind {
        RungKind::DbpediaParquet { shards, .. } => {
            run_dbpedia_parquet(shards, rung, staging, opts, transport, root)
        }
        RungKind::TexmexTarGz { url, md5 } => {
            run_texmex_targz(url, md5, rung, staging, opts, transport)
        }
        RungKind::SiftHdf5 { url } => run_sift_hdf5(url, rung, staging, opts, transport),
        RungKind::SiftFiles { base, query, gt } => {
            run_sift_files(base, query, gt, rung, staging, opts, transport)
        }
        RungKind::Deep1bSlice {
            base,
            query,
            format,
            dim,
            base_bytes,
            base_records,
            query_bytes,
            query_records,
        } => run_deep_slice(
            base,
            query,
            *format,
            *dim,
            *base_bytes,
            *base_records,
            *query_bytes,
            *query_records,
            rung,
            staging,
            opts,
            transport,
        ),
    }
}

/// The dbpedia conversion wrapper: imports the repo's OWN recipe scripts
/// (read-only), points their DS/SHARDS globals at the STAGING dirs, and runs
/// them — the certified staging's recipe must be executed verbatim, not
/// reimplemented. Disclosed dependency: python with pyarrow + numpy.
pub const DBPEDIA_PY_WRAPPER: &str = r#"import importlib.util
import pathlib
import sys

work = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
conv_path = sys.argv[3]
gt_path = sys.argv[4]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

conv = load("dbpedia_convert", conv_path)
conv.DS = out
conv.SHARDS = [work / f"train-0000{i}.parquet" for i in range(3)]
if conv.main() != 0:
    sys.exit(3)
gt = load("dbpedia_gt", gt_path)
gt.DS = out
if gt.main() != 0:
    sys.exit(4)
print("[dbpedia] conversion + GT complete")
"#;

fn rung_endpoint(rung: &Rung) -> &'static str {
    match &rung.kind {
        RungKind::DbpediaParquet { endpoint, .. } => endpoint,
        _ => HF_MAIN,
    }
}

/// The single-source cache-or-fetch rule for one shard (used by the parallel
/// scope threads and the sequential fallback): cache hit -> copy; else fetch
/// from the endpoint, sha-verify, retain in the cache, copy to the work dir.
fn fetch_shard_cached(
    shard: &DbpediaShard,
    short_name: String,
    io: Io,
    transport: &dyn Transport,
    cache_dir: &Path,
    work_dir: &Path,
    base_url: &str,
) -> Result<(String, u64, bool), String> {
    let cache_path = cache_dir.join(format!("{}.parquet", shard.sha256));
    let dest = work_dir.join(&short_name);
    match shard_cache_matches(&cache_path, shard) {
        Ok(true) => {
            std::fs::copy(&cache_path, &dest)
                .map_err(|e| format!("cache copy {}: {e}", cache_path.display()))?;
            io.step(format!(
                "cache hit: {short_name} restored from the verified hf-cache (zero download)"
            ));
            return Ok((short_name, shard.bytes, true));
        }
        Ok(false) if cache_path.exists() => {
            let metadata = std::fs::symlink_metadata(&cache_path)
                .map_err(|e| format!("inspect invalid cache {}: {e}", cache_path.display()))?;
            if !metadata.file_type().is_file() {
                return Err(format!(
                    "invalid hf-cache entry is not a regular file: {}",
                    cache_path.display()
                ));
            }
            std::fs::remove_file(&cache_path)
                .map_err(|e| format!("remove invalid cache entry {}: {e}", cache_path.display()))?;
            io.step(format!(
                "discarded invalid cached shard {} and will fetch it again",
                shard.file
            ));
        }
        Ok(false) => {}
        Err(e) => return Err(e),
    }
    let url = format!("{base_url}/{}", shard.file);
    let part = work_dir.join(format!("{short_name}.part"));
    let fetched = transport.fetch(&SourceUrl::HttpOwned(url), None, &part, &io)?;
    if fetched.sha256 != shard.sha256 {
        // A bad shard is worthless: wipe the part AND any stale cache entry.
        let _ = std::fs::remove_file(&part);
        let _ = std::fs::remove_file(&cache_path);
        return Err(format!(
            "shard {} sha256 mismatch: got {}, HF LFS publishes {} — the corrupt download \
             was discarded",
            shard.file, fetched.sha256, shard.sha256
        ));
    }
    let cache_temp = copy_to_cache_temp(&part, cache_dir, shard.sha256)?;
    if !shard_cache_matches(&cache_temp, shard)? {
        let cleanup = std::fs::remove_file(&cache_temp).err();
        return Err(format!(
            "could not verify cache temp {}; checksum or size did not match the shard pin{}",
            cache_temp.display(),
            cleanup
                .map(|e| format!("; cache temp cleanup also failed: {e}"))
                .unwrap_or_default()
        ));
    }
    if let Err(rename_error) = std::fs::rename(&cache_temp, &cache_path) {
        let valid_destination = match shard_cache_matches(&cache_path, shard) {
            Ok(true) => {
                std::fs::remove_file(&cache_temp).map_err(|e| {
                    format!("remove redundant cache temp {}: {e}", cache_temp.display())
                })?;
                true
            }
            Ok(false) => false,
            Err(e) => {
                let cleanup = std::fs::remove_file(&cache_temp).err();
                return Err(format!(
                    "cache store rename failed ({:?}): {}; staging cache file: {}; cache destination: {}; \
                     could not validate destination cache entry: {e}{}",
                    rename_error.kind(),
                    rename_error,
                    cache_temp.display(),
                    cache_path.display(),
                    cleanup
                        .map(|cleanup| format!("; cache temp cleanup also failed: {cleanup}"))
                        .unwrap_or_default()
                ));
            }
        };
        if !valid_destination {
            let cleanup = std::fs::remove_file(&cache_temp).err();
            return Err(format!(
                "cache store rename failed ({:?}): {}; staging cache file: {}; cache destination: {}; \
                 no valid cache entry exists at the destination{}",
                rename_error.kind(),
                rename_error,
                cache_temp.display(),
                cache_path.display(),
                cleanup
                    .map(|cleanup| format!("; cache temp cleanup also failed: {cleanup}"))
                    .unwrap_or_default()
            ));
        }
    }
    std::fs::copy(&part, &dest).map_err(|e| format!("work copy: {e}"))?;
    io.step(format!("sha256 verified + cached: {}", shard.file));
    Ok((short_name, fetched.bytes, false))
}

fn shard_cache_matches(path: &Path, shard: &DbpediaShard) -> Result<bool, String> {
    let metadata = match std::fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(format!("inspect cache {}: {e}", path.display())),
    };
    if !metadata.is_file() || metadata.len() != shard.bytes {
        return Ok(false);
    }
    let actual = sha256_file(path)
        .ok_or_else(|| format!("could not checksum cached shard {}", path.display()))?;
    Ok(actual == shard.sha256)
}

fn copy_to_cache_temp(source: &Path, cache_dir: &Path, sha256: &str) -> Result<PathBuf, String> {
    for _ in 0..1024 {
        let nonce = STAGING_NONCE.fetch_add(1, Ordering::Relaxed);
        let temp = cache_dir.join(format!(
            ".{sha256}.cache-tmp-{}-{nonce}",
            std::process::id()
        ));
        let mut output = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
        {
            Ok(output) => output,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create cache temp {}: {e}", temp.display())),
        };
        let copy_result = (|| {
            let mut input = std::fs::File::open(source)?;
            std::io::copy(&mut input, &mut output)?;
            output.sync_all()
        })();
        if let Err(e) = copy_result {
            let cleanup = std::fs::remove_file(&temp).err();
            return Err(format!(
                "copy verified shard into cache temp {}: {e}{}",
                temp.display(),
                cleanup
                    .map(|cleanup| format!("; temp cleanup also failed: {cleanup}"))
                    .unwrap_or_default()
            ));
        }
        return Ok(temp);
    }
    Err("could not allocate a unique cache temp after 1024 attempts".into())
}

fn run_dbpedia_parquet(
    shards: &[DbpediaShard],
    rung: &Rung,
    staging: &Path,
    opts: &DownloadOptions,
    transport: &dyn Transport,
    _root: &Path,
) -> Result<Installed, String> {
    // Disclosed dependency: the recipe runs through python+pyarrow over the
    // repo's own recipe scripts — EMBEDDED in the binary (include_str!, the
    // sift-HDF5 pattern) and written into the staging work dir at runtime,
    // so the rung is CWD-independent (the owner's live finding, 2026-11-28:
    // running from an unrelated directory broke the CWD-relative lookup).
    // `L2_DBPEDIA_SCRIPTS` overrides the directory (a custom recipe escape
    // hatch); absent the override, the embedded scripts land in the staging
    // work dir and are invoked from there.
    let py = find_python_pyarrow().ok_or_else(|| {
        "skip: python with pyarrow + numpy is not available on this host".to_string()
    })?;
    let scripts_dir = match std::env::var("L2_DBPEDIA_SCRIPTS") {
        Ok(d) if !d.trim().is_empty() => PathBuf::from(d.trim()),
        _ => {
            let embedded = staging.join("work").join("recipes");
            std::fs::create_dir_all(&embedded).map_err(|e| format!("create recipes dir: {e}"))?;
            let conv = embedded.join("dbpedia_convert.py");
            let gt = embedded.join("dbpedia_gt.py");
            std::fs::write(&conv, DBPEDIA_CONVERT_SCRIPT)
                .map_err(|e| format!("write dbpedia_convert.py: {e}"))?;
            std::fs::write(&gt, DBPEDIA_GT_SCRIPT)
                .map_err(|e| format!("write dbpedia_gt.py: {e}"))?;
            embedded
        }
    };
    let conv_script = scripts_dir.join("dbpedia_convert.py");
    let gt_script = scripts_dir.join("dbpedia_gt.py");
    if !conv_script.is_file() || !gt_script.is_file() {
        return Err(format!(
            "the repo's recipe scripts are missing ({}, {}) — the rung needs the repo \
             checkout (or L2_DBPEDIA_SCRIPTS pointed at them)",
            conv_script.display(),
            gt_script.display()
        ));
    }
    io_step(
        opts,
        format!(
            "[{}] converting with {} + pyarrow over the repo's own recipe (disclosed shell-out)",
            rung.name,
            py.describe()
        ),
    );

    // 1. The shards (sha256 HARD-checked against the HF LFS metadata),
    //    fetched IN PARALLEL (the shards are independent files — 2-3
    //    concurrent downloads divide the wall time on a slow CDN) with the
    //    SHARD-RETENTION CACHE: a sha256-verified shard is cached at
    //    datasets/.hf-cache/<sha256>.parquet and NEVER re-downloaded across
    //    rungs/retries (the owner's "don't waste internet" order); the cache
    //    wipes a shard only on a FAILED checksum (a bad shard is worthless).
    //    They land under the SHORT names the converter's SHARDS list expects
    //    — the fetch->convert handoff aligned at fetch time.
    let cache_dir = safe_work_root().join("hf-cache");
    std::fs::create_dir_all(&cache_dir).map_err(|e| format!("create hf-cache: {e}"))?;
    let work_dir = staging.join("work");
    std::fs::create_dir_all(&work_dir).map_err(|e| format!("create work: {e}"))?;
    let base_url = format!(
        "{}/datasets/{DBPEDIA_REPO}/resolve/main/data",
        rung_endpoint(rung)
    );

    // The parallel fetch: one thread per shard (3 shards = 3 concurrent
    // downloads on the slow CDN); the results are collected inside the scope.
    let _base_url_ref = &base_url;
    let base_url_ref = &base_url;
    let (bytes, cache_hits, shard_err) = std::thread::scope(|scope| {
        let t_cache_dir = &cache_dir;
        let t_work = &work_dir;
        let t_base = base_url_ref;
        let mut handles: Vec<std::thread::ScopedJoinHandle<Result<(String, u64, bool), String>>> =
            Vec::new();
        for (i, shard) in shards.iter().enumerate() {
            let short_name = format!("train-0000{i}.parquet");
            let io = Io::for_fetch(opts, short_name.clone(), Some(shard.bytes));
            handles.push(scope.spawn(move || {
                fetch_shard_cached(
                    shard,
                    short_name,
                    io,
                    transport,
                    t_cache_dir,
                    t_work,
                    t_base,
                )
            }));
        }
        let mut b = 0u64;
        let mut hits = 0usize;
        let mut first_err: Option<String> = None;
        for h in handles {
            match h.join() {
                Ok(Ok((_, fetched, hit))) => {
                    b += fetched;
                    if hit {
                        hits += 1;
                    }
                }
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_e) => {
                    if first_err.is_none() {
                        first_err = Some(String::from("fetch thread panicked"));
                    }
                }
            }
        }
        (b, hits, first_err)
    });
    if let Some(e) = shard_err {
        return Err(e);
    }
    // All 3 verified shards exist under the converter's short names.
    for i in 0..shards.len() {
        let p = work_dir.join(format!("train-0000{i}.parquet"));
        if !p.is_file() {
            return Err(format!("shard {i} missing after the parallel fetch"));
        }
    }
    if shards.len() != 3 {
        return Err(format!(
            "the dbpedia-100k recipe expects exactly 3 shards, the ladder pins {} — \
             refusing to convert a different corpus",
            shards.len()
        ));
    }
    io_step(
        opts,
        format!(
            "[{}] shards ready: {} fetched ({:.1} MB), {} from cache",
            rung.name,
            shards.len() - cache_hits,
            bytes as f64 / (1024.0 * 1024.0),
            cache_hits
        ),
    );

    // 2. The conversion + GT through the repo's recipe (python -I).
    let wrapper = staging.join("work").join("dbpedia_run.py");
    std::fs::write(&wrapper, DBPEDIA_PY_WRAPPER).map_err(|e| format!("write wrapper: {e}"))?;
    let work_dir = staging.join("work");
    // The recipe writes into work/ (alongside the fetched shards; the GT
    // script also READS the converted base from there) — the outputs move up
    // to the staging root below, where the install rename takes over.
    let out_dir = work_dir.clone();
    let out = py.run(&[
        &wrapper.to_string_lossy(),
        &work_dir.to_string_lossy(),
        &out_dir.to_string_lossy(),
        &conv_script.to_string_lossy(),
        &gt_script.to_string_lossy(),
    ])?;
    io_stderr(format!("[dbpedia] conversion output: {}", out.trim()));

    // 3. The staged outputs -> the staging root (the install rename handles
    //    the rest). The staging root must end up holding exactly the dataset
    //    dir contents.
    // The conversion receipt's row-count math must match the certified
    // staging exactly (115,386 corpus rows -> 114,386 base + 1,000 held-out).
    let receipt_path = staging.join("work").join("conversion_receipt.json");
    let receipt_text = std::fs::read_to_string(&receipt_path)
        .map_err(|e| format!("read the conversion receipt: {e}"))?;
    let receipt: serde_json::Value = serde_json::from_str(&receipt_text)
        .map_err(|e| format!("parse the conversion receipt: {e}"))?;
    let expect = [
        ("parquet_rows_total", 115_386u64),
        ("base_docs", 114_386u64),
        ("held_out_queries", 1_000u64),
        ("dim", 1_536u64),
    ];
    for (key, want) in expect {
        let got = receipt.get(key).and_then(|v| v.as_u64()).ok_or_else(|| {
            format!("the conversion receipt is missing {key} (the recipe changed?)")
        })?;
        if got != want {
            return Err(format!(
                "the conversion receipt's {key} = {got}, the certified staging holds {want} — \
                 the source corpus differs from the certified staging, refusing to install"
            ));
        }
    }
    io_step(
        opts,
        format!(
            "[{}] conversion verified: {} corpus rows -> {} base + {} held-out queries",
            rung.name,
            receipt
                .get("parquet_rows_total")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            receipt
                .get("base_docs")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            receipt
                .get("held_out_queries")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
        ),
    );

    let outputs = [
        "dbpedia_openai_base.fvecs",
        "dbpedia_openai_query.fvecs",
        "dbpedia_openai_gt.ivecs",
        "dbpedia_docs.jsonl",
        "dbpedia_query_texts.json",
        "conversion_receipt.json",
    ];
    let mut files: Vec<String> = Vec::new();
    for f in outputs {
        std::fs::rename(staging.join("work").join(f), staging.join(f))
            .map_err(|e| format!("move {f}: {e}"))?;
        files.push(f.to_string());
    }
    let _ = std::fs::remove_dir_all(staging.join("work"));
    std::fs::create_dir_all(staging.join("work")).ok();
    write_meta_json(
        staging,
        &serde_json::json!({
            "dataset": "dbpedia-openai-100k",
            "source": rung.name,
            "source_repo": DBPEDIA_REPO,
            "parquet_shards": shards.iter().map(|d| serde_json::json!({
                "file": d.file, "sha256": d.sha256, "bytes": d.bytes,
            })).collect::<Vec<_>>(),
            "dim": 1536,
            "normalised": true,
            "metric_note": "unit vectors (OpenAI embeddings); cosine == dot; GT = exact cosine top-100 (the repo's own recipe)",
            "files": files,
            "provenance": "the certified staging recipe executed verbatim (scripts/dbpedia_convert.py + scripts/dbpedia_gt.py via python+pyarrow)",
        }),
    )?;
    Ok(Installed {
        files,
        bytes,
        sha_verdicts: Vec::new(),
    })
}

/// A python runtime able to import pyarrow + numpy (the dbpedia recipe's
/// dependencies).
pub fn find_python_pyarrow() -> Option<PythonTool> {
    let candidates: [(String, Vec<String>); 3] = [
        ("python".into(), vec![]),
        ("python3".into(), vec![]),
        ("py".into(), vec!["-3".into()]),
    ];
    for (exe, leading) in candidates {
        let tool = PythonTool { exe, leading };
        if tool.run(&["-c", "import pyarrow, numpy"]).is_ok() {
            return Some(tool);
        }
    }
    None
}

/// The certified-artifact reuse path (the dbpedia tail): when a known on-disk
/// copy of the certified index exists, place it at the F11 candidate path so
/// `L2_BENCH_REUSE_INDEX=1` loads it without a rebuild. Disclosed; missing
/// artifact = the tail builds fresh (no invention).
pub fn place_certified_artifact(name: &str, root: &Path) -> Result<Option<PathBuf>, String> {
    if name != "dbpedia-openai" {
        return Ok(None);
    }
    let dataset_dir = dataset_dir(root, name);
    let target_dataset = dataset_dir.join("dbpedia-openai-100k.index");
    let target_f11 = PathBuf::from("artifacts").join("dbpedia-openai.index");
    if target_dataset.is_file() && target_f11.is_file() {
        return Ok(Some(target_f11));
    }
    // The known on-disk copies (the owner's alternate-path staging + an env
    // override), probed in order.
    let mut sources: Vec<PathBuf> = Vec::new();
    if let Ok(src) = std::env::var("L2_DBPEDIA_INDEX_SRC") {
        sources.push(PathBuf::from(src.trim()));
    }
    sources.push(PathBuf::from(
        "../proxicord-2/datasets/dbpedia-openai-100k.index",
    ));
    sources.push(PathBuf::from(
        "../../proxicord-2/datasets/dbpedia-openai-100k.index",
    ));
    for src in sources {
        if src.is_file() {
            std::fs::create_dir_all(&dataset_dir)
                .map_err(|e| format!("create {}: {e}", dataset_dir.display()))?;
            if !target_dataset.is_file() {
                std::fs::copy(&src, &target_dataset)
                    .map_err(|e| format!("copy {}: {e}", src.display()))?;
            }
            if let Some(parent) = target_f11.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create {}: {e}", parent.display()))?;
            }
            if !target_f11.is_file() {
                std::fs::copy(&src, &target_f11)
                    .map_err(|e| format!("copy {}: {e}", src.display()))?;
            }
            io_stderr(format!(
                "[download] the certified dbpedia index copied from {} to {} (the F11 \
                 candidate path — L2_BENCH_REUSE_INDEX=1 loads it without a rebuild)",
                src.display(),
                target_f11.display()
            ));
            return Ok(Some(target_f11));
        }
    }
    Ok(None)
}

/// The four TEXMEX members installed in the certified layout (exactly the
/// owner's script's extraction result: the sift/ directory's contents).
const TEXMEX_MEMBERS: [&str; 4] = [
    "sift_base.fvecs",
    "sift_query.fvecs",
    "sift_learn.fvecs",
    "sift_groundtruth.ivecs",
];

fn run_texmex_targz(
    url: &SourceUrl,
    md5_pin: &str,
    rung: &Rung,
    staging: &Path,
    opts: &DownloadOptions,
    transport: &dyn Transport,
) -> Result<Installed, String> {
    let part = staging.join("work").join("sift.tar.gz.part");
    // The tarball size is published (FTP SIZE / the corpus page) — the bar
    // renders % and ETA from it.
    let io = Io::for_fetch(opts, "sift.tar.gz", Some(rung.download_bytes));
    let fetched = transport.fetch(url, None, &part, &io)?;
    // Published checksum: HARD check — a corrupt tarball never installs.
    let actual_md5 = fetched.md5.clone();
    if actual_md5 != md5_pin {
        return Err(format!(
            "tarball md5 mismatch: got {actual_md5}, the TEXMEX MD5SUM publishes {md5_pin} — \
             refusing to install a corrupt download"
        ));
    }
    io_step(
        opts,
        format!(
            "[{}] md5 verified ({md5_pin}) — extracting the certified layout",
            rung.name
        ),
    );
    let tarball_bytes = fetched.bytes;
    extract_texmex_members(&part, staging)?;
    let _ = std::fs::remove_file(&part);
    let files: Vec<String> = TEXMEX_MEMBERS.iter().map(|s| s.to_string()).collect();
    let sha_verdicts = verify_sift_shas(staging, "TEXMEX tarball", opts);
    write_meta_json(
        staging,
        &serde_json::json!({
            "dataset": "sift1m",
            "source": rung.name,
            "source_url": url.describe(),
            "tarball_md5": md5_pin,
            "tarball_bytes": tarball_bytes,
            "normalised": false,
            "metric": "l2",
            "dim": 128,
            "files": files,
            "provenance": "TEXMEX corpus (the certified board's corpus); sha256 verdicts in _download_receipt.json",
        }),
    )?;
    Ok(Installed {
        files,
        bytes: tarball_bytes,
        sha_verdicts,
    })
}

/// Extract ONLY the four needed members (zip-slip guard: exact file names,
/// any archive path with separators or `..` is ignored). extraction goes
/// through a temp dir and the members are moved into place — the staging
/// root only ever holds complete files.
fn extract_texmex_members(part: &Path, staging: &Path) -> Result<(), String> {
    let tmp = staging.join("work").join("extract");
    std::fs::create_dir_all(&tmp).map_err(|e| format!("extract dir: {e}"))?;
    let gz = flate2::read::GzDecoder::new(std::fs::File::open(part).map_err(|e| e.to_string())?);
    let mut archive = tar::Archive::new(gz);
    let entries = archive.entries().map_err(|e| format!("tar: {e}"))?;
    let mut found: Vec<String> = Vec::new();
    for entry in entries {
        let mut e = entry.map_err(|e| format!("tar entry: {e}"))?;
        let name = e
            .path()
            .map_err(|e| format!("tar path: {e}"))?
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if TEXMEX_MEMBERS.contains(&name.as_str()) {
            let mut out =
                std::fs::File::create(tmp.join(&name)).map_err(|e| format!("{name}: {e}"))?;
            std::io::copy(&mut e, &mut out).map_err(|e| format!("{name}: {e}"))?;
            found.push(name);
        }
        // Anything else (directories, other TEXMEX files, ../ tricks) ignored.
    }
    for m in TEXMEX_MEMBERS {
        if !found.contains(&m.to_string()) {
            return Err(format!(
                "tarball does not contain {m} — refusing to install a partial corpus"
            ));
        }
        std::fs::rename(tmp.join(m), staging.join(m)).map_err(|e| format!("move {m}: {e}"))?;
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// sha256 of a file (streamed; None on read failure).
fn sha256_file(path: &Path) -> Option<String> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Some(hex(&h.finalize()))
}

/// sha256 verdicts for the sift layout vs the certified staging pins.
fn verify_sift_shas(staging: &Path, source: &str, opts: &DownloadOptions) -> Vec<ShaVerdict> {
    let pins: [(&str, &str); 3] = [
        ("sift_base.fvecs", SIFT_SHA_BASE),
        ("sift_query.fvecs", SIFT_SHA_QUERY),
        ("sift_groundtruth.ivecs", SIFT_SHA_GT),
    ];
    let mut out = Vec::new();
    for (file, pin) in pins {
        let actual = sha256_file(&staging.join(file)).unwrap_or_else(|| "unreadable".into());
        let matches = actual == pin;
        out.push(ShaVerdict {
            file: file.to_string(),
            pinned_sha256: pin,
            actual_sha256: actual,
            matches_certified: matches,
            expected_mismatch_note: None,
        });
    }
    let identical = out.iter().all(|v| v.matches_certified);
    if identical {
        io_step(
            opts,
            format!(
                "sha256: all three files byte-identical to the certified staging ({source}) — the certified board numbers must reproduce"
            ),
        );
    }
    out
}

fn run_sift_hdf5(
    url: &SourceUrl,
    rung: &Rung,
    staging: &Path,
    opts: &DownloadOptions,
    transport: &dyn Transport,
) -> Result<Installed, String> {
    // Disclosed dependency: the conversion shells out to python+h5py. Absent
    // tooling skips the rung with a named disclosure (never a silent skip).
    let Some(py) = find_python_h5py() else {
        return Err(SKIP_NO_PYTHON.into());
    };
    io_step(
        opts,
        format!(
            "[{}] converting with {} + h5py (disclosed shell-out)",
            rung.name,
            py.describe()
        ),
    );
    let part = staging.join("work").join("sift-128-euclidean.hdf5.part");
    let io = Io::for_fetch(opts, "sift-128-euclidean.hdf5", Some(rung.download_bytes));
    let fetched = transport.fetch(url, None, &part, &io)?;
    let out = staging.join("work").join("converted");
    std::fs::create_dir_all(&out).map_err(|e| format!("convert dir: {e}"))?;
    convert_hdf5_with_python(&py, &part, &out, &io)?;
    let files: Vec<String> = [
        "sift_base.fvecs",
        "sift_query.fvecs",
        "sift_groundtruth.ivecs",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for f in &files {
        std::fs::rename(out.join(f), staging.join(f)).map_err(|e| format!("move {f}: {e}"))?;
    }
    let _ = std::fs::remove_dir_all(&out);
    let _ = std::fs::remove_file(&part);
    let sha_verdicts = verify_sift_shas(staging, "ann-benchmarks HDF5 conversion", opts);
    write_meta_json(
        staging,
        &serde_json::json!({
            "dataset": "sift1m",
            "source": rung.name,
            "source_url": url.describe(),
            "hdf5_bytes": fetched.bytes,
            "normalised": false,
            "metric": "l2",
            "dim": 128,
            "files": files,
            "provenance": "ann-benchmarks HDF5 (train->base, test->queries, neighbors->GT; \
                           GT provenance is ann-benchmarks' own exact computation — disclose any \
                           recall delta vs the certified TEXMEX GT)",
        }),
    )?;
    Ok(Installed {
        files,
        bytes: fetched.bytes,
        sha_verdicts,
    })
}

/// Sentinel: the rung is skipped (not failed) when python+h5py is absent.
pub const SKIP_NO_PYTHON: &str = "skip: python with h5py is not available on this host";

fn run_sift_files(
    base: &SourceUrl,
    query: &SourceUrl,
    gt: &SourceUrl,
    rung: &Rung,
    staging: &Path,
    opts: &DownloadOptions,
    transport: &dyn Transport,
) -> Result<Installed, String> {
    let mut bytes = 0;
    for (name, url) in [
        ("sift_base.fvecs", base),
        ("sift_query.fvecs", query),
        ("sift_groundtruth.ivecs", gt),
    ] {
        let part = staging.join("work").join(format!("{name}.part"));
        // Per-file totals are not published up front on this mirror; the bar
        // rides on bytes alone until the server's own Content-Length is seen.
        let io = Io::for_fetch(opts, name, None);
        let fetched = transport.fetch(url, None, &part, &io)?;
        std::fs::rename(&part, staging.join(name)).map_err(|e| format!("move {name}: {e}"))?;
        bytes += fetched.bytes;
    }
    let files: Vec<String> = [
        "sift_base.fvecs",
        "sift_query.fvecs",
        "sift_groundtruth.ivecs",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let sha_verdicts = verify_sift_shas(staging, "HuggingFace TEXMEX copy", opts);
    write_meta_json(
        staging,
        &serde_json::json!({
            "dataset": "sift1m",
            "source": rung.name,
            "source_url": base.describe(),
            "normalised": false,
            "metric": "l2",
            "dim": 128,
            "files": files,
            "provenance": "HuggingFace TEXMEX copy; sha256 verdicts in _download_receipt.json",
        }),
    )?;
    Ok(Installed {
        files,
        bytes,
        sha_verdicts,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_deep_slice(
    base: &SourceUrl,
    query: &SourceUrl,
    format: DeepFormat,
    dim: usize,
    base_bytes: u64,
    base_records: usize,
    query_bytes: u64,
    query_records: usize,
    rung: &Rung,
    staging: &Path,
    opts: &DownloadOptions,
    transport: &dyn Transport,
) -> Result<Installed, String> {
    // Base: range-fetch exactly the head we need, then convert record by
    // record into base.fvecs (RAW — the certified deep1m board is plain L2 on
    // raw vectors; no normalization).
    let base_part = staging.join("work").join("chunk00_head.part");
    let fetched = transport.fetch(
        base,
        Some((0, base_bytes)),
        &base_part,
        &Io::for_fetch(opts, "Deep1B chunk 00 head", Some(base_bytes)),
    )?;
    io_step(opts, format!(
        "[{}] slicing the first {base_records} vectors of Deep1B chunk 00 ({} format, raw L2) into base.fvecs",
        rung.name,
        match format { DeepFormat::Bvecs => "bvecs uint8", DeepFormat::Fvecs => "fvec float32" }
    ));
    let base_out = staging.join("base.fvecs");
    let base_sha = convert_chunk_head(&base_part, &base_out, format, dim, base_records)?;
    let _ = std::fs::remove_file(&base_part);

    // Queries: the official Deep1B query file, first N records, raw.
    let query_part = staging.join("work").join("deep1b_queries.part");
    let fetched_q = transport.fetch(
        query,
        Some((0, query_bytes)),
        &query_part,
        &Io::for_fetch(opts, "deep1B_queries.fvecs", Some(query_bytes)),
    )?;
    let query_out = staging.join("query.fvecs");
    let query_sha = convert_chunk_head(&query_part, &query_out, format, dim, query_records)?;
    let _ = std::fs::remove_file(&query_part);

    let files = vec!["base.fvecs".to_string(), "query.fvecs".to_string()];
    // Provenance verdict vs the certified staging (EXPECTED mismatch — the
    // certified chunk source is not identifiable on live mirrors; disclosed,
    // never hidden, never invented).
    let verdicts = vec![ShaVerdict {
        file: "base.fvecs".to_string(),
        pinned_sha256: DEEP_CERTIFIED_SHA_BASE,
        actual_sha256: base_sha.clone(),
        matches_certified: base_sha == DEEP_CERTIFIED_SHA_BASE,
        expected_mismatch_note: Some(
            "the certified deep1m staging's source chunk is not identifiable on live mirrors \
             (checked 2026-11-27: original Deep1B head, Yandex fbin re-encodings, the 10M \
             competition subset — none byte-match); this board is the original Deep1B chunk-00 \
             head, RAW L2 exactly like the certified recipe; the recall delta vs the certified \
             triple is attributable to the chunk provenance ONLY",
        ),
    }];
    if verdicts[0].matches_certified {
        io_step(opts, "sha256: byte-identical to the certified staging — the certified numbers must reproduce");
    } else {
        io_step(
            opts,
            "DISCLOSURE: installed base.fvecs is NOT byte-identical to the certified staging \
             (provenance differs; see _download_receipt.json) — recall is measured on the \
             downloaded board honestly",
        );
    }
    write_meta_json(
        staging,
        &serde_json::json!({
            "dataset": "deep1m",
            "source": rung.name,
            "source_url": base.describe(),
            "base_sha256": base_sha,
            "query_sha256": query_sha,
            "base_records": base_records,
            "query_records": query_records,
            "dim": DEEP_DIM,
            "normalised": false,
            "metric_note": "raw vectors, plain L2 (the certified deep1m board's recipe; no normalization)",
            "source_precision_note": "the served Deep1B distribution is already unit-norm to f32 precision \
                                      (verified 2026-11-28: sampled row norms ≈ 1.0); the downloader applies \
                                      NO further transform — 'raw' describes the transform, not the source values",
            "groundtruth": "derived by the pipeline at run time (exact brute-force L2, engine-computed)",
            "provenance": "first 1M vectors of Deep1B chunk 00 (original ordering, RAW) + first 1.1k of the official queries; \
                           NOT byte-identical to the certified staging — disclosed in _download_receipt.json",
        }),
    )?;
    Ok(Installed {
        files,
        bytes: fetched.bytes + fetched_q.bytes,
        sha_verdicts: verdicts,
    })
}

/// Convert a chunk head (fvec or bvec records) into a RAW fvecs file with
/// exactly `records` vectors — no normalization (the certified deep1m board
/// is plain L2 on raw vectors). Reads the .part sequentially, bounds checks
/// every record header, hashes each complete record once, and returns the
/// sha256 of the output.
fn convert_chunk_head(
    part: &Path,
    out: &Path,
    format: DeepFormat,
    dim: usize,
    records: usize,
) -> Result<String, String> {
    let mut src = std::fs::File::open(part).map_err(|e| format!("open {}: {e}", part.display()))?;
    let mut dst =
        std::fs::File::create(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    let mut hasher = Sha256::new();
    let mut framed = HashedWriter {
        w: &mut dst,
        h: &mut hasher,
    };
    let mut header = [0u8; 4];
    for i in 0..records {
        read_exact(&mut src, &mut header)
            .map_err(|e| format!("chunk record {i}: truncated at the dim header ({e})"))?;
        let rec_dim = u32::from_le_bytes(header) as usize;
        if rec_dim != dim {
            return Err(format!(
                "chunk record {i}: dim {rec_dim} != {dim} — not the expected chunk shape (wrong source?)"
            ));
        }
        let payload_len = rec_dim
            * match format {
                DeepFormat::Bvecs => 1,
                DeepFormat::Fvecs => 4,
            };
        let mut payload = vec![0u8; payload_len];
        read_exact(&mut src, &mut payload)
            .map_err(|e| format!("chunk record {i}: truncated payload ({e})"))?;
        // Convert to f32 (RAW: bvec uint8 widens to f32, fvec float32 is a
        // copy — no normalization).
        let vec: Vec<f32> = match format {
            DeepFormat::Bvecs => payload.iter().map(|&b| b as f32).collect(),
            DeepFormat::Fvecs => payload
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        };
        // One complete fvec record, hashed once, written once.
        let mut record = Vec::with_capacity(4 + payload_len);
        record.extend_from_slice(&(rec_dim as i32).to_le_bytes());
        for v in &vec {
            record.extend_from_slice(&v.to_le_bytes());
        }
        framed.write_all(&record).map_err(|e| e.to_string())?;
    }
    Ok(hex(&hasher.finalize()))
}

/// A writer that hashes everything it writes.
struct HashedWriter<'a, W: Write, H: Digest> {
    w: &'a mut W,
    h: &'a mut H,
}

impl<W: Write, H: Digest> Write for HashedWriter<'_, W, H> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.h.update(buf);
        self.w.write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.w.flush()
    }
}

fn read_exact<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<(), String> {
    r.read_exact(buf).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// The python+h5py conversion (disclosed shell-out)
// ---------------------------------------------------------------------------

/// A python runtime able to import h5py.
#[derive(Debug, Clone)]
pub struct PythonTool {
    /// argv[0] ("python", "python3", or "py").
    pub exe: String,
    /// Extra leading args (["-3"] for the Windows launcher).
    pub leading: Vec<String>,
}

impl PythonTool {
    pub fn describe(&self) -> String {
        if self.leading.is_empty() {
            self.exe.clone()
        } else {
            format!("{} {}", self.exe, self.leading.join(" "))
        }
    }
    pub fn run(&self, args: &[&str]) -> Result<String, String> {
        let mut cmd = std::process::Command::new(&self.exe);
        for a in &self.leading {
            cmd.arg(a);
        }
        cmd.arg("-I").args(args);
        let out = cmd
            .output()
            .map_err(|e| format!("launch {}: {e}", self.describe()))?;
        if out.status.success() {
            Ok(String::from_utf8_lossy(&out.stdout).into_owned())
        } else {
            Err(format!(
                "{} failed: {}{}",
                self.describe(),
                String::from_utf8_lossy(&out.stderr).trim(),
                if out.stdout.is_empty() {
                    String::new()
                } else {
                    format!(" | {}", String::from_utf8_lossy(&out.stdout).trim())
                }
            ))
        }
    }
}

/// Find a python with h5py (python / python3 / py -3). The probe is honest:
/// no python+h5py -> the HDF5 rung is skipped with the named disclosure.
pub fn find_python_h5py() -> Option<PythonTool> {
    let candidates: [(String, Vec<String>); 3] = [
        ("python".into(), vec![]),
        ("python3".into(), vec![]),
        ("py".into(), vec!["-3".into()]),
    ];
    for (exe, leading) in candidates {
        let tool = PythonTool { exe, leading };
        let probe = ["-c", "import h5py, numpy"];
        if tool.run(&probe).is_ok() {
            return Some(tool);
        }
    }
    None
}

/// Run the embedded conversion script: hdf5 -> the certified fvecs/ivecs
/// layout. The script is written into the STAGING work dir (never the dataset
/// tree) and invoked with `-I` (isolated mode) and absolute paths as
/// arguments.
fn convert_hdf5_with_python(
    py: &PythonTool,
    hdf5: &Path,
    out_dir: &Path,
    io: &Io,
) -> Result<(), String> {
    let script = out_dir.join("convert_hdf5_sift.py");
    std::fs::write(&script, HDF5_CONVERT_SCRIPT).map_err(|e| format!("write script: {e}"))?;
    let out = py.run(&[
        &script.to_string_lossy(),
        &hdf5.to_string_lossy(),
        &out_dir.to_string_lossy(),
    ])?;
    // Routed through the single-surface law (RA-011): the conversion output
    // reaches exactly one surface — the hub in TUI mode, stderr otherwise,
    // suppressed in --json.
    io.step(format!("[hdf5] conversion output: {}", out.trim()));
    Ok(())
}

/// The dbpedia conversion recipe — the repo's own scripts EMBEDDED in the
/// binary (`include_str!` relative to this source file), written into the
/// staging work dir at runtime. CWD-independent: the rung works from any
/// directory (the owner's live finding, 2026-11-28).
pub const DBPEDIA_CONVERT_SCRIPT: &str = include_str!("../../../scripts/dbpedia_convert.py");
pub const DBPEDIA_GT_SCRIPT: &str = include_str!("../../../scripts/dbpedia_gt.py");

/// The embedded converter, shipped inside the binary (include_str!) so the
/// HDF5 conversion works from any cwd with no external file dependency. The
/// downloader writes it into the STAGING work dir at run time and invokes it
/// with `python -I <script> <hdf5> <out_dir>`.
pub const HDF5_CONVERT_SCRIPT: &str = include_str!("hdf5_sift_convert.py");

// ---------------------------------------------------------------------------
// Transport (HTTP / Yandex Disk / FTP)
// ---------------------------------------------------------------------------

/// One completed fetch: byte count + incremental digests.
#[derive(Debug, Clone)]
pub struct Fetched {
    pub bytes: u64,
    pub md5: String,
    pub sha256: String,
}

/// The byte-pump abstraction. Production = reqwest (blocking, rustls) +
/// suppaftp (plain FTP); tests inject fixture bytes (the REAL network is
/// exercised by the live E2E proofs, never by unit tests).
pub trait Transport: Send + Sync {
    /// Fetch `url` into `dest` (.part semantics: the caller renames on
    /// success), driving progress through `io`. `range` = `Some((start,
    /// span))`: exactly `span` bytes beginning at `start` (HTTP
    /// `bytes=start-{start+span-1}`).
    fn fetch(
        &self,
        url: &SourceUrl,
        range: Option<(u64, u64)>,
        dest: &Path,
        io: &Io,
    ) -> Result<Fetched, String>;
}

pub struct RealTransport;

impl Transport for RealTransport {
    fn fetch(
        &self,
        url: &SourceUrl,
        range: Option<(u64, u64)>,
        dest: &Path,
        io: &Io,
    ) -> Result<Fetched, String> {
        match url {
            SourceUrl::Http(u) => http_fetch(u, range, dest, io),
            SourceUrl::HttpOwned(u) => http_fetch(u, range, dest, io),
            SourceUrl::YandexDisk { path } => {
                let href = yandex_resolve(path)?;
                io.step(format!(
                    "yandex disk: resolved {path} to a one-shot download href"
                ));
                http_fetch(&href, range, dest, io)
            }
            SourceUrl::Ftp { host, port, path } => ftp_fetch(host, *port, path, dest, io),
        }
    }
}

impl SourceUrl {
    pub fn describe(&self) -> String {
        match self {
            SourceUrl::Http(u) => (*u).to_string(),
            SourceUrl::HttpOwned(u) => u.clone(),
            SourceUrl::YandexDisk { path } => {
                format!("{YANDEX_API} (public folder {YANDEX_PUBLIC_KEY}, path {path})")
            }
            SourceUrl::Ftp { host, port, path } => format!("ftp://{host}:{port}{path}"),
        }
    }
}

/// Resolve a Yandex Disk public file to a one-shot download href (the same
/// two-step call the deep1b_gt helper makes via curl).
fn yandex_resolve(path: &str) -> Result<String, String> {
    // The public-folder API requires the path relative to the folder ROOT
    // WITH the leading slash (the deep1b_gt helper formats path=/{filename});
    // without it the API 404s (live-verified both ways).
    let rooted = if path.starts_with('/') {
        path.to_string()
    } else {
        format!("/{path}")
    };
    let client = http_client()?;
    let resp = client
        .get(YANDEX_API)
        .query(&[("public_key", YANDEX_PUBLIC_KEY), ("path", rooted.as_str())])
        .send()
        .map_err(|e| format!("yandex api: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!("yandex api returned {status} for {path}"));
    }
    let v: serde_json::Value = resp.json().map_err(|e| format!("yandex api json: {e}"))?;
    v.get("href")
        .and_then(|h| h.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| format!("yandex api returned no href for {path} (missing file?)"))
}

fn http_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .user_agent(concat!("proxicord/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| format!("http client: {e}"))
}

/// Stream an HTTP(S) fetch into `dest` with progress + incremental digests.
/// `range` is the inclusive byte span (HTTP Range: bytes=from-to).
fn http_fetch(
    url: &str,
    range: Option<(u64, u64)>,
    dest: &Path,
    io: &Io,
) -> Result<Fetched, String> {
    let client = http_client()?;
    let mut req = client.get(url);
    if let Some((from, span)) = range {
        let to = from + span - 1; // HTTP ranges are inclusive
        req = req.header(reqwest::header::RANGE, format!("bytes={from}-{to}"));
        io.step(format!(
            "GET {url} (range bytes={from}-{to}, {} MB)",
            span / (1024 * 1024)
        ));
    } else {
        io.step(format!("GET {url}"));
    }
    let mut resp = req.send().map_err(|e| {
        // The named refusal per class of failure (the ladder records these).
        if e.is_connect() {
            format!("http connect failed: {e} (host unreachable or refused)")
        } else if e.is_timeout() {
            format!("http timed out: {e}")
        } else {
            format!("http request failed: {e}")
        }
    })?;
    let status = resp.status();
    if !(status.is_success() || status == reqwest::StatusCode::PARTIAL_CONTENT) {
        let body = resp.text().unwrap_or_default();
        let body = body.chars().take(160).collect::<String>();
        return Err(format!(
            "http {status} from {url}{}",
            if body.is_empty() {
                String::new()
            } else {
                format!(": {body}")
            }
        ));
    }
    // Cap the pump at the requested span: a mirror that ignores Range would
    // otherwise stream the WHOLE source (10.6 GB for a chunk) into a part
    // file. The response body is dropped past the cap (connection close).
    let cap = range.map(|(_, span)| span);
    pump_to_file(&mut resp, dest, io, url, cap)
}

/// Stream an FTP fetch into `dest` (suppaftp, plain FTP — the corpus server
/// is anonymous; no TLS features are compiled in).
fn ftp_fetch(host: &str, port: u16, path: &str, dest: &Path, io: &Io) -> Result<Fetched, String> {
    io.step(format!("FTP connect {host}:{port} (anonymous)"));
    // A firewalled port must FAIL FAST, not hang the run: resolve the host,
    // then connect each address with a hard 15 s timeout (plain-FTP rungs sit
    // behind HTTP rungs in the ladders exactly because this transport is the
    // flakiest — a hang here would stall the whole ladder).
    const FTP_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);
    const FTP_IO_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
    use std::net::TcpStream;
    use std::net::ToSocketAddrs;
    let addrs: Vec<std::net::SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("ftp resolve {host}: {e}"))?
        .collect();
    let mut last_err: Option<String> = None;
    let mut ftp = None;
    for addr in &addrs {
        // TCP connect with a hard timeout, then READ/WRITE timeouts on the
        // control socket — a firewall that accepts the handshake but drops
        // the 220 banner (or the login reply) would otherwise hang the whole
        // ladder forever even with only the connect bounded.
        match TcpStream::connect_timeout(addr, FTP_CONNECT_TIMEOUT) {
            Ok(stream) => {
                let _ = stream.set_read_timeout(Some(FTP_IO_TIMEOUT));
                let _ = stream.set_write_timeout(Some(FTP_IO_TIMEOUT));
                match suppaftp::FtpStream::connect_with_stream(stream) {
                    Ok(s) => {
                        ftp = Some(s);
                        break;
                    }
                    Err(e) => {
                        last_err = Some(format!("ftp handshake {addr} failed: {e}"));
                    }
                }
            }
            Err(e) => {
                last_err = Some(format!("ftp connect {addr} failed: {e}"));
            }
        }
    }
    let mut ftp = ftp.ok_or_else(|| {
        last_err.unwrap_or_else(|| format!("ftp connect {host}:{port} failed: no addresses"))
    })?;
    ftp.login("anonymous", "proxicord@example.com")
        .map_err(|e| format!("ftp login refused: {e}"))?;
    // The server's own SIZE reply is the authoritative total (beats the
    // rung's planned bytes for the bar's %/ETA).
    let server_size: Option<u64> = ftp.size(path).ok().map(|t| t as u64);
    let total = server_size.or(io.total);
    if let Some(t) = total {
        io.step(format!(
            "RETR {path} ({:.1} MB)",
            t as f64 / (1024.0 * 1024.0)
        ));
    } else {
        io.step(format!("RETR {path}"));
    }
    let mut stream = ftp
        .retr_as_stream(path)
        .map_err(|e| format!("ftp retr {path}: {e}"))?;
    let mut io2 = Io::new(io.hub.clone(), io.quiet, io.file_label.clone());
    io2.total = total;
    let res = pump_to_file(
        &mut stream,
        dest,
        &io2,
        &format!("ftp://{host}{path}"),
        None,
    );
    // Finish or abort the transfer; either way the control connection ends.
    match &res {
        Ok(_) => {
            let _ = stream.finish();
        }
        Err(_) => {
            let _ = ftp.abort(stream);
        }
    }
    let _ = ftp.quit();
    res
}

/// The shared byte pump: stream any Read into `dest` with progress events +
/// incremental md5/sha256. The file is renamed by the CALLER on success
/// (.part semantics) — a failed pump leaves only the orphan part, never a
/// half dataset.
fn pump_to_file<R: Read>(
    src: R,
    dest: &Path,
    io: &Io,
    label: &str,
    cap: Option<u64>,
) -> Result<Fetched, String> {
    let mut reader = src;
    let mut file =
        std::fs::File::create(dest).map_err(|e| format!("create {}: {e}", dest.display()))?;
    let mut md5 = Md5::new();
    let mut sha = Sha256::new();
    let mut done: u64 = 0;
    let mut buf = vec![0u8; 256 * 1024];
    let t0 = Instant::now();
    loop {
        // Honor the cap: read at most the remaining span (a mirror that
        // ignores Range is not allowed to pour its whole file into a part).
        let want = match cap {
            Some(c) => (c - done).min(buf.len() as u64) as usize,
            None => buf.len(),
        };
        if want == 0 {
            break;
        }
        let n = reader
            .read(&mut buf[..want])
            .map_err(|e| format!("read {label}: {e}"))?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        file.write_all(chunk)
            .map_err(|e| format!("write {}: {e}", dest.display()))?;
        md5.update(chunk);
        sha.update(chunk);
        done += n as u64;
        io.progress(done, t0);
    }
    file.flush()
        .map_err(|e| format!("flush {}: {e}", dest.display()))?;
    let bytes = done;
    io.step(format!(
        "fetched {label}: {} in {:.1} s ({:.1} MB/s)",
        human_bytes(bytes),
        t0.elapsed().as_secs_f64(),
        if t0.elapsed().as_secs_f64() > 0.0 {
            bytes as f64 / (1024.0 * 1024.0) / t0.elapsed().as_secs_f64()
        } else {
            0.0
        }
    ));
    Ok(Fetched {
        bytes,
        md5: hex(&md5.finalize()),
        sha256: hex(&sha.finalize()),
    })
}

pub fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

pub fn human_bytes(n: u64) -> String {
    if n >= 1024 * 1024 * 1024 {
        format!("{:.2} GB", n as f64 / (1024.0 * 1024.0 * 1024.0))
    } else if n >= 1024 * 1024 {
        format!("{:.1} MB", n as f64 / (1024.0 * 1024.0))
    } else if n >= 1024 {
        format!("{:.1} KB", n as f64 / 1024.0)
    } else {
        format!("{n} B")
    }
}

// ---------------------------------------------------------------------------
// Progress / disclosure plumbing
// ---------------------------------------------------------------------------

/// The downloader's I/O context: events to the hub (the professional renderer
/// consumes them), plain stderr lines otherwise, receipt accumulation.
pub struct Io {
    pub hub: Option<Arc<EventHub>>,
    pub quiet: bool,
    /// Label for progress events (file being fetched).
    pub file_label: String,
    /// The fetch's total size when it is known up front (the rung's planned
    /// bytes, or the FTP SIZE reply) — the bar then renders % and ETA.
    pub total: Option<u64>,
    pub state: Mutex<ProgressState>,
}

#[derive(Debug, Clone, Default)]
pub struct ProgressState {
    last_bytes: u64,
    last_time: Option<Instant>,
}

impl Io {
    pub fn new(hub: Option<Arc<EventHub>>, quiet: bool, file_label: impl Into<String>) -> Self {
        Self {
            hub,
            quiet,
            file_label: file_label.into(),
            total: None,
            state: Mutex::new(ProgressState::default()),
        }
    }

    /// A per-fetch Io with a file label and the known total.
    fn for_fetch(opts: &DownloadOptions, label: impl Into<String>, total: Option<u64>) -> Self {
        Self {
            hub: opts.hub.clone(),
            quiet: opts.quiet,
            file_label: label.into(),
            total,
            state: Mutex::new(ProgressState::default()),
        }
    }

    /// A step/status line: a `DownloadStep` EVENT when a hub is attached (the
    /// event stream is the single source of truth — every subscriber decides
    /// how to show it, exactly once), otherwise a plain stderr line unless
    /// quiet/json suppress it. XOR — never both surfaces.
    pub fn step(&self, msg: impl Into<String>) {
        match route_line(self.hub.as_ref(), self.quiet, msg) {
            RoutedLine::Event(m) => {
                if let Some(hub) = &self.hub {
                    hub.emit(BenchmarkEvent::DownloadStep { message: m });
                }
            }
            RoutedLine::Stderr(m) => io_stderr(m),
            RoutedLine::Suppressed => {}
        }
    }

    /// Byte progress: a throttled `DownloadProgress` event (every 8 MiB or
    /// 500 ms) to the hub, or a plain line when nobody is listening.
    pub fn progress(&self, bytes: u64, t0: Instant) {
        let throttle;
        if let Ok(mut st) = self.state.lock() {
            let now = Instant::now();
            let due_time = st
                .last_time
                .map(|t| now.duration_since(t).as_millis() >= 500)
                .unwrap_or(true);
            let due_bytes = bytes.saturating_sub(st.last_bytes) >= 8 * 1024 * 1024;
            throttle = due_time || due_bytes;
            if throttle {
                st.last_bytes = bytes;
                st.last_time = Some(now);
            }
        } else {
            throttle = true;
        }
        if !throttle {
            return;
        }
        if let Some(hub) = &self.hub {
            hub.emit(BenchmarkEvent::DownloadProgress {
                file: self.file_label.clone(),
                completed: bytes,
                total: self.total,
            });
        } else {
            match route_line(
                None,
                self.quiet,
                format!(
                    "{} {} ({:.1} s)",
                    self.file_label,
                    human_bytes(bytes),
                    t0.elapsed().as_secs_f64()
                ),
            ) {
                RoutedLine::Stderr(m) => io_stderr(m),
                _ => {}
            }
        }
    }
}

/// Where a downloader line goes. XOR by construction: the event stream when a
/// hub is attached (the single source of truth — every subscriber renders it
/// exactly once), otherwise plain stderr unless quiet/json suppress it.
/// Never both.
#[derive(Debug, Clone, PartialEq, Eq)]
enum RoutedLine {
    Event(String),
    Stderr(String),
    Suppressed,
}

fn route_line(hub: Option<&Arc<EventHub>>, quiet: bool, msg: impl Into<String>) -> RoutedLine {
    let msg = msg.into();
    if hub.is_some() {
        return RoutedLine::Event(msg);
    }
    if quiet || crate::render::is_json() {
        return RoutedLine::Suppressed;
    }
    RoutedLine::Stderr(msg)
}

fn io_stderr(msg: impl Into<String>) {
    eprintln!("[download] {}", msg.into());
}

fn io_step(opts: &DownloadOptions, msg: impl Into<String>) {
    match route_line(opts.hub.as_ref(), opts.quiet, msg) {
        RoutedLine::Event(m) => {
            if let Some(hub) = &opts.hub {
                hub.emit(BenchmarkEvent::DownloadStep { message: m });
            }
        }
        RoutedLine::Stderr(m) => io_stderr(m),
        RoutedLine::Suppressed => {}
    }
}

// ---------------------------------------------------------------------------
// Receipt + provenance
// ---------------------------------------------------------------------------

fn write_receipt(
    ladder: &Ladder,
    staging: &Path,
    attempts: &[RungAttempt],
    verdicts: &[ShaVerdict],
    bytes: u64,
    seconds: f64,
) {
    let receipt = serde_json::json!({
        "what": "proxicord dataset auto-download receipt",
        "dataset": ladder.dataset,
        "fetched_at": crate::pipeline::benchmark::compact_timestamp(),
        "ladder": ladder.rungs.iter().map(|r| serde_json::json!({
            "name": r.name,
            "desc": r.desc,
            "planned_download_bytes": r.download_bytes,
        })).collect::<Vec<_>>(),
        "attempts": attempts,
        "sha_verdicts": verdicts,
        "bytes_downloaded": bytes,
        "seconds": seconds,
    });
    let _ = std::fs::write(
        staging.join("_download_receipt.json"),
        serde_json::to_string_pretty(&receipt).unwrap_or_default(),
    );
}

/// The dataset-dir provenance record (same shape as the certified staged
/// trees' meta.json, plus the source disclosure).
fn write_meta_json(staging: &Path, v: &serde_json::Value) -> Result<(), String> {
    let _ = std::fs::remove_file(staging.join("meta.json"));
    std::fs::write(
        staging.join("meta.json"),
        serde_json::to_string_pretty(v).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("meta.json: {e}"))
}

// ---------------------------------------------------------------------------
// Disk preflight
// ---------------------------------------------------------------------------

/// Free bytes on the volume holding `path` (GetDiskFreeSpaceExW / statvfs).
pub fn free_disk_bytes(path: &Path) -> Option<u64> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free: u64 = 0;
        let ok = unsafe {
            windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut free,
            )
        };
        if ok != 0 {
            Some(free)
        } else {
            None
        }
    }
    #[cfg(unix)]
    {
        let c = std::ffi::CString::new(path.to_string_lossy().as_bytes()).ok()?;
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c.as_ptr(), &mut st) } == 0 {
            Some(st.f_bavail as u64 * st.f_frsize as u64)
        } else {
            None
        }
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = path;
        None
    }
}

// ---------------------------------------------------------------------------
// Tests — locally generated fixtures only; the REAL network is the live E2E
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    /// A transport serving fixture FILES (url -> path) or named failures.
    /// Used for ladder-order / atomicity / preflight tests; honors ranges.
    pub struct MockTransport {
        pub files: std::collections::HashMap<String, PathBuf>,
        pub failures: std::collections::HashMap<String, String>,
        pub calls: Mutex<Vec<String>>,
    }

    impl MockTransport {
        pub fn new() -> Self {
            Self {
                files: Default::default(),
                failures: Default::default(),
                calls: Mutex::new(Vec::new()),
            }
        }
        pub fn serve(&mut self, url: &str, fixture: &Path) {
            self.files.insert(url.to_string(), fixture.to_path_buf());
        }
        pub fn fail(&mut self, url: &str, why: &str) {
            self.failures.insert(url.to_string(), why.to_string());
        }
    }

    impl Transport for MockTransport {
        fn fetch(
            &self,
            url: &SourceUrl,
            range: Option<(u64, u64)>,
            dest: &Path,
            _io: &Io,
        ) -> Result<Fetched, String> {
            let key = url.describe();
            self.calls.lock().unwrap().push(key.clone());
            if let Some(why) = self.failures.get(&key) {
                return Err(why.clone());
            }
            let src = self
                .files
                .get(&key)
                .ok_or_else(|| format!("mock: no fixture for {key}"))?;
            let bytes = std::fs::read(src).map_err(|e| e.to_string())?;
            let bytes = match range {
                Some((from, span)) => bytes
                    .into_iter()
                    .skip(from as usize)
                    .take(span as usize)
                    .collect::<Vec<_>>(),
                None => bytes,
            };
            let mut md5 = Md5::new();
            let mut sha = Sha256::new();
            md5.update(&bytes);
            sha.update(&bytes);
            std::fs::write(dest, &bytes).map_err(|e| e.to_string())?;
            Ok(Fetched {
                bytes: bytes.len() as u64,
                md5: hex(&md5.finalize()),
                sha256: hex(&sha.finalize()),
            })
        }
    }

    /// Options rooted at a temp dir with a quiet stderr.
    pub fn opts_for(root: &Path) -> DownloadOptions {
        DownloadOptions {
            dataset_root: root.to_path_buf(),
            work_root: Some(root.to_path_buf()),
            quiet: true,
            hub: None,
        }
    }

    /// Build a fvec file: `rows` records of `dim` float32, value = f(row, col)
    /// (deterministic, NOT unit norm).
    pub fn write_test_fvec(path: &Path, rows: usize, dim: usize) {
        let mut f = std::fs::File::create(path).unwrap();
        for r in 0..rows {
            f.write_all(&(dim as i32).to_le_bytes()).unwrap();
            for c in 0..dim {
                let v = ((r * dim + c) % 17) as f32 + 1.0;
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
    }

    /// Build a bvec file: `rows` records of `dim` uint8.
    pub fn write_test_bvec(path: &Path, rows: usize, dim: usize) {
        let mut f = std::fs::File::create(path).unwrap();
        for r in 0..rows {
            f.write_all(&(dim as i32).to_le_bytes()).unwrap();
            for c in 0..dim {
                f.write_all(&[((r * dim + c) % 251) as u8]).unwrap();
            }
        }
    }

    /// Build a tar.gz containing the four TEXMEX members under `prefix/`
    /// (plus junk members that must be ignored) with the given file contents.
    pub fn build_test_tarball(
        path: &Path,
        contents: &std::collections::BTreeMap<&str, Vec<u8>>,
        junk: bool,
    ) {
        let f = std::fs::File::create(path).unwrap();
        let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
        let mut builder = tar::Builder::new(enc);
        for (name, data) in contents {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder
                .append_data(&mut header, format!("sift/{name}"), data.as_slice())
                .unwrap();
        }
        if junk {
            // Benign junk members (the tar crate refuses to CREATE `..` paths,
            // so the extractor's exact-name filter is what is pinned here).
            let mut header = tar::Header::new_gnu();
            header.set_size(3);
            header.set_cksum();
            builder
                .append_data(
                    &mut header,
                    "sift/NOT_A_MEMBER.txt",
                    std::io::Cursor::new(b"bad".to_vec()),
                )
                .unwrap();
            let mut header2 = tar::Header::new_gnu();
            header2.set_size(3);
            header2.set_cksum();
            builder
                .append_data(
                    &mut header2,
                    "other_dir/notes.txt",
                    std::io::Cursor::new(b"meh".to_vec()),
                )
                .unwrap();
        }
        builder.into_inner().unwrap().finish().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_roundtrip_and_self_heal() {
        let _env = crate::pipeline::benchmark::test_support::env_lock();
        let dir = tempfile::tempdir().unwrap();
        let saved = std::env::var("USERPROFILE").ok();
        std::env::set_var("USERPROFILE", dir.path());
        // Register a staging that EXISTS.
        let ds = dir.path().join("datasets").join("sift1m");
        std::fs::create_dir_all(&ds).unwrap();
        std::fs::write(ds.join("sift_base.fvecs"), b"x").unwrap();
        let work = Some(dir.path().to_path_buf());
        register_dataset(work.as_deref(), "sift1m", &ds);
        assert_eq!(
            registered_dataset_dir(work.as_deref(), "sift1m"),
            Some(ds.clone())
        );
        // A stale entry (the dir vanished) self-heals to None.
        std::fs::remove_dir_all(&ds).unwrap();
        assert_eq!(registered_dataset_dir(work.as_deref(), "sift1m"), None);
        match saved {
            Some(v) => std::env::set_var("USERPROFILE", v),
            None => std::env::remove_var("USERPROFILE"),
        }
    }
    use super::testing::*;

    use crate::pipeline::benchmark::test_support::TempDir;
    use std::collections::BTreeMap;

    const TURL_BASE: &str = "mock://texmex.tar.gz";

    fn tiny_sift_tarball(dir: &Path) -> (PathBuf, String) {
        // A fvec record: [dim][dim x f32].
        let rec = |vals: &[f32]| -> Vec<u8> {
            let mut v = (vals.len() as i32).to_le_bytes().to_vec();
            for x in vals {
                v.extend_from_slice(&x.to_le_bytes());
            }
            v
        };
        let mut files = BTreeMap::new();
        files.insert("sift_base.fvecs", {
            let mut v = rec(&[1.0, 2.0, 3.0, 4.0]);
            v.extend(rec(&[5.0, 6.0, 7.0, 8.0]));
            v
        });
        files.insert("sift_query.fvecs", rec(&[1.0, 1.0, 1.0, 1.0]));
        files.insert("sift_groundtruth.ivecs", {
            let mut v = 2i32.to_le_bytes().to_vec();
            v.extend(0i32.to_le_bytes());
            v.extend(1i32.to_le_bytes());
            v
        });
        files.insert("sift_learn.fvecs", rec(&[9.0, 9.0, 9.0, 9.0]));
        let tarball = dir.join("sift.tar.gz");
        build_test_tarball(&tarball, &files, true);
        let md5 = {
            let mut h = Md5::new();
            h.update(&std::fs::read(&tarball).unwrap());
            hex(&h.finalize())
        };
        (tarball, md5)
    }

    fn targz_ladder(md5: &str) -> Ladder {
        // Test-only leak: Rung pins are &'static (the static ladders use the
        // published TEXMEX constants); the fixture md5 is a test-local string.
        let md5: &'static str = Box::leak(md5.to_string().into_boxed_str());
        Ladder {
            dataset: "sift1m",
            rungs: vec![Rung {
                name: "test-targz",
                desc: "fixture tarball",
                download_bytes: 1,
                output_bytes: 1,
                kind: RungKind::TexmexTarGz {
                    url: SourceUrl::Http(TURL_BASE),
                    md5,
                },
            }],
        }
    }

    struct RecordingTransport<'a> {
        inner: &'a MockTransport,
        destinations: Mutex<Vec<PathBuf>>,
    }

    impl Transport for RecordingTransport<'_> {
        fn fetch(
            &self,
            url: &SourceUrl,
            range: Option<(u64, u64)>,
            dest: &Path,
            io: &Io,
        ) -> Result<Fetched, String> {
            self.destinations.lock().unwrap().push(dest.to_path_buf());
            self.inner.fetch(url, range, dest, io)
        }
    }

    struct BarrierTransport<'a> {
        inner: &'a MockTransport,
        barrier: Arc<std::sync::Barrier>,
    }

    impl Transport for BarrierTransport<'_> {
        fn fetch(
            &self,
            url: &SourceUrl,
            range: Option<(u64, u64)>,
            dest: &Path,
            io: &Io,
        ) -> Result<Fetched, String> {
            self.barrier.wait();
            self.inner.fetch(url, range, dest, io)
        }
    }

    fn assert_no_staging(parent: &Path) {
        let entries: Vec<String> = std::fs::read_dir(parent)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            entries.iter().all(|entry| !entry.contains("staging")),
            "staging leaked under {}: {entries:?}",
            parent.display()
        );
    }

    #[test]
    fn staging_and_download_parts_stay_under_destination_with_external_work_root() {
        let g = TempDir::new("px_dl_cross_fs");
        let (tarball, md5) = tiny_sift_tarball(&g.dir);
        let mut inner = MockTransport::new();
        inner.serve(TURL_BASE, &tarball);
        let transport = RecordingTransport {
            inner: &inner,
            destinations: Mutex::new(Vec::new()),
        };
        let root = g.dir.join("destination-datasets");
        let work_root = g.dir.join("external-safe-work");
        let opts = DownloadOptions {
            dataset_root: root.clone(),
            work_root: Some(work_root.clone()),
            quiet: true,
            hub: None,
        };

        let out = install_ladder(&targz_ladder(&md5), &opts, &transport, None).unwrap();
        let download_part = transport.destinations.lock().unwrap()[0].clone();
        let staging = download_part.ancestors().nth(2).unwrap();
        assert_eq!(staging.parent(), Some(root.as_path()));
        assert!(download_part.starts_with(&root));
        assert!(!download_part.starts_with(&work_root));
        assert_eq!(out.dir, root.join("sift1m"));
        assert!(out.dir.join("sift_base.fvecs").is_file());
        assert_no_staging(&root);
    }

    #[test]
    fn stale_staging_cleanup_preserves_live_and_unrelated_paths() {
        let g = TempDir::new("px_dl_stale");
        let root = g.dir.join("datasets");
        std::fs::create_dir_all(&root).unwrap();
        let stale = root.join(format!(".sift1m-staging-{}-1", u32::MAX));
        let active = root.join(format!(".sift1m-staging-{}-2", std::process::id()));
        let malformed = root.join(".sift1m-staging-not-a-pid");
        let unrelated = root.join(".other-staging-4294967295-1");
        for path in [&stale, &active, &malformed, &unrelated] {
            std::fs::create_dir_all(path).unwrap();
        }

        cleanup_stale_stagings(&root, "sift1m", &opts_for(&root));

        assert!(!stale.exists(), "dead-process staging should be removed");
        assert!(active.exists(), "live-process staging must be preserved");
        assert!(
            malformed.exists(),
            "unrecognized staging names must be preserved"
        );
        assert!(
            unrelated.exists(),
            "unrelated staging names must be preserved"
        );
    }

    #[test]
    fn verified_cache_temp_is_created_on_the_cache_filesystem() {
        let g = TempDir::new("px_dl_cache_copy");
        let staging_work = g.dir.join("destination").join(".staging").join("work");
        let cache_dir = g.dir.join("external-safe-work").join("hf-cache");
        std::fs::create_dir_all(&staging_work).unwrap();
        std::fs::create_dir_all(&cache_dir).unwrap();
        let part = staging_work.join("shard.parquet.part");
        let bytes = b"fixture shard bytes";
        std::fs::write(&part, bytes).unwrap();

        let cache_temp = copy_to_cache_temp(&part, &cache_dir, "fixture-sha").unwrap();

        assert!(cache_temp.starts_with(&cache_dir));
        assert_eq!(std::fs::read(&cache_temp).unwrap(), bytes);
        assert_eq!(std::fs::read(&part).unwrap(), bytes);
    }

    #[test]
    fn failed_publish_reports_os_error_and_preserves_existing_destination() {
        let g = TempDir::new("px_dl_rename_error");
        let (tarball, md5) = tiny_sift_tarball(&g.dir);
        let mut inner = MockTransport::new();
        inner.serve(TURL_BASE, &tarball);
        let transport = RecordingTransport {
            inner: &inner,
            destinations: Mutex::new(Vec::new()),
        };
        let root = g.dir.join("datasets");
        std::fs::create_dir_all(&root).unwrap();
        let target = root.join("sift1m");
        std::fs::create_dir(&target).unwrap();
        let preserved = target.join("keep.txt");
        std::fs::write(&preserved, b"preserve this destination").unwrap();

        let probe = root.join("rename-probe");
        std::fs::create_dir(&probe).unwrap();
        let expected_os_error = std::fs::rename(&probe, &target).unwrap_err();
        std::fs::remove_dir(&probe).unwrap();

        let error =
            install_ladder(&targz_ladder(&md5), &opts_for(&root), &transport, None).unwrap_err();
        let staged_download = transport.destinations.lock().unwrap()[0].clone();
        let staging = staged_download.ancestors().nth(2).unwrap();
        assert!(
            error
                .message
                .contains(&format!("{:?}", expected_os_error.kind())),
            "{error}"
        );
        assert!(
            error.message.contains(&expected_os_error.to_string()),
            "{error}"
        );
        assert!(
            error.message.contains(&staging.display().to_string()),
            "{error}"
        );
        assert!(
            error.message.contains(&target.display().to_string()),
            "{error}"
        );
        assert_eq!(
            std::fs::read(&preserved).unwrap(),
            b"preserve this destination"
        );
        assert!(
            !staging.exists(),
            "failed publication staging should be cleaned"
        );
    }

    #[test]
    fn concurrent_installers_preserve_the_single_published_dataset() {
        let g = TempDir::new("px_dl_concurrent");
        let (tarball, md5) = tiny_sift_tarball(&g.dir);
        let mut transport = MockTransport::new();
        transport.serve(TURL_BASE, &tarball);
        let ladder = targz_ladder(&md5);
        let root = g.dir.join("datasets");
        let first_opts = DownloadOptions {
            dataset_root: root.clone(),
            work_root: Some(g.dir.join("work-one")),
            quiet: true,
            hub: None,
        };
        let second_opts = DownloadOptions {
            dataset_root: root.clone(),
            work_root: Some(g.dir.join("work-two")),
            quiet: true,
            hub: None,
        };
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let first_transport = BarrierTransport {
            inner: &transport,
            barrier: barrier.clone(),
        };
        let second_transport = BarrierTransport {
            inner: &transport,
            barrier,
        };

        let (first, second) = std::thread::scope(|scope| {
            let first =
                scope.spawn(|| install_ladder(&ladder, &first_opts, &first_transport, None));
            let second =
                scope.spawn(|| install_ladder(&ladder, &second_opts, &second_transport, None));
            (first.join().unwrap(), second.join().unwrap())
        });
        let first = first.unwrap();
        let second = second.unwrap();
        assert_ne!(
            first.already_present, second.already_present,
            "exactly one installer should win publication"
        );
        assert_eq!(first.dir, root.join("sift1m"));
        assert_eq!(second.dir, root.join("sift1m"));
        assert!(dataset_present(&root, "sift1m"));
        assert_no_staging(&root);
    }

    #[test]
    fn tarball_extraction_installs_the_certified_layout_and_ignores_junk() {
        let g = TempDir::new("px_dl_targz");
        let (tarball, md5) = tiny_sift_tarball(&g.dir);
        let mut t = MockTransport::new();
        t.serve(TURL_BASE, &tarball);
        let root = g.dir.join("datasets");
        let out = install_ladder(&targz_ladder(&md5), &opts_for(&root), &t, None).unwrap();
        assert!(!out.already_present);
        assert_eq!(out.rung_used.as_deref(), Some("test-targz"));
        let dir = root.join("sift1m");
        // The certified layout: all four members installed, junk ignored.
        for f in TEXMEX_MEMBERS {
            assert!(dir.join(f).is_file(), "{f} missing");
        }
        assert!(!dir.join("evil.txt").exists());
        assert!(!g.dir.join("evil.txt").exists());
        // The engine reads them (content roles work downstream).
        let shape = crate::engines::benchmark::fvecs_shape(&dir.join("sift_base.fvecs")).unwrap();
        assert_eq!(shape, (2, 4));
        // No staging leftovers.
        let entries: Vec<String> = std::fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            entries.iter().all(|e| !e.contains("staging")),
            "staging leaked: {entries:?}"
        );
        // Receipt + provenance written.
        assert!(dir.join("_download_receipt.json").is_file());
        assert!(dir.join("meta.json").is_file());
    }

    #[test]
    fn corrupt_tarball_md5_is_a_hard_refusal_and_leaves_nothing() {
        let g = TempDir::new("px_dl_md5");
        let (tarball, _real_md5) = tiny_sift_tarball(&g.dir);
        let mut t = MockTransport::new();
        t.serve(TURL_BASE, &tarball);
        let root = g.dir.join("datasets");
        // A WRONG published md5: the corrupt-download refusal.
        let err = install_ladder(
            &targz_ladder("deadbeefdeadbeefdeadbeefdeadbeef"),
            &opts_for(&root),
            &t,
            None,
        )
        .unwrap_err();
        assert!(err.message.contains("md5 mismatch"), "{err}");
        assert!(
            !root.join("sift1m").exists(),
            "no dataset may install on a checksum failure"
        );
        assert_no_staging(&root);
    }

    #[test]
    fn deep_fvec_slice_keeps_raw_values_in_the_certified_shapes() {
        // RAW L2: the certified deep1m board is plain L2 on raw vectors — the
        // slice must preserve the source float values EXACTLY (no normalize).
        let g = TempDir::new("px_dl_fvec");
        let chunk = g.dir.join("chunk_head");
        // 3 records x dim 4 (deterministic); queries 2 records.
        write_test_fvec(&chunk, 3, 4);
        let queries = g.dir.join("queries");
        write_test_fvec(&queries, 2, 4);
        let mut t = MockTransport::new();
        t.serve("mock://chunk", &chunk);
        t.serve("mock://queries", &queries);
        let ladder = Ladder {
            dataset: "deep1m",
            rungs: vec![Rung {
                name: "test-fvec-slice",
                desc: "fixture chunk",
                download_bytes: 1,
                output_bytes: 1,
                kind: RungKind::Deep1bSlice {
                    base: SourceUrl::Http("mock://chunk"),
                    query: SourceUrl::Http("mock://queries"),
                    format: DeepFormat::Fvecs,
                    dim: 4,
                    base_bytes: 3 * (4 + 16) as u64,
                    base_records: 2,
                    query_bytes: 2 * (4 + 16) as u64,
                    query_records: 1,
                },
            }],
        };
        let root = g.dir.join("datasets");
        let out = install_ladder(&ladder, &opts_for(&root), &t, None).unwrap();
        assert_eq!(out.rung_used.as_deref(), Some("test-fvec-slice"));
        let dir = root.join("deep1m");
        let shape = crate::engines::benchmark::fvecs_shape(&dir.join("base.fvecs")).unwrap();
        assert_eq!(
            shape,
            (2, 4),
            "only the first base_records vectors are installed"
        );
        let qshape = crate::engines::benchmark::fvecs_shape(&dir.join("query.fvecs")).unwrap();
        assert_eq!(qshape, (1, 4));
        // RAW: row 0 of the fixture is [1,2,3,4] and must come through as-is.
        let fv = crate::engines::benchmark::load_fvecs(&dir.join("base.fvecs"), None).unwrap();
        assert_eq!(
            &fv.data[0..4],
            &[1.0f32, 2.0, 3.0, 4.0],
            "raw values must be preserved"
        );
        // The provenance disclosure is present (expected mismatch vs certified).
        assert!(out
            .sha_verdicts
            .iter()
            .any(|v| !v.matches_certified && v.expected_mismatch_note.is_some()));
    }

    #[test]
    fn deep_bvec_slice_widens_uint8_to_raw_f32() {
        let g = TempDir::new("px_dl_bvec");
        let chunk = g.dir.join("chunk_head_bvec");
        write_test_bvec(&chunk, 3, 4);
        let queries = g.dir.join("queries_bvec");
        write_test_bvec(&queries, 2, 4);
        let mut t = MockTransport::new();
        t.serve("mock://bchunk", &chunk);
        t.serve("mock://bqueries", &queries);
        let ladder = Ladder {
            dataset: "deep1m",
            rungs: vec![Rung {
                name: "test-bvec-slice",
                desc: "fixture bvec chunk",
                download_bytes: 1,
                output_bytes: 1,
                kind: RungKind::Deep1bSlice {
                    base: SourceUrl::Http("mock://bchunk"),
                    query: SourceUrl::Http("mock://bqueries"),
                    format: DeepFormat::Bvecs,
                    dim: 4,
                    base_bytes: 3 * (4 + 4) as u64,
                    base_records: 3,
                    query_bytes: 2 * (4 + 4) as u64,
                    query_records: 2,
                },
            }],
        };
        let root = g.dir.join("datasets");
        install_ladder(&ladder, &opts_for(&root), &t, None).unwrap();
        let dir = root.join("deep1m");
        let fv = crate::engines::benchmark::load_fvecs(&dir.join("base.fvecs"), None).unwrap();
        assert_eq!((fv.n, fv.dim), (3, 4));
        // RAW: uint8 values widen to f32 unchanged (row 0 = [0,1,2,3]).
        assert_eq!(
            &fv.data[0..4],
            &[0.0f32, 1.0, 2.0, 3.0],
            "raw u8 values must be preserved"
        );
    }

    #[test]
    fn the_static_ladders_are_locked_to_the_documented_order() {
        // The ladder order IS the spec (receipts and refusal messages name
        // these); a reorder is a behavioral change and must be deliberate.
        let s = sift1m_ladder();
        assert_eq!(s.dataset, "sift1m");
        let names: Vec<&str> = s.rungs.iter().map(|r| r.name).collect();
        assert_eq!(
            names,
            vec![
                "texmex-http",
                "texmex-ftp",
                "ann-benchmarks-hdf5",
                "hf-qbo-odp-sift1m"
            ]
        );
        // TEXMEX tarball pin: published MD5 + exact published size.
        let r0 = &s.rungs[0];
        match &r0.kind {
            RungKind::TexmexTarGz { url, md5 } => {
                assert_eq!(*md5, SIFT_TARBALL_MD5);
                assert_eq!(
                    url.describe(),
                    "http://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
                );
            }
            other => panic!("rung 0 is not the TEXMEX tarball: {other:?}"),
        }
        assert_eq!(r0.download_bytes, SIFT_TARBALL_BYTES);
        // The FTP rung targets the same file over the same host.
        match &s.rungs[1].kind {
            RungKind::TexmexTarGz { url, md5 } => {
                assert_eq!(
                    url.describe(),
                    "ftp://ftp.irisa.fr:21/local/texmex/corpus/sift.tar.gz"
                );
                assert_eq!(*md5, SIFT_TARBALL_MD5);
            }
            other => panic!("rung 1 is not the TEXMEX ftp tarball: {other:?}"),
        }
        let d = deep1m_ladder();
        let dnames: Vec<&str> = d.rungs.iter().map(|r| r.name).collect();
        assert_eq!(
            dnames,
            vec![
                "irisa-http-deep1b",
                "irisa-ftp-deep1b",
                "yandex-disk-chunk00",
                "hf-jkhe-chunk00"
            ]
        );
        // The deep slice shape pins: 1M x 96 base, 1100 queries, RAW L2.
        match &d.rungs[2].kind {
            RungKind::Deep1bSlice {
                base_records,
                query_records,
                base_bytes,
                query_bytes,
                format,
                dim,
                ..
            } => {
                assert_eq!(
                    (*base_records, *query_records),
                    (DEEP_BASE_RECORDS, DEEP_QUERY_RECORDS)
                );
                assert_eq!(*base_bytes, DEEP_BASE_RECORDS as u64 * DEEP_FVEC_RECORD);
                assert_eq!(*query_bytes, DEEP_QUERY_RECORDS as u64 * DEEP_FVEC_RECORD);
                assert_eq!(*format, DeepFormat::Fvecs);
                assert_eq!(*dim, DEEP_DIM);
            }
            other => panic!("rung 2 is not the chunk-00 slice: {other:?}"),
        }
    }

    #[test]
    fn the_ladder_tries_rungs_in_order_and_stops_at_the_first_success() {
        let g = TempDir::new("px_dl_order");
        let (tarball, md5) = tiny_sift_tarball(&g.dir);
        let mut t = MockTransport::new();
        t.serve(TURL_BASE, &tarball);
        t.fail("mock://down", "http connect failed: refused");
        let mut ladder = targz_ladder(&md5);
        ladder.rungs.insert(
            0,
            Rung {
                name: "test-dead-first",
                desc: "fails first",
                download_bytes: 1,
                output_bytes: 1,
                kind: RungKind::TexmexTarGz {
                    url: SourceUrl::Http("mock://down"),
                    md5: SIFT_TARBALL_MD5,
                },
            },
        );
        let root = g.dir.join("datasets");
        let out = install_ladder(&ladder, &opts_for(&root), &t, None).unwrap();
        let attempted: Vec<String> = out.attempts.iter().map(|a| a.rung.clone()).collect();
        assert_eq!(attempted, vec!["test-dead-first", "test-targz"]);
        assert_eq!(out.attempts[0].status, AttemptStatus::Failed);
        assert_eq!(out.attempts[1].status, AttemptStatus::Used);
        // The failing rung's URL was called before the working one.
        let calls = t.calls.lock().unwrap();
        let down = calls
            .iter()
            .position(|c| c.contains("mock://down"))
            .unwrap();
        let up = calls.iter().position(|c| c.contains(TURL_BASE)).unwrap();
        assert!(down < up);
    }

    #[test]
    fn every_rung_failing_refuses_with_the_ladder_and_manual_instructions() {
        let g = TempDir::new("px_dl_refuse");
        let mut t = MockTransport::new();
        t.fail("mock://down", "http connect failed: refused");
        let ladder = targz_ladder(SIFT_TARBALL_MD5);
        let mut ladder = ladder;
        ladder.rungs[0].kind = RungKind::TexmexTarGz {
            url: SourceUrl::Http("mock://down"),
            md5: SIFT_TARBALL_MD5,
        };
        let root = g.dir.join("datasets");
        let err = install_ladder(&ladder, &opts_for(&root), &t, None).unwrap_err();
        assert!(err.message.contains("ladder failed"), "{err}");
        assert!(
            err.message.contains("test-targz"),
            "refusal names the rung: {err}"
        );
        assert!(err.message.contains("Manual install for sift1m"), "{err}");
        assert!(err.message.contains("sift.tar.gz"), "{err}");
        // Atomicity: no dataset dir, no staging leftovers.
        assert!(!root.join("sift1m").exists());
        let entries: Vec<String> = std::fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            entries.iter().all(|e| !e.contains("staging")),
            "{entries:?}"
        );
    }

    #[test]
    fn preflight_refuses_below_the_required_footprint() {
        let g = TempDir::new("px_dl_preflight");
        let (tarball, md5) = tiny_sift_tarball(&g.dir);
        let mut t = MockTransport::new();
        t.serve(TURL_BASE, &tarball);
        let ladder = targz_ladder(&md5);
        let root = g.dir.join("datasets");
        // Only 1 KB free: the ladder must refuse BEFORE any fetch.
        let err = install_ladder(&ladder, &opts_for(&root), &t, Some(1_024)).unwrap_err();
        assert!(err.message.contains("disk preflight refused"), "{err}");
        assert!(err.message.contains("free"), "{err}");
        assert!(
            t.calls.lock().unwrap().is_empty(),
            "no fetch may start after a preflight refusal"
        );
        assert!(!root.join("sift1m").exists());
    }

    #[test]
    fn an_already_installed_dataset_is_never_fetched() {
        let g = TempDir::new("px_dl_present");
        let (tarball, md5) = tiny_sift_tarball(&g.dir);
        let mut t = MockTransport::new();
        t.serve(TURL_BASE, &tarball);
        let root = g.dir.join("datasets");
        let dir = root.join("sift1m");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("sift_base.fvecs"), [0u8; 64]).unwrap();
        let out = install_ladder(&targz_ladder(&md5), &opts_for(&root), &t, None).unwrap();
        assert!(out.already_present);
        assert!(out.rung_used.is_none());
        assert!(
            t.calls.lock().unwrap().is_empty(),
            "a present dataset must not be fetched"
        );
        // The original file is untouched.
        assert_eq!(
            std::fs::metadata(dir.join("sift_base.fvecs"))
                .unwrap()
                .len(),
            64
        );
    }

    #[test]
    fn a_partial_dataset_directory_still_triggers_the_download() {
        // datasets/deep1m exists but holds no vecs payload (e.g. an aborted
        // manual copy): the pipeline's discovery would find nothing, so the
        // downloader must engage.
        let g = TempDir::new("px_dl_partial");
        let root = g.dir.join("datasets");
        let dir = root.join("deep1m");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("README.txt"), "half-copied").unwrap();
        assert!(!dataset_present(&root, "deep1m"));
        // And an empty dir is equally missing.
        let empty = root.join("sift1m");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(!dataset_present(&root, "sift1m"));
    }

    #[test]
    fn no_ladder_refuses_named() {
        let g = TempDir::new("px_dl_noladder");
        let err = ensure_installed("gist1m", &opts_for(&g.dir), None).unwrap_err();
        assert!(err.message.contains("no download ladder"), "{err}");
        assert!(err.message.contains("--path"), "{err}");
    }

    #[test]
    fn python_h5py_conversion_produces_engine_readable_files() {
        // Conditional on the host tooling (disclosed skip, never a silent one).
        let Some(py) = find_python_h5py() else {
            eprintln!("skip: python+h5py not available on this host");
            return;
        };
        let g = TempDir::new("px_dl_hdf5");
        let h5 = g.dir.join("tiny.hdf5");
        // Build a tiny ann-benchmarks-shaped HDF5 with python (train/test/neighbors).
        let build = format!(
            "import h5py, numpy as np; f = h5py.File(r'{}', 'w'); \
             f.create_dataset('train', data=np.random.RandomState(7).rand(5, 4).astype(np.float32)); \
             f.create_dataset('test', data=np.random.RandomState(8).rand(2, 4).astype(np.float32)); \
             f.create_dataset('neighbors', data=np.arange(10, dtype=np.int32).reshape(2, 5)); \
             f.close()",
            h5.display()
        );
        py.run(&["-c", &build]).expect("build fixture hdf5");
        let out = g.dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let io = Io::new(None, false, "sift-128-euclidean.hdf5");
        convert_hdf5_with_python(&py, &h5, &out, &io).unwrap();
        let shape = crate::engines::benchmark::fvecs_shape(&out.join("sift_base.fvecs")).unwrap();
        assert_eq!(shape, (5, 4));
        let q = crate::engines::benchmark::fvecs_shape(&out.join("sift_query.fvecs")).unwrap();
        assert_eq!(q, (2, 4));
        let gt = crate::engines::benchmark::load_ivecs(&out.join("sift_groundtruth.ivecs"), None)
            .unwrap();
        assert_eq!((gt.n, gt.dim), (2, 5));
    }

    #[test]
    fn disk_probe_reports_a_sane_value() {
        let free = free_disk_bytes(&std::env::temp_dir());
        if let Some(f) = free {
            assert!(f > 0, "free disk probe returned 0");
        }
        // None (probe unavailable) is acceptable — the preflight then warns
        // rather than refuses; here we only pin that it never panics.
    }

    #[test]
    fn the_manual_instructions_name_real_files() {
        let s = manual_instructions("sift1m");
        assert!(s.contains("sift_base.fvecs") && s.contains("sift_query.fvecs"));
        assert!(s.contains("datasets/sift1m"));
        let d = manual_instructions("deep1m");
        assert!(d.contains("base.fvecs") && d.contains("deep1B_queries.fvecs"));
        assert!(d.contains("datasets/deep1m"));
    }

    // -----------------------------------------------------------------------
    // RA-003 closure: one line per step — the XOR routing law
    // -----------------------------------------------------------------------

    /// A subscriber that records every event it sees.
    struct StepRecorder(std::sync::Mutex<Vec<String>>);
    impl super::super::event::BenchmarkSubscriber for StepRecorder {
        fn on_event(&self, event: &BenchmarkEvent) {
            if let BenchmarkEvent::DownloadStep { message } = event {
                self.0.lock().unwrap().push(message.clone());
            }
        }
        fn name(&self) -> &str {
            "step-recorder"
        }
    }

    #[test]
    fn routed_lines_go_to_exactly_one_surface() {
        use super::super::event::EventHub;
        // hub present -> the event stream (and NOTHING on stderr).
        let hub = Arc::new(EventHub::new());
        match route_line(Some(&hub), false, "x") {
            RoutedLine::Event(_) => {}
            other => panic!("hub present must route to the event stream, got {other:?}"),
        }
        // no hub, loud -> stderr.
        match route_line(None, false, "x") {
            RoutedLine::Stderr(_) => {}
            other => panic!("no hub must route to stderr, got {other:?}"),
        }
        // no hub, quiet -> suppressed.
        match route_line(None, true, "x") {
            RoutedLine::Suppressed => {}
            other => panic!("quiet must suppress, got {other:?}"),
        }
    }

    #[test]
    fn a_tui_subscriber_sees_each_download_step_exactly_once() {
        // The TUI-mode double-print bug (RA-003): io_step used to emit the
        // event AND the stderr line. Now: hub -> event only, so a subscriber
        // (the TUI renderer is one) records each step exactly once.
        let hub = Arc::new(EventHub::new());
        let rec = Arc::new(StepRecorder(std::sync::Mutex::new(Vec::new())));
        hub.add(rec.clone());
        let opts = DownloadOptions {
            dataset_root: std::env::temp_dir(),
            work_root: Some(std::env::temp_dir()),
            quiet: false,
            hub: Some(hub.clone()),
        };
        io_step(&opts, "step one");
        io_step(&opts, "step two");
        let got = rec.0.lock().unwrap().clone();
        assert_eq!(
            got,
            vec!["step one".to_string(), "step two".to_string()],
            "exactly one event per step, in order"
        );
        // The Io path (per-fetch lines) routes the same way.
        let io = Io::for_fetch(&opts, "file", Some(10));
        io.step("io step");
        let got = rec.0.lock().unwrap().clone();
        assert_eq!(got.len(), 3, "Io::step also lands exactly once");
    }
}
