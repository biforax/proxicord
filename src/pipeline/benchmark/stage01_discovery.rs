//! Stage 01 — Dataset discovery.
//!
//! Locate the dataset directory (a registered name under the canonical tree,
//! or a directly supplied folder / .fvecs file path) and take a BOUNDED
//! single-level inventory of it (no recursive scanning — a dataset directory
//! is one directory; nested trees are someone else's problem and would be an
//! unbounded walk). Discovery only NAMES candidates; roles are decided by
//! stage 02 from record content, never from extensions.

use super::{
    Discovery, ErrorKind, FileCandidate, PipelineCtx, PipelineError, PipelineStage,
};

pub fn run(ctx: &PipelineCtx) -> Result<Discovery, PipelineError> {
    let stage = PipelineStage::Discovery;
    let dataset = ctx.cfg.dataset.clone();

    // Input can be (a) a registered dataset name under `dataset_root`, (b) a
    // direct folder path, or (c) a direct .fvecs file whose parent folder
    // holds its companions. The engine resolver handles the dbpedia-openai
    // -> dbpedia-openai-100k alias and the canonical trees. Read-only.
    let raw = std::path::Path::new(&dataset);
    let dir = if raw.is_dir() {
        raw.to_path_buf()
    } else if raw.is_file() {
        raw.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| std::path::PathBuf::from("."))
    } else {
        crate::engines::benchmark::resolve_dataset_dir(
            &ctx.cfg.dataset_root.to_string_lossy(),
            &dataset,
        )
    };
    if !dir.is_dir() {
        return Err(PipelineError::new(
            stage,
            ErrorKind::DatasetMissing,
            format!(
                "dataset '{dataset}' not found: no directory at {} (pass a folder path or 
                 one .fvecs file inside it)",
                dir.display()
            ),
        ));
    }

    // Bounded single-level inventory: exactly one read_dir of this directory.
    // Every entry becomes a candidate; stage 02 decides what each one is.
    let mut files: Vec<FileCandidate> = Vec::new();
    let entries = std::fs::read_dir(&dir).map_err(|e| {
        PipelineError::new(
            stage,
            ErrorKind::Io,
            format!("read_dir {}: {e}", dir.display()),
        )
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| {
            PipelineError::new(
                stage,
                ErrorKind::Io,
                format!("read_dir entry in {}: {e}", dir.display()),
            )
        })?;
        let path = entry.path();
        // Only files: subdirectories are listed as entries but marked by name
        // and skipped for role probing (no recursion, no descent).
        let meta = entry.metadata().map_err(|e| {
            PipelineError::new(
                stage,
                ErrorKind::Io,
                format!("metadata {}: {e}", path.display()),
            )
        })?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if meta.is_file() {
            files.push(FileCandidate {
                path,
                name,
                size_bytes: meta.len(),
                ext,
            });
        } else {
            files.push(FileCandidate {
                path,
                name: format!("{name}/"),
                size_bytes: 0,
                ext: String::new(),
            });
        }
    }

    if files.is_empty() {
        return Err(PipelineError::new(
            stage,
            ErrorKind::DatasetMissing,
            format!(
                "dataset '{dataset}' directory {} is empty — nothing to inspect",
                dir.display()
            ),
        ));
    }

    files.sort_by(|a, b| a.name.cmp(&b.name));
    let total_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
    ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
        name: "discovered_files".into(),
        value: files.len() as f64,
        unit: crate::events::Unit::Count,
        kind: crate::events::MetricKind::Measured,
    });
    ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
        name: "discovered_bytes".into(),
        value: total_bytes as f64,
        unit: crate::events::Unit::Bytes,
        kind: crate::events::MetricKind::Measured,
    });

    Ok(Discovery {
        dataset,
        dir,
        files,
    })
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{make_ctx, TempDir};
    use super::*;
    use crate::pipeline::benchmark::PipelineConfig;

    #[test]
    fn discovers_files_in_a_dataset_dir() {
        let g = TempDir::new("px_stage01_root");
        let ds = g.dir.join("myset");
        std::fs::create_dir_all(&ds).unwrap();
        std::fs::write(ds.join("base.fvecs"), vec![0u8; 64]).unwrap();
        std::fs::write(ds.join("meta.json"), b"{}").unwrap();

        let cfg = PipelineConfig {
            dataset: "myset".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = run(&ctx).unwrap();
        assert_eq!(disc.files.len(), 2);
        assert_eq!(disc.files[0].name, "base.fvecs");
        assert_eq!(disc.files[1].name, "meta.json");
    }

    #[test]
    fn missing_dataset_is_a_named_error() {
        let g = TempDir::new("px_stage01_missing");
        let cfg = PipelineConfig {
            dataset: "nope".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let err = run(&ctx).unwrap_err();
        assert_eq!(err.kind, ErrorKind::DatasetMissing);
        assert!(err.message.contains("not found"));
    }

    #[test]
    fn accepts_a_direct_folder_path() {
        let g = TempDir::new("px_stage01_direct");
        let ds = g.dir.join("standalone");
        std::fs::create_dir_all(&ds).unwrap();
        std::fs::write(ds.join("corpus.fvecs"), vec![0u8; 64]).unwrap();
        let cfg = PipelineConfig {
            dataset: ds.display().to_string(),
            dataset_root: g.dir.join("unused"),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = run(&ctx).unwrap();
        assert_eq!(disc.dir, ds);
        assert!(disc.files.iter().any(|f| f.name == "corpus.fvecs"));
    }

    #[test]
    fn accepts_a_direct_fvecs_file_path() {
        let g = TempDir::new("px_stage01_file");
        let ds = g.dir.join("standalone");
        std::fs::create_dir_all(&ds).unwrap();
        let f = ds.join("vectors.fvecs");
        std::fs::write(&f, vec![0u8; 64]).unwrap();
        let cfg = PipelineConfig {
            dataset: f.display().to_string(),
            dataset_root: g.dir.join("unused"),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = run(&ctx).unwrap();
        assert_eq!(disc.dir, ds);
        assert!(disc.files.iter().any(|x| x.name == "vectors.fvecs"));
    }

    #[test]
    fn empty_dataset_dir_is_a_named_error() {
        let g = TempDir::new("px_stage01_empty");
        std::fs::create_dir_all(g.dir.join("emptyset")).unwrap();
        let cfg = PipelineConfig {
            dataset: "emptyset".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let err = run(&ctx).unwrap_err();
        assert_eq!(err.kind, ErrorKind::DatasetMissing);
        assert!(err.message.contains("empty"));
    }
}
