//! Stage 05 — Adaptive benchmark planning.
//!
//! Analyzes (N, D, element type, available RAM, CPU/topology, the selected
//! backend, the supported parameter surface, and the existing calibration
//! data) and chooses the operating point from the ENGINE'S OWN machinery —
//! the pipeline keeps no second table:
//!
//! - `calibrated_defaults(name)` for the 7 certified boards (measured rows,
//!   verbatim — the certified boards keep their certified points).
//! - `auto_scale_params(n, d, ram)` for everything else (pure closed-form,
//!   unit-tested in the engine, always buildable for any (N, D)).
//!
//! The three configurations are distinct and all recorded (never secretly
//! changed):
//!
//! 1. `recommended` — what the planner proposes for this dataset.
//! 2. `executed` — what this run actually uses: `recommended` plus any
//!    explicit env overrides (L2_BALANCED_NPROBE / L2_BALANCED_RERANK /
//!    L2_SUBDIM / L2_SPILL / L2_RESIDUAL), each named in `override_note`.
//! 3. `official` — the certified board's point used in official comparisons
//!    (Some only for certified datasets; identical to `recommended` unless
//!    overridden).
//!
//! A run that cannot fit (raw corpus + estimated resident > available RAM)
//! is REFUSED here with `InsufficientMemory` — an honest preflight refusal,
//! not a mid-build allocation crash. Softer warnings (over the 0.5×-raw
//! budget) ride through as run warnings.

use super::{ErrorKind, Inspection, PipelineCtx, PipelineError, PipelineStage, Plan, Prepared};
use crate::engines::benchmark::{
    apply_calibrated_defaults, auto_scale_params, calibrated_defaults, resident_budget_mb,
    ResolvedPoint,
};
use crate::engines::config::L2Config;

pub fn run(ctx: &PipelineCtx, insp: &Inspection, prep: &Prepared) -> Result<Plan, PipelineError> {
    let stage = PipelineStage::Planning;
    if ctx.cancelled() {
        return Err(PipelineError::new(stage, ErrorKind::Cancelled, "cancelled"));
    }

    let n = insp.base_n.unwrap_or(0) as usize;
    let d = insp.dim.unwrap_or(0);
    if n == 0 || d == 0 {
        return Err(PipelineError::new(
            stage,
            ErrorKind::MalformedFile,
            format!("plan needs a shape; inspection produced n={n} d={d}"),
        ));
    }

    let available_ram_mb = crate::utils::simd::available_ram_mb();
    if available_ram_mb <= 0.0 {
        return Err(PipelineError::new(
            stage,
            ErrorKind::Internal,
            "available_ram_mb probe returned 0 on a supported platform",
        ));
    }
    let machine = crate::utils::fingerprint::machine_state_json();

    // -- The recommended point (the engine's own resolution ladder) ----------
    let recommended = crate::engines::benchmark::resolve_operating_point(
        &ctx.cfg.dataset,
        n,
        d,
        available_ram_mb,
    );

    // -- Memory preflight -----------------------------------------------------
    // The scaler's estimate is a labeled estimate; the corpus bytes are real.
    let auto = auto_scale_params(n, d, available_ram_mb);
    let est_resident = if calibrated_defaults(&ctx.cfg.dataset).is_some() {
        // Certified board: the budget target is the honest planning number
        // (the measured resident lives in the artifacts; the budget is what
        // the engine commits to).
        resident_budget_mb(n, d)
    } else {
        auto.estimated_resident_mb
    };
    memory_preflight(auto.raw_f32_mb, est_resident, available_ram_mb)
        .map_err(|msg| PipelineError::new(stage, ErrorKind::InsufficientMemory, msg))?;
    if let Some(w) = auto.ram_warning(available_ram_mb) {
        ctx.warn(w);
    }

    // -- The executed config (recommended + explicit overrides) ---------------
    let mut cfg = L2Config::default();
    apply_calibrated_defaults(&mut cfg, &ctx.cfg.dataset);
    // Auto-scaled geometry for unknown datasets (certified rows keep 2048).
    if calibrated_defaults(&ctx.cfg.dataset).is_none() {
        cfg.index.nlist = auto.nlist;
        cfg.quant.subdim = auto.subdim;
        cfg.paths.balanced_nprobe = auto.nprobe;
        cfg.paths.balanced_rerank = auto.rerank;
    }
    let mut executed = recommended;
    let mut overrides: Vec<String> = Vec::new();
    if let Some(v) = env_usize("L2_BALANCED_NPROBE") {
        // Boundary decision (campaign finding F-PX-7, 2026-11-18): an
        // override ABOVE nlist (e.g. L2_BALANCED_NPROBE=999999 on a 64-list
        // index) is applied VERBATIM to the executed point and the manifest
        // override_note — it is never silently rewritten here. The
        // scan-time clamp (`budget.nprobe.min(index.nlist)` in
        // `L2Config::path_budget` / the probe-order selection) absorbs the
        // impossible value, so the answers stay exact while the plan records
        // what the caller asked for. Pinned by stress_suite's
        // `env_nprobe_over_nlist_is_disclosed_and_safe`; the env-override
        // ladder tests rely on the verbatim application.
        cfg.paths.balanced_nprobe = v;
        executed.balanced_nprobe = v;
        overrides.push(format!("L2_BALANCED_NPROBE={v}"));
    }
    if let Some(v) = env_usize("L2_BALANCED_RERANK") {
        cfg.paths.balanced_rerank = v;
        executed.balanced_rerank = v;
        overrides.push(format!("L2_BALANCED_RERANK={v}"));
    }
    if let Some(v) = env_usize("L2_SUBDIM") {
        cfg.quant.subdim = v;
        executed.subdim = v;
        overrides.push(format!("L2_SUBDIM={v}"));
    }
    if let Some(v) = env_usize("L2_SPILL") {
        cfg.index.spill = v;
        executed.spill = v;
        overrides.push(format!("L2_SPILL={v}"));
    }
    if let Ok(v) = std::env::var("L2_RESIDUAL") {
        let on = v.trim() == "1";
        cfg.quant.pq_residual = on;
        executed.residual = on;
        overrides.push(format!("L2_RESIDUAL={v}"));
    }
    // OPQ training rounds (owner's "train opq even more" lever): the engine
    // default is 0 — the parametric covariance start alone. Each round is a
    // full quantize->align pass over the rotation sample; the cost scales
    // linearly and lands in the build time (disclosed per run).
    if let Some(v) = env_usize("L2_OPQ_ITERS") {
        cfg.opq.iterations = v;
        overrides.push(format!("L2_OPQ_ITERS={v}"));
    }
    // MAX_M guard: the PQ plane scan caps subquantizer count at 64. An
    // override that breaks the geometry is a named refusal, not a panic.
    if let Some(msg) = geometry_check(d, cfg.quant.subdim) {
        return Err(PipelineError::new(stage, ErrorKind::Internal, msg));
    }

    // -- Workers ---------------------------------------------------------------
    let workers = ctx.cfg.workers.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    });

    // -- Backend (the runtime's own planner; diagnostics only) -----------------
    let rt = crate::runtime::Runtime::auto(&cfg);
    let backend = rt.plan.backend.as_str().to_string();
    let backend_reason = rt.plan.reason.as_str().to_string();

    // -- The official-comparison point (certified boards only) ------------------
    let official = calibrated_defaults(&ctx.cfg.dataset).map(|cal| ResolvedPoint {
        balanced_nprobe: cal.balanced_nprobe,
        balanced_rerank: cal.balanced_rerank,
        subdim: cal.subdim,
        spill: cal.spill,
        residual: cal.residual,
        nlist: 2048,
        f16_prewarm: true,
        raw_f32_mb: auto.raw_f32_mb,
        resident_budget_mb: resident_budget_mb(n, d),
        source: crate::engines::benchmark::PointSource::Certified,
    });

    let src_label = match executed.source {
        crate::engines::benchmark::PointSource::Certified => "certified",
        crate::engines::benchmark::PointSource::AutoScaled => "auto-scaled",
    };
    crate::events::emit(crate::events::Event::Decision {
        subject: "operating point".into(),
        selected: format!(
            "np{}/rr{}/subdim{}/spill{}/residual={} [{}]",
            executed.balanced_nprobe,
            executed.balanced_rerank,
            executed.subdim,
            executed.spill,
            executed.residual,
            src_label
        ),
        reason: Some(format!(
            "nlist {} · workers {workers} · backend {backend} · RAM {available_ram_mb:.0} MB",
            executed.nlist
        )),
    });

    let _ = prep;
    Ok(Plan {
        recommended,
        executed,
        official,
        config: cfg,
        workers,
        available_ram_mb,
        backend,
        backend_reason,
        machine,
        override_note: if overrides.is_empty() {
            None
        } else {
            Some(overrides.join(", "))
        },
        build_mode: src_label_static(src_label),
    })
}

fn src_label_static(s: &str) -> &'static str {
    match s {
        "certified" => "certified",
        _ => "auto-scaled",
    }
}

/// The pure PQ-geometry check (audit/test surface): returns Some(reason)
/// when (D, subdim) cannot build (m = D/subdim must divide D, m <= MAX_M).
pub fn geometry_check(d: usize, subdim: usize) -> Option<String> {
    let m = if subdim > 0 { d / subdim } else { 0 };
    if m == 0 || m > crate::engines::quantization::MAX_M || d % subdim != 0 {
        Some(format!(
            "PQ geometry invalid: D={d}, subdim={subdim} gives m={m} (MAX_M={}, must divide D)",
            crate::engines::quantization::MAX_M
        ))
    } else {
        None
    }
}

/// The pure memory-preflight rule: the run is refused when the raw corpus
/// plus the estimated resident index cannot fit in the available RAM — an
/// honest refusal BEFORE the build, not a mid-build allocation crash. Pure
/// so the refusal rule is unit-testable without a 20 GB fixture.
pub fn memory_preflight(
    raw_corpus_mb: f64,
    estimated_resident_mb: f64,
    available_ram_mb: f64,
) -> Result<(), String> {
    let needed = raw_corpus_mb + estimated_resident_mb;
    if needed > available_ram_mb {
        return Err(format!(
            "preflight: corpus {raw_corpus_mb:.0} MB + estimated resident \
             {estimated_resident_mb:.0} MB exceeds available RAM {available_ram_mb:.0} MB \
             — refusing rather than failing mid-build"
        ));
    }
    Ok(())
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{make_ctx, temp_env_lock, TempDir};
    use super::*;
    use crate::pipeline::benchmark::PipelineConfig;

    fn shape_upstream(
        g: &TempDir,
        dataset: &str,
        n: usize,
        d: usize,
    ) -> (PipelineCtx, Inspection, Prepared) {
        let ds = g.dir.join(dataset);
        std::fs::create_dir_all(&ds).unwrap();
        let mut buf = Vec::new();
        for _ in 0..n {
            buf.extend_from_slice(&(d as i32).to_le_bytes());
            for j in 0..d {
                buf.extend_from_slice(&((j % 97) as f32 * 0.5).to_le_bytes());
            }
        }
        std::fs::write(ds.join("base.fvecs"), &buf).unwrap();
        let mut q = Vec::new();
        for _ in 0..8 {
            q.extend_from_slice(&(d as i32).to_le_bytes());
            for j in 0..d {
                q.extend_from_slice(&((j % 89) as f32 * 0.25).to_le_bytes());
            }
        }
        std::fs::write(ds.join("query.fvecs"), &q).unwrap();
        let cfg = PipelineConfig {
            dataset: dataset.into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = super::super::stage01_discovery::run(&ctx).unwrap();
        let insp = super::super::stage02_inspection::run(&ctx, &disc).unwrap();
        let val = super::super::stage03_validation::run(&ctx, &disc, &insp).unwrap();
        let prep = super::super::stage04_preparation::run(&ctx, &disc, &insp, &val).unwrap();
        (ctx, insp, prep)
    }

    #[test]
    fn certified_dataset_gets_the_certified_point() {
        let _env = temp_env_lock();
        let g = TempDir::new("px_stage05_cert");
        let (ctx, insp, prep) = shape_upstream(&g, "sift1m", 1000, 128);
        let plan = run(&ctx, &insp, &prep).unwrap();
        assert_eq!(
            plan.recommended.source,
            crate::engines::benchmark::PointSource::Certified
        );
        assert_eq!(plan.executed.balanced_nprobe, 96);
        assert_eq!(plan.executed.balanced_rerank, 2000);
        assert_eq!(plan.executed.spill, 2);
        assert_eq!(plan.executed.nlist, 2048);
        assert!(plan.official.is_some());
        assert_eq!(plan.official.unwrap(), plan.recommended);
        assert_eq!(plan.config.index.spill, 2);
    }

    #[test]
    fn unknown_dataset_gets_the_auto_scaled_point() {
        let _env = temp_env_lock();
        let g = TempDir::new("px_stage05_auto");
        // 50k x 384 -> m48/s8 per the subdivisibility matrix.
        let (ctx, insp, prep) = shape_upstream(&g, "myset384", 50_000, 384);
        let plan = run(&ctx, &insp, &prep).unwrap();
        assert_eq!(
            plan.recommended.source,
            crate::engines::benchmark::PointSource::AutoScaled
        );
        assert_eq!(plan.executed.subdim, 8);
        assert_eq!(plan.executed.nlist, 447); // round(2*sqrt(50000))
        assert!(
            plan.official.is_none(),
            "no official point for an unknown dataset"
        );
    }

    #[test]
    fn env_override_wins_and_is_named() {
        let _env = temp_env_lock();
        let g = TempDir::new("px_stage05_env");
        let (ctx, insp, prep) = shape_upstream(&g, "sift1m", 1000, 128);
        std::env::set_var("L2_BALANCED_NPROBE", "32");
        let plan = run(&ctx, &insp, &prep);
        std::env::remove_var("L2_BALANCED_NPROBE");
        let plan = plan.unwrap();
        assert_eq!(plan.executed.balanced_nprobe, 32);
        assert_eq!(
            plan.recommended.balanced_nprobe, 96,
            "recommended unchanged"
        );
        assert!(plan
            .override_note
            .as_deref()
            .unwrap()
            .contains("L2_BALANCED_NPROBE=32"));
    }

    #[test]
    fn impossible_subdim_override_is_a_named_refusal() {
        let _env = temp_env_lock();
        let g = TempDir::new("px_stage05_baddim");
        let (ctx, insp, prep) = shape_upstream(&g, "sift1m", 1000, 128);
        std::env::set_var("L2_SUBDIM", "7"); // 128 % 7 != 0
        let res = run(&ctx, &insp, &prep);
        std::env::remove_var("L2_SUBDIM");
        let err = res.unwrap_err();
        assert!(err.message.contains("PQ geometry invalid"), "{err}");
    }
}
