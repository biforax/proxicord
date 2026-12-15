//! Proxicord namespace isolation demo — driven entirely through the BMP
//! uniform engine interface (`BmpEngine`).
//!
//! Shows three logical namespaces — personal / work / project — each a fully
//! isolated `ProxicordEngine::with_namespace` instance:
//!
//!   1. Writes through BMP:   OP_ADD  -> OP_MERGE -> OP_SEARCH   (work)
//!   2. Hard-purge through BMP: OP_DELETE -> OP_EXACT_SEARCH     (personal)
//!   3. Cross-namespace enforcement: a request scoped to the wrong
//!      namespace is rejected (`namespace mismatch`).
//!   4. Isolation proof: a query only ever matches the namespace it was
//!      added to (distance forensics: ~0 inside, >>1000 outside).
//!   5. Persistence: per-namespace storage paths
//!      (`<index_path>.<namespace>` + `<...>.tomb` sidecar), reload, and the
//!      isolation + deletions survive a fresh engine.
//!
//! Usage:
//!   cargo run --release --example namespace_demo
//!
//! Demo artifacts live under artifacts/namespace_demo/ and are removed at the
//! end (nothing else is touched).

use futures::executor::block_on;
use proxicord::api::ProxicordEngine;
use proxicord::engine_interface::{
    BmpEngine, EngineRequest, OP_ADD, OP_DELETE, OP_EXACT_SEARCH, OP_MERGE, OP_SEARCH,
};
use proxicord::engines::config::L2Config;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const DIM: usize = 32;
const N: usize = 2000;
/// Per-namespace cluster base so distances are semantically distinct.
const BASE: [(&str, f32, u64); 3] = [
    ("personal", 1.0, 11),
    ("work", 10.0, 22),
    ("project", 20.0, 33),
];
const DEMO_DIR: &str = "artifacts/namespace_demo";

// ---------------------------------------------------------------------------

/// Small/fast config (same shape as the interface tests), with the demo
/// storage base path so per-namespace files land in their own directory.
fn ns_config() -> L2Config {
    let mut c = L2Config::default();
    c.index.nlist = 128;
    c.index.train_sample = 2000;
    c.index.kmeans_iters = 6;
    c.index.pq_iters = 6;
    c.storage.index_path = format!("{DEMO_DIR}/demo.index");
    c
}

/// `n` dim-dimensional vectors clustered near `base` (deterministic).
fn synthetic(n: usize, base: f32, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = vec![0.0f32; n * DIM];
    for i in 0..n {
        for d in 0..DIM {
            out[i * DIM + d] = base + rng.gen::<f32>() * 0.5;
        }
    }
    out
}

fn qstr(v: &[f32]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn call(
    engine: &ProxicordEngine,
    req: EngineRequest,
) -> proxicord::engine_interface::EngineResponse {
    block_on(engine.execute(&req))
}

/// First hit of a search payload ("id:distance id:distance ...").
fn first_hit(payload: &str) -> Option<(u32, f32)> {
    payload.split(' ').find_map(|tok| {
        let (id, d) = tok.split_once(':')?;
        Some((id.parse().ok()?, d.parse().ok()?))
    })
}

/// k nearest distances of a query vector on an engine, through BMP search.
fn top_distances(engine: &ProxicordEngine, q: &[f32], k: usize) -> Vec<f32> {
    let mut req = EngineRequest::with_payload(OP_SEARCH, qstr(q));
    req.params.insert("k".to_string(), k.to_string());
    let resp = call(engine, req);
    assert!(resp.success, "search failed: {}", resp.message);
    resp.payload
        .split(' ')
        .filter_map(|tok| tok.split_once(':').and_then(|(_, d)| d.parse().ok()))
        .collect()
}

// ---------------------------------------------------------------------------

fn main() {
    println!("=== Proxicord namespace isolation demo (BMP interface) ===");
    println!("namespaces: personal (base 1.0) | work (base 10.0) | project (base 20.0)");
    println!("index: {N} x {DIM} per namespace, storage base {DEMO_DIR}/demo.index");

    // ---- 0. Three isolated engines + interface identity ------------------
    let engines: Vec<(String, ProxicordEngine)> = BASE
        .iter()
        .map(|(ns, base, seed)| {
            let mut e = ProxicordEngine::with_namespace(ns_config(), *ns);
            e.build(synthetic(N, *base, *seed), DIM).expect("build");
            (ns.to_string(), e)
        })
        .collect();

    println!("\n[1] engines built (each a fully isolated instance)");
    for (ns, e) in &engines {
        let id = block_on(e.initialize()).expect("initialize");
        println!(
            "    {ns:<8} -> name={} version={} ns={} initialized={id}",
            block_on(e.name_async()),
            e.version(),
            e.namespace()
        );
    }

    // ---- 1. BMP write into 'work': ADD -> MERGE -> SEARCH ----------------
    let work_idx = engines.iter().position(|(ns, _)| ns == "work").unwrap();
    let (_, work) = &engines[work_idx];
    let add: Vec<f32> = synthetic(10, 10.0, 77);
    let mut add_req = EngineRequest::with_payload(OP_ADD, qstr(&add));
    add_req.params.insert("dim".to_string(), DIM.to_string());
    add_req.namespace_id = "work".to_string();
    let add_resp = call(work, add_req);
    assert!(add_resp.success, "OP_ADD failed: {}", add_resp.message);
    let merge_resp = call(work, EngineRequest::simple(OP_MERGE, "", ""));
    assert!(
        merge_resp.success,
        "OP_MERGE failed: {}",
        merge_resp.message
    );

    let new_q = add[DIM * 9..DIM * 10].to_vec(); // last added vector
    let search_resp = call(work, EngineRequest::with_payload(OP_SEARCH, qstr(&new_q)));
    let (hit_id, hit_d) = first_hit(&search_resp.payload).expect("no hits");
    println!("\n[2] BMP write into 'work' (OP_ADD 10 vectors -> OP_MERGE)");
    println!(
        "    add: {} | merge: {}",
        add_resp.message, merge_resp.message
    );
    println!(
        "    search of an added vector -> top hit id={hit_id} distance={hit_d:.4} (visible after merge: {})",
        hit_d < 1.0
    );
    assert!(hit_d < 1.0, "added vector not visible in its own namespace");

    // ---- 2. BMP hard-purge in 'personal': DELETE -> EXACT_SEARCH ---------
    let personal_idx = engines.iter().position(|(ns, _)| ns == "personal").unwrap();
    let (_, personal) = &engines[personal_idx];
    let victim: Vec<f32> = engines[personal_idx].1.row_f32(42).expect("row 42");
    let del_resp = call(personal, EngineRequest::with_payload(OP_DELETE, "42"));
    assert!(del_resp.success, "OP_DELETE failed: {}", del_resp.message);
    let exact_resp = call(
        personal,
        EngineRequest::with_payload(OP_EXACT_SEARCH, qstr(&victim)),
    );
    let purged = !exact_resp
        .payload
        .split(' ')
        .any(|tok| tok.starts_with("42:"));
    println!("\n[3] BMP hard-purge in 'personal' (OP_DELETE id 42)");
    println!(
        "    delete: {} | exact search still returns k live hits: purged={purged}",
        del_resp.message
    );
    assert!(purged, "purged id 42 resurfaced in exact search");

    // ---- 3. Cross-namespace enforcement -----------------------------------
    let wq: Vec<f32> = work.row_f32(0).expect("work row 0");
    let mut wrong = EngineRequest::with_payload(OP_SEARCH, qstr(&wq));
    wrong.namespace_id = "personal".to_string();
    let wrong_resp = call(work, wrong);
    let mut right = EngineRequest::with_payload(OP_SEARCH, qstr(&wq));
    right.namespace_id = "work".to_string();
    let right_resp = call(work, right);
    println!("\n[4] cross-namespace enforcement (BMP namespace_id)");
    println!(
        "    work engine + namespace_id=personal -> success={} ({})",
        wrong_resp.success, wrong_resp.message
    );
    println!(
        "    work engine + namespace_id=work     -> success={}",
        right_resp.success
    );
    assert!(!wrong_resp.success && wrong_resp.message.contains("namespace mismatch"));
    assert!(right_resp.success);

    // ---- 4. Isolation proof (distance forensics) ---------------------------
    println!("\n[5] isolation proof — a query only matches the namespace it lives in");
    println!(
        "    {:<12} {:>14} {:>14} {:>14}",
        "query", "personal", "work", "project"
    );
    let mut all_ok = true;
    for (ns, e) in &engines {
        let q = e.row_f32(3).expect("row 3");
        let mut row = format!("    {ns:<12}");
        for (other_ns, other) in &engines {
            let d = top_distances(other, &q, 1)[0];
            let inside = ns == other_ns;
            let ok = if inside { d < 1.0 } else { d > 1000.0 };
            all_ok &= ok;
            row.push_str(&format!(" {d:>12.1} {}", if ok { "ok" } else { "FAIL" }));
            let _ = other_ns;
        }
        println!("{row}");
    }
    println!("    (inside ~0, outside >>1000 — no cross-namespace leakage)");
    assert!(all_ok, "isolation proof failed");

    // ---- 5. Persistence: per-namespace paths + reload ----------------------
    println!("\n[6] persistence — per-namespace storage paths");
    for (_, e) in &engines {
        e.save_index(None).expect("save");
    }
    let mut files: Vec<String> = std::fs::read_dir(DEMO_DIR)
        .expect("demo dir")
        .filter_map(|f| f.ok().map(|f| f.file_name().to_string_lossy().to_string()))
        .collect();
    files.sort();
    for f in &files {
        let size = std::fs::metadata(format!("{DEMO_DIR}/{f}"))
            .map(|m| m.len())
            .unwrap_or(0);
        println!("    {f} ({size} B)");
    }

    // Reload into three FRESH engines and re-verify isolation + deletions.
    let reloaded: Vec<ProxicordEngine> = BASE
        .iter()
        .map(|(ns, _, _)| {
            let mut e = ProxicordEngine::with_namespace(ns_config(), *ns);
            e.load_index(None).expect("load");
            e
        })
        .collect();

    let rw = reloaded.iter().find(|e| e.namespace() == "work").unwrap();
    let rp = reloaded
        .iter()
        .find(|e| e.namespace() == "personal")
        .unwrap();
    let v = block_on(rw.validate(&EngineRequest::simple(0, "", "")));
    println!("    reloaded work validate     -> {}", v.payload);
    let rw_search = call(rw, EngineRequest::with_payload(OP_SEARCH, qstr(&new_q)));
    let merged_survived = first_hit(&rw_search.payload)
        .map(|(_, d)| d < 1.0)
        .unwrap_or(false);
    let rp_exact = call(
        rp,
        EngineRequest::with_payload(OP_EXACT_SEARCH, qstr(&victim)),
    );
    let delete_survived = !rp_exact
        .payload
        .split(' ')
        .any(|tok| tok.starts_with("42:"));
    let rw_iso = top_distances(rw, &personal.row_f32(3).unwrap(), 1)[0] > 1000.0;
    println!("    merged work vector still found after reload: {merged_survived}");
    println!("    personal hard-purge still honored after reload: {delete_survived}");
    println!("    personal query still absent from work after reload: {rw_iso}");
    assert!(merged_survived && delete_survived && rw_iso);

    // ---- 6. Cleanup --------------------------------------------------------
    for f in files {
        let _ = std::fs::remove_file(format!("{DEMO_DIR}/{f}"));
    }
    println!("\n[7] demo artifacts removed ({DEMO_DIR}/ cleaned)");
    println!("\n=== namespace isolation verified end-to-end through the BMP interface ===");
}

// Small helper so we can print the interface name without shadowing the
// trait method name (avoids `BmpEngine::name` needing a fully-qualified call).
trait NameHelper {
    fn name_async(&self) -> futures::future::Ready<String>;
}
impl NameHelper for ProxicordEngine {
    fn name_async(&self) -> futures::future::Ready<String> {
        use proxicord::engine_interface::BmpEngine;
        futures::future::ready(BmpEngine::name(self))
    }
}
