//! Query embedding for `--search` (the CLI's semantic-search surface).
//!
//! DISCLOSED DEPENDENCY: text queries require an embedding provider because
//! the flagship corpus (dbpedia-openai) lives in the OpenAI text-embedding
//! 1536-d space — a text query must be embedded by the SAME model family or
//! the distances are meaningless. The corpus's own model class is the
//! default (`text-embedding-3-small`, 1536-d); `L2_EMBED_MODEL` overrides it.
//! No key configured is an HONEST error — the CLI never silently degrades,
//! never invents an embedding, and never calls a remote API without the
//! operator's key.
//!
//! Transport: reqwest blocking + rustls (already in the dependency tree via
//! failsafe_engine — the edge adds no new crate). The pre-embedded path
//! (`--search-vector`) needs no provider and no network.

use crate::engines::config::L2Config;

pub const DEFAULT_MODEL: &str = "text-embedding-3-small";
pub const DEFAULT_ENDPOINT: &str = "https://api.openai.com/v1/embeddings";

/// The embedding model the dataset's index was built against (disclosed in
/// the dataset's conversion receipt and docs/hybrid_test_lane.md).
pub fn dataset_model() -> &'static str {
    "text-embedding-3-small (1536-d, the dbpedia-openai corpus's embedding family)"
}

/// Embed one text query through the configured provider.
pub fn embed_query(text: &str) -> Result<Vec<f32>, String> {
    let key = std::env::var("OPENAI_API_KEY").map_err(|_| {
        format!(
            "--search text queries require OPENAI_API_KEY: the dbpedia-openai corpus \
             lives in the {} space and the query MUST be embedded by the same model \
             family or the distances are meaningless. Set OPENAI_API_KEY, or use \
             --search-vector with a pre-computed {}-d embedding (no network, no key).",
            dataset_model(),
            expected_dim(&L2Config::default())
        )
    })?;
    if key.trim().is_empty() {
        return Err("OPENAI_API_KEY is set but empty".into());
    }
    let model = std::env::var("L2_EMBED_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string());
    let endpoint =
        std::env::var("L2_EMBED_ENDPOINT").unwrap_or_else(|_| DEFAULT_ENDPOINT.to_string());

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| format!("http client: {e}"))?;
    let resp = client
        .post(&endpoint)
        .bearer_auth(key.trim())
        .json(&serde_json::json!({ "model": model, "input": text }))
        .send()
        .map_err(|e| format!("embedding request failed: {e} (endpoint {endpoint})"))?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().unwrap_or_default();
        let body = if body.len() > 400 {
            body[..400].to_string()
        } else {
            body
        };
        return Err(format!("embedding provider returned {status}: {body}"));
    }
    let v: serde_json::Value = resp
        .json()
        .map_err(|e| format!("embedding response: {e}"))?;
    let arr = v
        .get("data")
        .and_then(|d| d.get(0))
        .and_then(|d| d.get("embedding"))
        .and_then(|e| e.as_array())
        .ok_or("embedding response has no data[0].embedding")?;
    let vec: Vec<f32> = arr
        .iter()
        .map(|x| x.as_f64().map(|f| f as f32))
        .collect::<Option<Vec<_>>>()
        .ok_or("embedding vector contains non-numeric values")?;
    if vec.is_empty() {
        return Err("embedding provider returned an empty vector".into());
    }
    Ok(vec)
}

/// Parse a pre-computed vector from `--search-vector "0.1,0.2,..."`.
/// Bounds-checked: numbers only, non-empty, no NaN/Inf.
pub fn parse_search_vector(s: &str) -> Result<Vec<f32>, String> {
    let parts: Vec<&str> = s.split(',').map(|p| p.trim()).collect();
    if parts.is_empty() || (parts.len() == 1 && parts[0].is_empty()) {
        return Err("--search-vector needs comma-separated numbers (e.g. \"0.1,0.2,...\")".into());
    }
    let mut out = Vec::with_capacity(parts.len());
    for (i, p) in parts.iter().enumerate() {
        let v: f32 = p
            .parse()
            .map_err(|_| format!("--search-vector: element {i} ('{p}') is not a number"))?;
        if !v.is_finite() {
            return Err(format!("--search-vector: element {i} is not finite"));
        }
        out.push(v);
    }
    Ok(out)
}

/// The dimension the configured index expects (for error messages).
pub fn expected_dim(_cfg: &L2Config) -> usize {
    // The flagship corpus's dim; the real check happens against the loaded
    // index (`search_dim_checked`). The cfg parameter stays in the signature
    // so future per-config dims drop in without touching the call sites.
    1536
}

/// The index artifact for --search: the flagship's calibrated artifact by
/// default (the F11 identity rule — a certified point only ever loads its own
/// artifact shape), overridable with L2_SEARCH_INDEX for tests.
pub fn search_index_path() -> Result<std::path::PathBuf, String> {
    if let Ok(p) = std::env::var("L2_SEARCH_INDEX") {
        if !p.trim().is_empty() {
            return Ok(std::path::PathBuf::from(p.trim()));
        }
    }
    for cand in crate::engines::benchmark::calibrated_index_candidates("dbpedia-openai", 1, false) {
        let p = std::path::PathBuf::from(&cand);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(format!(
        "no dbpedia-openai index artifact found (looked for {}). Run `proxicord --benchmark` \
         first to build one, or point L2_SEARCH_INDEX at an artifact.",
        crate::engines::benchmark::calibrated_index_candidates("dbpedia-openai", 1, false)
            .join(" or ")
    ))
}

/// Load the search index through RC with the dataset's calibrated search
/// config (the artifact's own metadata governs the search path; the applied
/// defaults keep the search config in parity with the artifact).
pub fn load_search_engine() -> Result<(crate::api::ProxicordEngine, usize), String> {
    let path = search_index_path()?;
    let mut cfg = L2Config::default();
    crate::engines::benchmark::apply_calibrated_defaults(&mut cfg, "dbpedia-openai");
    let mut engine = crate::api::ProxicordEngine::new(cfg);
    engine
        .load_index(Some(&path.to_string_lossy()))
        .map_err(|e| format!("index load {}: {e}", path.display()))?;
    let dim = engine
        .index_info()
        .map(|i| i.dim)
        .ok_or("loaded index reports no info")?;
    Ok((engine, dim))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_vector_parses_and_bounds_checks() {
        let v = parse_search_vector("0.1, -2, 3e2").unwrap();
        assert_eq!(v, vec![0.1, -2.0, 300.0]);
        assert!(parse_search_vector("").is_err());
        assert!(parse_search_vector("0.1,,2").is_err());
        assert!(parse_search_vector("0.1,abc").is_err());
        assert!(parse_search_vector("0.1,nan").is_err());
        assert!(parse_search_vector("0.1,inf").is_err());
    }

    #[test]
    fn missing_key_is_an_honest_error_naming_the_model_family() {
        // Ensure no key is visible for this test.
        let had = std::env::var("OPENAI_API_KEY").ok();
        std::env::remove_var("OPENAI_API_KEY");
        let err = embed_query("hello").unwrap_err();
        assert!(err.contains("OPENAI_API_KEY"), "{err}");
        assert!(err.contains("text-embedding-3-small"), "{err}");
        assert!(err.contains("--search-vector"));
        if let Some(k) = had {
            std::env::set_var("OPENAI_API_KEY", k);
        }
    }
}
