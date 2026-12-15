use proxicord::prelude::*;
use serde_json::Value;
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let here = std::env::current_dir()?;
    let index_path = here.join("sample.index");
    let query_path = here.join("query.json");

    if !index_path.is_file() {
        eprintln!("Missing sample.index. Download it first (see docs/GETTING_STARTED.md).");
        std::process::exit(1);
    }

    let data: Value = serde_json::from_str(&fs::read_to_string(&query_path)?)?;
    let query: Vec<f32> = data["query"]
        .as_array()
        .ok_or("query must be an array")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(0.0) as f32)
        .collect();

    // Build an index from your own vectors (Rust only):
    // let mut engine = ProxicordEngine::new(L2Config::default());
    // engine.build(vectors, dim)?;
    // engine.save_index(Some("my.index"))?;

    let mut engine = ProxicordEngine::new(L2Config::default());
    engine.load_index(Some(index_path.to_str().unwrap()))?;
    let result = engine.search(&query, 10)?;

    println!("Proxicord Rust search results:");
    for (rank, hit) in result.hits.iter().enumerate() {
        println!("rank {:2}  row {:4}  distance {}", rank + 1, hit.id, hit.distance);
    }

    // Representative error handling.
    match engine.search(&[0.0f32; 4], 10) {
        Err(e) => println!("expected error handled: {e}"),
        Ok(_) => println!("unexpected success"),
    }

    println!("info: {}", engine.info());
    Ok(())
}
