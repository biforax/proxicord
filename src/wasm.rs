use crate::core::types::ExecutionPath;
use crate::engines::config::L2Config;
use crate::engines::index::IvfIndex;
use crate::engines::retrieval::RetrievalEngine;
use crate::engines::storage::StorageEngine;
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct WasmIndex {
    index: IvfIndex,
    engine: RetrievalEngine,
    budget: crate::core::types::PathBudget,
}

#[derive(Serialize)]
struct WasmSearchHit {
    id: u32,
    distance: f32,
}

#[wasm_bindgen]
impl WasmIndex {
    #[wasm_bindgen(constructor)]
    pub fn new(index_file: &[u8]) -> Result<WasmIndex, JsError> {
        let storage = StorageEngine::new(Default::default());
        let index = storage
            .load_index_from_bytes(index_file)
            .map_err(|error| JsError::new(&format!("failed to load index bytes: {error}")))?;
        let config = L2Config::default();
        let budget = config.path_budget(ExecutionPath::Balanced);
        let engine = RetrievalEngine::new(config.pipeline.clone());
        Ok(Self {
            index,
            engine,
            budget,
        })
    }

    pub fn search(&self, query: &[f32], k: u32) -> Result<String, JsError> {
        if k == 0 {
            return Err(JsError::new("invalid k <= 0 (-4)"));
        }
        if query.len() != self.index.dim {
            return Err(JsError::new("query dimension mismatch (-2)"));
        }
        let hits = self
            .engine
            .search(
                &self.index,
                query,
                k as usize,
                &self.budget,
                ExecutionPath::Balanced,
            )
            .map_err(|error| JsError::new(&format!("search failed (-3): {error}")))?
            .0
            .into_iter()
            .map(|(id, distance)| WasmSearchHit { id, distance })
            .collect::<Vec<_>>();
        serde_json::to_string(&hits)
            .map_err(|error| JsError::new(&format!("could not serialize search results: {error}")))
    }

    pub fn dimension(&self) -> u32 {
        self.index.dim as u32
    }
}
