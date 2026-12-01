//! Checklist item 300 — Fuzz Testing Filter Parser.
//!
//! N/A — no filter parser exists to fuzz (no filter compiler, no expression
//| tree; see the Category 5 N/A rows). The JSON parser the engine DOES
//! have is fuzzed under item 289. Executable absence pin.

use crate::common::assert_config_free_of;

#[test]
fn item_300_no_filter_parser_to_fuzz() {
    assert_config_free_of(300, &["metadata", "hybrid", "attribute", "payload"]);
    let ops = crate::common::retrieval_ops(300);
    assert_eq!(ops.len(), 8, "only the 8 retrieval ops exist");
}
