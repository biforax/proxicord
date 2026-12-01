//! Checklist item 148 — Complex Expression Tree Depth (50 nested clauses).
//!
//! N/A — no filter parser/evaluator exists: there is no expression tree and
//! no stack-depth surface. (The parser-like surface the engine DOES have —
//! the serde JSON config reader — is fuzzed for nesting depth under item
//! 289.) Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_148_no_expression_tree_surface() {
    assert_no_metadata_surface(148);
}
