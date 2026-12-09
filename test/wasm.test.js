"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const proxicord = require("../index.js");

const FIXTURE_DIR = path.join(__dirname, "fixture");
const INDEX_PATH = path.join(FIXTURE_DIR, "ffi_tiny.index");
const QUERY_PATH = path.join(FIXTURE_DIR, "ffi_tiny.query.json");

test("WASM open, search, batch search, and close use the real engine", () => {
  const { query, k, row } = JSON.parse(fs.readFileSync(QUERY_PATH, "utf8"));
  const index = proxicord.openWasm(INDEX_PATH);
  try {
    const hits = index.search(query, k);
    assert.equal(hits.length, k);
    assert.equal(hits[0].id, row);
    assert.ok(hits[0].distance < 1e-4);
    assert.deepEqual(index.searchBatch([query], k), [hits]);
  } finally {
    index.close();
  }
});

test("WASM search preserves dimension, k, and closed-handle errors", () => {
  const { query } = JSON.parse(fs.readFileSync(QUERY_PATH, "utf8"));
  const index = proxicord.openWasm(INDEX_PATH);
  assert.throws(
    () => index.search(query.slice(0, -1), 5),
    (error) => error instanceof proxicord.ProxicordSearchError && error.code === -2
  );
  assert.throws(
    () => index.search(query, 0),
    (error) => error instanceof proxicord.ProxicordSearchError && error.code === -4
  );
  index.close();
  assert.throws(
    () => index.search(query, 5),
    (error) => error instanceof proxicord.ProxicordSearchError && error.code === -1
  );
});
