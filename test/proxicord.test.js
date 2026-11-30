"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const proxicord = require("../index.js");

const FIXTURE_DIR = path.join(__dirname, "fixture");
const INDEX_PATH = path.join(FIXTURE_DIR, "ffi_tiny.index");
const QUERY_PATH = path.join(FIXTURE_DIR, "ffi_tiny.query.json");

function loadQuery() {
  return JSON.parse(fs.readFileSync(QUERY_PATH, "utf8"));
}

test("open, search, and close on fixture index", () => {
  const { query, k, row } = loadQuery();
  const idx = proxicord.open(INDEX_PATH);
  try {
    const hits = idx.search(query, k);
    assert.equal(hits.length, k);
    assert.equal(hits[0].id, row);
    assert.ok(hits[0].distance < 1e-4);
    assert.equal(new Set(hits.map((h) => h.id)).size, k);
    for (let i = 1; i < hits.length; i++) {
      assert.ok(hits[i - 1].distance <= hits[i].distance);
    }
  } finally {
    idx.close();
  }
});

test("error codes for dim mismatch, k <= 0, and closed handle", () => {
  const { query } = loadQuery();
  const idx = proxicord.open(INDEX_PATH);
  assert.throws(
    () => idx.search(query.slice(0, -1), 5),
    (err) => err instanceof proxicord.ProxicordSearchError && err.code === -2
  );
  assert.throws(
    () => idx.search(query, 0),
    (err) => err instanceof proxicord.ProxicordSearchError && err.code === -4
  );
  idx.close();
  assert.throws(
    () => idx.search(query, 5),
    (err) => err instanceof proxicord.ProxicordSearchError && err.code === -1
  );
});

test("missing index throws ProxicordLoadError", () => {
  assert.throws(
    () => proxicord.open(path.join(FIXTURE_DIR, "does_not_exist.index")),
    proxicord.ProxicordLoadError
  );
});

test("CLI bin runs --version and --stats --json", () => {
  const binPath = path.join(__dirname, "..", "bin", "proxicord.js");
  const ver = execFileSync(process.execPath, [binPath, "--version"], { encoding: "utf8" });
  assert.match(ver.toLowerCase(), /proxicord/);

  const stats = execFileSync(process.execPath, [binPath, "--stats", "--json"], {
    encoding: "utf8",
  });
  assert.match(stats, /dbpedia-openai/);
});
