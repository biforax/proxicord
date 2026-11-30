"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const proxicord = require("../index.js");

const FIXTURE_DIR = path.join(__dirname, "fixture");
const INDEX_PATH = path.join(FIXTURE_DIR, "ffi_tiny.index");
const QUERY_PATH = path.join(FIXTURE_DIR, "ffi_tiny.query.json");

function loadQuery() {
  return JSON.parse(fs.readFileSync(QUERY_PATH, "utf8"));
}

test("open, search, searchBatch, and close on fixture index", () => {
  const { query, k, row } = loadQuery();
  const idx = proxicord.open(INDEX_PATH);
  try {
    const hits = idx.search(query, k);
    const batch = idx.searchBatch([query], k);
    assert.deepEqual(batch, [hits]);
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

test("missing index or missing calib sidecar throws ProxicordLoadError", () => {
  assert.throws(
    () => proxicord.open(path.join(FIXTURE_DIR, "does_not_exist.index")),
    proxicord.ProxicordLoadError
  );
  assert.throws(
    () => proxicord.openVerified(INDEX_PATH),
    proxicord.ProxicordLoadError
  );
});

test("custom embedFn with searchText", async () => {
  const { query, k, row } = loadQuery();
  const emb = new proxicord.Embedder({ embedFn: () => query });
  const idx = proxicord.open(INDEX_PATH);
  try {
    const hits = await idx.searchText("custom fn query", k, emb);
    assert.equal(hits[0].id, row);
    assert.ok(hits[0].distance < 1e-4);
  } finally {
    idx.close();
  }
});

test("embedder rejects missing API key", async () => {
  const prev = process.env.OPENAI_API_KEY;
  delete process.env.OPENAI_API_KEY;
  try {
    const emb = new proxicord.Embedder({ apiKey: null });
    await assert.rejects(() => emb.embed("hello"), proxicord.ProxicordEmbedError);
  } finally {
    if (prev !== undefined) process.env.OPENAI_API_KEY = prev;
  }
});

test("embedder HTTP and searchText", async () => {
  const { query, k, row } = loadQuery();
  let capturedAuth = null;
  let capturedBody = null;

  const server = http.createServer((req, res) => {
    capturedAuth = req.headers.authorization;
    let raw = "";
    req.on("data", (chunk) => (raw += chunk));
    req.on("end", () => {
      capturedBody = JSON.parse(raw);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ data: [{ index: 0, embedding: query }] }));
    });
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  try {
    proxicord.configureEmbedding({
      apiKey: "test-key-js",
      model: "text-embedding-3-small",
      endpoint: `http://127.0.0.1:${port}/v1/embeddings`,
    });
    const idx = proxicord.open(INDEX_PATH);
    try {
      const hits = await idx.searchText("find row seven", k);
      assert.equal(capturedAuth, "Bearer test-key-js");
      assert.equal(capturedBody.model, "text-embedding-3-small");
      assert.equal(capturedBody.input, "find row seven");
      assert.equal(hits[0].id, row);
      assert.ok(hits[0].distance < 1e-4);
    } finally {
      idx.close();
    }
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});

test("version, stats, and CLI bin", () => {
  assert.match(proxicord.version().toLowerCase(), /proxicord/);
  const s = proxicord.stats();
  assert.equal(typeof s, "object");

  const binPath = path.join(__dirname, "..", "bin", "proxicord.js");
  const ver = execFileSync(process.execPath, [binPath, "--version"], { encoding: "utf8" });
  assert.match(ver.toLowerCase(), /proxicord/);
});
