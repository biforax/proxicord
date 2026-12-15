// Proxicord Node.js quickstart — no API key, no GPU, no source checkout.
//
// Prerequisites:
//   npm install proxicord
//   Download sample.index and query.json (see docs/GETTING_STARTED.md).
//
// Run: node quickstart.js

const fs = require("fs");
const path = require("path");
const proxicord = require("proxicord");

const here = __dirname;
const indexPath = path.join(here, "sample.index");
const queryPath = path.join(here, "query.json");
const expectedPath = path.join(here, "expected-results.json");

function fail(msg) {
  console.error(msg);
  process.exit(1);
}

if (!fs.existsSync(indexPath)) fail(`Missing ${indexPath}. Download sample.index first.`);
if (!fs.existsSync(queryPath)) fail(`Missing ${queryPath}. Download query.json first.`);

const { query } = JSON.parse(fs.readFileSync(queryPath, "utf8"));

const index = proxicord.open(indexPath);
let hits;
try {
  hits = index.search(query, 10);
} finally {
  index.close();
}

console.log("Proxicord Node.js search results:");
hits.forEach((h, i) => {
  console.log(`rank ${String(i + 1).padStart(2)}  row ${String(h.id).padStart(4)}  distance ${h.distance}`);
});

if (fs.existsSync(expectedPath)) {
  const expected = JSON.parse(fs.readFileSync(expectedPath, "utf8")).results;
  let ok = true;
  for (let i = 0; i < hits.length; i++) {
    if (hits[i].id !== expected[i].row || Math.abs(hits[i].distance - expected[i].distance) > 1e-6) {
      ok = false;
      break;
    }
  }
  console.log("verification:", ok ? "PASS" : "FAIL");
  if (!ok) process.exit(2);
}

// Representative error handling.
try {
  const idx2 = proxicord.open(indexPath);
  try {
    idx2.search([0, 0, 0, 0], 10);
  } finally {
    idx2.close();
  }
} catch (err) {
  console.log(`expected error handled: ${err.message} (code=${err.code})`);
}

console.log(`proxicord version: ${proxicord.version()}`);
