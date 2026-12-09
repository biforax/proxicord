"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { packageAssets, preparePackage } = require("../scripts/prepare_package.js");

function createAssetDirectory(version) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "proxicord-assets-"));
  const assets = packageAssets(version);
  const lines = [];
  for (const asset of assets) {
    const bytes = Buffer.from(`verified test asset: ${asset.name}`);
    fs.writeFileSync(path.join(dir, asset.name), bytes);
    lines.push(`${crypto.createHash("sha256").update(bytes).digest("hex")}  ${asset.name}`);
  }
  fs.writeFileSync(path.join(dir, "SHA256SUMS"), `${lines.join("\n")}\n`);
  return dir;
}

test("package preparation stages each release asset only after checksum verification", async () => {
  const version = "0.0.0-test";
  const assetDir = createAssetDirectory(version);
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "proxicord-package-"));
  try {
    await preparePackage({ root, version, assetDir });
    for (const asset of packageAssets(version)) {
      assert.deepEqual(
        fs.readFileSync(path.join(root, asset.destination)),
        fs.readFileSync(path.join(assetDir, asset.name))
      );
    }
  } finally {
    fs.rmSync(assetDir, { recursive: true, force: true });
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test("package preparation rejects an asset whose checksum does not match", async () => {
  const version = "0.0.0-test";
  const assetDir = createAssetDirectory(version);
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "proxicord-package-"));
  const asset = packageAssets(version)[0];
  try {
    fs.appendFileSync(path.join(assetDir, asset.name), "tampered");
    await assert.rejects(
      () => preparePackage({ root, version, assetDir }),
      /SHA-256 mismatch/
    );
    assert.equal(fs.existsSync(path.join(root, "native-prebuilds")), false);
  } finally {
    fs.rmSync(assetDir, { recursive: true, force: true });
    fs.rmSync(root, { recursive: true, force: true });
  }
});
