"use strict";

const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");

function packageAssets(version) {
  const prefix = `proxicord-v${version}-`;
  return [
    {
      name: `${prefix}win32-x64.dll`,
      destination: path.join("native-prebuilds", "win32-x64", "proxicord.dll"),
    },
    {
      name: `${prefix}linux-x64.so`,
      destination: path.join("native-prebuilds", "linux-x64", "libproxicord.so"),
    },
    {
      name: `${prefix}darwin-universal.dylib`,
      destination: path.join("native-prebuilds", "darwin-universal", "libproxicord.dylib"),
    },
    {
      name: `${prefix}wasm-node.js`,
      destination: path.join("wasm", "node", "proxicord.js"),
    },
    {
      name: `${prefix}wasm-node_bg.wasm`,
      destination: path.join("wasm", "node", "proxicord_bg.wasm"),
    },
  ];
}

function parseChecksums(text) {
  const entries = new Map();
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    const match = /^([a-fA-F0-9]{64})\s+\*?(.+)$/.exec(line);
    if (!match) {
      throw new Error(`Invalid SHA256SUMS entry: ${line}`);
    }
    entries.set(match[2].trim(), match[1].toLowerCase());
  }
  return entries;
}

async function preparePackage({ root, version, assetDir, baseUrl, fetchImpl = fetch }) {
  let checksumText;
  if (assetDir) {
    checksumText = fs.readFileSync(path.join(assetDir, "SHA256SUMS"), "utf8");
  } else {
    const response = await fetchImpl(`${baseUrl.replace(/\/+$/, "")}/SHA256SUMS`);
    if (!response.ok) {
      throw new Error(`Could not download native release checksums: HTTP ${response.status}`);
    }
    checksumText = await response.text();
  }

  const checksums = parseChecksums(checksumText);
  const assets = packageAssets(version);
  const verified = [];
  for (const asset of assets) {
    const expected = checksums.get(asset.name);
    if (!expected) {
      throw new Error(`SHA256SUMS does not list required asset '${asset.name}'`);
    }
    let bytes;
    if (assetDir) {
      bytes = fs.readFileSync(path.join(assetDir, asset.name));
    } else {
      const response = await fetchImpl(
        `${baseUrl.replace(/\/+$/, "")}/${encodeURIComponent(asset.name)}`
      );
      if (!response.ok) {
        throw new Error(`Could not download '${asset.name}': HTTP ${response.status}`);
      }
      bytes = Buffer.from(await response.arrayBuffer());
    }
    const actual = crypto.createHash("sha256").update(bytes).digest("hex");
    if (actual !== expected) {
      throw new Error(`SHA-256 mismatch for '${asset.name}'`);
    }
    verified.push({ ...asset, bytes });
  }

  for (const asset of verified) {
    const destination = path.join(root, asset.destination);
    fs.mkdirSync(path.dirname(destination), { recursive: true });
    fs.writeFileSync(destination, asset.bytes);
  }
  console.log(`[proxicord] Staged and verified ${verified.length} release assets.`);
}

if (require.main === module) {
  const root = path.resolve(__dirname, "..");
  const version = require("../package.json").version;
  const releaseTag = process.env.PROXICORD_RELEASE_TAG || `npm-v${version}`;
  const baseUrl =
    process.env.PROXICORD_RELEASE_BASE_URL ||
    `https://github.com/biforax/proxicord/releases/download/${encodeURIComponent(releaseTag)}`;
  preparePackage({
    root,
    version,
    assetDir: process.env.PROXICORD_RELEASE_ASSET_DIR,
    baseUrl,
  }).catch((error) => {
    console.error(`[proxicord] Package preparation failed: ${error.message}`);
    process.exitCode = 1;
  });
}

module.exports = { packageAssets, parseChecksums, preparePackage };
