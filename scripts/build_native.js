"use strict";

const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const root = path.resolve(__dirname, "..");

function nativeLibName() {
  if (process.platform === "win32") return "proxicord.dll";
  if (process.platform === "darwin") return "libproxicord.dylib";
  return "libproxicord.so";
}

function main() {
  const libName = nativeLibName();
  const cargoToml = path.join(root, "Cargo.toml");
  if (!fs.existsSync(cargoToml)) {
    throw new Error(`Cargo.toml not found at ${cargoToml}`);
  }

  const platformDir = `${process.platform}-${process.arch}`;
  console.log("[proxicord] Building native Rust engine (cargo build --release --lib --locked)...");
  execFileSync("cargo", ["build", "--release", "--lib", "--locked"], {
    cwd: root,
    stdio: "inherit",
  });

  const built = path.join(root, "target", "release", libName);
  if (!fs.existsSync(built)) {
    throw new Error(`Expected compiled library at ${built}`);
  }

  const destDir = path.join(root, "lib", platformDir);
  fs.mkdirSync(destDir, { recursive: true });
  fs.copyFileSync(built, path.join(destDir, libName));
  console.log(`[proxicord] Staged ${libName} in ${destDir}`);
}

main();
