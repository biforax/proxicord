"use strict";

const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const koffi = require("koffi");
const {
  DEFAULT_EMBED_MODEL,
  DEFAULT_EMBED_ENDPOINT,
  ProxicordEmbedError,
  Embedder,
  configureEmbedding,
  getEmbedder,
  embed,
} = require("./embed.js");

const LIB_DIR = path.join(__dirname, "lib");

class ProxicordError extends Error {
  constructor(message) {
    super(message);
    this.name = "ProxicordError";
  }
}

class ProxicordLoadError extends ProxicordError {
  constructor(message) {
    super(message);
    this.name = "ProxicordLoadError";
  }
}

class ProxicordSearchError extends ProxicordError {
  constructor(code, message) {
    super(message);
    this.name = "ProxicordSearchError";
    this.code = code;
  }
}

function resolveLibraryPath() {
  const override = process.env.PROXICORD_LIB_PATH;
  if (override) {
    if (!fs.existsSync(override)) {
      throw new ProxicordLoadError(`PROXICORD_LIB_PATH does not exist: ${override}`);
    }
    return override;
  }

  let filename;
  if (process.platform === "win32") {
    filename = "proxicord.dll";
  } else if (process.platform === "linux") {
    filename = "libproxicord.so";
  } else if (process.platform === "darwin") {
    filename = "libproxicord.dylib";
  } else {
    throw new ProxicordLoadError(`Unsupported operating system: ${process.platform}`);
  }

  const candidates = [
    path.join(__dirname, "native-prebuilds", `${process.platform}-${process.arch}`, filename),
    ...(process.platform === "darwin"
      ? [path.join(__dirname, "native-prebuilds", "darwin-universal", filename)]
      : []),
    path.join(LIB_DIR, `${process.platform}-${process.arch}`, filename),
    path.join(__dirname, "target", "release", filename),
  ];
  for (const libPath of candidates) {
    if (fs.existsSync(libPath)) {
      return libPath;
    }
  }
  throw new ProxicordLoadError(
    `Compiled Proxicord library '${filename}' not found in ${LIB_DIR} or target/release. Run \`npm run build\` or \`cargo build --release --lib\`.`
  );
}

let cachedApi = null;

function loadApi() {
  if (cachedApi) return cachedApi;
  const lib = koffi.load(resolveLibraryPath());

  const ProxicordHandle = koffi.opaque("ProxicordHandle");
  const HandlePtr = koffi.pointer(ProxicordHandle);

  cachedApi = {
    open: lib.func("proxicord_open", HandlePtr, ["string"]),
    search: lib.func("proxicord_search", "int", [
      HandlePtr,
      "const float *",
      "int",
      "int",
      koffi.out("uint32_t *"),
      koffi.out("float *"),
    ]),
    close: lib.func("proxicord_close", "void", [HandlePtr]),

    openVerified: lib.func("proxicord_open_verified", HandlePtr, ["string"]),
    searchVerified: lib.func("proxicord_search_verified", "int", [
      HandlePtr,
      "const float *",
      "int",
      "int",
      koffi.out("uint32_t *"),
      koffi.out("float *"),
    ]),
    closeVerified: lib.func("proxicord_close_verified", "void", [HandlePtr]),

    cliRun: lib.func("proxicord_cli_run", "int", ["int", "const char **"]),
  };
  return cachedApi;
}

function mapSearchError(code) {
  const messages = {
    [-1]: "null argument or closed index handle (-1)",
    [-2]: "query dimension mismatch (-2)",
    [-3]: "search failed (-3)",
    [-4]: "invalid k <= 0 (-4)",
  };
  return new ProxicordSearchError(code, messages[code] || `search error (${code})`);
}

class BaseIndex {
  constructor(indexPath, verified) {
    this._api = loadApi();
    this._verified = verified;
    const handle = verified
      ? this._api.openVerified(String(indexPath))
      : this._api.open(String(indexPath));
    if (!handle) {
      const lane = verified ? "verified" : "legacy";
      throw new ProxicordLoadError(
        `Failed to open Proxicord index (${lane} lane): ${indexPath}`
      );
    }
    this._handle = handle;
  }

  search(query, k = 10) {
    if (!this._handle) {
      throw new ProxicordSearchError(-1, "index handle is closed (-1)");
    }
    if (!Number.isInteger(k) || k <= 0) {
      throw mapSearchError(-4);
    }

    const qArr = query instanceof Float32Array ? query : Float32Array.from(query);
    const outIds = new Uint32Array(k);
    const outDists = new Float32Array(k);

    const searchFn = this._verified ? this._api.searchVerified : this._api.search;
    const n = searchFn(this._handle, qArr, qArr.length, k, outIds, outDists);
    if (n < 0) {
      throw mapSearchError(n);
    }

    const results = new Array(n);
    for (let i = 0; i < n; i++) {
      results[i] = { id: outIds[i], distance: outDists[i] };
    }
    return results;
  }

  searchBatch(queries, k = 10) {
    return Array.from(queries, (q) => this.search(q, k));
  }

  async searchText(text, k = 10, embedder = null) {
    const client = embedder || getEmbedder();
    const vec = await client.embed(text);
    return this.search(vec, k);
  }

  close() {
    if (this._handle) {
      const closeFn = this._verified ? this._api.closeVerified : this._api.close;
      closeFn(this._handle);
      this._handle = null;
    }
  }
}

class Index extends BaseIndex {
  constructor(indexPath) {
    super(indexPath, false);
  }
}

class VerifiedIndex extends BaseIndex {
  constructor(indexPath) {
    super(indexPath, true);
  }
}

class WasmIndex {
  constructor(indexPath) {
    let CoreWasmIndex;
    try {
      ({ WasmIndex: CoreWasmIndex } = require("./wasm/node/proxicord.js"));
      this._handle = new CoreWasmIndex(fs.readFileSync(indexPath));
    } catch (error) {
      throw new ProxicordLoadError(
        `Failed to open Proxicord WASM index '${indexPath}': ${error.message}`
      );
    }
    this._closed = false;
  }

  search(query, k = 10) {
    if (this._closed) {
      throw new ProxicordSearchError(-1, "index handle is closed (-1)");
    }
    if (!Number.isInteger(k) || k <= 0) {
      throw mapSearchError(-4);
    }
    const qArr = query instanceof Float32Array ? query : Float32Array.from(query);
    try {
      return JSON.parse(this._handle.search(qArr, k));
    } catch (error) {
      const code = / \((-?\d+)\)/.exec(error.message);
      throw code ? mapSearchError(Number(code[1])) : new ProxicordSearchError(-3, error.message);
    }
  }

  searchBatch(queries, k = 10) {
    return Array.from(queries, (query) => this.search(query, k));
  }

  async searchText(text, k = 10, embedder = null) {
    const client = embedder || getEmbedder();
    return this.search(await client.embed(text), k);
  }

  close() {
    if (!this._closed) {
      this._handle.free();
      this._handle = null;
      this._closed = true;
    }
  }
}

function open(indexPath) {
  return new Index(indexPath);
}

function openWasm(indexPath) {
  return new WasmIndex(indexPath);
}

function openVerified(indexPath) {
  return new VerifiedIndex(indexPath);
}

function cliRun(args = []) {
  const api = loadApi();
  const argv = ["proxicord", ...args.map(String)];
  return api.cliRun(argv.length, argv);
}

function captureCli(args) {
  const binPath = path.join(__dirname, "bin", "proxicord.js");
  return execFileSync(process.execPath, [binPath, ...args], {
    encoding: "utf8",
  }).trim();
}

function version() {
  return captureCli(["--version"]);
}

function stats() {
  return JSON.parse(captureCli(["--stats", "--json"]));
}

module.exports = {
  DEFAULT_EMBED_MODEL,
  DEFAULT_EMBED_ENDPOINT,
  Index,
  VerifiedIndex,
  WasmIndex,
  Embedder,
  ProxicordError,
  ProxicordLoadError,
  ProxicordSearchError,
  ProxicordEmbedError,
  open,
  openWasm,
  openVerified,
  configureEmbedding,
  getEmbedder,
  embed,
  cliRun,
  version,
  stats,
  resolveLibraryPath,
};
