"use strict";

const DEFAULT_EMBED_MODEL = "text-embedding-3-small";
const DEFAULT_EMBED_ENDPOINT = "https://api.openai.com/v1/embeddings";

class ProxicordEmbedError extends Error {
  constructor(message) {
    super(message);
    this.name = "ProxicordEmbedError";
  }
}

class Embedder {
  constructor(options = {}) {
    this.apiKey = options.apiKey !== undefined ? options.apiKey : null;
    this.model = options.model || process.env.L2_EMBED_MODEL || DEFAULT_EMBED_MODEL;
    this.endpoint =
      options.endpoint || process.env.L2_EMBED_ENDPOINT || DEFAULT_EMBED_ENDPOINT;
    this.timeoutMs = options.timeoutMs !== undefined ? options.timeoutMs : 30000;
    this.extraHeaders = options.extraHeaders ? { ...options.extraHeaders } : {};
    this.embedFn = typeof options.embedFn === "function" ? options.embedFn : null;
  }

  _resolveApiKey() {
    const key = this.apiKey !== null ? this.apiKey : process.env.OPENAI_API_KEY;
    if (!key || !String(key).trim()) {
      throw new ProxicordEmbedError(
        "No embedding API key configured. Pass apiKey to configureEmbedding(...) / new Embedder(...), set OPENAI_API_KEY, or pass a custom embedFn."
      );
    }
    return String(key).trim();
  }

  async embed(text) {
    if (typeof text !== "string" || text.length === 0) {
      throw new ProxicordEmbedError("text must be a non-empty string");
    }
    if (this.embedFn) {
      const vec = Array.from(await this.embedFn(text), Number);
      if (vec.length === 0) {
        throw new ProxicordEmbedError("custom embedFn returned an empty vector");
      }
      return vec;
    }
    const batch = await this.embedBatch([text]);
    return batch[0];
  }

  async embedBatch(texts) {
    const items = Array.from(texts || []);
    if (items.length === 0) {
      throw new ProxicordEmbedError("texts must not be empty");
    }
    for (let i = 0; i < items.length; i++) {
      if (typeof items[i] !== "string" || items[i].length === 0) {
        throw new ProxicordEmbedError(`texts[${i}] must be a non-empty string`);
      }
    }

    if (this.embedFn) {
      const out = [];
      for (const t of items) {
        const vec = Array.from(await this.embedFn(t), Number);
        if (vec.length === 0) {
          throw new ProxicordEmbedError("custom embedFn returned an empty vector");
        }
        out.push(vec);
      }
      return out;
    }

    const key = this._resolveApiKey();
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    let resp;
    try {
      resp = await fetch(this.endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${key}`,
          ...this.extraHeaders,
        },
        body: JSON.stringify({
          model: this.model,
          input: items.length === 1 ? items[0] : items,
        }),
        signal: controller.signal,
      });
    } catch (err) {
      throw new ProxicordEmbedError(
        `Embedding request failed (${this.endpoint}): ${err.message}`
      );
    } finally {
      clearTimeout(timer);
    }

    if (!resp.ok) {
      const body = (await resp.text()).slice(0, 400);
      throw new ProxicordEmbedError(
        `Embedding provider returned HTTP ${resp.status}: ${body}`
      );
    }

    const parsed = await resp.json();
    if (!Array.isArray(parsed.data) || parsed.data.length !== items.length) {
      throw new ProxicordEmbedError(
        `Expected ${items.length} embeddings in response, got ${typeof parsed.data}`
      );
    }

    const ordered = [...parsed.data].sort(
      (a, b) => Number(a.index || 0) - Number(b.index || 0)
    );
    return ordered.map((entry) => {
      if (!entry || !Array.isArray(entry.embedding) || entry.embedding.length === 0) {
        throw new ProxicordEmbedError(
          "Embedding entry missing non-empty 'embedding' array"
        );
      }
      return entry.embedding.map(Number);
    });
  }
}

let defaultEmbedder = null;

function configureEmbedding(options = {}) {
  defaultEmbedder = new Embedder(options);
  return defaultEmbedder;
}

function getEmbedder() {
  return defaultEmbedder || new Embedder();
}

async function embed(textOrTexts, embedder = null) {
  const client = embedder || getEmbedder();
  if (typeof textOrTexts === "string") {
    return client.embed(textOrTexts);
  }
  return client.embedBatch(textOrTexts);
}

module.exports = {
  DEFAULT_EMBED_MODEL,
  DEFAULT_EMBED_ENDPOINT,
  ProxicordEmbedError,
  Embedder,
  configureEmbedding,
  getEmbedder,
  embed,
};
