export const DEFAULT_EMBED_MODEL: string;
export const DEFAULT_EMBED_ENDPOINT: string;

export class ProxicordError extends Error {}
export class ProxicordLoadError extends ProxicordError {}
export class ProxicordSearchError extends ProxicordError {
  readonly code: number;
}
export class ProxicordEmbedError extends Error {}

export interface SearchHit {
  id: number;
  distance: number;
}

export interface EmbedderOptions {
  apiKey?: string | null;
  model?: string;
  endpoint?: string;
  timeoutMs?: number;
  extraHeaders?: Record<string, string>;
  embedFn?: (text: string) => Promise<ArrayLike<number>> | ArrayLike<number>;
}

export class Embedder {
  constructor(options?: EmbedderOptions);
  embed(text: string): Promise<number[]>;
  embedBatch(texts: string[]): Promise<number[][]>;
}

export class Index {
  constructor(indexPath: string);
  search(query: Float32Array | ArrayLike<number>, k?: number): SearchHit[];
  searchBatch(queries: Array<Float32Array | ArrayLike<number>>, k?: number): SearchHit[][];
  searchText(text: string, k?: number, embedder?: Embedder | null): Promise<SearchHit[]>;
  close(): void;
}

export class VerifiedIndex {
  constructor(indexPath: string);
  search(query: Float32Array | ArrayLike<number>, k?: number): SearchHit[];
  searchBatch(queries: Array<Float32Array | ArrayLike<number>>, k?: number): SearchHit[][];
  searchText(text: string, k?: number, embedder?: Embedder | null): Promise<SearchHit[]>;
  close(): void;
}

export class WasmIndex {
  constructor(indexPath: string);
  search(query: Float32Array | ArrayLike<number>, k?: number): SearchHit[];
  searchBatch(queries: Array<Float32Array | ArrayLike<number>>, k?: number): SearchHit[][];
  searchText(text: string, k?: number, embedder?: Embedder | null): Promise<SearchHit[]>;
  close(): void;
}

export function open(indexPath: string): Index;
export function openWasm(indexPath: string): WasmIndex;
export function openVerified(indexPath: string): VerifiedIndex;
export function configureEmbedding(options?: EmbedderOptions): Embedder;
export function getEmbedder(): Embedder;
export function embed(text: string, embedder?: Embedder | null): Promise<number[]>;
export function embed(texts: string[], embedder?: Embedder | null): Promise<number[][]>;
export function cliRun(args?: string[]): number;
export function version(): string;
export function stats(): Record<string, unknown>;
export function resolveLibraryPath(): string;
