export class ProxicordError extends Error {}
export class ProxicordLoadError extends ProxicordError {}
export class ProxicordSearchError extends ProxicordError {
  readonly code: number;
}

export interface SearchHit {
  id: number;
  distance: number;
}

export class Index {
  constructor(indexPath: string);
  search(query: Float32Array | ArrayLike<number>, k?: number): SearchHit[];
  close(): void;
}

export class VerifiedIndex {
  constructor(indexPath: string);
  search(query: Float32Array | ArrayLike<number>, k?: number): SearchHit[];
  close(): void;
}

export function open(indexPath: string): Index;
export function openVerified(indexPath: string): VerifiedIndex;
export function cliRun(args?: string[]): number;
export function resolveLibraryPath(): string;
