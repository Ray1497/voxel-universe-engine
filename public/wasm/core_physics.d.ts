/* tslint:disable */
/* eslint-disable */

/**
 * 舊版 API（保留向下相容）
 */
export function analyze_collapse(voxels: Uint32Array | number[], w: number, h: number, d: number, max_cantilever: number): Uint32Array;

/**
 * 材質承重權重 + 連通分群崩塌檢測
 * 回傳扁平陣列，每 4 個 u32 代表一顆失去支撐的體素：[x, y, z, cluster_id]
 * - anchor_edges: 若分析範圍比整座長橋小，可設為 true 將左右邊界視為錨點
 */
export function analyze_collapse_clusters(voxels: Uint32Array | number[], w: number, h: number, d: number, base_cantilever: number, anchor_edges: boolean): Uint32Array;

/**
 * 測試 WASM 是否正常連線
 */
export function physics_version(): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly analyze_collapse: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number];
    readonly analyze_collapse_clusters: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number];
    readonly physics_version: () => [number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
