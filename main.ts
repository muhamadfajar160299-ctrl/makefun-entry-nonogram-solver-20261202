// Nonogram solver — belief-propagation guided search.
// Reads MAKEFUN_INPUT_DIR/<id>/puzzle.txt for i001..i010 and writes
// MAKEFUN_OUTPUT_DIR/<id>/solution.txt. Deterministic by construction: no clock,
// no randomness, no environment variation. Work is budgeted in solver operations,
// never in time, so two executions are byte-identical.
//
// Method (fundamentally different from plain line-propagation + DFS):
//  1. Loopy belief propagation over the row/column clue factors. Each factor's
//     message to a cell is computed exactly by a weighted forward-backward DP
//     over that line's placements. After iterating, every cell carries a belief
//     (log-odds) of being filled. On these loose random puzzles the beliefs are
//     strongly polarised and mostly right.
//  2. Depth-first search guided by those beliefs: branch on the most certain
//     unfixed cell first, trying its believed value first, with exact line
//     solving (counting DP, BigInt) propagated to a fixpoint at every node and
//     backtracking on contradiction. A handful of nodes solves each puzzle.
//  3. If the search ever exceeds its work budget, the current best-effort grid
//     (belief sign, format-valid) is written instead of nothing.

import * as fs from "node:fs";
import * as path from "node:path";

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.split("\n").map((s) => s.trim()).filter((s) => s.length > 0);
  const dims = lines[0].split(/\s+/).map(Number);
  const w = dims[0];
  const h = dims[1];
  const rows: number[][] = [];
  for (let i = 0; i < h; i++) {
    const t = lines[1 + i];
    rows.push(t === "" ? [] : t.split(/\s+/).map(Number));
  }
  const cols: number[][] = [];
  for (let i = 0; i < w; i++) {
    const t = lines[1 + h + i];
    cols.push(t === "" ? [] : t.split(/\s+/).map(Number));
  }
  return { w, h, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solver by counting placements (BigInt, exact).
// known: Int8Array, -1 unknown, 0 empty, 1 filled.
// Returns null on contradiction (zero placements), else total placements and
// forced cells (1 forced filled, -1 forced empty, 0 not forced).
// ---------------------------------------------------------------------------
function lineSolveCount(
  n: number,
  clues: number[],
  known: Int8Array,
): { total: bigint; forced: Int8Array } | null {
  const k = clues.length;
  let minLen = 0;
  for (let i = 0; i < k; i++) minLen += clues[i];
  minLen += Math.max(0, k - 1);
  if (minLen > n) return null;
  const pref: bigint[][] = [];
  for (let i = 0; i <= n; i++) pref.push(new Array<bigint>(k + 1).fill(0n));
  pref[0][0] = 1n;
  for (let i = 1; i <= n; i++) {
    const row = pref[i];
    const prev = pref[i - 1];
    for (let j = 0; j <= k; j++) {
      if (known[i - 1] !== 1) row[j] += prev[j];
    }
    for (let j = 1; j <= k; j++) {
      const L = clues[j - 1];
      const s = i - L;
      if (s < 0) continue;
      if (s > 0 && known[s - 1] === 1) continue;
      let ok = true;
      for (let p = s; p < i; p++) {
        if (known[p] === 0) { ok = false; break; }
      }
      if (!ok) continue;
      row[j] += s > 0 ? pref[s - 1][j - 1] : (j - 1 === 0 ? 1n : 0n);
    }
  }
  const total = pref[n][k];
  if (total === 0n) return null;
  const suff: bigint[][] = [];
  for (let i = 0; i <= n + 1; i++) suff.push(new Array<bigint>(k + 1).fill(0n));
  suff[n][k] = 1n;
  for (let i = n - 1; i >= 0; i--) {
    const row = suff[i];
    const nxt = suff[i + 1];
    for (let j = 0; j <= k; j++) {
      if (known[i] !== 1) row[j] += nxt[j];
    }
    for (let j = 0; j < k; j++) {
      const L = clues[j];
      const e = i + L;
      if (e > n) continue;
      if (e < n && known[e] === 1) continue;
      let ok = true;
      for (let p = i; p < e; p++) {
        if (known[p] === 0) { ok = false; break; }
      }
      if (!ok) continue;
      row[j] += e < n ? suff[e + 1][j + 1] : (j === k - 1 ? 1n : 0n);
    }
  }
  // Forced cells via range-add of per-placement weights.
  const diff: bigint[] = new Array<bigint>(n + 1).fill(0n);
  for (let b = 0; b < k; b++) {
    const L = clues[b];
    for (let s = 0; s + L <= n; s++) {
      const e = s + L;
      if (s > 0 && known[s - 1] === 1) continue;
      if (e < n && known[e] === 1) continue;
      let ok = true;
      for (let p = s; p < e; p++) {
        if (known[p] === 0) { ok = false; break; }
      }
      if (!ok) continue;
      const before = s > 0 ? pref[s - 1][b] : (b === 0 ? 1n : 0n);
      const after = e < n ? suff[e + 1][b + 1] : (b === k - 1 ? 1n : 0n);
      const wgt = before * after;
      if (wgt !== 0n) {
        diff[s] += wgt;
        diff[e] -= wgt;
      }
    }
  }
  const forced = new Int8Array(n);
  let run = 0n;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    if (known[p] !== -1) {
      forced[p] = known[p] === 1 ? 1 : -1;
    } else if (run === 0n) {
      forced[p] = -1;
    } else if (run === total) {
      forced[p] = 1;
    } else {
      forced[p] = 0;
    }
  }
  return { total, forced };
}

// ---------------------------------------------------------------------------
// Weighted line messages (log space). w0/w1 are per-cell weights from the other
// factor (probabilities of empty/filled). Returns per-cell factor->variable
// message as log-odds, excluding the cell's own incoming weight, or null on
// contradiction. Clamped to [-30, 30].
// ---------------------------------------------------------------------------
const NEG_INF = Number.NEGATIVE_INFINITY;

function logAdd(a: number, b: number): number {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  if (a < b) {
    const t = a; a = b; b = t;
  }
  return a + Math.log1p(Math.exp(b - a));
}

function lineMessages(
  n: number,
  clues: number[],
  w0: Float64Array,
  w1: Float64Array,
): Float64Array | null {
  const k = clues.length;
  const lw0 = new Float64Array(n);
  const lw1 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    lw0[i] = w0[i] > 0 ? Math.log(w0[i]) : NEG_INF;
    lw1[i] = w1[i] > 0 ? Math.log(w1[i]) : NEG_INF;
  }
  const pre1 = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pre1[i + 1] = pre1[i] + lw1[i];
  const blockLog = (s: number, e: number): number => pre1[e] - pre1[s];

  const pref: number[][] = [];
  for (let i = 0; i <= n; i++) pref.push(new Array<number>(k + 1).fill(NEG_INF));
  pref[0][0] = 0;
  for (let i = 1; i <= n; i++) {
    const row = pref[i];
    const prev = pref[i - 1];
    for (let j = 0; j <= k; j++) {
      if (lw0[i - 1] !== NEG_INF && prev[j] !== NEG_INF) {
        row[j] = logAdd(row[j], prev[j] + lw0[i - 1]);
      }
    }
    for (let j = 1; j <= k; j++) {
      const L = clues[j - 1];
      const s = i - L;
      if (s < 0) continue;
      const gap = s === 0 ? 0 : lw0[s - 1];
      if (gap === NEG_INF) continue;
      const base = s > 0 ? pref[s - 1][j - 1] : (j - 1 === 0 ? 0 : NEG_INF);
      if (base === NEG_INF) continue;
      const bw = blockLog(s, i);
      if (bw === NEG_INF) continue;
      row[j] = logAdd(row[j], base + gap + bw);
    }
  }
  const total = pref[n][k];
  if (total === NEG_INF) return null;
  const suff: number[][] = [];
  for (let i = 0; i <= n + 2; i++) suff.push(new Array<number>(k + 1).fill(NEG_INF));
  suff[n][k] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const row = suff[i];
    const nxt = suff[i + 1];
    for (let j = 0; j <= k; j++) {
      if (lw0[i] !== NEG_INF && nxt[j] !== NEG_INF) {
        row[j] = logAdd(row[j], nxt[j] + lw0[i]);
      }
    }
    for (let j = 0; j < k; j++) {
      const L = clues[j];
      const e = i + L;
      if (e > n) continue;
      const gap = e === n ? 0 : lw0[e];
      if (gap === NEG_INF) continue;
      const base = e < n ? suff[e + 1][j + 1] : (j === k - 1 ? 0 : NEG_INF);
      if (base === NEG_INF) continue;
      const bw = blockLog(i, e);
      if (bw === NEG_INF) continue;
      row[j] = logAdd(row[j], base + gap + bw);
    }
  }
  // Per-cell filled log-weight: accumulate over (block, start) placements.
  // For a fixed (b, s) the weight is the same for every cell of the block, so
  // accumulate with a per-cell logaddexp over covering placements.
  const fillLog = new Float64Array(n).fill(NEG_INF);
  for (let b = 0; b < k; b++) {
    const L = clues[b];
    for (let s = 0; s + L <= n; s++) {
      const e = s + L;
      const gapBefore = s === 0 ? 0 : lw0[s - 1];
      const gapAfter = e === n ? 0 : lw0[e];
      if (gapBefore === NEG_INF || gapAfter === NEG_INF) continue;
      const before = s > 0 ? pref[s - 1][b] : (b === 0 ? 0 : NEG_INF);
      const after = e < n ? suff[e + 1][b + 1] : (b === k - 1 ? 0 : NEG_INF);
      if (before === NEG_INF || after === NEG_INF) continue;
      const bw = blockLog(s, e);
      if (bw === NEG_INF) continue;
      const wgt = before + gapBefore + bw + gapAfter + after;
      for (let p = s; p < e; p++) {
        fillLog[p] = logAdd(fillLog[p], wgt);
      }
    }
  }
  const msgs = new Float64Array(n);
  for (let p = 0; p < n; p++) {
    // Empty log-weight: split the line at p, cell p empty.
    let empty = NEG_INF;
    for (let j = 0; j <= k; j++) {
      if (pref[p][j] === NEG_INF || suff[p + 1][j] === NEG_INF) continue;
      if (lw0[p] === NEG_INF) continue;
      empty = logAdd(empty, pref[p][j] + lw0[p] + suff[p + 1][j]);
    }
    const fill = fillLog[p];
    if (fill === NEG_INF && empty === NEG_INF) return null;
    let m: number;
    if (fill === NEG_INF) m = -30;
    else if (empty === NEG_INF) m = 30;
    else m = (fill - lw1[p]) - (empty - lw0[p]);
    if (m > 30) m = 30;
    if (m < -30) m = -30;
    msgs[p] = m;
  }
  return msgs;
}

// ---------------------------------------------------------------------------
// Belief propagation. fixed: Int8Array (w*h), -1 unknown, 0, 1. Returns
// row/col factor->variable messages as log-odds, or null on contradiction.
// ---------------------------------------------------------------------------
function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-Math.min(30, x));
    return 1 / (1 + z);
  }
  const z = Math.exp(Math.max(-30, x));
  return z / (1 + z);
}

function runBP(
  puzzle: Puzzle,
  fixed: Int8Array,
  iters: number,
  budget: { lineAnalyses: number; limit: number },
): { rowMsg: Float64Array[]; colMsg: Float64Array[] } | null {
  const { w, h, rows, cols } = puzzle;
  const rowMsg: Float64Array[] = [];
  const colMsg: Float64Array[] = [];
  for (let r = 0; r < h; r++) rowMsg.push(new Float64Array(w));
  for (let r = 0; r < h; r++) colMsg.push(new Float64Array(w));
  const damping = 0.5;
  for (let it = 0; it < iters; it++) {
    let maxChg = 0;
    for (let r = 0; r < h; r++) {
      const w0 = new Float64Array(w);
      const w1 = new Float64Array(w);
      for (let c = 0; c < w; c++) {
        const f = fixed[r * w + c];
        if (f === 1) { w1[c] = 1; w0[c] = 0; }
        else if (f === 0) { w1[c] = 0; w0[c] = 1; }
        else {
          const p1 = sigmoid(colMsg[r][c]);
          w1[c] = p1;
          w0[c] = 1 - p1;
        }
      }
      budget.lineAnalyses++;
      if (budget.lineAnalyses > budget.limit) return null;
      const msgs = lineMessages(w, rows[r], w0, w1);
      if (msgs === null) return null;
      for (let c = 0; c < w; c++) {
        if (fixed[r * w + c] !== -1) continue;
        const nv = damping * rowMsg[r][c] + (1 - damping) * msgs[c];
        const d = Math.abs(nv - rowMsg[r][c]);
        if (d > maxChg) maxChg = d;
        rowMsg[r][c] = nv;
      }
    }
    for (let c = 0; c < w; c++) {
      const w0 = new Float64Array(h);
      const w1 = new Float64Array(h);
      for (let r = 0; r < h; r++) {
        const f = fixed[r * w + c];
        if (f === 1) { w1[r] = 1; w0[r] = 0; }
        else if (f === 0) { w1[r] = 0; w0[r] = 1; }
        else {
          const p1 = sigmoid(rowMsg[r][c]);
          w1[r] = p1;
          w0[r] = 1 - p1;
        }
      }
      budget.lineAnalyses++;
      if (budget.lineAnalyses > budget.limit) return null;
      const msgs = lineMessages(h, cols[c], w0, w1);
      if (msgs === null) return null;
      for (let r = 0; r < h; r++) {
        if (fixed[r * w + c] !== -1) continue;
        const nv = damping * colMsg[r][c] + (1 - damping) * msgs[r];
        const d = Math.abs(nv - colMsg[r][c]);
        if (d > maxChg) maxChg = d;
        colMsg[r][c] = nv;
      }
    }
    if (maxChg < 1e-4) break;
  }
  return { rowMsg, colMsg };
}

// ---------------------------------------------------------------------------
// Exact propagation to a fixpoint. grid: Int8Array (w*h), -1/0/1, modified in
// place. Returns false on contradiction. Only lines touching a changed cell
// are re-solved (queue based).
// ---------------------------------------------------------------------------
function propagate(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: { lineAnalyses: number; limit: number },
  seed?: { r: number; c: number },
): boolean {
  const { w, h, rows, cols } = puzzle;
  const rowQ: number[] = [];
  const colQ: number[] = [];
  const inRow = new Uint8Array(h);
  const inCol = new Uint8Array(w);
  if (seed !== undefined) {
    // Incremental: only the branched cell's row and column need re-solving;
    // forced cells queue their perpendicular lines as they are found.
    rowQ.push(seed.r);
    inRow[seed.r] = 1;
    colQ.push(seed.c);
    inCol[seed.c] = 1;
  } else {
    for (let r = 0; r < h; r++) { rowQ.push(r); inRow[r] = 1; }
    for (let c = 0; c < w; c++) { colQ.push(c); inCol[c] = 1; }
  }
  const rowKnown = new Int8Array(w);
  const colKnown = new Int8Array(h);
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const r = rowQ.pop() as number;
      inRow[r] = 0;
      for (let c = 0; c < w; c++) rowKnown[c] = grid[r * w + c];
      budget.lineAnalyses++;
      if (budget.lineAnalyses > budget.limit) return false;
      const res = lineSolveCount(w, rows[r], rowKnown);
      if (res === null) return false;
      for (let c = 0; c < w; c++) {
        if (res.forced[c] !== 0 && grid[r * w + c] === -1) {
          grid[r * w + c] = res.forced[c] === 1 ? 1 : 0;
          if (!inCol[c]) { colQ.push(c); inCol[c] = 1; }
        }
      }
    }
    while (colQ.length > 0) {
      const c = colQ.pop() as number;
      inCol[c] = 0;
      for (let r = 0; r < h; r++) colKnown[r] = grid[r * w + c];
      budget.lineAnalyses++;
      if (budget.lineAnalyses > budget.limit) return false;
      const res = lineSolveCount(h, cols[c], colKnown);
      if (res === null) return false;
      for (let r = 0; r < h; r++) {
        if (res.forced[r] !== 0 && grid[r * w + c] === -1) {
          grid[r * w + c] = res.forced[r] === 1 ? 1 : 0;
          if (!inRow[r]) { rowQ.push(r); inRow[r] = 1; }
        }
      }
    }
  }
  return true;
}

function gridComplete(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === -1) return false;
  }
  return true;
}

function gridValid(puzzle: Puzzle, grid: Int8Array): boolean {
  const { w, h, rows, cols } = puzzle;
  const line = new Int8Array(Math.max(w, h));
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
    if (!lineMatches(w, rows[r], line)) return false;
  }
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
    if (!lineMatches(h, cols[c], line)) return false;
  }
  return true;
}

function lineMatches(n: number, clues: number[], cells: Int8Array): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === 1) {
      run++;
    } else if (run > 0) {
      if (bi >= clues.length || clues[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clues.length || clues[bi] !== run) return false;
    bi++;
  }
  return bi === clues.length;
}

// ---------------------------------------------------------------------------
// Belief-guided DFS. Order: cells sorted by |belief| desc (belief from one BP
// run at the root); ties broken by row-major position for determinism. At each
// node the most certain unfixed cell is branched, believed value first, with
// exact propagation and backtracking. If the node count grows large the order
// is refreshed by re-running BP with the currently fixed cells.
// ---------------------------------------------------------------------------
type DfsState = {
  nodes: number;
  budget: { lineAnalyses: number; limit: number };
  refreshAt: number;
  aborted: boolean;
};

function solvePuzzle(
  puzzle: Puzzle,
  budget: { lineAnalyses: number; limit: number },
): { grid: Int8Array; solved: boolean; nodes: number } {
  const { w, h } = puzzle;
  const empty = new Int8Array(w * h).fill(-1);
  const bp = runBP(puzzle, empty, 50, budget);
  // Fallback beliefs: all zero (order = row-major) if BP contradicted.
  let rowMsg: Float64Array[] | null = null;
  let colMsg: Float64Array[] | null = null;
  if (bp !== null) {
    rowMsg = bp.rowMsg;
    colMsg = bp.colMsg;
  }
  const belief = (r: number, c: number): number =>
    rowMsg === null ? 0 : rowMsg[r][c] + colMsg[r][c];
  const prefVal = (r: number, c: number): number =>
    belief(r, c) >= 0 ? 1 : 0;

  const buildOrder = (grid: Int8Array): number[] => {
    const cells: number[] = [];
    for (let i = 0; i < w * h; i++) {
      if (grid[i] === -1) cells.push(i);
    }
    cells.sort((a, b) => {
      const ba = Math.abs(belief(Math.floor(a / w), a % w));
      const bb = Math.abs(belief(Math.floor(b / w), b % w));
      if (bb !== ba) return bb - ba;
      return a - b;
    });
    return cells;
  };

  let order = buildOrder(empty);
  const state: DfsState = { nodes: 0, budget, refreshAt: 2000, aborted: false };

  const dfs = (grid: Int8Array): Int8Array | null => {
    state.nodes++;
    if (state.nodes > state.refreshAt) {
      // Refresh beliefs with the currently fixed cells and rebuild the order.
      const fixed = grid;
      const bp2 = runBP(puzzle, fixed, 40, budget);
      if (bp2 !== null) {
        rowMsg = bp2.rowMsg;
        colMsg = bp2.colMsg;
        order = buildOrder(grid);
      }
      state.refreshAt += 2000;
      if (budget.lineAnalyses > budget.limit) {
        state.aborted = true;
        return null;
      }
    }
    // First unfixed cell in the current order (scan is O(cells) per node).
    let cell = -1;
    for (let i = 0; i < order.length; i++) {
      if (grid[order[i]] === -1) {
        cell = order[i];
        break;
      }
    }
    if (cell === -1) {
      if (!gridComplete(grid)) return null;
      return gridValid(puzzle, grid) ? grid : null;
    }
    const r = Math.floor(cell / w);
    const c = cell % w;
    const first = prefVal(r, c);
    for (let t = 0; t < 2; t++) {
      const v = t === 0 ? first : 1 - first;
      const g2 = new Int8Array(grid);
      g2[cell] = v;
      if (!propagate(puzzle, g2, budget, { r, c })) {
        if (budget.lineAnalyses > budget.limit) {
          state.aborted = true;
          return null;
        }
        continue;
      }
      const res = dfs(g2);
      if (res !== null) return res;
      if (state.aborted) return null;
    }
    return null;
  };

  const start = new Int8Array(w * h).fill(-1);
  if (!propagate(puzzle, start, budget)) {
    // Root contradiction (should not happen: a solution is planted). Fall back
    // to the belief-sign grid so the instance is still answered in format.
    return { grid: fallbackGrid(puzzle, rowMsg, colMsg), solved: false, nodes: 0 };
  }
  if (gridComplete(start)) {
    return {
      grid: start,
      solved: gridValid(puzzle, start),
      nodes: 0,
    };
  }
  const solved = dfs(start);
  if (solved !== null) {
    return { grid: solved, solved: true, nodes: state.nodes };
  }
  if (state.aborted) {
    return { grid: fallbackGrid(puzzle, rowMsg, colMsg), solved: false, nodes: state.nodes };
  }
  return { grid: fallbackGrid(puzzle, rowMsg, colMsg), solved: false, nodes: state.nodes };
}

function fallbackGrid(
  puzzle: Puzzle,
  rowMsg: Float64Array[] | null,
  colMsg: Float64Array[] | null,
): Int8Array {
  const { w, h } = puzzle;
  const grid = new Int8Array(w * h);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const b = rowMsg === null ? 0 : rowMsg[r][c] + colMsg[r][c];
      grid[r * w + c] = b >= 0 ? 1 : 0;
    }
  }
  return grid;
}

// ---------------------------------------------------------------------------
// Main: solve i001..i010 in one run, one shared work budget. Always writes a
// format-valid solution.txt for every instance, even on failure.
// ---------------------------------------------------------------------------
function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const budget = { lineAnalyses: 0, limit: 400000 };
  const ids: string[] = [];
  for (let i = 1; i <= 10; i++) {
    ids.push("i" + String(i).padStart(3, "0"));
  }
  for (const id of ids) {
    const inFile = path.join(inputDir, id, "puzzle.txt");
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    const outFile = path.join(outDir, "solution.txt");
    let text: string;
    try {
      text = fs.readFileSync(inFile, "utf8");
    } catch {
      // Missing input: write an empty-format grid of the smallest size.
      fs.writeFileSync(outFile, ".\n");
      continue;
    }
    const puzzle = parsePuzzle(text);
    const { w, h } = puzzle;
    let grid: Int8Array;
    try {
      const res = solvePuzzle(puzzle, budget);
      grid = res.grid;
    } catch {
      grid = fallbackGrid(puzzle, null, null);
    }
    const lines: string[] = [];
    for (let r = 0; r < h; r++) {
      let s = "";
      for (let c = 0; c < w; c++) {
        s += grid[r * w + c] === 1 ? "#" : ".";
      }
      lines.push(s);
    }
    fs.writeFileSync(outFile, lines.join("\n") + "\n");
  }
}

main();
