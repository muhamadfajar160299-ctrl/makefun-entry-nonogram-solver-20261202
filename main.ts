// main.ts — Nonogram solver for make.fun "Build the best nonogram solver".
// Plain JavaScript in a .ts file (Node 22 runs it as-is; no TS-only syntax).
// No dependencies, no clock reads, no randomness, no network.
// Reads MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, falling back to /input and /output.
// Never depends on the working directory; never deletes the output directory.
//
// Method: line propagation plus bounded search, under a fixed per-puzzle
// work budget (never a wall-clock cut-off, so two runs are byte-identical).
// A line is solved with a forward pass and a backward pass over block
// placements: the forward pass records, for every cell position and every
// count of placed blocks, whether the blocks so far can fit while covering
// every known-filled cell; the backward pass does the same from the other
// end. A cell that cannot be empty in any placement consistent with both
// passes is forced filled; a cell that cannot be filled in any such
// placement is forced empty; a line with no consistent placement is a
// contradiction. Propagation repeats over every row and column until a
// full pass changes nothing. At a stall, search branches on the line with
// the fewest consistent placements (at most 24), trying each in turn, and
// falls back to the single most constrained unknown cell (filled, then
// empty) when every line has more than 24 placements. A puzzle that
// exhausts its work share is answered with its best partial grid, so every
// instance is always answered in format.

import fs from "node:fs";
import path from "node:path";

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";
const IDS = ["i001", "i002", "i003", "i004", "i005", "i006", "i007", "i008", "i009", "i010"];
const TOTAL_BUDGET = 1000000;
const MIN_SHARE = 50000;
const MAX_LINE_PLACEMENTS = 24;
const ABORT = {};

// Parse one puzzle.txt: line 1 is "W H", then H row clue lines, then W column
// clue lines. A clue line holds space-separated block lengths; an empty line
// or "0" means no blocks.
function parsePuzzle(text) {
  const lines = text.split("\n");
  const head = lines[0].trim().split(/\s+/);
  const w = parseInt(head[0], 10);
  const h = parseInt(head[1], 10);
  const parseClue = (line) => {
    const t = (line || "").trim();
    if (t === "" || t === "0") return [];
    return t.split(/\s+/).map((x) => parseInt(x, 10)).filter((x) => x > 0);
  };
  const rows = [];
  for (let r = 0; r < h; r++) rows.push(parseClue(lines[1 + r]));
  const cols = [];
  for (let c = 0; c < w; c++) cols.push(parseClue(lines[1 + h + c]));
  return { w, h, rows, cols };
}

// Solve one line in place. Returns { changed, contradiction }.
function solveLine(cells, clues) {
  const n = cells.length;
  const k = clues.length;

  // Prefix counts of known-empty cells, so "no empty cell in [s, e)" is O(1).
  const emptyPref = new Array(n + 1).fill(0);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  const blockFree = (s, e) => emptyPref[e] - emptyPref[s] === 0;

  // Forward pass: F[p][j] is true when the first j blocks fit inside the
  // first p cells while covering every known-filled cell among them.
  const F = [];
  for (let p = 0; p <= n; p++) F.push(new Array(k + 1).fill(false));
  F[0][0] = true;
  for (let p = 1; p <= n; p++) F[p][0] = F[p - 1][0] && cells[p - 1] !== FILLED;
  for (let j = 1; j <= k; j++) {
    const L = clues[j - 1];
    for (let p = 1; p <= n; p++) {
      let ok = F[p - 1][j] && cells[p - 1] !== FILLED;
      if (!ok) {
        const s = p - L;
        if (s >= 0 && blockFree(s, p)) {
          if (s === 0) ok = F[0][j - 1];
          else if (cells[s - 1] !== FILLED) ok = F[s - 1][j - 1];
        }
      }
      F[p][j] = ok;
    }
  }
  if (!F[n][k]) return { changed: false, contradiction: true };

  // Backward pass: B[p][j] is true when blocks j..k-1 fit inside cells
  // [p, n) while covering every known-filled cell among them.
  const B = [];
  for (let p = 0; p <= n; p++) B.push(new Array(k + 1).fill(false));
  B[n][k] = true;
  for (let p = n - 1; p >= 0; p--) B[p][k] = B[p + 1][k] && cells[p] !== FILLED;
  for (let j = k - 1; j >= 0; j--) {
    const L = clues[j];
    for (let p = n - 1; p >= 0; p--) {
      let ok = B[p + 1][j] && cells[p] !== FILLED;
      if (!ok) {
        const e = p + L;
        if (e <= n && blockFree(p, e)) {
          if (e === n) ok = B[n][j + 1];
          else if (cells[e] !== FILLED) ok = B[e + 1][j + 1];
        }
      }
      B[p][j] = ok;
    }
  }

  // A cell can be filled when some block covering it has a consistent
  // prefix before it and suffix after it. Mark all such cells at once
  // with a difference array over block starts.
  const diff = new Array(n + 1).fill(0);
  for (let j = 0; j < k; j++) {
    const L = clues[j];
    for (let s = 0; s + L <= n; s++) {
      if (!blockFree(s, s + L)) continue;
      const e = s + L;
      const pre = s === 0 ? F[0][j] : cells[s - 1] !== FILLED && F[s - 1][j];
      if (!pre) continue;
      const post = e === n ? B[n][j + 1] : cells[e] !== FILLED && B[e + 1][j + 1];
      if (!post) continue;
      diff[s] += 1;
      diff[e] -= 1;
    }
  }
  const canFill = new Array(n).fill(false);
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diff[i];
    canFill[i] = run > 0;
  }

  let changed = false;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    // A cell can be empty when some split puts j blocks before it and the
    // rest after it, with the cell itself empty.
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (F[i][j] && B[i + 1][j]) {
        canEmpty = true;
        break;
      }
    }
    if (!canFill[i] && !canEmpty) return { changed, contradiction: true };
    if (canFill[i] && !canEmpty) {
      cells[i] = FILLED;
      changed = true;
    } else if (canEmpty && !canFill[i]) {
      cells[i] = EMPTY;
      changed = true;
    }
  }
  return { changed, contradiction: false };
}

// List every placement of a line's blocks that is consistent with the known
// cells, as arrays of block start positions. Stops early once more than
// `cap` placements have been found.
function enumeratePlacements(cells, clues, cap) {
  const n = cells.length;
  const k = clues.length;
  const out = [];
  const starts = new Array(k).fill(0);
  const sufLen = new Array(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) sufLen[j] = sufLen[j + 1] + clues[j];
  const rec = (j, pos) => {
    if (out.length > cap) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (cells[i] === FILLED) return;
      out.push(starts.slice());
      return;
    }
    const L = clues[j];
    const need = sufLen[j] + (k - j - 1);
    for (let s = pos; s + need <= n; s++) {
      let gapOk = true;
      for (let i = pos; i < s; i++) {
        if (cells[i] === FILLED) {
          gapOk = false;
          break;
        }
      }
      if (!gapOk) break;
      let blkOk = true;
      for (let c = s; c < s + L; c++) {
        if (cells[c] === EMPTY) {
          blkOk = false;
          break;
        }
      }
      if (!blkOk) continue;
      const after = s + L;
      if (after < n && cells[after] === FILLED) continue;
      starts[j] = s;
      rec(j + 1, after + 1);
      if (out.length > cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// Write one placement into a line: block cells filled, everything else empty.
function applyPlacement(cells, clues, starts) {
  for (let i = 0; i < cells.length; i++) cells[i] = EMPTY;
  for (let j = 0; j < clues.length; j++) {
    for (let c = starts[j]; c < starts[j] + clues[j]; c++) cells[c] = FILLED;
  }
}

// Repeat the line solver over every row and column until a full pass
// changes nothing. Returns 1 when solved, 0 when stalled with unknowns,
// -1 on contradiction, -2 when the work budget runs out.
function propagate(grid, puzzle, counter) {
  const { w, h, rows, cols } = puzzle;
  let changed = true;
  while (changed) {
    changed = false;
    for (let r = 0; r < h; r++) {
      const line = new Array(w);
      for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
      const res = solveLine(line, rows[r]);
      counter.steps += 1;
      if (counter.steps > counter.limit) return -2;
      if (res.contradiction) return -1;
      if (res.changed) {
        for (let c = 0; c < w; c++) grid[r * w + c] = line[c];
        changed = true;
      }
    }
    for (let c = 0; c < w; c++) {
      const line = new Array(h);
      for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
      const res = solveLine(line, cols[c]);
      counter.steps += 1;
      if (counter.steps > counter.limit) return -2;
      if (res.contradiction) return -1;
      if (res.changed) {
        for (let r = 0; r < h; r++) grid[r * w + c] = line[r];
        changed = true;
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 0;
  return 1;
}

// Recursive search. Returns the solved grid, null on contradiction, or
// ABORT when the work budget runs out (the caller then keeps the partial grid).
function search(grid, puzzle, counter) {
  const status = propagate(grid, puzzle, counter);
  if (status === 1) return grid;
  if (status === -1) return null;
  if (status === -2) return ABORT;
  if (counter.steps > counter.limit) return ABORT;
  const { w, h, rows, cols } = puzzle;

  // Branch on the line with the fewest consistent placements (2 to 24).
  let best = null;
  const scanLine = (line, clues, isRow, index) => {
    if (best !== null && best.placements.length === 2) return;
    const placements = enumeratePlacements(line, clues, MAX_LINE_PLACEMENTS);
    counter.steps += 1;
    if (placements.length === 0) return;
    if (placements.length < 2 || placements.length > MAX_LINE_PLACEMENTS) return;
    if (best === null || placements.length < best.placements.length) {
      best = { placements, isRow, index };
    }
  };
  for (let r = 0; r < h; r++) {
    const line = new Array(w);
    for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
    scanLine(line, rows[r], true, r);
    if (counter.steps > counter.limit) return ABORT;
  }
  for (let c = 0; c < w; c++) {
    const line = new Array(h);
    for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
    scanLine(line, cols[c], false, c);
    if (counter.steps > counter.limit) return ABORT;
  }
  if (best !== null) {
    for (const starts of best.placements) {
      const next = grid.slice();
      if (best.isRow) {
        const line = new Array(w);
        for (let c = 0; c < w; c++) line[c] = next[best.index * w + c];
        applyPlacement(line, rows[best.index], starts);
        for (let c = 0; c < w; c++) next[best.index * w + c] = line[c];
      } else {
        const line = new Array(h);
        for (let r = 0; r < h; r++) line[r] = next[r * w + best.index];
        applyPlacement(line, cols[best.index], starts);
        for (let r = 0; r < h; r++) next[r * w + best.index] = line[r];
      }
      const found = search(next, puzzle, counter);
      if (found === ABORT) return ABORT;
      if (found !== null) return found;
      if (counter.steps > counter.limit) return ABORT;
    }
    return null;
  }

  // No line has 24 or fewer placements: branch on the single most
  // constrained unknown cell — the one whose row and column together have
  // the fewest unknowns left — trying filled, then empty.
  const rowUnknown = new Array(h).fill(0);
  const colUnknown = new Array(w).fill(0);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (grid[r * w + c] === UNKNOWN) {
        rowUnknown[r] += 1;
        colUnknown[c] += 1;
      }
    }
  }
  let cell = -1;
  let cellScore = Infinity;
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (grid[r * w + c] !== UNKNOWN) continue;
      const score = rowUnknown[r] + colUnknown[c];
      if (score < cellScore) {
        cellScore = score;
        cell = r * w + c;
      }
    }
  }
  for (const value of [FILLED, EMPTY]) {
    const next = grid.slice();
    next[cell] = value;
    const found = search(next, puzzle, counter);
    if (found === ABORT) return ABORT;
    if (found !== null) return found;
    if (counter.steps > counter.limit) return ABORT;
  }
  return null;
}

function solvePuzzle(puzzle, budget) {
  const grid = new Array(puzzle.w * puzzle.h).fill(UNKNOWN);
  const counter = { steps: 0, limit: budget };
  const found = search(grid, puzzle, counter);
  if (found !== null && found !== ABORT) return found;
  return grid;
}

function main() {
  const loaded = [];
  let totalCells = 0;
  for (const id of IDS) {
    try {
      const text = fs.readFileSync(path.join(INPUT_DIR, id, "puzzle.txt"), "utf8");
      const puzzle = parsePuzzle(text);
      loaded.push({ id, puzzle });
      totalCells += puzzle.w * puzzle.h;
    } catch (e) {
      loaded.push({ id, puzzle: null });
    }
  }
  for (const { id, puzzle } of loaded) {
    if (puzzle === null) continue;
    const cells = puzzle.w * puzzle.h;
    const share = Math.max(MIN_SHARE, Math.floor((TOTAL_BUDGET * cells) / totalCells));
    const grid = solvePuzzle(puzzle, share);
    const outDir = path.join(OUTPUT_DIR, id);
    fs.mkdirSync(outDir, { recursive: true });
    const lines = [];
    for (let r = 0; r < puzzle.h; r++) {
      let row = "";
      for (let c = 0; c < puzzle.w; c++) row += grid[r * puzzle.w + c] === FILLED ? "#" : ".";
      lines.push(row);
    }
    fs.writeFileSync(path.join(outDir, "solution.txt"), lines.join("\n") + "\n", "utf8");
  }
}

main();
