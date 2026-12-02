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
//
// The dynamic-programming tables and line buffers are reused across calls
// (module-level scratch), so a search node costs work, not allocation.

import fs from "node:fs";
import path from "node:path";

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";
const IDS = ["i001", "i002", "i003", "i004", "i005", "i006", "i007", "i008", "i009", "i010"];
const TOTAL_BUDGET = 600000;
const MIN_SHARE = 60000;
const MAX_LINE_PLACEMENTS = 24;
const ABORT = {};

// Scratch buffers, reused by every line solve. Sized far above the
// competition's 70-a-side maximum; a line past this size is left alone.
const MAXD = 512;
const FBUF = new Uint8Array((MAXD + 1) * (MAXD + 1));
const BBUF = new Uint8Array((MAXD + 1) * (MAXD + 1));
const EMPTY_PREF = new Int32Array(MAXD + 1);
const DIFF = new Int32Array(MAXD + 1);
const CANFILL = new Uint8Array(MAXD + 1);
const LINE = new Int8Array(MAXD);
const CUR_STARTS = new Int16Array(MAXD);
// Flat storage for up to 25 placements of one line (25 x 70 starts).
const PLBUF = new Int16Array((MAX_LINE_PLACEMENTS + 1) * MAXD);
const BESTBUF = new Int16Array((MAX_LINE_PLACEMENTS + 1) * MAXD);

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

// Solve one line in place (first n entries of cells). Returns
// { changed, contradiction }.
function solveLine(cells, n, clues) {
  const k = clues.length;
  if (n > MAXD || k > MAXD) return { changed: false, contradiction: false };
  const stride = k + 1;

  // Prefix counts of known-empty cells, so "no empty cell in [s, e)" is O(1).
  EMPTY_PREF[0] = 0;
  for (let i = 0; i < n; i++) EMPTY_PREF[i + 1] = EMPTY_PREF[i] + (cells[i] === EMPTY ? 1 : 0);
  const blockFree = (s, e) => EMPTY_PREF[e] - EMPTY_PREF[s] === 0;

  // Forward pass: F[p][j] is true when the first j blocks fit inside the
  // first p cells while covering every known-filled cell among them.
  FBUF.fill(0, 0, (n + 1) * stride);
  FBUF[0] = 1;
  for (let p = 1; p <= n; p++) {
    FBUF[p * stride] = FBUF[(p - 1) * stride] && cells[p - 1] !== FILLED ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const L = clues[j - 1];
    for (let p = 1; p <= n; p++) {
      let ok = FBUF[(p - 1) * stride + j] && cells[p - 1] !== FILLED ? 1 : 0;
      if (!ok) {
        const s = p - L;
        if (s >= 0 && blockFree(s, p)) {
          if (s === 0) ok = FBUF[j - 1];
          else if (cells[s - 1] !== FILLED) ok = FBUF[(s - 1) * stride + j - 1];
        }
      }
      FBUF[p * stride + j] = ok;
    }
  }
  if (!FBUF[n * stride + k]) return { changed: false, contradiction: true };

  // Backward pass: B[p][j] is true when blocks j..k-1 fit inside cells
  // [p, n) while covering every known-filled cell among them.
  BBUF.fill(0, 0, (n + 1) * stride);
  BBUF[n * stride + k] = 1;
  for (let p = n - 1; p >= 0; p--) {
    BBUF[p * stride + k] = BBUF[(p + 1) * stride + k] && cells[p] !== FILLED ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const L = clues[j];
    for (let p = n - 1; p >= 0; p--) {
      let ok = BBUF[(p + 1) * stride + j] && cells[p] !== FILLED ? 1 : 0;
      if (!ok) {
        const e = p + L;
        if (e <= n && blockFree(p, e)) {
          if (e === n) ok = BBUF[n * stride + j + 1];
          else if (cells[e] !== FILLED) ok = BBUF[(e + 1) * stride + j + 1];
        }
      }
      BBUF[p * stride + j] = ok;
    }
  }

  // A cell can be filled when some block covering it has a consistent
  // prefix before it and suffix after it. Mark all such cells at once
  // with a difference array over block starts.
  DIFF.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const L = clues[j];
    for (let s = 0; s + L <= n; s++) {
      if (!blockFree(s, s + L)) continue;
      const e = s + L;
      const pre = s === 0 ? FBUF[j] : cells[s - 1] !== FILLED && FBUF[(s - 1) * stride + j];
      if (!pre) continue;
      const post = e === n ? BBUF[n * stride + j + 1] : cells[e] !== FILLED && BBUF[(e + 1) * stride + j + 1];
      if (!post) continue;
      DIFF[s] += 1;
      DIFF[e] -= 1;
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += DIFF[i];
    CANFILL[i] = run > 0 ? 1 : 0;
  }

  let changed = false;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    // A cell can be empty when some split puts j blocks before it and the
    // rest after it, with the cell itself empty.
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (FBUF[i * stride + j] && BBUF[(i + 1) * stride + j]) {
        canEmpty = true;
        break;
      }
    }
    if (!CANFILL[i] && !canEmpty) return { changed, contradiction: true };
    if (CANFILL[i] && !canEmpty) {
      cells[i] = FILLED;
      changed = true;
    } else if (canEmpty && !CANFILL[i]) {
      cells[i] = EMPTY;
      changed = true;
    }
  }
  return { changed, contradiction: false };
}

// Count the placements of a line's blocks that are consistent with the
// known cells, writing their block starts flat into outBuf (count * k
// entries). Stops early once more than `cap` placements have been found,
// and returns the count found (cap + 1 at most when capped).
function enumeratePlacements(cells, n, clues, cap, outBuf) {
  const k = clues.length;
  let count = 0;
  const sufLen = new Array(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) sufLen[j] = sufLen[j + 1] + clues[j];
  const rec = (j, pos) => {
    if (count > cap) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (cells[i] === FILLED) return;
      for (let t = 0; t < k; t++) outBuf[count * k + t] = CUR_STARTS[t];
      count += 1;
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
      CUR_STARTS[j] = s;
      rec(j + 1, after + 1);
      if (count > cap) return;
    }
  };
  rec(0, 0);
  return count;
}

// Write one placement into a line: block cells filled, everything else empty.
// The placement's starts are the k entries at flat[startOff..].
function applyPlacement(cells, n, clues, flat, startOff) {
  for (let i = 0; i < n; i++) cells[i] = EMPTY;
  for (let j = 0; j < clues.length; j++) {
    const s = flat[startOff + j];
    for (let c = s; c < s + clues[j]; c++) cells[c] = FILLED;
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
      const line = LINE.subarray(0, w);
      for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
      const res = solveLine(line, w, rows[r]);
      counter.steps += 1;
      if (counter.steps > counter.limit) return -2;
      if (res.contradiction) return -1;
      if (res.changed) {
        for (let c = 0; c < w; c++) grid[r * w + c] = line[c];
        changed = true;
      }
    }
    for (let c = 0; c < w; c++) {
      const line = LINE.subarray(0, h);
      for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
      const res = solveLine(line, h, cols[c]);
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
  // The best line's placements are kept in BESTBUF; PLBUF is reused per line.
  let bestCount = 0;
  let bestK = 0;
  let bestIsRow = false;
  let bestIndex = -1;
  const scanLine = (line, n, clues, isRow, index) => {
    if (bestCount === 2) return;
    const k = clues.length;
    const count = enumeratePlacements(line, n, clues, MAX_LINE_PLACEMENTS, PLBUF);
    counter.steps += 1;
    if (count < 2 || count > MAX_LINE_PLACEMENTS) return;
    if (bestCount === 0 || count < bestCount) {
      for (let t = 0; t < count * k; t++) BESTBUF[t] = PLBUF[t];
      bestCount = count;
      bestK = k;
      bestIsRow = isRow;
      bestIndex = index;
    }
  };
  for (let r = 0; r < h; r++) {
    const line = LINE.subarray(0, w);
    for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
    scanLine(line, w, rows[r], true, r);
    if (counter.steps > counter.limit) return ABORT;
  }
  for (let c = 0; c < w; c++) {
    const line = LINE.subarray(0, h);
    for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
    scanLine(line, h, cols[c], false, c);
    if (counter.steps > counter.limit) return ABORT;
  }
  if (bestCount > 0) {
    const clues = bestIsRow ? rows[bestIndex] : cols[bestIndex];
    // Copy the placements out: the recursive search below reuses BESTBUF.
    const placements = Array.from(BESTBUF.subarray(0, bestCount * bestK));
    for (let p = 0; p < bestCount; p++) {
      const next = grid.slice();
      if (bestIsRow) {
        const line = LINE.subarray(0, w);
        for (let c = 0; c < w; c++) line[c] = next[bestIndex * w + c];
        applyPlacement(line, w, clues, placements, p * bestK);
        for (let c = 0; c < w; c++) next[bestIndex * w + c] = line[c];
      } else {
        const line = LINE.subarray(0, h);
        for (let r = 0; r < h; r++) line[r] = next[r * w + bestIndex];
        applyPlacement(line, h, clues, placements, p * bestK);
        for (let r = 0; r < h; r++) next[r * w + bestIndex] = line[r];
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
  const grid = new Int8Array(puzzle.w * puzzle.h).fill(UNKNOWN);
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
