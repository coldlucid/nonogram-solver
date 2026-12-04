// Original nonogram solver for make.fun nonogram-solver-01.
// Approach: exact line solving by forward/backward dynamic programming,
// propagation to a fixed point, single-cell probing (trial assignment +
// propagation; a contradiction forces the opposite value), then depth-first
// search branching on whole line placements (most constrained line first)
// or on a single cell.
// Determinism: the search is budgeted by WORK (line solves performed),
// never by the wall clock; no clock, environment or randomness is read.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget: counted in line solves, monotonic across the whole run.
// Shared across the set, with a per-puzzle cap so one hard puzzle cannot
// starve the rest. Tuned so the practice set finishes well inside the
// 60 s wall on this machine.
const TOTAL_WORK_BUDGET = 600000;
const PER_PUZZLE_WORK_CAP = 250000;
// Placement enumeration cap per line; branching only on lines with at most
// this many placements.
const ENUM_CAP = 32;
const LINE_BRANCH_MAX = 32;
// How many candidate lines (by fewest unknown cells) to enumerate when
// picking the branch line.
const CANDIDATE_LINES = 8;
// How many unknown cells of the most constrained line to probe per node.
const PROBE_CELLS_PER_NODE = 32;

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parseClue(s: string): number[] {
  const t = s.trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number);
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const head = lines[0].trim().split(/\s+/);
  const w = Number(head[0]);
  const h = Number(head[1]);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(parseClue(lines[1 + r] ?? '0'));
  for (let c = 0; c < w; c++) cols.push(parseClue(lines[1 + h + c] ?? '0'));
  return { w, h, rows, cols };
}

// ---------------------------------------------------------------------------
// Puzzle state: one grid plus propagation queue and reused DP scratch.
// ---------------------------------------------------------------------------
class Solver {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  work: number;
  workCap: number;
  failedReason: string;
  // Reused scratch buffers, sized for the largest line / longest clue.
  maxN: number;
  stride: number;
  bad: Int32Array;
  A: Uint8Array;
  B: Uint8Array;
  C: Uint8Array;
  D: Uint8Array;
  diff: Int32Array;
  forced: Int8Array;
  canEmptyCell: Uint8Array;
  canFillCell: Uint8Array;
  lineBuf: Int8Array;

  constructor(p: Puzzle, workCap: number) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.w * p.h);
    this.work = 0;
    this.workCap = workCap;
    this.failedReason = 'ok';
    this.maxN = Math.max(p.w, p.h);
    let maxK = 0;
    for (const cl of p.rows) maxK = Math.max(maxK, cl.length);
    for (const cl of p.cols) maxK = Math.max(maxK, cl.length);
    this.stride = maxK + 1;
    const cells = (this.maxN + 1) * this.stride;
    this.bad = new Int32Array(this.maxN + 1);
    this.A = new Uint8Array(cells);
    this.B = new Uint8Array(cells);
    this.C = new Uint8Array(cells);
    this.D = new Uint8Array(cells);
    this.diff = new Int32Array(this.maxN + 1);
    this.forced = new Int8Array(this.maxN);
    this.canEmptyCell = new Uint8Array(this.maxN);
    this.canFillCell = new Uint8Array(this.maxN);
    this.lineBuf = new Int8Array(this.maxN);
  }

  rowCells(r: number): Int8Array {
    const buf = this.lineBuf;
    for (let c = 0; c < this.w; c++) buf[c] = this.grid[r * this.w + c];
    return buf.subarray(0, this.w);
  }

  colCells(c: number): Int8Array {
    const buf = this.lineBuf;
    for (let r = 0; r < this.h; r++) buf[r] = this.grid[r * this.w + c];
    return buf.subarray(0, this.h);
  }

  // Exact line solve by forward/backward DP.
  // A[i][j]: prefix cells[0..i) satisfiable with j blocks, cell i-1 empty
  // (or i == 0). B[i][j]: same prefix, block j ends exactly at i-1.
  // C[i][j]: suffix cells[i..n) satisfiable with blocks j..k-1, cell i
  // empty (or i == n). D[i][j]: same suffix, block j starts exactly at i.
  // A cell can be empty iff some split (prefix with j blocks, suffix with
  // the rest) fits around it; it can be filled iff some block covering it
  // fits between a gap-ended prefix and a gap-started suffix.
  // Returns the forced values, or null on contradiction. The returned
  // array is this.forced, valid until the next solveLine call.
  solveLine(cells: Int8Array, clue: number[]): Int8Array | null {
    const n = cells.length;
    const k = clue.length;
    const S = this.stride;
    const A = this.A;
    const B = this.B;
    const C = this.C;
    const D = this.D;
    const bad = this.bad;
    for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (cells[i] === EMPTY ? 1 : 0);
    const fillOk = (a: number, b: number): boolean => bad[b] - bad[a] === 0;
    A.fill(0, 0, (n + 1) * S);
    B.fill(0, 0, (n + 1) * S);
    C.fill(0, 0, (n + 1) * S);
    D.fill(0, 0, (n + 1) * S);
    A[0] = 1;
    for (let i = 1; i <= n; i++) {
      const canEmpty = cells[i - 1] !== FILLED;
      const base = i * S;
      const prev = (i - 1) * S;
      for (let j = 0; j <= k; j++) {
        if (canEmpty && (A[prev + j] || B[prev + j])) A[base + j] = 1;
        if (j > 0) {
          const len = clue[j - 1];
          if (i >= len && fillOk(i - len, i) && A[(i - len) * S + (j - 1)]) {
            B[base + j] = 1;
          }
        }
      }
    }
    if (!A[n * S + k] && !B[n * S + k]) return null;
    C[n * S + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const canEmpty = cells[i] !== FILLED;
      const base = i * S;
      const next = (i + 1) * S;
      for (let j = 0; j <= k; j++) {
        if (canEmpty && (C[next + j] || D[next + j])) C[base + j] = 1;
        if (j < k) {
          const len = clue[j];
          if (i + len <= n && fillOk(i, i + len) && C[(i + len) * S + (j + 1)]) {
            D[base + j] = 1;
          }
        }
      }
    }
    const forced = this.forced;
    const canEmptyCell = this.canEmptyCell;
    const canFillCell = this.canFillCell;
    canEmptyCell.fill(0, 0, n);
    canFillCell.fill(0, 0, n);
    for (let p = 0; p < n; p++) {
      const aRow = p * S;
      const cRow = (p + 1) * S;
      for (let j = 0; j <= k; j++) {
        if ((A[aRow + j] || B[aRow + j]) && (C[cRow + j] || D[cRow + j])) {
          canEmptyCell[p] = 1;
          break;
        }
      }
    }
    const diff = this.diff;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      diff.fill(0, 0, n + 1);
      for (let s = 0; s + len <= n; s++) {
        if (A[s * S + j] && fillOk(s, s + len) && C[(s + len) * S + (j + 1)]) {
          diff[s] += 1;
          diff[s + len] -= 1;
        }
      }
      let run = 0;
      for (let p = 0; p < n; p++) {
        run += diff[p];
        if (run > 0) canFillCell[p] = 1;
      }
    }
    for (let p = 0; p < n; p++) {
      const f = canFillCell[p];
      const e = canEmptyCell[p];
      if (f && e) forced[p] = UNKNOWN;
      else if (f) forced[p] = FILLED;
      else if (e) forced[p] = EMPTY;
      else return null;
    }
    return forced;
  }

  // Propagate line solving to a fixed point, starting from the dirty lines
  // given (ids 0..h-1 rows, h..h+w-1 columns). False on contradiction or
  // when the work cap is hit; this.failedReason says which.
  propagate(seedDirty: number[]): boolean {
    const queue: number[] = seedDirty.slice();
    const inQueue = new Uint8Array(this.h + this.w);
    for (const id of queue) inQueue[id] = 1;
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++];
      inQueue[id] = 0;
      let forced: Int8Array | null;
      let len: number;
      let isRow: boolean;
      if (id < this.h) {
        len = this.w;
        isRow = true;
        forced = this.solveLine(this.rowCells(id), this.rows[id]);
      } else {
        len = this.h;
        isRow = false;
        forced = this.solveLine(this.colCells(id - this.h), this.cols[id - this.h]);
      }
      this.work++;
      if (this.work > this.workCap) {
        this.failedReason = 'cap';
        return false;
      }
      if (forced === null) {
        this.failedReason = 'contradiction';
        return false;
      }
      for (let i = 0; i < len; i++) {
        const v = forced[i];
        if (v === UNKNOWN) continue;
        let idx: number;
        let cross: number;
        if (isRow) {
          idx = id * this.w + i;
          cross = this.h + i;
        } else {
          idx = i * this.w + (id - this.h);
          cross = i;
        }
        if (this.grid[idx] === UNKNOWN) {
          this.grid[idx] = v;
          if (!inQueue[cross]) {
            inQueue[cross] = 1;
            queue.push(cross);
          }
        } else if (this.grid[idx] !== v) {
          this.failedReason = 'contradiction';
          return false;
        }
      }
    }
    this.failedReason = 'ok';
    return true;
  }

  allKnown(): boolean {
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === UNKNOWN) return false;
    }
    return true;
  }

  unknownCounts(): { rowU: Int32Array; colU: Int32Array } {
    const rowU = new Int32Array(this.h);
    const colU = new Int32Array(this.w);
    for (let r = 0; r < this.h; r++) {
      for (let c = 0; c < this.w; c++) {
        if (this.grid[r * this.w + c] === UNKNOWN) {
          rowU[r]++;
          colU[c]++;
        }
      }
    }
    return { rowU, colU };
  }

  // Enumerate placements of a line consistent with known cells, up to
  // ENUM_CAP + 1 entries (the extra entry signals "more than cap").
  enumeratePlacements(cells: Int8Array, clue: number[]): Int8Array[] {
    const n = cells.length;
    const k = clue.length;
    const out: Int8Array[] = [];
    const cur = new Int8Array(n);
    cur.fill(EMPTY);
    const suffixLen = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) suffixLen[j] = suffixLen[j + 1] + clue[j] + 1;
    function rec(j: number, prevEnd: number): void {
      if (out.length > ENUM_CAP) return;
      if (j === k) {
        for (let i = prevEnd; i < n; i++) if (cells[i] === FILLED) return;
        out.push(cur.slice());
        return;
      }
      const len = clue[j];
      // Last start so the remaining blocks still fit: they need
      // suffixLen[j+1] cells including one gap each, minus the trailing
      // gap the final block does not need.
      const last = n - len - Math.max(0, suffixLen[j + 1] - 1);
      for (let s = prevEnd; s <= last; s++) {
        let ok = true;
        for (let i = prevEnd; i < s; i++) {
          if (cells[i] === FILLED) {
            ok = false;
            break;
          }
        }
        if (!ok) break; // a filled cell in the gap kills all later starts
        for (let i = s; i < s + len; i++) {
          if (cells[i] === EMPTY) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        rec(j + 1, s + len + 1);
        for (let i = s; i < s + len; i++) cur[i] = EMPTY;
        if (out.length > ENUM_CAP) return;
        // If cells[s] is filled, the block must cover it: later starts
        // leave it in the gap, so stop.
        if (cells[s] === FILLED) break;
      }
    }
    rec(0, 0);
    return out;
  }

  // Trial: set cell (r, c) to v on a copy, propagate, restore.
  // Returns 'ok' (consistent), 'contradiction', or 'cap'.
  trial(r: number, c: number, v: number): string {
    const idx = r * this.w + c;
    const saved = this.grid.slice();
    this.grid[idx] = v;
    const ok = this.propagate([r, this.h + c]);
    const reason = this.failedReason;
    this.grid.set(saved);
    if (ok) return 'ok';
    return reason === 'cap' ? 'cap' : 'contradiction';
  }

  // Probe every unknown cell once (row-major order by increasing
  // rowU + colU): trial both values; a value that contradicts forces the
  // other value in the real grid. One sweep; the caller repeats while it
  // reports progress. Returns 'solved', 'progress', 'none', 'fail', 'cap'.
  probeAll(): string {
    const { rowU, colU } = this.unknownCounts();
    const cells: number[] = [];
    for (let r = 0; r < this.h; r++) {
      for (let c = 0; c < this.w; c++) {
        if (this.grid[r * this.w + c] === UNKNOWN) cells.push(r * this.w + c);
      }
    }
    cells.sort((a, b) => {
      const ra = Math.floor(a / this.w);
      const ca = a % this.w;
      const rb = Math.floor(b / this.w);
      const cb = b % this.w;
      const sa = rowU[ra] + colU[ca];
      const sb = rowU[rb] + colU[cb];
      return sa - sb || a - b;
    });
    let progress = false;
    for (const idx of cells) {
      if (this.grid[idx] !== UNKNOWN) continue;
      const r = Math.floor(idx / this.w);
      const c = idx % this.w;
      const tFill = this.trial(r, c, FILLED);
      if (tFill === 'cap') return 'cap';
      if (tFill === 'contradiction') {
        this.grid[idx] = EMPTY;
        if (!this.propagate([r, this.h + c])) {
          return this.failedReason === 'cap' ? 'cap' : 'fail';
        }
        progress = true;
        if (this.allKnown()) return 'solved';
        continue;
      }
      const tEmpty = this.trial(r, c, EMPTY);
      if (tEmpty === 'cap') return 'cap';
      if (tEmpty === 'contradiction') {
        this.grid[idx] = FILLED;
        if (!this.propagate([r, this.h + c])) {
          return this.failedReason === 'cap' ? 'cap' : 'fail';
        }
        progress = true;
        if (this.allKnown()) return 'solved';
      }
      if (this.work > this.workCap) return 'cap';
    }
    return progress ? 'progress' : 'none';
  }

  // Probe the unknown cells of the most constrained line (fewest unknown
  // cells, ties by lowest index): for each, trial both values; a value
  // that contradicts forces the other value in the real grid.
  // Returns 'solved', 'progress', 'none', 'fail' (contradiction), 'cap'.
  probeNode(): string {
    const { rowU, colU } = this.unknownCounts();
    let bestRow = -1;
    let bestRowU = Infinity;
    for (let r = 0; r < this.h; r++) {
      if (rowU[r] > 0 && rowU[r] < bestRowU) {
        bestRowU = rowU[r];
        bestRow = r;
      }
    }
    let bestCol = -1;
    let bestColU = Infinity;
    for (let c = 0; c < this.w; c++) {
      if (colU[c] > 0 && colU[c] < bestColU) {
        bestColU = colU[c];
        bestCol = c;
      }
    }
    if (bestRow < 0 && bestCol < 0) return 'solved';
    const isRow = bestCol < 0 || (bestRow >= 0 && bestRowU <= bestColU);
    const cells: number[] = [];
    if (isRow) {
      for (let c = 0; c < this.w && cells.length < PROBE_CELLS_PER_NODE; c++) {
        if (this.grid[bestRow * this.w + c] === UNKNOWN) cells.push(c);
      }
    } else {
      for (let r = 0; r < this.h && cells.length < PROBE_CELLS_PER_NODE; r++) {
        if (this.grid[r * this.w + bestCol] === UNKNOWN) cells.push(r);
      }
    }
    let progress = false;
    for (const pos of cells) {
      const r = isRow ? bestRow : pos;
      const c = isRow ? pos : bestCol;
      const idx = r * this.w + c;
      if (this.grid[idx] !== UNKNOWN) continue;
      const tFill = this.trial(r, c, FILLED);
      if (tFill === 'cap') return 'cap';
      if (tFill === 'contradiction') {
        this.grid[idx] = EMPTY;
        if (!this.propagate([r, this.h + c])) {
          return this.failedReason === 'cap' ? 'cap' : 'fail';
        }
        progress = true;
        continue;
      }
      const tEmpty = this.trial(r, c, EMPTY);
      if (tEmpty === 'cap') return 'cap';
      if (tEmpty === 'contradiction') {
        this.grid[idx] = FILLED;
        if (!this.propagate([r, this.h + c])) {
          return this.failedReason === 'cap' ? 'cap' : 'fail';
        }
        progress = true;
      }
      if (this.work > this.workCap) return 'cap';
    }
    return progress ? 'progress' : 'none';
  }

  // Depth-first search, propagating only `dirty` lines first. Returns true
  // when a full solution is in this.grid. Work is monotonic: it is never
  // reset between sibling attempts, so the cap bounds the whole search.
  // At the root (depth 0) every unknown cell is probed before branching.
  search(dirty: number[], depth = 0): boolean {
    if (this.work > this.workCap) return false;
    if (!this.propagate(dirty)) return false;
    if (this.allKnown()) return true;
    if (depth === 0) {
      for (;;) {
        const p = this.probeAll();
        if (p === 'fail' || p === 'cap') return false;
        if (p === 'solved' || this.allKnown()) return true;
        if (p === 'none') break;
        if (this.work > this.workCap) return false;
      }
    }
    // Probe until it stops making progress.
    for (;;) {
      const p = this.probeNode();
      if (p === 'fail' || p === 'cap') return false;
      if (p === 'solved' || this.allKnown()) return true;
      if (p === 'none') break;
      if (this.work > this.workCap) return false;
    }
    if (this.allKnown()) return true;

    // Choose the branch line: among the candidate lines with the fewest
    // unknown cells, the one with the fewest placements.
    const { rowU, colU } = this.unknownCounts();
    const candRows: number[] = [];
    const candCols: number[] = [];
    {
      const rowsIdx: number[] = [];
      for (let r = 0; r < this.h; r++) if (rowU[r] > 0) rowsIdx.push(r);
      rowsIdx.sort((a, b) => rowU[a] - rowU[b] || a - b);
      for (let i = 0; i < Math.min(CANDIDATE_LINES, rowsIdx.length); i++) {
        candRows.push(rowsIdx[i]);
      }
      const colsIdx: number[] = [];
      for (let c = 0; c < this.w; c++) if (colU[c] > 0) colsIdx.push(c);
      colsIdx.sort((a, b) => colU[a] - colU[b] || a - b);
      for (let i = 0; i < Math.min(CANDIDATE_LINES, colsIdx.length); i++) {
        candCols.push(colsIdx[i]);
      }
    }
    let bestId = -1;
    let bestCount = ENUM_CAP + 1;
    let bestPlacements: Int8Array[] | null = null;
    let bestIsRow = true;
    for (const r of candRows) {
      const pls = this.enumeratePlacements(this.rowCells(r), this.rows[r]);
      if (pls.length === 0) return false;
      if (pls.length < bestCount) {
        bestCount = pls.length;
        bestId = r;
        bestPlacements = pls;
        bestIsRow = true;
        if (bestCount <= 1) break;
      }
    }
    if (bestCount > 1) {
      for (const c of candCols) {
        const pls = this.enumeratePlacements(this.colCells(c), this.cols[c]);
        if (pls.length === 0) return false;
        if (pls.length < bestCount) {
          bestCount = pls.length;
          bestId = c;
          bestPlacements = pls;
          bestIsRow = false;
          if (bestCount <= 1) break;
        }
      }
    }

    if (bestPlacements !== null && bestCount <= LINE_BRANCH_MAX) {
      const saved = this.grid.slice();
      const colDirty: number[] = [];
      for (let c = 0; c < this.w; c++) colDirty.push(this.h + c);
      const rowDirty: number[] = [];
      for (let r = 0; r < this.h; r++) rowDirty.push(r);
      for (const pl of bestPlacements) {
        this.grid.set(saved);
        if (bestIsRow) {
          for (let c = 0; c < this.w; c++) this.grid[bestId * this.w + c] = pl[c];
          if (this.search(colDirty, depth + 1)) return true;
        } else {
          for (let r = 0; r < this.h; r++) this.grid[r * this.w + bestId] = pl[r];
          if (this.search(rowDirty, depth + 1)) return true;
        }
        if (this.work > this.workCap) {
          this.grid.set(saved);
          return false;
        }
      }
      this.grid.set(saved);
      return false;
    }

    // Single-cell branch: unknown cell minimising rowU * colU, first in
    // row-major order on ties. FILLED first, then EMPTY.
    let cellR = -1;
    let cellC = -1;
    let cellScore = Infinity;
    for (let r = 0; r < this.h; r++) {
      for (let c = 0; c < this.w; c++) {
        if (this.grid[r * this.w + c] !== UNKNOWN) continue;
        const s = rowU[r] * colU[c];
        if (s < cellScore) {
          cellScore = s;
          cellR = r;
          cellC = c;
        }
      }
    }
    if (cellR < 0) return this.allKnown();
    const idx = cellR * this.w + cellC;
    const saved = this.grid.slice();
    for (const v of [FILLED, EMPTY]) {
      this.grid.set(saved);
      this.grid[idx] = v;
      if (this.search([cellR, this.h + cellC], depth + 1)) return true;
      if (this.work > this.workCap) {
        this.grid.set(saved);
        return false;
      }
    }
    this.grid.set(saved);
    return false;
  }

  toText(): string {
    const lines: string[] = [];
    for (let r = 0; r < this.h; r++) {
      let s = '';
      for (let c = 0; c < this.w; c++) {
        s += this.grid[r * this.w + c] === FILLED ? '#' : '.';
      }
      lines.push(s);
    }
    return lines.join('\n') + '\n';
  }
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  let remaining = TOTAL_WORK_BUDGET;
  for (const id of ids) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    const cap = Math.min(PER_PUZZLE_WORK_CAP, remaining);
    const solver = new Solver(puzzle, cap);
    const allLines: number[] = [];
    for (let i = 0; i < puzzle.h + puzzle.w; i++) allLines.push(i);
    solver.search(allLines);
    remaining -= solver.work;
    if (remaining < 0) remaining = 0;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), solver.toText());
  }
}

main();
