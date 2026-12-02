// Nonogram solver — written from scratch for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
//
// Approach: exact line solving by dynamic programming over block placements
// (forward/backward feasibility, forced cells from the intersection of all
// consistent placements), iterated to a fixed point over rows and columns,
// then depth-first search with propagation. Branching picks the line with the
// fewest consistent placements (counted by a capped DP) and the unknown cell
// whose filled-fraction is closest to one half, trying the majority value
// first. Work is budgeted by counting line solves, never by the clock, so
// two executions on the same input write byte-identical output.
//
// Usage (grader): node /bot/main.ts   (reads /input/<id>/puzzle.txt,
// writes /output/<id>/solution.txt). Locally the input/output roots can be
// overridden with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.
//
// puzzle.txt: "<width> <height>", then one line of block lengths per row,
// then one per column; an empty clue is "0".
// solution.txt: one line per row of '#' (filled) and '.' (empty).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (counts of line solves), never wall-clock time.
// The whole set must finish well inside the 60 s wall on a slower machine.
const FULL_PROBE = process.env.MAKEFUN_FULL_PROBE === '1';
const PROBE_ROUNDS = Number(process.env.MAKEFUN_PROBE_ROUNDS ?? 0);
const VALUE_ORDER = process.env.MAKEFUN_VALUE_ORDER ?? 'majority';
const LINE_PICK = process.env.MAKEFUN_LINE_PICK ?? 'min';
const SEED = Number(process.env.MAKEFUN_SEED ?? 0);
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const PROBE_CELLS = Number(process.env.MAKEFUN_PROBE_CELLS ?? 1000000);
const GLOBAL_LINE_BUDGET = Number(process.env.MAKEFUN_GLOBAL_BUDGET ?? 750000);
const PER_PUZZLE_LINE_BUDGET = Number(process.env.MAKEFUN_PER_PUZZLE_BUDGET ?? 300000);
const COUNT_CAP = 1000000000000;

let lineSolves = 0;
let dfsNodes = 0;
let budgetHit = false;

// Reused scratch buffers for analyzeLine / filledFractions (n <= 70, k <= 70).
const MAXN = 128;
const MAXK = 128;
const BUF_W = MAXN + 1;
const _canFill = new Uint8Array(MAXN);
const _canEmpty = new Uint8Array(MAXN);
const _preFill = new Int32Array(MAXN + 1);
const _preEmpty = new Int32Array(MAXN + 1);
const _pref = new Uint8Array((MAXK + 1) * BUF_W);
const _prefCnt = new Float64Array((MAXK + 1) * BUF_W);
const _suff = new Uint8Array((MAXK + 1) * BUF_W);
const _suffCnt = new Float64Array((MAXK + 1) * BUF_W);
const _diff = new Int32Array(MAXN + 1);
const _forced = new Int8Array(MAXN);
const _frac = new Float64Array(MAXN);

/* ---------------- puzzle parsing ---------------- */

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

/* ---------------- line analysis ----------------
   cells: Int8Array of length n (UNKNOWN/FILLED/EMPTY), clue: number[].
   Returns null on contradiction, else { forced, count } where forced is an
   Int8Array (UNKNOWN where the line leaves the cell open) and count is the
   number of consistent placements, capped at COUNT_CAP. */

function analyzeLine(cells, clue, needCount) {
  lineSolves++;
  if (lineSolves > GLOBAL_LINE_BUDGET) budgetHit = true;
  const n = cells.length;
  const k = clue.length;
  const canFill = _canFill;
  const canEmpty = _canEmpty;
  for (let i = 0; i < n; i++) {
    canFill[i] = cells[i] !== EMPTY ? 1 : 0;
    canEmpty[i] = cells[i] !== FILLED ? 1 : 0;
  }
  // Prefix sums for O(1) range checks.
  const preFill = _preFill;
  const preEmpty = _preEmpty;
  preFill[0] = 0;
  preEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    preFill[i + 1] = preFill[i] + canFill[i];
    preEmpty[i + 1] = preEmpty[i] + canEmpty[i];
  }
  const blockFits = (s, len) => preFill[s + len] - preFill[s] === len;
  const rangeEmpty = (a, b) => preEmpty[b] - preEmpty[a] === b - a;

  // pref[j][i]: first j blocks fit in cells [0..i).
  const W = n + 1;
  const pref = _pref;
  const prefCnt = _prefCnt;
  // pref[0][i]: zero blocks placed, so every cell in [0..i) must be empty-able.
  pref[0] = 1; prefCnt[0] = 1;
  for (let i = 1; i <= n; i++) {
    pref[i] = pref[i - 1] && canEmpty[i - 1] ? 1 : 0;
    prefCnt[i] = pref[i];
  }
  for (let j = 1; j <= k; j++) { pref[j * W] = 0; prefCnt[j * W] = 0; }
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    const row = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      let cnt = 0;
      if (canEmpty[i - 1] && pref[row + i - 1]) { ok = 1; cnt = prefCnt[row + i - 1]; }
      if (i >= b && blockFits(i - b, b)) {
        let before = 0;
        let beforeCnt = 0;
        if (i - b === 0) { before = j === 1 ? 1 : 0; beforeCnt = j === 1 ? 1 : 0; }
        else if (canEmpty[i - b - 1] && pref[prev + i - b - 1]) {
          before = 1; beforeCnt = prefCnt[prev + i - b - 1];
        }
        if (before) { ok = 1; cnt = needCount ? Math.min(COUNT_CAP, cnt + beforeCnt) : 1; }
      }
      pref[row + i] = ok;
      prefCnt[row + i] = cnt;
    }
  }
  if (!pref[k * W + n]) return null;

  // suff[j][i]: blocks j..k-1 fit in cells [i..n).
  const suff = _suff;
  const suffCnt = _suffCnt;
  // suff[k][i]: no blocks left, so every cell in [i..n) must be empty-able.
  suff[k * W + n] = 1; suffCnt[k * W + n] = 1;
  for (let i = n - 1; i >= 0; i--) {
    suff[k * W + i] = suff[k * W + i + 1] && canEmpty[i] ? 1 : 0;
    suffCnt[k * W + i] = suff[k * W + i];
  }
  for (let j = 0; j < k; j++) { suff[j * W + n] = 0; suffCnt[j * W + n] = 0; }
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    const row = j * W;
    const next = (j + 1) * W;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      let cnt = 0;
      if (canEmpty[i] && suff[row + i + 1]) { ok = 1; cnt = suffCnt[row + i + 1]; }
      if (i + b <= n && blockFits(i, b)) {
        let after = 0;
        let afterCnt = 0;
        if (i + b >= n) { after = j + 1 === k ? 1 : 0; afterCnt = after; }
        else if (canEmpty[i + b] && suff[next + i + b + 1]) {
          after = 1; afterCnt = suffCnt[next + i + b + 1];
        }
        if (after) { ok = 1; cnt = needCount ? Math.min(COUNT_CAP, cnt + afterCnt) : 1; }
      }
      suff[row + i] = ok;
      suffCnt[row + i] = cnt;
    }
  }

  // Feasible starts per block -> possibly-filled cells (difference array).
  const diff = _diff;
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    const prevRow = j * W;
    const nextRow = (j + 1) * W;
    for (let s = 0; s + b <= n; s++) {
      if (!blockFits(s, b)) continue;
      let preOk;
      if (j === 0) preOk = rangeEmpty(0, s);
      else preOk = s > 0 && canEmpty[s - 1] && pref[prevRow + s - 1];
      if (!preOk) continue;
      let sufOk;
      if (s + b >= n) sufOk = j + 1 === k;
      else sufOk = canEmpty[s + b] && suff[nextRow + s + b + 1];
      if (!sufOk) continue;
      diff[s]++;
      diff[s + b]--;
    }
  }
  const forced = _forced;
  for (let i = 0; i < n; i++) forced[i] = UNKNOWN;
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    const maybeFilled = run > 0;
    // Possibly empty: some split of blocks around p.
    let maybeEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (pref[j * W + p] && suff[j * W + p + 1]) { maybeEmpty = true; break; }
    }
    if (cells[p] === FILLED && !maybeFilled) return null;
    if (cells[p] === EMPTY && !maybeEmpty) return null;
    if (cells[p] === UNKNOWN) {
      if (!maybeFilled) forced[p] = EMPTY;
      else if (!maybeEmpty) forced[p] = FILLED;
    }
  }
  return { forced, count: prefCnt[k * W + n] };
}

// Filled-fraction of each unknown cell of a line, for branching: the share
// of consistent placements (capped counts) in which the cell is filled.
// Returns a Float64Array of fractions, or null if the line is contradictory.
function filledFractions(cells, clue) {
  if (!analyzeLine(cells, clue, false)) return null;
  const n = cells.length;
  const k = clue.length;
  const canFill = _canFill;
  const canEmpty = _canEmpty;
  for (let i = 0; i < n; i++) {
    canFill[i] = cells[i] !== EMPTY ? 1 : 0;
    canEmpty[i] = cells[i] !== FILLED ? 1 : 0;
  }
  const preFill = _preFill;
  const preEmpty = _preEmpty;
  preFill[0] = 0;
  preEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    preFill[i + 1] = preFill[i] + canFill[i];
    preEmpty[i + 1] = preEmpty[i] + canEmpty[i];
  }
  const blockFits = (s, len) => preFill[s + len] - preFill[s] === len;
  const rangeEmpty = (a, b) => preEmpty[b] - preEmpty[a] === b - a;
  const W = n + 1;
  const prefCnt = _prefCnt;
  prefCnt[0] = 1;
  for (let i = 1; i <= n; i++) prefCnt[i] = (prefCnt[i - 1] && canEmpty[i - 1]) ? 1 : 0;
  for (let j = 1; j <= k; j++) prefCnt[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    const row = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= n; i++) {
      let cnt = 0;
      if (canEmpty[i - 1]) cnt = prefCnt[row + i - 1];
      if (i >= b && blockFits(i - b, b)) {
        if (i - b === 0) { if (j === 1) cnt = Math.min(COUNT_CAP, cnt + 1); }
        else if (canEmpty[i - b - 1]) cnt = Math.min(COUNT_CAP, cnt + prefCnt[prev + i - b - 1]);
      }
      prefCnt[row + i] = cnt;
    }
  }
  const suffCnt = _suffCnt;
  suffCnt[k * W + n] = 1;
  for (let i = n - 1; i >= 0; i--) suffCnt[k * W + i] = (suffCnt[k * W + i + 1] && canEmpty[i]) ? 1 : 0;
  for (let j = 0; j < k; j++) suffCnt[j * W + n] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    const row = j * W;
    const next = (j + 1) * W;
    for (let i = n - 1; i >= 0; i--) {
      let cnt = 0;
      if (canEmpty[i]) cnt = suffCnt[row + i + 1];
      if (i + b <= n && blockFits(i, b)) {
        if (i + b >= n) { if (j + 1 === k) cnt = Math.min(COUNT_CAP, cnt + 1); }
        else if (canEmpty[i + b]) cnt = Math.min(COUNT_CAP, cnt + suffCnt[next + i + b + 1]);
      }
      suffCnt[row + i] = cnt;
    }
  }
  const total = prefCnt[k * W + n] || 1;
  const frac = _frac;
  for (let p = 0; p < n; p++) frac[p] = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      if (!blockFits(s, b)) continue;
      let preWays;
      if (j === 0) preWays = rangeEmpty(0, s) ? 1 : 0;
      else preWays = s > 0 && canEmpty[s - 1] ? prefCnt[j * W + s - 1] : 0;
      if (!preWays) continue;
      let sufWays;
      if (s + b >= n) sufWays = j + 1 === k ? 1 : 0;
      else sufWays = canEmpty[s + b] ? suffCnt[(j + 1) * W + s + b + 1] : 0;
      if (!sufWays) continue;
      const ways = Math.min(COUNT_CAP, preWays * sufWays);
      for (let p = s; p < s + b; p++) frac[p] += ways;
    }
  }
  for (let p = 0; p < n; p++) frac[p] = Math.min(1, frac[p] / total);
  return frac;
}

/* ---------------- propagation + search ---------------- */

function solvePuzzle(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  const startSolves = lineSolves;
  const grid = new Int8Array(W * H);
  const lineCells = [];
  for (let y = 0; y < H; y++) {
    const idx = new Int32Array(W);
    for (let x = 0; x < W; x++) idx[x] = y * W + x;
    lineCells.push(idx);
  }
  for (let x = 0; x < W; x++) {
    const idx = new Int32Array(H);
    for (let y = 0; y < H; y++) idx[y] = y * W + x;
    lineCells.push(idx);
  }
  const lineClue = [...rows, ...cols];
  const scratch = new Int8Array(Math.max(W, H));

  function readLine(li, out) {
    const idx = lineCells[li];
    for (let i = 0; i < idx.length; i++) out[i] = grid[idx[i]];
    return idx.length;
  }
  const changedCells = [];
  function writeLine(li, forced) {
    const idx = lineCells[li];
    changedCells.length = 0;
    for (let i = 0; i < idx.length; i++) {
      if (forced[i] !== UNKNOWN && grid[idx[i]] === UNKNOWN) {
        grid[idx[i]] = forced[i];
        changedCells.push(idx[i]);
      }
    }
    return changedCells.length > 0;
  }
  function overBudget() {
    return budgetHit || lineSolves - startSolves > PER_PUZZLE_LINE_BUDGET;
  }
  function linesOf(g) {
    return [Math.floor(g / W), H + (g % W)];
  }
  // Propagate to a fixed point. seed: null (every line) or the lines to
  // start from (after a single cell changed, only its row and column can
  // newly contradict). Returns 'solved' | 'stuck' | 'dead' | 'cutoff'.
  function propagate(seed) {
    const queue = [];
    const inQueue = new Uint8Array(lineCells.length);
    const push = (li) => { if (!inQueue[li]) { queue.push(li); inQueue[li] = 1; } };
    if (seed) { for (const li of seed) push(li); }
    else { for (let li = 0; li < lineCells.length; li++) push(li); }
    let head = 0;
    while (head < queue.length) {
      if (overBudget()) return 'cutoff';
      const li = queue[head++];
      inQueue[li] = 0;
      const n = readLine(li, scratch);
      const res = analyzeLine(scratch.subarray(0, n), lineClue[li], false);
      if (!res) return 'dead';
      if (writeLine(li, res.forced)) {
        for (const g of changedCells) {
          push(li < H ? H + (g % W) : Math.floor(g / W));
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  function snapshot() { return grid.slice(); }
  function restore(snap) { grid.set(snap); }
  function hasUnknown() {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return true;
    return false;
  }

  // Pick the branching line (fewest consistent placements) and the unknown
  // cell in it whose filled-fraction is closest to one half. Returns null
  // when there is nothing to branch on, 'dead'/'cutoff' on failure, else
  // { li, cells, pos, val }.
  // Per-puzzle seeded RNG (deterministic: same puzzle + same seed -> same run).
  const rng = mulberry32((SEED * 2654435761 + W * 97 + H * 13 + lineClue.length) >>> 0);
  function selectBranch() {
    let bestLi = -1;
    let bestCount = LINE_PICK === 'max' ? -1 : Infinity;
    let bestCells = null;
    const cands = [];
    for (let li = 0; li < lineCells.length; li++) {
      const n = readLine(li, scratch);
      let hasU = false;
      for (let i = 0; i < n; i++) if (scratch[i] === UNKNOWN) { hasU = true; break; }
      if (!hasU) continue;
      const res = analyzeLine(scratch.subarray(0, n), lineClue[li], true);
      if (!res) return 'dead';
      if (overBudget()) return 'cutoff';
      cands.push([li, res.count, scratch.slice(0, n)]);
      const better = LINE_PICK === 'max' ? res.count > bestCount : res.count < bestCount;
      if (better) {
        bestCount = res.count;
        bestLi = li;
        bestCells = scratch.slice(0, n);
        if (LINE_PICK !== 'max' && bestCount <= 2) break;
      }
    }
    if (bestLi === -1) return null;
    // With a nonzero seed, diversify: pick randomly among lines whose
    // placement count is near the best (within 2x). Seed 0 is the plain
    // deterministic minimum.
    if (SEED !== 0 && cands.length > 1) {
      const near = cands.filter((c) => c[1] <= bestCount * 2 + 1);
      if (near.length > 1) {
        const pick = near[Math.floor(rng() * near.length)];
        bestLi = pick[0];
        bestCount = pick[1];
        bestCells = pick[2];
      }
    }
    const frac = filledFractions(bestCells, lineClue[bestLi]);
    let bestPos = -1;
    let bestScore = Infinity;
    let bestVal = FILLED;
    for (let i = 0; i < bestCells.length; i++) {
      if (bestCells[i] !== UNKNOWN) continue;
      const f = frac ? frac[i] : 0.5;
      const score = Math.abs(f - 0.5);
      if (score < bestScore) {
        bestScore = score;
        bestPos = i;
        bestVal = f >= 0.5 ? FILLED : EMPTY;
      }
    }
    if (bestPos === -1) return null;
    return { li: bestLi, cells: bestCells, pos: bestPos, val: bestVal };
  }

  // Lookahead data from the latest probe: grid index -> { f, e }, the
  // number of cells a trial propagation assigned when the cell was set to
  // FILLED / EMPTY. Used to pick the branch cell.
  let probeInfo = new Map();

  // Probe a list of grid cells: try both values with propagation. A value
  // that contradicts forces the other one; a cell assigned the same value
  // by both trials is forced too. Returns 'solved' when a trial (or the
  // forced cells it learned) completes the grid, 'dead' / 'cutoff' on
  // failure, 'none' when probing learned nothing, or the propagate status
  // ('stuck') after applying what it learned.
  function probeCells(list) {
    const forcedList = [];
    probeInfo = new Map();
    for (const g of list) {
      if (grid[g] !== UNKNOWN) continue;
      const seed = linesOf(g);
      const diffs = {};
      let contradicted = false;
      for (const v of [FILLED, EMPTY]) {
        const snap = snapshot();
        grid[g] = v;
        const st = propagate(seed);
        if (st === 'solved') return 'solved';
        if (st === 'cutoff') { restore(snap); return 'cutoff'; }
        if (st === 'dead') {
          forcedList.push([g, v === FILLED ? EMPTY : FILLED]);
          contradicted = true;
          restore(snap);
          break;
        }
        const diff = [];
        for (let c = 0; c < grid.length; c++) {
          if (grid[c] !== snap[c]) diff.push([c, grid[c]]);
        }
        diffs[v] = diff;
        restore(snap);
      }
      if (contradicted) continue;
      if (overBudget()) return 'cutoff';
      const emptyMap = new Map(diffs[EMPTY]);
      for (const [c, v] of diffs[FILLED]) {
        if (emptyMap.get(c) === v) forcedList.push([c, v]);
      }
      probeInfo.set(g, { f: diffs[FILLED].length, e: diffs[EMPTY].length });
    }
    if (forcedList.length === 0) return 'none';
    const seen = new Set();
    const seed = [];
    for (const [g, v] of forcedList) {
      if (seen.has(g)) continue;
      seen.add(g);
      if (grid[g] !== UNKNOWN && grid[g] !== v) return 'dead';
      grid[g] = v;
      seed.push(Math.floor(g / W), H + (g % W));
    }
    return propagate(seed);
  }

  // Probe every unknown cell of line li (a wrapper around probeCells).
  function probe(li) {
    const idx = lineCells[li];
    const n = readLine(li, scratch);
    const cells = scratch.slice(0, n);
    const list = [];
    let probed = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] !== UNKNOWN) continue;
      if (probed >= PROBE_CELLS) break;
      probed++;
      list.push(idx[i]);
    }
    return probeCells(list);
  }

  // Full probing: probe every unknown cell in the grid, repeat while it
  // keeps forcing cells. Very strong but expensive; used at the root only.
  function fullProbe() {
    for (let round = 0; round < 3; round++) {
      const unknowns = [];
      for (let c = 0; c < grid.length; c++) if (grid[c] === UNKNOWN) unknowns.push(c);
      if (unknowns.length === 0) return 'solved';
      const pr = probeCells(unknowns);
      if (pr !== 'stuck') return pr;
      if (!hasUnknown()) return 'solved';
    }
    return 'stuck';
  }

  function dfs(changed) {
    dfsNodes++;
    let st = propagate(changed >= 0 ? linesOf(changed) : null);
    if (st === 'solved') return true;
    if (st !== 'stuck') return false;
    if (changed === -1 && FULL_PROBE) {
      const fp = fullProbe();
      if (fp === 'solved') return true;
      if (fp === 'dead' || fp === 'cutoff') return false;
      if (!hasUnknown()) return true;
    }
    // Probing rounds: force cells by trial contradiction and consensus
    // before branching. The last round (which learns nothing) leaves
    // lookahead data for the branch choice.
    for (let round = 0; round < PROBE_ROUNDS; round++) {
      const sel = selectBranch();
      if (sel === 'dead' || sel === 'cutoff') return false;
      if (sel === null) return !hasUnknown();
      const pr = probe(sel.li);
      if (pr === 'solved') return true;
      if (pr === 'dead' || pr === 'cutoff') return false;
      if (pr === 'none') break;
      // pr === 'stuck': probing forced cells and re-propagated; select again.
      if (!hasUnknown()) return true;
    }
    const sel = selectBranch();
    if (sel === 'dead' || sel === 'cutoff') return false;
    if (sel === null) return !hasUnknown();
    // Branch cell: prefer the lookahead winner (both trials propagate a
    // lot); otherwise the cell whose line-local fraction is nearest 1/2.
    let cellIdx = -1;
    let firstVal = FILLED;
    let bestLook = -1;
    for (let i = 0; i < sel.cells.length; i++) {
      if (sel.cells[i] !== UNKNOWN) continue;
      const info = probeInfo.get(lineCells[sel.li][i]);
      if (!info) continue;
      const look = Math.min(info.f, info.e);
      if (look > bestLook) {
        bestLook = look;
        cellIdx = lineCells[sel.li][i];
        const maj = info.f >= info.e ? FILLED : EMPTY;
        firstVal = VALUE_ORDER === 'minority' ? (maj === FILLED ? EMPTY : FILLED) : maj;
      }
    }
    if (cellIdx === -1) {
      cellIdx = lineCells[sel.li][sel.pos];
      firstVal = VALUE_ORDER === 'minority'
        ? (sel.val === FILLED ? EMPTY : FILLED)
        : VALUE_ORDER === 'filled' ? FILLED
        : VALUE_ORDER === 'empty' ? EMPTY
        : sel.val;
    }
    const snap = snapshot();
    for (const v of [firstVal, firstVal === FILLED ? EMPTY : FILLED]) {
      restore(snap);
      grid[cellIdx] = v;
      if (dfs(cellIdx)) return true;
      if (overBudget()) { restore(snap); return false; }
    }
    restore(snap);
    return false;
  }

  const ok = dfs(-1);
  return { grid, solved: ok };
}

/* ---------------- driver ---------------- */

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const solvesBefore = lineSolves;
    const nodesBefore = dfsNodes;
    const { grid, solved } = solvePuzzle(puzzle);
    const solvesUsed = lineSolves - solvesBefore;
    const nodesUsed = dfsNodes - nodesBefore;
    const out = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) {
        const v = grid[y * puzzle.width + x];
        row += v === FILLED ? '#' : '.';
      }
      out.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), out.join('\n') + '\n');
    // A line on stderr only; stdout stays clean and deterministic content
    // does not depend on it.
    process.stderr.write(`${id}: ${solved ? 'solved' : 'unsolved'} (${puzzle.width}x${puzzle.height}) lineSolves=${solvesUsed} dfsNodes=${nodesUsed}\n`);
  }
}

main();
