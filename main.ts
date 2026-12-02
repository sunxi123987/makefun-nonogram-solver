// Nonogram solver, written from scratch for make.fun nonogram-solver-01.
// Strategy: exact DP line solving to a fixed point, then probing (single-cell
// trials), then depth-first search branching on the most constrained line's
// first unknown cell. All budgets are counted in line solves, never wall
// time, so two runs produce byte-identical output.
//
// Usage: node main.ts  (reads MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR,
// defaults /input and /output)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Exact line solver.
// solveLine(line, L, clue, k, out): every placement of the blocks consistent
// with the known cells is weighed; out[c] becomes the value every placement
// agrees on (or stays UNKNOWN). Returns false on contradiction.
// `line` and `out` are Int8Array views of length L; clue is a plain array.
// Scratch buffers are module-level and reused (calls are strictly sequential).
// ---------------------------------------------------------------------------
const MAXL = 256;
const MAXK = 128;
const _prefE = new Int32Array(MAXL + 1);
const _prefF = new Int32Array(MAXL + 1);
const _fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const _bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const _canE = new Uint8Array(MAXL);
const _mark = new Int32Array(MAXL + 1);

function solveLine(line, L, clue, k, out) {
  // Prefix counts of EMPTY / FILLED.
  _prefE[0] = 0;
  _prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    _prefE[i + 1] = _prefE[i] + (line[i] === EMPTY ? 1 : 0);
    _prefF[i + 1] = _prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => _prefE[b] - _prefE[a] === 0;
  const noFilled = (a, b) => _prefF[b] - _prefF[a] === 0;

  const S1 = L + 1;
  // fwd[j*S1+i]: blocks 0..j-1 fit inside [0,i). The DP writes fwd[j][i]
  // for i >= 1 only, so the i = 0 column (always 0 for j >= 1) must be
  // zeroed: the scratch is reused and an older call may have left a 1 there.
  for (let i = 0; i <= L; i++) _fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) _fwd[j * S1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * S1;
    const prev = (j - 1) * S1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (_fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) {
            if (_fwd[s] === 1) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && _fwd[prev + s - 1] === 1) {
            ok = 1;
          }
        }
      }
      _fwd[base + i] = ok;
    }
  }
  if (_fwd[k * S1 + L] !== 1) return false;

  const S2 = L + 2;
  // bwd[j*S2+i]: blocks j..k-1 fit inside [i,L). The DP writes bwd[j][i]
  // for i <= L-1 only, so the i = L column (always 0 for j < k) must be
  // zeroed for the same reuse reason.
  for (let i = 0; i <= L; i++) _bwd[k * S2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) _bwd[j * S2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * S2;
    const next = (j + 1) * S2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && _bwd[base + i + 1] === 1) ok = 1;
      else {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) {
            if (_bwd[k * S2 + e] === 1) ok = 1;
          } else if (e < L && line[e] !== FILLED && _bwd[next + e + 1] === 1) {
            ok = 1;
          }
        }
      }
      _bwd[base + i] = ok;
    }
  }

  // canEmpty[c]: some split point j with the left blocks before c and the
  // right blocks after c.
  for (let c = 0; c < L; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (_fwd[j * S1 + c] === 1 && _bwd[j * S2 + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    _canE[c] = e;
  }
  // canFill via difference array over all valid block placements.
  for (let i = 0; i <= L; i++) _mark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = _fwd[s] === 1;
      else left = s >= 1 && line[s - 1] !== FILLED && _fwd[j * S1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = _bwd[k * S2 + e] === 1;
      else right = e < L && line[e] !== FILLED && _bwd[(j + 1) * S2 + e + 1] === 1;
      if (!right) continue;
      _mark[s]++;
      _mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += _mark[c];
    const f = run > 0;
    const e = _canE[c] === 1;
    if (!f && !e) return false;
    const v = line[c];
    if (v === FILLED) {
      if (!f) return false;
      out[c] = FILLED;
    } else if (v === EMPTY) {
      if (!e) return false;
      out[c] = EMPTY;
    } else {
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle + propagation to a fixed point.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = (l ?? '').trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function lineClueOf(grid, start, step, n) {
  const out = [];
  let r = 0;
  for (let i = 0; i < n; i++) {
    if (grid[start + i * step] === FILLED) r++;
    else if (r > 0) {
      out.push(r);
      r = 0;
    }
  }
  if (r > 0) out.push(r);
  return out;
}

function verify(p, grid) {
  const { width: W, height: H } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClueOf(grid, y * W, 1, W), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!same(lineClueOf(grid, x, W, H), p.cols[x])) return false;
  }
  return true;
}

class Solver {
  constructor(p) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.work = 0; // line solves spent
    this.budget = 0;
    this.out = false; // budget exhausted
    this.nodes = 0; // search nodes visited
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
  }

  // Propagate to a fixed point. dirtyRows/dirtyCols (Uint8Array) limit the
  // first sweep; null means all lines. Returns 'solved' | 'stuck' |
  // 'contradiction'. Mutates grid in place.
  propagate(grid, dirtyRows, dirtyCols) {
    const { p, W, H } = this;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x];
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.out = true;
          return 'stuck';
        }
        if (!solveLine(this.rowBuf, W, p.rows[y], p.rows[y].length, this.rowOut)) {
          return 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x];
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.out = true;
          return 'stuck';
        }
        if (!solveLine(this.colBuf, H, p.cols[x], p.cols[x].length, this.colOut)) {
          return 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(p, grid) ? 'solved' : 'contradiction';
  }

  // Trial: copy grid, set one cell, propagate from that row/col only.
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    const status = this.propagate(g, dr, dc);
    return { grid: g, status };
  }

  // Probing: try every unknown cell both ways; a value that contradicts is
  // ruled out, cells both trials agree on are set. Repeats until a full
  // pass moves nothing. Mutates grid in place.
  probe(grid) {
    let r = this.propagate(grid, null, null);
    if (r !== 'stuck' || this.out) return r;
    const { W, H } = this;
    // Order cells by (row unknowns + col unknowns), ascending, index tie-break.
    const rowU = new Int32Array(H);
    const colU = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
        rowU[y]++;
        colU[x]++;
      }
    }
    const cells = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) cells.push(i);
    }
    cells.sort((a, b) => {
      const sa = rowU[(a / W) | 0] + colU[a % W];
      const sb = rowU[(b / W) | 0] + colU[b % W];
      return sa - sb || a - b;
    });
    for (let moved = true; moved && !this.out; ) {
      moved = false;
      for (let ci = 0; ci < cells.length; ci++) {
        const cell = cells[ci];
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (this.out) return 'stuck';
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (this.out) return 'stuck';
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const s = this.propagate(grid, null, null);
            if (s !== 'stuck') return s;
            if (this.out) return 'stuck';
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // Most constrained line's first unknown cell (rows then columns).
  branchCell(grid) {
    const { W, H } = this;
    let best = -1;
    let bestN = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestN) {
        bestN = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestN) {
        bestN = n;
        best = first;
      }
    }
    return best;
  }

  // Depth-first search. `depth` counts branch decisions from the root.
  // Probing runs at nodes with depth <= PROBE_DEPTH (tuning knob; -1 disables).
  search(grid, depth) {
    if (this.out) return null;
    this.nodes++;
    let status;
    if (depth <= PROBE_DEPTH) {
      status = this.probe(grid);
    } else {
      status = this.propagate(grid, null, null);
    }
    if (this.out) return null;
    if (status === 'contradiction') return null;
    if (status === 'solved') return grid;
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const found = this.search(g, depth + 1);
      if (found) return found;
      if (this.out) return null;
    }
    return null;
  }

  solve(budget) {
    this.budget = budget;
    this.work = 0;
    this.out = false;
    const grid = new Int8Array(this.W * this.H);
    const found = this.search(grid, 0);
    return { grid: found ?? grid, solved: found !== null, work: this.work, out: this.out };
  }
}

// ---------------------------------------------------------------------------
// Driver: one run over the whole set, budgets split by puzzle area.
// ---------------------------------------------------------------------------
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = false;
const dbg = (...a) => {
  if (DEBUG) console.error('[dbg]', ...a);
};

// Total work budget across the set (line solves). Calibrated so a full run
// stays well inside the 60 s wall on a 1-CPU sandbox.
const TOTAL_BUDGET = 520000;
// Probing runs at the root node only (depth 0). The root probe is what
// collapses a probe-friendly puzzle; deeper probing costs a full pass per
// node and is pure waste on the big, probe-dead puzzles.
const PROBE_DEPTH = 0;

function main() {
  const ids = readdirSync(INPUT).sort().filter((id) => {
    try {
      readFileSync(join(INPUT, id, 'puzzle.txt'));
      return true;
    } catch {
      return false;
    }
  });
  const puzzles = ids.map((id) => {
    const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
    return { id, p, area: p.width * p.height };
  });
  // Smallest first: cheap wins bank work for the big ones.
  puzzles.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));
  let remaining = TOTAL_BUDGET;
  const results = new Map();
  for (const q of puzzles) {
    // Per-puzzle work cap by size. Small puzzles need under 1k line solves
    // on practice; medium (40-50) need up to ~60k; big (60-70) are
    // near-unsolvable by line solving + probing + search (the kit's own
    // reference search fails them at 3M work), so they get a bounded
    // lottery ticket instead of the clock.
    const cap = q.area < 1000 ? 30000 : q.area < 2600 ? 100000 : 50000;
    const budget = Math.min(cap, remaining);
    const solver = new Solver(q.p);
    const t0 = DEBUG ? performance.now() : 0;
    const r = solver.solve(Math.max(budget, 1000));
    if (DEBUG) {
      dbg(q.id, `${q.p.width}x${q.p.height}`, 'budget', budget, 'work', r.work, 'nodes', solver.nodes, 'solved', r.solved, 'out', r.out, 'ms', Math.round(performance.now() - t0));
    }
    remaining -= r.work;
    if (remaining < 0) remaining = 0;
    results.set(q.id, r);
  }
  for (const q of puzzles) {
    const r = results.get(q.id);
    const rows = [];
    for (let y = 0; y < q.p.height; y++) {
      let line = '';
      for (let x = 0; x < q.p.width; x++) {
        line += r.grid[y * q.p.width + x] === FILLED ? '#' : '.';
      }
      rows.push(line);
    }
    mkdirSync(join(OUTPUT, q.id), { recursive: true });
    writeFileSync(join(OUTPUT, q.id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

if (process.argv[1] && /main\.ts$/.test(process.argv[1])) main();

export { Solver, parsePuzzle, verify, solveLine, UNKNOWN, FILLED, EMPTY };
