// Faster drop-in for makefun-diff 1.0.0: run({ old, new }) returns the same
// patch string, byte for byte, for every input.
//
// Method: cut both texts into lines (a line ends right after its "\n"; a
// trailing fragment without one is a line too), intern lines to integer
// ids, keep the longest common prefix and then the longest common suffix
// of what remains, and run Myers's greedy furthest-reaching search on the
// middle exactly as specified: on each diagonal the path reaching furthest
// into the old text wins, a deletion wins ties against an insertion, moves
// past either end are not candidates, and every run of equal lines is
// followed as far as it goes.
//
// Speed comes from three exactness-preserving devices:
//  1. An upper bound dub on the middle's edit distance, from aligning the
//     lines that occur once in both middles (a longest increasing
//     subsequence of those unique pairs) and solving each gap between
//     consecutive anchors exactly. Any alignment bounds the optimum, so
//     dub >= D always.
//  2. Banding: at step d only diagonals within (dub - d) of the target
//     diagonal can still finish within dub edits, so the search visits
//     about dub^2/4 cells instead of D^2/2, with identical furthest-reach
//     values on every visited diagonal (the band is closed under
//     predecessors, and the winning path never leaves it).
//  3. All search rows live in one flat Int32Array with guard slots, snakes
//     run against sentinel ids so the inner loop needs no bounds checks,
//     and the winning path is backtracked from the stored rows with the
//     same deletion-wins comparison the forward pass used.

const KEEP = 0;
const DEL = 1;
const INS = 2;
const CONTEXT = 3;

// Cut a text into lines: every line ends right after its "\n" when it has
// one; a trailing fragment without "\n" is a line of its own. Empty text
// yields no lines at all.
function cutLines(text) {
  const lines = [];
  let from = 0;
  let nl = text.indexOf('\n', from);
  while (nl !== -1) {
    lines.push(text.slice(from, nl + 1));
    from = nl + 1;
    nl = text.indexOf('\n', from);
  }
  if (from < text.length) lines.push(text.slice(from));
  return lines;
}

// Scratch rows for editDistance, reused across calls (fully overwritten
// over the used range on every call).
let scratchA = new Int32Array(1024);
let scratchB = new Int32Array(1024);

// Exact edit distance (deletions + insertions) between id slices
// A[a0..a0+na) and B[b0..b0+nb), by two-row Myers search. Used only for
// the small gaps between anchors and as a fallback bound.
function editDistance(A, a0, na, B, b0, nb) {
  if (na === 0) return nb;
  if (nb === 0) return na;
  if (na === 1) {
    const v = A[a0];
    for (let j = 0; j < nb; j++) if (B[b0 + j] === v) return nb - 1;
    return nb + 1;
  }
  if (nb === 1) {
    const v = B[b0];
    for (let i = 0; i < na; i++) if (A[a0 + i] === v) return na - 1;
    return na + 1;
  }
  const maxD = na + nb;
  const need = 2 * maxD + 1;
  if (scratchA.length < need) {
    scratchA = new Int32Array(need * 2);
    scratchB = new Int32Array(need * 2);
  }
  let prev = scratchA;
  let cur = scratchB;
  const off = maxD;
  prev.fill(-1, 0, need);
  cur.fill(-1, 0, need);
  {
    let x = 0;
    let y = 0;
    while (x < na && y < nb && A[a0 + x] === B[b0 + y]) { x++; y++; }
    prev[off] = x;
    if (x === na && y === nb) return 0;
  }
  for (let d = 1; d <= maxD; d++) {
    for (let k = -d; k <= d; k += 2) {
      const delPrev = prev[off + k - 1];
      const insPrev = prev[off + k + 1];
      const delOk = delPrev >= 0 && delPrev < na;
      const insOk = insPrev >= 0 && insPrev - (k + 1) < nb;
      if (!delOk && !insOk) { cur[off + k] = -1; continue; }
      let x = delOk && (!insOk || delPrev + 1 >= insPrev) ? delPrev + 1 : insPrev;
      let y = x - k;
      while (x < na && y < nb && A[a0 + x] === B[b0 + y]) { x++; y++; }
      cur[off + k] = x;
      if (x === na && y === nb) return d;
    }
    const t = prev;
    prev = cur;
    cur = t;
  }
  return maxD;
}

// Upper bound on the middle's edit distance: match the longest increasing
// subsequence of the pairs of lines occurring once in both middles, then
// add the exact edit distance of every gap between consecutive anchors.
// Returns na + nb (no useful bound) when the gaps are too large to solve
// cheaply; the bound is valid either way.
function anchorUpperBound(A, a0, na, B, b0, nb, distinct) {
  const cntA = new Int32Array(distinct);
  const cntB = new Int32Array(distinct);
  for (let i = 0; i < na; i++) cntA[A[a0 + i]]++;
  for (let j = 0; j < nb; j++) cntB[B[b0 + j]]++;
  const posA = new Int32Array(distinct).fill(-1);
  for (let i = 0; i < na; i++) {
    const id = A[a0 + i];
    if (cntA[id] === 1 && cntB[id] === 1) posA[id] = i;
  }
  // Unique pairs in new-text order.
  let cap = 1024;
  let pj = new Int32Array(cap);
  let pi = new Int32Array(cap);
  let np = 0;
  for (let j = 0; j < nb; j++) {
    const i = posA[B[b0 + j]];
    if (i >= 0) {
      if (np === cap) {
        const ncap = cap * 2;
        const npj = new Int32Array(ncap); npj.set(pj); pj = npj;
        const npi = new Int32Array(ncap); npi.set(pi); pi = npi;
        cap = ncap;
      }
      pj[np] = j;
      pi[np] = i;
      np++;
    }
  }
  // Longest strictly increasing subsequence of pi (all values distinct).
  const tails = new Int32Array(np);
  const tailsP = new Int32Array(np);
  const parent = new Int32Array(np).fill(-1);
  let tlen = 0;
  for (let p = 0; p < np; p++) {
    const v = pi[p];
    let lo = 0;
    let hi = tlen;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (tails[mid] < v) lo = mid + 1; else hi = mid;
    }
    if (lo > 0) parent[p] = tailsP[lo - 1];
    tails[lo] = v;
    tailsP[lo] = p;
    if (lo === tlen) tlen++;
  }
  const anchI = new Int32Array(tlen);
  const anchJ = new Int32Array(tlen);
  if (tlen > 0) {
    let p = tailsP[tlen - 1];
    for (let t = tlen - 1; t >= 0; t--) {
      anchI[t] = pi[p];
      anchJ[t] = pj[p];
      p = parent[p];
    }
  }
  let work = 0;
  let dub = 0;
  let prevI = -1;
  let prevJ = -1;
  for (let s = 0; s <= tlen; s++) {
    const ai = s < tlen ? anchI[s] : na;
    const aj = s < tlen ? anchJ[s] : nb;
    const sa = ai - prevI - 1;
    const sb = aj - prevJ - 1;
    work += (sa + sb) * (sa + sb);
    if (work > 4_000_000) return na + nb;
    dub += editDistance(A, a0 + prevI + 1, sa, B, b0 + prevJ + 1, sb);
    prevI = ai;
    prevJ = aj;
  }
  return dub;
}

// Reusable search buffers, grown as needed and fully rewritten per call.
let vBuf = new Int32Array(1024);
let offBuf = new Int32Array(1024);
let loBuf = new Int32Array(1024);
let wBuf = new Int32Array(1024);

// Banded Myers search on the middle slices A[a0..a0+na), B[b0..b0+nb).
// Positions are counts: x old lines and y new lines consumed, diagonal
// k = x - y. Row d stores the furthest x on each band diagonal after its
// snake, or -1 when no path of d edits reaches it. Returns the edit runs
// as [kind, count] pairs, oldest first.
function middleRuns(A, a0, na, B, b0, nb, dub) {
  // Sentinel-terminated copies so snakes stop without bounds checks:
  // real ids are >= 0, the sentinels -1 and -2 differ from them and from
  // each other.
  const a = new Int32Array(na + 1);
  a.set(A.subarray(a0, a0 + na));
  a[na] = -1;
  const b = new Int32Array(nb + 1);
  b.set(B.subarray(b0, b0 + nb));
  b[nb] = -2;
  const n = na;
  const m = nb;
  const kStar = n - m;
  if (dub > n + m) dub = n + m;
  const minDub = kStar >= 0 ? kStar : -kStar;
  if (dub < minDub) dub = minDub;

  // Row layout in the flat buffer: [guard][cells][guard][guard] per row,
  // offsets[d] at the first cell. Guard slots hold -1 so predecessor
  // reads just outside a row need no range checks.
  const layout = (bound) => {
    if (offBuf.length < bound + 2) {
      const nc = (bound + 2) * 2;
      offBuf = new Int32Array(nc);
      loBuf = new Int32Array(nc);
      wBuf = new Int32Array(nc);
    }
    let total = 1;
    for (let d = 0; d <= bound; d++) {
      let lo = Math.max(-d, kStar - (bound - d));
      if (((lo - d) & 1) !== 0) lo++;
      let hi = Math.min(d, kStar + (bound - d));
      if (((hi - d) & 1) !== 0) hi--;
      const w = hi >= lo ? ((hi - lo) >> 1) + 1 : 0;
      loBuf[d] = lo;
      wBuf[d] = w;
      offBuf[d] = total;
      total += w + 2;
    }
    offBuf[bound + 1] = total;
    return total;
  };
  let total = layout(dub);
  if (total > 96_000_000) {
    // Bound too loose to store: tighten it to the exact distance first.
    dub = editDistance(A, a0, na, B, b0, nb);
    total = layout(dub);
  }
  const offsets = offBuf;
  const kLos = loBuf;
  const widths = wBuf;
  if (vBuf.length < total) vBuf = new Int32Array(total * 2);
  const V = vBuf;
  for (let d = 0; d <= dub; d++) {
    const o = offsets[d];
    V[o - 1] = -1;
    V[o + widths[d]] = -1;
    V[o + widths[d] + 1] = -1;
  }

  let foundD = -1;
  let foundK = 0;
  let foundX = 0;
  {
    let x = 0;
    let y = 0;
    while (a[x] === b[y]) { x++; y++; }
    V[offsets[0]] = x;
    if (x === n && y === m) { foundD = 0; foundK = 0; foundX = x; }
  }
  for (let d = 1; d <= dub && foundD < 0; d++) {
    const lo = kLos[d];
    const w = widths[d];
    const rowOff = offsets[d];
    const prevOff = offsets[d - 1];
    const prevLo = kLos[d - 1];
    let delIdx = (lo - 1 - prevLo) >> 1;
    let insIdx = (lo + 1 - prevLo) >> 1;
    let k = lo;
    for (let idx = 0; idx < w; idx++, k += 2, delIdx++, insIdx++) {
      const delPrev = V[prevOff + delIdx];
      const insPrev = V[prevOff + insIdx];
      // Deletion candidate reaches delPrev + 1, insertion candidate
      // reaches insPrev; furthest into the old text wins, deletion on ties.
      let x = -1;
      if (delPrev >= 0 && delPrev < n) x = delPrev + 1;
      if (insPrev >= 0 && insPrev - k <= m && insPrev > x) x = insPrev;
      if (x < 0) { V[rowOff + idx] = -1; continue; }
      let y = x - k;
      while (a[x] === b[y]) { x++; y++; }
      V[rowOff + idx] = x;
      if (x === n && y === m) { foundD = d; foundK = k; foundX = x; break; }
    }
  }
  if (foundD < 0) throw new Error('diff search exhausted');

  // Walk the stored rows backwards, applying the same comparison, so the
  // retraced path is exactly the one the forward search chose.
  const getV = (d, k) => {
    const idx = (k - kLos[d]) >> 1;
    if (idx < 0 || idx >= widths[d] || ((k - d) & 1) !== 0) return -1;
    return V[offsets[d] + idx];
  };
  const rev = [];
  let d = foundD;
  let k = foundK;
  let x = foundX;
  while (d > 0) {
    const delPrev = getV(d - 1, k - 1);
    const insPrev = getV(d - 1, k + 1);
    const delOk = delPrev >= 0 && delPrev < n;
    const insOk = insPrev >= 0 && insPrev - (k + 1) < m;
    if (delOk && (!insOk || delPrev + 1 >= insPrev)) {
      const snake = x - (delPrev + 1);
      if (snake > 0) rev.push([KEEP, snake]);
      rev.push([DEL, 1]);
      x = delPrev;
      k -= 1;
    } else {
      const snake = x - insPrev;
      if (snake > 0) rev.push([KEEP, snake]);
      rev.push([INS, 1]);
      x = insPrev;
      k += 1;
    }
    d -= 1;
  }
  if (x > 0) rev.push([KEEP, x]);
  rev.reverse();
  return rev;
}

export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('run expects { old, new } strings');
  }
  const A = cutLines(input.old);
  const B = cutLines(input.new);
  const n = A.length;
  const m = B.length;

  // Intern every distinct line to a small integer id; id equality is line
  // equality because the map keys lines by their exact code units.
  const ids = new Map();
  const aIds = new Int32Array(n);
  const bIds = new Int32Array(m);
  for (let i = 0; i < n; i++) {
    let id = ids.get(A[i]);
    if (id === undefined) { id = ids.size; ids.set(A[i], id); }
    aIds[i] = id;
  }
  for (let i = 0; i < m; i++) {
    let id = ids.get(B[i]);
    if (id === undefined) { id = ids.size; ids.set(B[i], id); }
    bIds[i] = id;
  }
  const distinct = ids.size;

  // Longest shared head, then longest shared tail of what remains.
  let head = 0;
  const headCap = n < m ? n : m;
  while (head < headCap && aIds[head] === bIds[head]) head++;
  let tail = 0;
  while (tail < n - head && tail < m - head && aIds[n - 1 - tail] === bIds[m - 1 - tail]) tail++;

  const midNa = n - tail - head;
  const midNb = m - tail - head;
  const dub = anchorUpperBound(aIds, head, midNa, bIds, head, midNb, distinct);
  const mid = middleRuns(aIds, head, midNa, bIds, head, midNb, dub);

  // Full run list with neighbouring runs of one kind fused.
  const runs = [];
  const pushRun = (kind, count) => {
    if (count <= 0) return;
    const lastRun = runs[runs.length - 1];
    if (lastRun !== undefined && lastRun[0] === kind) lastRun[1] += count;
    else runs.push([kind, count]);
  };
  pushRun(KEEP, head);
  for (const r of mid) pushRun(r[0], r[1]);
  pushRun(KEEP, tail);

  // Change blocks: every deletion and insertion between the same pair of
  // kept lines. Block fields: [oldAt, newAt, delCount, insCount].
  const blocks = [];
  let oi = 0;
  let ni = 0;
  let totalDel = 0;
  let totalIns = 0;
  for (const [kind, count] of runs) {
    if (kind === KEEP) { oi += count; ni += count; continue; }
    let blk = blocks[blocks.length - 1];
    if (blk === undefined || blk[0] + blk[2] !== oi || blk[1] + blk[3] !== ni) {
      blk = [oi, ni, 0, 0];
      blocks.push(blk);
    }
    if (kind === DEL) { blk[2] += count; oi += count; totalDel += count; }
    else { blk[3] += count; ni += count; totalIns += count; }
  }

  // Hunks: blocks at most 2*CONTEXT kept lines apart share one.
  const hunks = [];
  for (const blk of blocks) {
    const cur = hunks[hunks.length - 1];
    if (cur !== undefined && blk[0] - (cur[cur.length - 1][0] + cur[cur.length - 1][2]) <= 2 * CONTEXT) cur.push(blk);
    else hunks.push([blk]);
  }

  // Only a text's last line can lack its newline; it is written with one
  // and followed by a "%" line.
  const aBare = n > 0 && !A[n - 1].endsWith('\n');
  const bBare = m > 0 && !B[m - 1].endsWith('\n');
  let out = `makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${totalDel} inserted=${totalIns}\n`;
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldFrom = Math.max(0, first[0] - CONTEXT);
    const newFrom = first[1] - (first[0] - oldFrom);
    const trailing = Math.min(CONTEXT, n - (last[0] + last[2]));
    const oldTo = last[0] + last[2] + trailing;
    const newTo = last[1] + last[3] + trailing;
    out += `@ ${oldFrom + 1} ${oldTo - oldFrom} ${newFrom + 1} ${newTo - newFrom}\n`;
    let at = oldFrom;
    for (const blk of h) {
      while (at < blk[0]) {
        out += '=' + A[at];
        if (aBare && at === n - 1) out += '\n%\n';
        at++;
      }
      for (let i = 0; i < blk[2]; i++) {
        const li = blk[0] + i;
        out += '-' + A[li];
        if (aBare && li === n - 1) out += '\n%\n';
      }
      for (let i = 0; i < blk[3]; i++) {
        const li = blk[1] + i;
        out += '+' + B[li];
        if (bBare && li === m - 1) out += '\n%\n';
      }
      at = blk[0] + blk[2];
    }
    while (at < oldTo) {
      out += '=' + A[at];
      if (aBare && at === n - 1) out += '\n%\n';
      at++;
    }
  }
  return out;
}
