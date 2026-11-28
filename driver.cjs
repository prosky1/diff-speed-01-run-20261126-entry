'use strict';
// Zero-copy driver for diff-speed v5.
//
// Fast path: cases.json is read as a raw Buffer, copied once into a
// pre-grown WASM memory, and never JSON.parsed. WASM scanJson locates
// the "old"/"new" string spans (validating that the only escapes are
// \n and \r), internEsc scans+interns lines directly over the escaped
// bytes, the v4 bound+banded-Myers core runs over the ids in the same
// memory, and writePatch emits each patch as JSON-escaped bytes copied
// verbatim from the input. answers.json is assembled by wrapping those
// bytes in quotes — no JSON.stringify, no per-line JS strings.
//
// Fallback: any failure (scanJson -1, WASM trap, count mismatch) drops
// to the v4 path: JSON.parse + solve.js run() per case.
//
// Diff core interface (pluggable): diffCore(ctx) takes interned ids in
// WASM memory (aIdsPtr/bIdsPtr, counts, distinct) plus the bound/search
// scratch layout and returns runs: [[kind, count], ...] with kind
// 0=keep 1=del 2=ins covering both texts. The current core is the v4
// anchor-LIS bound + banded Myers search (WASM) with JS backtrack.
const fs = require('node:fs');
const path = require('node:path');

const KEEP = 0, DEL = 1, INS = 2;
const RES = 0;          // result slots (16 i32)
const IN = 4096;        // cases.json bytes
const MAX_CASES = 64;

let wasm = null; // { X, mem }
function loadWasm() {
  if (wasm) return wasm;
  const bytes = fs.readFileSync(path.join(__dirname, 'core.wasm'));
  const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), {});
  const mem = inst.exports.mem;
  mem.grow(256); // pre-grow 16 MiB (>= 10 MiB streaming layout)
  wasm = { X: inst.exports, mem };
  return wasm;
}

function growTo(mem, end) {
  if (end > 1_000_000_000) throw new Error('wasm layout too large');
  const pages = Math.ceil(end / 65536);
  const cur = mem.buffer.byteLength / 65536;
  if (pages > cur) mem.grow(pages - cur);
}

// One case on the zero-copy path. spans: [oldPtr, oldLen, newPtr, newLen]
// (absolute addresses into WASM memory). ws: workspace base. Returns a
// Buffer with the JSON-escaped patch bytes.
// Fusion (squeeze): escCntA/escCntB are the \n-escape counts scanJson
// recorded while locating the spans (6 i32/case layout); line counts are
// derived as escCnt + (bare trailing fragment ? 1 : 0), so the separate
// countLines passes are skipped. When escCnt is undefined (direct callers
// such as test harnesses), countLines is used as before. internEsc's own
// line counts are still cross-checked below, so a fusion miscount throws
// and the caller falls back to the v4 path instead of answering wrong.
function solveCaseZC(X, mem, oldPtr, oldLen, newPtr, newLen, ws, escCntA, escCntB) {
  const I32 = () => new Int32Array(mem.buffer);
  const U8 = () => new Uint8Array(mem.buffer);
  const endsEscN = (ptr, len) => len >= 2 && U8()[ptr + len - 2] === 0x5c && U8()[ptr + len - 1] === 0x6e;
  const aBare = oldLen > 0 && !endsEscN(oldPtr, oldLen);
  const bBare = newLen > 0 && !endsEscN(newPtr, newLen);
  const countA = escCntA === undefined ? X.countLines(oldPtr, oldLen) : (oldLen === 0 ? 0 : escCntA + (aBare ? 1 : 0));
  const countB = escCntB === undefined ? X.countLines(newPtr, newLen) : (newLen === 0 ? 0 : escCntB + (bBare ? 1 : 0));
  let size = 1024;
  while (size < (countA + countB) * 2) size *= 2;
  const maxIds = Math.max(countA + countB, 1);
  const pairCap = Math.max(Math.min(countA, countB), 1);
  // layout phase 1: ids, starts, hash table, bound scratch
  let p = ws;
  const aIdsPtr = p; p += (countA + 4) * 4;
  const bIdsPtr = p; p += (countB + 4) * 4;
  const startsAPtr = p; p += (countA + 1) * 4;
  const startsBPtr = p; p += (countB + 1) * 4;
  const tabHashPtr = p; p += size * 4;
  const tabIdPtr = p; p += size * 4;
  const occPtr = p; p += size * 4;
  const repStartPtr = p; p += maxIds * 4;
  const repLenPtr = p; p += maxIds * 4;
  const repSrcPtr = p; p += maxIds * 4;
  const cntAPtr = p; p += maxIds * 4;
  const cntBPtr = p; p += maxIds * 4;
  const posAPtr = p; p += maxIds * 4;
  const isRestPtr = p; p += maxIds * 4;
  const heavyIdxPtr = p; p += maxIds * 4;
  const heavyIdsPtr = p; p += maxIds * 4;
  const occAPtr = p; p += Math.max(countA, 1) * 4;
  const occBPtr = p; p += Math.max(countB, 1) * 4;
  const occStartAPtr = p; p += (maxIds + 1) * 4;
  const occStartBPtr = p; p += (maxIds + 1) * 4;
  const fillAPtr = p; p += maxIds * 4;
  const fillBPtr = p; p += maxIds * 4;
  const pjPtr = p; p += pairCap * 4;
  const piPtr = p; p += pairCap * 4;
  const tailsPtr = p; p += pairCap * 4;
  const tailsPPtr = p; p += pairCap * 4;
  const parentPtr = p; p += pairCap * 4;
  const anchIPtr = p; p += pairCap * 4;
  const anchJPtr = p; p += pairCap * 4;
  const isAnchAPtr = p; p += Math.max(countA, 1) * 4;
  const isAnchBPtr = p; p += Math.max(countB, 1) * 4;
  const combAPtr = p; p += (countA + 1) * 4;
  const combBPtr = p; p += (countB + 1) * 4;
  const layout1End = p;
  growTo(mem, layout1End);
  I32().fill(0, occPtr >> 2, (occPtr >> 2) + size);
  const distinct = X.internEsc(oldPtr, oldLen, newPtr, newLen, aIdsPtr, bIdsPtr, startsAPtr, startsBPtr, tabHashPtr, tabIdPtr, occPtr, repStartPtr, repLenPtr, repSrcPtr, size - 1, RES);
  const res1 = I32();
  if (res1[3] !== countA || res1[4] !== countB || res1[5] !== distinct) throw new Error('internEsc count mismatch');
  const runs = diffCore(X, mem, {
    aIdsPtr, bIdsPtr, countA, countB, distinct, pairCap,
    cntAPtr, cntBPtr, posAPtr, pjPtr, piPtr, tailsPtr, tailsPPtr, parentPtr,
    anchIPtr, anchJPtr, isRestPtr, heavyIdxPtr, heavyIdsPtr, occAPtr, occBPtr,
    occStartAPtr, occStartBPtr, fillAPtr, fillBPtr, isAnchAPtr, isAnchBPtr,
    combAPtr, combBPtr, layout1End, maxIds,
  });
  // writePatch: runs + blocks + output after the core workspace
  const nRuns = runs.length;
  const runsPtr = (diffCore.endPtr + 3) & ~3;
  const blocksPtr = runsPtr + nRuns * 8;
  const outPtr = blocksPtr + nRuns * 16 + 64;
  const outCap = oldLen + newLen + (countA + countB) * 6 + 256;
  growTo(mem, outPtr + outCap);
  const m = I32();
  for (let i = 0; i < nRuns; i++) { m[(runsPtr >> 2) + i * 2] = runs[i][0]; m[(runsPtr >> 2) + i * 2 + 1] = runs[i][1]; }
  const written = X.writePatch(outPtr, runsPtr, nRuns, startsAPtr, startsBPtr, oldPtr, newPtr, countA, countB, aBare ? 1 : 0, bBare ? 1 : 0, blocksPtr);
  if (written < 0 || written > outCap) throw new Error('writePatch overflow');
  return Buffer.from(new Uint8Array(mem.buffer, outPtr, written));
}

// ---- pluggable diff core: ids in WASM memory -> runs ----
// Current core: v4 anchor-LIS upper bound (bound1/bound2) + banded
// Myers forward search (WASM) + JS backtrack with the same tie-break
// (furthest into old wins, deletion wins ties). Sets diffCore.endPtr to
// the first free workspace address after its layout.
function diffCore(X, mem, c) {
  const I32 = () => new Int32Array(mem.buffer);
  const { countA, countB, distinct, pairCap, maxIds } = c;
  const aIds = I32().subarray(c.aIdsPtr >> 2, (c.aIdsPtr >> 2) + countA);
  const bIds = I32().subarray(c.bIdsPtr >> 2, (c.bIdsPtr >> 2) + countB);
  let head = 0;
  const headCap = countA < countB ? countA : countB;
  while (head < headCap && aIds[head] === bIds[head]) head++;
  let tail = 0;
  while (tail < countA - head && tail < countB - head && aIds[countA - 1 - tail] === bIds[countB - 1 - tail]) tail++;
  const n = countA - tail - head;
  const m = countB - tail - head;
  const aMidPtr = c.aIdsPtr + head * 4;
  const bMidPtr = c.bIdsPtr + head * 4;
  const m1 = I32();
  m1.fill(0, c.cntAPtr >> 2, (c.cntAPtr >> 2) + distinct);
  m1.fill(0, c.cntBPtr >> 2, (c.cntBPtr >> 2) + distinct);
  m1.fill(-1, c.posAPtr >> 2, (c.posAPtr >> 2) + distinct);
  m1.fill(0, c.isRestPtr >> 2, (c.isRestPtr >> 2) + distinct);
  m1.fill(-1, c.heavyIdxPtr >> 2, (c.heavyIdxPtr >> 2) + distinct);
  m1.fill(-1, c.parentPtr >> 2, (c.parentPtr >> 2) + pairCap);
  m1.fill(0, c.fillAPtr >> 2, (c.fillAPtr >> 2) + maxIds);
  m1.fill(0, c.fillBPtr >> 2, (c.fillBPtr >> 2) + maxIds);
  const heavyN = X.bound1(aMidPtr, n, bMidPtr, m, distinct, c.cntAPtr, c.cntBPtr, c.posAPtr, c.pjPtr, c.piPtr, c.tailsPtr, c.tailsPPtr, c.parentPtr, c.anchIPtr, c.anchJPtr, c.isRestPtr, c.heavyIdxPtr, c.heavyIdsPtr, c.occAPtr, c.occBPtr, c.occStartAPtr, c.occStartBPtr, c.fillAPtr, c.fillBPtr, RES);
  const tlen = I32()[7];
  let p = c.layout1End;
  const heavyPrefAPtr = p; p += heavyN * (n + 1) * 4;
  const heavyPrefBPtr = p; p += heavyN * (m + 1) * 4;
  const scratchPtr = p; p += 2 * ((2 * (n + m) + 1) + 2) * 4;
  const layout2End = p;
  growTo(mem, layout2End);
  const m2 = I32();
  m2.fill(0, c.isAnchAPtr >> 2, (c.isAnchAPtr >> 2) + n);
  m2.fill(0, c.isAnchBPtr >> 2, (c.isAnchBPtr >> 2) + m);
  let dub = X.bound2(aMidPtr, n, bMidPtr, m, distinct, c.cntAPtr, c.cntBPtr, c.anchIPtr, c.anchJPtr, tlen, c.isAnchAPtr, c.isAnchBPtr, c.combAPtr, c.combBPtr, c.isRestPtr, c.heavyIdxPtr, c.heavyIdsPtr, heavyN, heavyPrefAPtr, heavyPrefBPtr, c.occAPtr, c.occBPtr, c.occStartAPtr, c.occStartBPtr, scratchPtr, RES);
  const kStar = n - m;
  if (dub > n + m) dub = n + m;
  const minDub = kStar >= 0 ? kStar : -kStar;
  if (dub < minDub) dub = minDub;
  const offBuf = new Int32Array(dub + 2);
  const loBuf = new Int32Array(dub + 2);
  const wBuf = new Int32Array(dub + 2);
  let total = 1;
  for (let d = 0; d <= dub; d++) {
    let lo = Math.max(-d, kStar - (dub - d));
    if (((lo - d) & 1) !== 0) lo++;
    let hi = Math.min(d, kStar + (dub - d));
    if (((hi - d) & 1) !== 0) hi--;
    const w = hi >= lo ? ((hi - lo) >> 1) + 1 : 0;
    loBuf[d] = lo;
    wBuf[d] = w;
    offBuf[d] = total;
    total += w + 2;
  }
  offBuf[dub + 1] = total;
  if (total > 40_000_000) throw new Error('search layout too large');
  p = layout2End;
  const aCopyPtr = p; p += (n + 1) * 4;
  const bCopyPtr = p; p += (m + 1) * 4;
  const vPtr = p; p += total * 4;
  const offPtr = p; p += (dub + 2) * 4;
  const loPtr = p; p += (dub + 2) * 4;
  const wPtr = p; p += (dub + 2) * 4;
  const cLoPtr = p; p += (dub + 2) * 4;
  const cHiPtr = p; p += (dub + 2) * 4;
  growTo(mem, p);
  diffCore.endPtr = p;
  const memI = I32();
  memI.copyWithin(aCopyPtr >> 2, aMidPtr >> 2, (aMidPtr >> 2) + n);
  memI[(aCopyPtr >> 2) + n] = -1;
  memI.copyWithin(bCopyPtr >> 2, bMidPtr >> 2, (bMidPtr >> 2) + m);
  memI[(bCopyPtr >> 2) + m] = -2;
  memI.set(offBuf, offPtr >> 2);
  memI.set(loBuf.subarray(0, dub + 1), loPtr >> 2);
  memI.set(wBuf.subarray(0, dub + 1), wPtr >> 2);
  const V = memI.subarray(vPtr >> 2, (vPtr >> 2) + total);
  for (let d = 0; d <= dub; d++) {
    const o = offBuf[d];
    V[o - 1] = -1;
    V[o + wBuf[d]] = -1;
    V[o + wBuf[d] + 1] = -1;
  }
  X.search(n, m, dub, tlen, heavyN, aCopyPtr, bCopyPtr, vPtr, offPtr, loPtr, wPtr, cLoPtr, cHiPtr, c.anchIPtr, c.anchJPtr, c.combAPtr, c.combBPtr, heavyPrefAPtr, heavyPrefBPtr, n + 1, m + 1, RES);
  const foundD = memI[0];
  const foundK = memI[1];
  const foundX = memI[2];
  if (foundD < 0) throw new Error('search found nothing');
  const cLos = memI.subarray(cLoPtr >> 2, (cLoPtr >> 2) + dub + 1);
  const cHis = memI.subarray(cHiPtr >> 2, (cHiPtr >> 2) + dub + 1);
  const getV = (d, k) => {
    if (k < cLos[d] || k > cHis[d] || ((k - d) & 1) !== 0) return -1;
    return V[offBuf[d] + ((k - loBuf[d]) >> 1)];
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
  const runs = [];
  const pushRun = (kind, count) => {
    if (count <= 0) return;
    const lastRun = runs[runs.length - 1];
    if (lastRun !== undefined && lastRun[0] === kind) lastRun[1] += count;
    else runs.push([kind, count]);
  };
  pushRun(KEEP, head);
  for (const r of rev) pushRun(r[0], r[1]);
  pushRun(KEEP, tail);
  return runs;
}

// Whole cases.json Buffer -> answers.json Buffer, zero-copy path.
// Fusion layout: scanJson writes 6 i32 per case (oldPtr, oldLen, newPtr,
// newLen, oldEscCnt, newEscCnt).
function solveZeroCopy(buf) {
  const { X, mem } = loadWasm();
  growTo(mem, IN + buf.length + MAX_CASES * 24 + 4096);
  buf.copy(Buffer.from(mem.buffer), IN);
  const spansPtr = (IN + buf.length + 3) & ~3;
  const ncases = X.scanJson(IN, buf.length, spansPtr);
  if (ncases < 0) throw new Error('scanJson rejected input');
  const ws = spansPtr + MAX_CASES * 24 + 64;
  const parts = [Buffer.from('[')];
  for (let ci = 0; ci < ncases; ci++) {
    const i32 = new Int32Array(mem.buffer); // fresh view: grow() detaches
    const o = (spansPtr >> 2) + ci * 6;
    const patch = solveCaseZC(X, mem, i32[o], i32[o + 1], i32[o + 2], i32[o + 3], ws, i32[o + 4], i32[o + 5]);
    if (ci > 0) parts.push(Buffer.from(','));
    parts.push(Buffer.from('"'), patch, Buffer.from('"'));
  }
  parts.push(Buffer.from(']'));
  return Buffer.concat(parts);
}

function main() {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const buf = fs.readFileSync(path.join(inDir, 'cases.json'));
  try {
    fs.writeFileSync(path.join(outDir, 'answers.json'), solveZeroCopy(buf));
    return undefined;
  } catch {
    // fall through to the v4 path (async import: solve.js is ESM)
  }
  return import('./solve.js').then(({ run }) => {
    const cases = JSON.parse(buf.toString('utf8'));
    fs.writeFileSync(path.join(outDir, 'answers.json'), JSON.stringify(cases.map((c) => run(c.input))));
  });
}

module.exports = { main, solveZeroCopy, solveCaseZC, diffCore, loadWasm };
if (require.main === module) main();
