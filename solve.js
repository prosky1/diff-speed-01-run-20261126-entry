// Faster drop-in for makefun-diff 1.0.0: run({ old, new }) returns the same
// patch string, byte for byte, for every input.
//
// Method: scan both texts into line ranges (start offsets, no per-line
// substring objects), intern ranges to integer ids with a custom
// open-addressing hash table over the raw code units, keep the longest
// common prefix and then the longest common suffix of what remains, and
// run Myers's greedy furthest-reaching search on the middle exactly as
// specified (furthest into the old text wins, deletion wins ties, moves
// past either end are not candidates, every equal run followed fully).
//
// Speed devices (all exactness-preserving):
//  1. Lines are ranges into the original strings; hashing and equality
//     work on code units in place. Only lines the patch actually prints
//     are ever sliced out.
//  2. An upper bound dub on the middle's edit distance, from aligning
//     the lines that occur once in both middles (LIS of those unique
//     pairs) and solving each gap between consecutive anchors exactly.
//  3. Banding: at step d only diagonals within (dub - d) of the target
//     diagonal can still finish within dub edits.
//  4. Search rows in one flat Int32Array with guard slots and sentinel
//     ids; the winning path is backtracked with the same comparison.
//
// v4: the whole frontend (line scan, interning, anchor bound) also runs
// in the hand-assembled WASM module over the UTF-8 bytes of both texts
// (encodeInto straight into WASM memory; only for well-formed strings,
// where byte equality is line equality). Interning, bound and search
// share one memory, so no bound arrays are copied between stages. Any
// WASM failure falls back to the JS path above, unchanged.

const KEEP = 0;
const DEL = 1;
const INS = 2;
const CONTEXT = 3;

// Line start offsets of a text: a line ends right after its "\n"; a
// trailing fragment without one is a line too. Empty text: no lines.
// Returns starts (length count+1, last entry = text.length sentinel end
// of the final line) — line i spans [starts[i], starts[i+1]).
let scanBufA = new Int32Array(1024);
let scanBufB = new Int32Array(1024);

function scanLines(text, which) {
  let starts = which === 0 ? scanBufA : scanBufB;
  let count = 0;
  let from = 0;
  const len = text.length;
  while (from < len) {
    if (count + 1 >= starts.length) {
      const ns = new Int32Array(starts.length * 2);
      ns.set(starts);
      starts = ns;
      if (which === 0) scanBufA = ns; else scanBufB = ns;
    }
    starts[count++] = from;
    const nl = text.indexOf('\n', from);
    from = nl === -1 ? len : nl + 1;
  }
  starts[count] = len;
  return { starts, count };
}

// FNV-1a over the first 16 code units of text[s..e) plus the length, as
// a signed 32-bit int. Prefix-only hashing is safe: hash hits are always
// verified code unit by code unit before ids are shared.
function hashRange(text, s, e) {
  let h = 0x811c9dc5;
  const stop = e - s > 16 ? s + 16 : e;
  for (let i = s; i < stop; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  h ^= e - s;
  h = Math.imul(h, 0x01000193);
  return h | 0;
}

function rangesEqual(t1, s1, t2, s2, len) {
  for (let i = 0; i < len; i++) {
    if (t1.charCodeAt(s1 + i) !== t2.charCodeAt(s2 + i)) return false;
  }
  return true;
}

// Reusable intern buffers, grown as needed; only the used prefix is
// rewritten per call (occupied is refilled, the rest is write-before-read
// through the occupied flags).
let tabHashBuf = new Int32Array(1024);
let tabIdBuf = new Int32Array(1024);
let occupiedBuf = new Uint8Array(1024);
let repSrcBuf = new Uint8Array(1024);
let repStartBuf = new Int32Array(1024);
let repLenBuf = new Int32Array(1024);
let aIdsBuf = new Int32Array(1024);
let bIdsBuf = new Int32Array(1024);

// Intern every line range of both texts to small integer ids; id equality
// is line equality (hash hits are verified code unit by code unit).
function internAll(textA, startsA, countA, textB, startsB, countB) {
  let size = 1024;
  while (size < (countA + countB) * 2) size *= 2;
  const mask = size - 1;
  if (tabHashBuf.length < size) {
    tabHashBuf = new Int32Array(size * 2);
    tabIdBuf = new Int32Array(size * 2);
    occupiedBuf = new Uint8Array(size * 2);
  }
  const tabHash = tabHashBuf;
  const tabId = tabIdBuf;
  const occupied = occupiedBuf;
  occupied.fill(0, 0, size);
  const maxIds = countA + countB;
  if (repSrcBuf.length < maxIds) {
    repSrcBuf = new Uint8Array(maxIds * 2);
    repStartBuf = new Int32Array(maxIds * 2);
    repLenBuf = new Int32Array(maxIds * 2);
  }
  const repSrc = repSrcBuf;
  const repStart = repStartBuf;
  const repLen = repLenBuf;
  let distinct = 0;
  if (aIdsBuf.length < countA) aIdsBuf = new Int32Array(countA * 2);
  if (bIdsBuf.length < countB) bIdsBuf = new Int32Array(countB * 2);
  const aIds = aIdsBuf;
  const bIds = bIdsBuf;

  const intern = (text, s, e, src) => {
    const len = e - s;
    const h = hashRange(text, s, e);
    let idx = h & mask;
    while (occupied[idx]) {
      if (tabHash[idx] === h) {
        const id = tabId[idx];
        if (repLen[id] === len) {
          const rt = repSrc[id] === 0 ? textA : textB;
          if (rangesEqual(text, s, rt, repStart[id], len)) return id;
        }
      }
      idx = (idx + 1) & mask;
    }
    const id = distinct++;
    occupied[idx] = 1;
    tabHash[idx] = h;
    tabId[idx] = id;
    repSrc[id] = src;
    repStart[id] = s;
    repLen[id] = len;
    return id;
  };

  for (let i = 0; i < countA; i++) aIds[i] = intern(textA, startsA[i], startsA[i + 1], 0);
  for (let i = 0; i < countB; i++) bIds[i] = intern(textB, startsB[i], startsB[i + 1], 1);
  return { aIds, bIds, distinct };
}

// Scratch rows for editDistance, reused across calls.
let scratchA = new Int32Array(1024);
let scratchB = new Int32Array(1024);

// Exact edit distance (deletions + insertions) between id slices, by
// two-row Myers search. Used only for small gaps and as a fallback bound.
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

// Upper bound on the middle's edit distance via unique-line LIS anchors
// plus exact gap distances. Valid either way; na + nb when gaps are big.
// Also returns the anchor pairs (middle coordinates) for the potential
// bound used by the search.
// Reusable bound buffers, grown as needed; the used prefix is fully
// rewritten per call.
let cntABuf = new Int32Array(1024);
let cntBBuf = new Int32Array(1024);
let posABuf = new Int32Array(1024);
let pjBuf = new Int32Array(1024);
let piBuf = new Int32Array(1024);
let tailsBuf = new Int32Array(1024);
let tailsPBuf = new Int32Array(1024);
let parentBuf = new Int32Array(1024);
let anchIBuf = new Int32Array(1024);
let anchJBuf = new Int32Array(1024);
let isAnchABuf = new Uint8Array(1024);
let isAnchBBuf = new Uint8Array(1024);
let movedAPrefBuf = new Int32Array(1024);
let movedBPrefBuf = new Int32Array(1024);
let isRestBuf = new Uint8Array(1024);
let heavyIdxBuf = new Int32Array(1024);
const heavyPrefABuf = [];
const heavyPrefBBuf = [];

function anchorUpperBound(A, a0, na, B, b0, nb, distinct) {
  if (cntABuf.length < distinct) {
    cntABuf = new Int32Array(distinct * 2);
    cntBBuf = new Int32Array(distinct * 2);
    posABuf = new Int32Array(distinct * 2);
    isRestBuf = new Uint8Array(distinct * 2);
  }
  const cntA = cntABuf;
  const cntB = cntBBuf;
  cntA.fill(0, 0, distinct);
  cntB.fill(0, 0, distinct);
  for (let i = 0; i < na; i++) cntA[A[a0 + i]]++;
  for (let j = 0; j < nb; j++) cntB[B[b0 + j]]++;
  const posA = posABuf;
  posA.fill(-1, 0, distinct);
  for (let i = 0; i < na; i++) {
    const id = A[a0 + i];
    if (cntA[id] === 1 && cntB[id] === 1) posA[id] = i;
  }
  const pairCap = na < nb ? na : nb;
  if (pjBuf.length < pairCap) {
    pjBuf = new Int32Array(pairCap * 2);
    piBuf = new Int32Array(pairCap * 2);
    tailsBuf = new Int32Array(pairCap * 2);
    tailsPBuf = new Int32Array(pairCap * 2);
    parentBuf = new Int32Array(pairCap * 2);
    anchIBuf = new Int32Array(pairCap * 2);
    anchJBuf = new Int32Array(pairCap * 2);
  }
  const pj = pjBuf;
  const pi = piBuf;
  let np = 0;
  for (let j = 0; j < nb; j++) {
    const i = posA[B[b0 + j]];
    if (i >= 0) {
      pj[np] = j;
      pi[np] = i;
      np++;
    }
  }
  const tails = tailsBuf;
  const tailsP = tailsPBuf;
  const parent = parentBuf;
  parent.fill(-1, 0, np);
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
  const anchI = anchIBuf;
  const anchJ = anchJBuf;
  if (tlen > 0) {
    let p = tailsP[tlen - 1];
    for (let t = tlen - 1; t >= 0; t--) {
      anchI[t] = pi[p];
      anchJ[t] = pj[p];
      p = parent[p];
    }
  }
  // Bound data for the potential cut: partition lines into anchors,
  // moved (unique in both, not in the LIS), heavy (repeated in either
  // text), and one-sided (never matchable). Prefix counts and occurrence
  // lists let the search upper-bound any suffix LCS per query.
  if (isAnchABuf.length < na) isAnchABuf = new Uint8Array(na * 2);
  if (isAnchBBuf.length < nb) isAnchBBuf = new Uint8Array(nb * 2);
  const isAnchA = isAnchABuf;
  const isAnchB = isAnchBBuf;
  isAnchA.fill(0, 0, na);
  isAnchB.fill(0, 0, nb);
  for (let t = 0; t < tlen; t++) { isAnchA[anchI[t]] = 1; isAnchB[anchJ[t]] = 1; }
  if (movedAPrefBuf.length < na + 1) movedAPrefBuf = new Int32Array((na + 1) * 2);
  if (movedBPrefBuf.length < nb + 1) movedBPrefBuf = new Int32Array((nb + 1) * 2);
  const combAPref = movedAPrefBuf;
  const combBPref = movedBPrefBuf;
  // Repeated ids split into heavy (per-id prefix counts) and rest
  // (counted in bulk with the moved lines); one-sided ids never match
  // and are excluded.
  const heavyIds = [];
  const isRest = isRestBuf;
  isRest.fill(0, 0, distinct);
  for (let id = 0; id < distinct; id++) {
    if (cntA[id] === 0 || cntB[id] === 0) continue;
    if (cntA[id] === 1 && cntB[id] === 1) continue;
    if (cntA[id] + cntB[id] >= 16) heavyIds.push(id);
    else isRest[id] = 1;
  }
  combAPref[0] = 0;
  for (let i = 0; i < na; i++) {
    const id = A[a0 + i];
    combAPref[i + 1] = combAPref[i] + ((!isAnchA[i] && cntA[id] === 1 && cntB[id] === 1) || isRest[id] ? 1 : 0);
  }
  combBPref[0] = 0;
  for (let j = 0; j < nb; j++) {
    const id = B[b0 + j];
    combBPref[j + 1] = combBPref[j] + ((!isAnchB[j] && cntA[id] === 1 && cntB[id] === 1) || isRest[id] ? 1 : 0);
  }
  // Heavy prefix counts in reused buffers (one row per heavy id), built
  // from occurrence positions with segment fills.
  while (heavyPrefABuf.length < heavyIds.length) {
    heavyPrefABuf.push(new Int32Array(1024));
    heavyPrefBBuf.push(new Int32Array(1024));
  }
  const heavyPrefA = heavyPrefABuf;
  const heavyPrefB = heavyPrefBBuf;
  if (heavyIdxBuf.length < distinct) heavyIdxBuf = new Int32Array(distinct * 2);
  const heavyIdxOf = heavyIdxBuf;
  heavyIdxOf.fill(-1, 0, distinct);
  for (let h = 0; h < heavyIds.length; h++) heavyIdxOf[heavyIds[h]] = h;
  const occA = heavyIds.map((hid) => new Int32Array(cntA[hid]));
  const occB = heavyIds.map((hid) => new Int32Array(cntB[hid]));
  const fillA = new Int32Array(heavyIds.length);
  const fillB = new Int32Array(heavyIds.length);
  for (let i = 0; i < na; i++) {
    const h = heavyIdxOf[A[a0 + i]];
    if (h >= 0) occA[h][fillA[h]++] = i;
  }
  for (let j = 0; j < nb; j++) {
    const h = heavyIdxOf[B[b0 + j]];
    if (h >= 0) occB[h][fillB[h]++] = j;
  }
  for (let h = 0; h < heavyIds.length; h++) {
    if (heavyPrefA[h].length < na + 1) heavyPrefA[h] = new Int32Array((na + 1) * 2);
    if (heavyPrefB[h].length < nb + 1) heavyPrefB[h] = new Int32Array((nb + 1) * 2);
    const pa = heavyPrefA[h];
    const pb = heavyPrefB[h];
    let prev = 0;
    let cnt = 0;
    for (let t = 0; t < occA[h].length; t++) {
      const p = occA[h][t];
      pa.fill(cnt, prev, p + 1);
      cnt++;
      prev = p + 1;
    }
    pa.fill(cnt, prev, na + 1);
    prev = 0;
    cnt = 0;
    for (let t = 0; t < occB[h].length; t++) {
      const p = occB[h][t];
      pb.fill(cnt, prev, p + 1);
      cnt++;
      prev = p + 1;
    }
    pb.fill(cnt, prev, nb + 1);
  }
  const boundData = { anchI, anchJ, tlen, combAPref, combBPref, heavyPrefA, heavyPrefB, heavyN: heavyIds.length };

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
    if (work > 4_000_000) return { dub: na + nb, boundData };
    dub += editDistance(A, a0 + prevI + 1, sa, B, b0 + prevJ + 1, sb);
    prevI = ai;
    prevJ = aj;
  }
  return { dub, boundData };
}

// Reusable search buffers, grown as needed and fully rewritten per call.
let vBuf = new Int32Array(1024);
let offBuf = new Int32Array(1024);
let loBuf = new Int32Array(1024);
let wBuf = new Int32Array(1024);
let cLoBuf = new Int32Array(1024);
let cHiBuf = new Int32Array(1024);

// Banded Myers search on the middle slices, with an exact potential cut:
// a frontier point (x, y) reached with d edits is dead when even the
// optimistic remaining progress cannot reach (n, m) within the bound:
//   x + (dub - d) + LCSbound(x, y) < n   (or the same for y < m)
// where LCSbound(x, y) = anchors fully inside the suffix + min(non-anchor
// A suffix, non-anchor B suffix) upper-bounds the true suffix LCS (anchor
// lines are unique in both texts, so they can only match their pair, and
// non-anchor lines can only match non-anchor lines). Deadness propagates
// to successors, so each row is only computed over the live diagonal
// range (plus one diagonal of slack on each side). The greedy path never
// passes through a dead point, and backtrack comparisons at path points
// are unaffected (a dead predecessor can never be the winning one), so
// the script is identical to the uncut search. Returns edit runs as
// [kind, count] pairs, oldest first.
let aCopyBuf = new Int32Array(1024);
let bCopyBuf = new Int32Array(1024);

// Hand-assembled WASM forward search (same banded Myers + potential cut
// as the JS loop in middleRuns); the JS loop remains as fallback.
const WASM_B64 = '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IAcgIyAiQQJqIB9rQQF1akEEbGpBfzYCAAsgISErICIhLCACIBZrITcgByAjICEgH2tBAXVqQQRsaigCACE7QQAhLUEAIS4gO0EASgRAQQAhOCADITkCQANAIDggOU4NASA4IDlqQQF1ITogDSA6QQRsaigCACA7SARAIDpBAWohOAUgOiE5CwwACwsgOCEtIDsgIWshPEEAITggAyE5AkADQCA4IDlODQEgOCA5akEBdSE6IA4gOkEEbGooAgAgPEgEQCA6QQFqITgFIDohOQsMAAsLIDghLgsCQAJAA0AgKyAiSg0CIAcgIyArIB9rQQF1akEEbGooAgAhGSAZQQBOBEAgGSArayEaAkADQCAtIANOIA0gLUEEbGooAgAgGU5yDQEgLUEBaiEtDAALCwJAA0AgLUEATCANIC1BAWtBBGxqKAIAIBlIcg0BIC1BAWshLQwACwsCQANAIC4gA04gDiAuQQRsaigCACAaTnINASAuQQFqIS4MAAsLAkADQCAuQQBMIA4gLkEBa0EEbGooAgAgGkhyDQEgLkEBayEuDAALCyAtIT0gLiA9SgRAIC4hPQsgAyA9ayEvIA8gAEEEbGooAgAgDyAZQQRsaigCAGshMCAQIAFBBGxqKAIAIBAgGkEEbGooAgBrITFBACEyQQAhMwJAA0AgMyAETg0BIBEgMyATbCAAakEEbGooAgAgESAzIBNsIBlqQQRsaigCAGshNCASIDMgFGwgAWpBBGxqKAIAIBIgMyAUbCAaakEEbGooAgBrITUgNCE9IDUgPUgEQCA1IT0LIDIgPWohMiAzQQFqITMMAAsLIDAhPSAxID1IBEAgMSE9CyAvIDJqID1qITYgGSA3aiA2aiAASCAaIDdqIDZqIAFIcgRABQwECwsgK0ECaiErDAALCwsgByAjICIgH2tBAXVqQQRsaigCACE7IAMhLSADIS4gO0EASgRAQQAhOCADITkCQANAIDggOU4NASA4IDlqQQF1ITogDSA6QQRsaigCACA7SARAIDpBAWohOAUgOiE5CwwACwsgOCEtIDsgImshPEEAITggAyE5AkADQCA4IDlODQEgOCA5akEBdSE6IA4gOkEEbGooAgAgPEgEQCA6QQFqITgFIDohOQsMAAsLIDghLgsCQAJAA0AgLCAhSA0CIAcgIyAsIB9rQQF1akEEbGooAgAhGSAZQQBOBEAgGSAsayEaAkADQCAtQQBMIA0gLUEBa0EEbGooAgAgGUhyDQEgLUEBayEtDAALCwJAA0AgLSADTiANIC1BBGxqKAIAIBlOcg0BIC1BAWohLQwACwsCQANAIC5BAEwgDiAuQQFrQQRsaigCACAaSHINASAuQQFrIS4MAAsLAkADQCAuIANOIA4gLkEEbGooAgAgGk5yDQEgLkEBaiEuDAALCyAtIT0gLiA9SgRAIC4hPQsgAyA9ayEvIA8gAEEEbGooAgAgDyAZQQRsaigCAGshMCAQIAFBBGxqKAIAIBAgGkEEbGooAgBrITFBACEyQQAhMwJAA0AgMyAETg0BIBEgMyATbCAAakEEbGooAgAgESAzIBNsIBlqQQRsaigCAGshNCASIDMgFGwgAWpBBGxqKAIAIBIgMyAUbCAaakEEbGooAgBrITUgNCE9IDUgPUgEQCA1IT0LIDIgPWohMiAzQQFqITMMAAsLIDAhPSAxID1IBEAgMSE9CyAvIDJqID1qITYgGSA3aiA2aiAASCAaIDdqIDZqIAFIcgRABQwECwsgLEECayEsDAALCwsgKyAsTARAICshJiAsIScFICEhJiAiIScLIBZBAWohFgwACwsLIBVBAEEEbGogKDYCACAVQQFBBGxqICk2AgAgFUECQQRsaiAqNgIAICgPCw==';
let wasmSearch = null;
let wasmMem = null;
let wasmIntern = null;
let wasmBound1 = null;
let wasmBound2 = null;
const FORCE_NO_WASM = false;
try {
  const bytes = Uint8Array.from(atob(WASM_B64), (c) => c.charCodeAt(0));
  const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), {});
  wasmSearch = inst.exports.search;
  wasmMem = inst.exports.mem;
  wasmIntern = inst.exports.intern;
  wasmBound1 = inst.exports.bound1;
  wasmBound2 = inst.exports.bound2;
} catch {
  wasmSearch = null;
  wasmMem = null;
  wasmIntern = null;
  wasmBound1 = null;
  wasmBound2 = null;
}
const textEncoder = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;

function middleRuns(A, a0, na, B, b0, nb, dub, boundData) {
  if (aCopyBuf.length < na + 1) aCopyBuf = new Int32Array((na + 1) * 2);
  if (bCopyBuf.length < nb + 1) bCopyBuf = new Int32Array((nb + 1) * 2);
  const a = aCopyBuf;
  a.set(A.subarray(a0, a0 + na));
  a[na] = -1;
  const b = bCopyBuf;
  b.set(B.subarray(b0, b0 + nb));
  b[nb] = -2;
  const n = na;
  const m = nb;
  const kStar = n - m;
  if (dub > n + m) dub = n + m;
  const minDub = kStar >= 0 ? kStar : -kStar;
  if (dub < minDub) dub = minDub;

  const layout = (bound) => {
    if (offBuf.length < bound + 2) {
      const nc = (bound + 2) * 2;
      offBuf = new Int32Array(nc);
      loBuf = new Int32Array(nc);
      wBuf = new Int32Array(nc);
      cLoBuf = new Int32Array(nc);
      cHiBuf = new Int32Array(nc);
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
    dub = editDistance(A, a0, na, B, b0, nb);
    total = layout(dub);
  }
  const offsets = offBuf;
  const kLos = loBuf;
  const widths = wBuf;
  const cLos = cLoBuf;
  const cHis = cHiBuf;
  if (vBuf.length < total) vBuf = new Int32Array(total * 2);
  let V = vBuf;
  for (let d = 0; d <= dub; d++) {
    const o = offsets[d];
    V[o - 1] = -1;
    V[o + widths[d]] = -1;
    V[o + widths[d] + 1] = -1;
  }

  const bd = boundData;

  let foundD = -1;
  let foundK = 0;
  let foundX = 0;
  let wasmDone = false;
  if (!FORCE_NO_WASM && wasmSearch !== null && bd !== null && bd !== undefined && total <= 40_000_000) {
    try {
      const tlen = bd.tlen;
      const heavyN = bd.heavyN;
      const strideA = na + 1;
      const strideB = nb + 1;
      const resPtr = 0;
      const aPtr = 16;
      const bPtr = aPtr + strideA * 4;
      const vPtr = bPtr + strideB * 4;
      const offPtr = vPtr + total * 4;
      const loPtr = offPtr + (dub + 2) * 4;
      const wPtr = loPtr + (dub + 2) * 4;
      const cLoPtr = wPtr + (dub + 2) * 4;
      const cHiPtr = cLoPtr + (dub + 2) * 4;
      const anchIPtr = cHiPtr + (dub + 2) * 4;
      const anchJPtr = anchIPtr + tlen * 4;
      const movedAPtr = anchJPtr + tlen * 4;
      const movedBPtr = movedAPtr + strideA * 4;
      const heavyAPtr = movedBPtr + strideB * 4;
      const heavyBPtr = heavyAPtr + heavyN * strideA * 4;
      const endPtr = heavyBPtr + heavyN * strideB * 4;
      const pages = Math.ceil(endPtr / 65536);
      const curPages = wasmMem.buffer.byteLength / 65536;
      if (pages > curPages) wasmMem.grow(pages - curPages);
      const mem = new Int32Array(wasmMem.buffer);
      mem.set(a.subarray(0, na + 1), aPtr >> 2);
      mem.set(b.subarray(0, nb + 1), bPtr >> 2);
      mem.set(offsets.subarray(0, dub + 2), offPtr >> 2);
      mem.set(kLos.subarray(0, dub + 1), loPtr >> 2);
      mem.set(widths.subarray(0, dub + 1), wPtr >> 2);
      mem.set(bd.anchI.subarray(0, tlen), anchIPtr >> 2);
      mem.set(bd.anchJ.subarray(0, tlen), anchJPtr >> 2);
      mem.set(bd.combAPref.subarray(0, na + 1), movedAPtr >> 2);
      mem.set(bd.combBPref.subarray(0, nb + 1), movedBPtr >> 2);
      for (let h = 0; h < heavyN; h++) {
        mem.set(bd.heavyPrefA[h].subarray(0, na + 1), (heavyAPtr >> 2) + h * strideA);
        mem.set(bd.heavyPrefB[h].subarray(0, nb + 1), (heavyBPtr >> 2) + h * strideB);
      }
      const wv = mem.subarray(vPtr >> 2, (vPtr >> 2) + total);
      for (let d = 0; d <= dub; d++) {
        const o = offsets[d];
        wv[o - 1] = -1;
        wv[o + widths[d]] = -1;
        wv[o + widths[d] + 1] = -1;
      }
      wasmSearch(n, m, dub, tlen, heavyN, aPtr, bPtr, vPtr, offPtr, loPtr, wPtr, cLoPtr, cHiPtr, anchIPtr, anchJPtr, movedAPtr, movedBPtr, heavyAPtr, heavyBPtr, strideA, strideB, resPtr);
      foundD = mem[0];
      foundK = mem[1];
      foundX = mem[2];
      cLos.set(mem.subarray(cLoPtr >> 2, (cLoPtr >> 2) + dub + 1));
      cHis.set(mem.subarray(cHiPtr >> 2, (cHiPtr >> 2) + dub + 1));
      V = wv;
      wasmDone = true;
    } catch {
      wasmDone = false;
    }
  }
  if (!wasmDone) {
  let liveLo = 0;
  let liveHi = 0;
  {
    let x = 0;
    let y = 0;
    while (a[x] === b[y]) { x++; y++; }
    V[offsets[0]] = x;
    cLos[0] = 0;
    cHis[0] = 0;
    if (x === n && y === m) { foundD = 0; foundK = 0; foundX = x; }
  }
  for (let d = 1; d <= dub && foundD < 0; d++) {
    const bandLo = kLos[d];
    const bandHi = bandLo + 2 * (widths[d] - 1);
    let rangeLo = liveLo - 1;
    if (rangeLo < bandLo) rangeLo = bandLo;
    if (((rangeLo - d) & 1) !== 0) rangeLo++;
    let rangeHi = liveHi + 1;
    if (rangeHi > bandHi) rangeHi = bandHi;
    if (((rangeHi - d) & 1) !== 0) rangeHi--;
    const rowOff = offsets[d];
    const prevOff = offsets[d - 1];
    const prevBandLo = kLos[d - 1];
    let delIdx = (rangeLo - 1 - prevBandLo) >> 1;
    let insIdx = (rangeLo + 1 - prevBandLo) >> 1;
    let k = rangeLo;
    for (let idx = (rangeLo - bandLo) >> 1; k <= rangeHi; idx++, k += 2, delIdx++, insIdx++) {
      const delPrev = V[prevOff + delIdx];
      const insPrev = V[prevOff + insIdx];
      let x = -1;
      if (delPrev >= 0 && delPrev < n) x = delPrev + 1;
      if (insPrev >= 0 && insPrev - k <= m && insPrev > x) x = insPrev;
      if (x < 0) { V[rowOff + idx] = -1; continue; }
      let y = x - k;
      while (a[x] === b[y]) { x++; y++; }
      V[rowOff + idx] = x;
      if (x === n && y === m) { foundD = d; foundK = k; foundX = x; break; }
    }
    cLos[d] = rangeLo;
    cHis[d] = rangeHi;
    if (foundD >= 0) break;
    // Guards just outside the computed range, read as predecessors by
    // the next row.
    if (rangeLo - 2 >= bandLo) V[rowOff + ((rangeLo - 2 - bandLo) >> 1)] = -1;
    if (rangeHi + 2 <= bandHi) V[rowOff + ((rangeHi + 2 - bandLo) >> 1)] = -1;
    // Shrink to the live diagonal span for the next row. The deadness
    // test is inlined with pointer walks over the anchor arrays (x and y
    // move slowly along a row edge, so the walks are amortized O(1)).
    let nLo = rangeLo;
    let nHi = rangeHi;
    if (bd !== null && bd !== undefined) {
      const anchI = bd.anchI;
      const anchJ = bd.anchJ;
      const tlen = bd.tlen;
      const combAPref = bd.combAPref;
      const combBPref = bd.combBPref;
      const hpa = bd.heavyPrefA;
      const hpb = bd.heavyPrefB;
      const heavyN = bd.heavyN;
      const rem = dub - d;
      // Binary-search the pointer starts once, then walk.
      let p1 = 0;
      let p2 = 0;
      {
        const x0 = V[rowOff + ((rangeLo - bandLo) >> 1)];
        if (x0 > 0) {
          let lo = 0;
          let hi = tlen;
          while (lo < hi) { const mid = (lo + hi) >> 1; if (anchI[mid] < x0) lo = mid + 1; else hi = mid; }
          p1 = lo;
          const y0 = x0 - rangeLo;
          lo = 0; hi = tlen;
          while (lo < hi) { const mid = (lo + hi) >> 1; if (anchJ[mid] < y0) lo = mid + 1; else hi = mid; }
          p2 = lo;
        }
      }
      while (nLo <= rangeHi) {
        const x = V[rowOff + ((nLo - bandLo) >> 1)];
        if (x >= 0) {
          const y = x - nLo;
          while (p1 < tlen && anchI[p1] < x) p1++;
          while (p1 > 0 && anchI[p1 - 1] >= x) p1--;
          while (p2 < tlen && anchJ[p2] < y) p2++;
          while (p2 > 0 && anchJ[p2 - 1] >= y) p2--;
          const anchSuf = tlen - (p1 > p2 ? p1 : p2);
          const movedA = combAPref[n] - combAPref[x];
          const movedB = combBPref[m] - combBPref[y];
          let heavyMin = 0;
          for (let h = 0; h < heavyN; h++) {
            const ca = hpa[h][n] - hpa[h][x];
            const cb = hpb[h][m] - hpb[h][y];
            heavyMin += ca < cb ? ca : cb;
          }
          const lb = anchSuf + heavyMin + (movedA < movedB ? movedA : movedB);
          if (!(x + rem + lb < n || y + rem + lb < m)) break;
        }
        nLo += 2;
      }
      p1 = tlen;
      p2 = tlen;
      {
        const x0 = V[rowOff + ((rangeHi - bandLo) >> 1)];
        if (x0 > 0) {
          let lo = 0;
          let hi = tlen;
          while (lo < hi) { const mid = (lo + hi) >> 1; if (anchI[mid] < x0) lo = mid + 1; else hi = mid; }
          p1 = lo;
          const y0 = x0 - rangeHi;
          lo = 0; hi = tlen;
          while (lo < hi) { const mid = (lo + hi) >> 1; if (anchJ[mid] < y0) lo = mid + 1; else hi = mid; }
          p2 = lo;
        }
      }
      while (nHi >= rangeLo) {
        const x = V[rowOff + ((nHi - bandLo) >> 1)];
        if (x >= 0) {
          const y = x - nHi;
          while (p1 > 0 && anchI[p1 - 1] >= x) p1--;
          while (p1 < tlen && anchI[p1] < x) p1++;
          while (p2 > 0 && anchJ[p2 - 1] >= y) p2--;
          while (p2 < tlen && anchJ[p2] < y) p2++;
          const anchSuf = tlen - (p1 > p2 ? p1 : p2);
          const movedA = combAPref[n] - combAPref[x];
          const movedB = combBPref[m] - combBPref[y];
          let heavyMin = 0;
          for (let h = 0; h < heavyN; h++) {
            const ca = hpa[h][n] - hpa[h][x];
            const cb = hpb[h][m] - hpb[h][y];
            heavyMin += ca < cb ? ca : cb;
          }
          const lb = anchSuf + heavyMin + (movedA < movedB ? movedA : movedB);
          if (!(x + rem + lb < n || y + rem + lb < m)) break;
        }
        nHi -= 2;
      }
    } else {
      while (nLo <= rangeHi && V[rowOff + ((nLo - bandLo) >> 1)] < 0) nLo += 2;
      while (nHi >= rangeLo && V[rowOff + ((nHi - bandLo) >> 1)] < 0) nHi -= 2;
    }
    if (nLo <= nHi) { liveLo = nLo; liveHi = nHi; }
    else { liveLo = rangeLo; liveHi = rangeHi; }
  }
  }
  if (foundD < 0) throw new Error('diff search exhausted');

  const getV = (d, k) => {
    if (k < cLos[d] || k > cHis[d] || ((k - d) & 1) !== 0) return -1;
    return V[offsets[d] + ((k - kLos[d]) >> 1)];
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

// ---- WASM frontend (v4): intern + anchor bound + search in one memory ----
// JS encodes both texts to UTF-8 (only when well-formed, so byte equality
// is line equality), copies the bytes in, and reads back the search result;
// interning, the LIS bound and the search all run in WASM over the shared
// memory, so no bound arrays are copied between stages. Any failure throws
// and run() falls back to the JS path above.
function frontendWasmRuns(textA, textB, countA, countB) {
  // UTF-8 needs at most 3 bytes per code unit; encodeInto writes straight
  // into WASM memory (no intermediate JS buffer, no copy).
  const capA = textA.length * 3 + 8;
  const capB = textB.length * 3 + 8;
  let size = 1024;
  while (size < (countA + countB) * 2) size *= 2;
  const maxIds = Math.max(countA + countB, 1);
  const pairCap = Math.max(Math.min(countA, countB), 1);
  const align4 = (x) => (x + 3) & ~3;
  const growTo = (end) => {
    if (end > 1_000_000_000) throw new Error('wasm layout too large');
    const pages = Math.ceil(end / 65536);
    const cur = wasmMem.buffer.byteLength / 65536;
    if (pages > cur) wasmMem.grow(pages - cur);
  };
  const I32 = () => new Int32Array(wasmMem.buffer);
  // layout phase 1: texts, ids, hash table, bound scratch
  let p = 64;
  const textAPtr = p; p += align4(capA);
  const textBPtr = p; p += align4(capB);
  const aIdsPtr = p; p += (countA + 4) * 4;
  const bIdsPtr = p; p += (countB + 4) * 4;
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
  growTo(layout1End);
  const encA = textEncoder.encodeInto(textA, new Uint8Array(wasmMem.buffer, textAPtr, capA));
  const encB = textEncoder.encodeInto(textB, new Uint8Array(wasmMem.buffer, textBPtr, capB));
  if (encA.read !== textA.length || encB.read !== textB.length) throw new Error('encodeInto truncated');
  I32().fill(0, occPtr >> 2, (occPtr >> 2) + size);
  const distinct = wasmIntern(textAPtr, encA.written, textBPtr, encB.written, aIdsPtr, bIdsPtr, tabHashPtr, tabIdPtr, occPtr, repStartPtr, repLenPtr, repSrcPtr, size - 1, 0);
  const res1 = I32();
  if (res1[3] !== countA || res1[4] !== countB || res1[5] !== distinct) throw new Error('wasm intern count mismatch');
  const aIds = res1.subarray(aIdsPtr >> 2, (aIdsPtr >> 2) + countA);
  const bIds = res1.subarray(bIdsPtr >> 2, (bIdsPtr >> 2) + countB);
  let head = 0;
  const headCap = countA < countB ? countA : countB;
  while (head < headCap && aIds[head] === bIds[head]) head++;
  let tail = 0;
  while (tail < countA - head && tail < countB - head && aIds[countA - 1 - tail] === bIds[countB - 1 - tail]) tail++;
  const n = countA - tail - head;
  const m = countB - tail - head;
  const aMidPtr = aIdsPtr + head * 4;
  const bMidPtr = bIdsPtr + head * 4;
  const m1 = I32();
  m1.fill(0, cntAPtr >> 2, (cntAPtr >> 2) + distinct);
  m1.fill(0, cntBPtr >> 2, (cntBPtr >> 2) + distinct);
  m1.fill(-1, posAPtr >> 2, (posAPtr >> 2) + distinct);
  m1.fill(0, isRestPtr >> 2, (isRestPtr >> 2) + distinct);
  m1.fill(-1, heavyIdxPtr >> 2, (heavyIdxPtr >> 2) + distinct);
  m1.fill(-1, parentPtr >> 2, (parentPtr >> 2) + pairCap);
  m1.fill(0, fillAPtr >> 2, (fillAPtr >> 2) + maxIds);
  m1.fill(0, fillBPtr >> 2, (fillBPtr >> 2) + maxIds);
  const heavyN = wasmBound1(aMidPtr, n, bMidPtr, m, distinct, cntAPtr, cntBPtr, posAPtr, pjPtr, piPtr, tailsPtr, tailsPPtr, parentPtr, anchIPtr, anchJPtr, isRestPtr, heavyIdxPtr, heavyIdsPtr, occAPtr, occBPtr, occStartAPtr, occStartBPtr, fillAPtr, fillBPtr, 0);
  const tlen = I32()[7];
  // layout phase 2: heavy prefixes + editDist scratch
  p = layout1End;
  const heavyPrefAPtr = p; p += heavyN * (n + 1) * 4;
  const heavyPrefBPtr = p; p += heavyN * (m + 1) * 4;
  const scratchPtr = p; p += 2 * ((2 * (n + m) + 1) + 2) * 4;
  const layout2End = p;
  growTo(layout2End);
  const m2 = I32();
  m2.fill(0, isAnchAPtr >> 2, (isAnchAPtr >> 2) + n);
  m2.fill(0, isAnchBPtr >> 2, (isAnchBPtr >> 2) + m);
  let dub = wasmBound2(aMidPtr, n, bMidPtr, m, distinct, cntAPtr, cntBPtr, anchIPtr, anchJPtr, tlen, isAnchAPtr, isAnchBPtr, combAPtr, combBPtr, isRestPtr, heavyIdxPtr, heavyIdsPtr, heavyN, heavyPrefAPtr, heavyPrefBPtr, occAPtr, occBPtr, occStartAPtr, occStartBPtr, scratchPtr, 0);
  // search layout (same banding arithmetic as middleRuns)
  const kStar = n - m;
  if (dub > n + m) dub = n + m;
  const minDub = kStar >= 0 ? kStar : -kStar;
  if (dub < minDub) dub = minDub;
  if (offBuf.length < dub + 2) {
    const nc = (dub + 2) * 2;
    offBuf = new Int32Array(nc);
    loBuf = new Int32Array(nc);
    wBuf = new Int32Array(nc);
    cLoBuf = new Int32Array(nc);
    cHiBuf = new Int32Array(nc);
  }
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
  if (total > 40_000_000) throw new Error('wasm search layout too large');
  // layout phase 3: search arrays
  p = layout2End;
  const aCopyPtr = p; p += (n + 1) * 4;
  const bCopyPtr = p; p += (m + 1) * 4;
  const vPtr = p; p += total * 4;
  const offPtr = p; p += (dub + 2) * 4;
  const loPtr = p; p += (dub + 2) * 4;
  const wPtr = p; p += (dub + 2) * 4;
  const cLoPtr = p; p += (dub + 2) * 4;
  const cHiPtr = p; p += (dub + 2) * 4;
  growTo(p);
  const mem = I32();
  mem.copyWithin(aCopyPtr >> 2, aMidPtr >> 2, (aMidPtr >> 2) + n);
  mem[(aCopyPtr >> 2) + n] = -1;
  mem.copyWithin(bCopyPtr >> 2, bMidPtr >> 2, (bMidPtr >> 2) + m);
  mem[(bCopyPtr >> 2) + m] = -2;
  mem.set(offBuf.subarray(0, dub + 2), offPtr >> 2);
  mem.set(loBuf.subarray(0, dub + 1), loPtr >> 2);
  mem.set(wBuf.subarray(0, dub + 1), wPtr >> 2);
  const V = mem.subarray(vPtr >> 2, (vPtr >> 2) + total);
  for (let d = 0; d <= dub; d++) {
    const o = offBuf[d];
    V[o - 1] = -1;
    V[o + wBuf[d]] = -1;
    V[o + wBuf[d] + 1] = -1;
  }
  wasmSearch(n, m, dub, tlen, heavyN, aCopyPtr, bCopyPtr, vPtr, offPtr, loPtr, wPtr, cLoPtr, cHiPtr, anchIPtr, anchJPtr, combAPtr, combBPtr, heavyPrefAPtr, heavyPrefBPtr, n + 1, m + 1, 0);
  const foundD = mem[0];
  const foundK = mem[1];
  const foundX = mem[2];
  if (foundD < 0) throw new Error('wasm search found nothing');
  const cLos = mem.subarray(cLoPtr >> 2, (cLoPtr >> 2) + dub + 1);
  const cHis = mem.subarray(cHiPtr >> 2, (cHiPtr >> 2) + dub + 1);
  const offsets = offBuf;
  const kLos = loBuf;
  const getV = (d, k) => {
    if (k < cLos[d] || k > cHis[d] || ((k - d) & 1) !== 0) return -1;
    return V[offsets[d] + ((k - kLos[d]) >> 1)];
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

export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('run expects { old, new } strings');
  }
  const textA = input.old;
  const textB = input.new;
  const scanA = scanLines(textA, 0);
  const scanB = scanLines(textB, 1);
  const n = scanA.count;
  const m = scanB.count;
  let runs = null;
  if (!FORCE_NO_WASM && wasmIntern !== null && textEncoder !== null
    && typeof textA.isWellFormed === 'function' && textA.isWellFormed() && textB.isWellFormed()) {
    try {
      runs = frontendWasmRuns(textA, textB, n, m);
    } catch {
      runs = null;
    }
  }
  if (runs === null) {
    const { aIds, bIds, distinct } = internAll(textA, scanA.starts, n, textB, scanB.starts, m);

    let head = 0;
    const headCap = n < m ? n : m;
    while (head < headCap && aIds[head] === bIds[head]) head++;
    let tail = 0;
    while (tail < n - head && tail < m - head && aIds[n - 1 - tail] === bIds[m - 1 - tail]) tail++;

    const midNa = n - tail - head;
    const midNb = m - tail - head;
    const bound = anchorUpperBound(aIds, head, midNa, bIds, head, midNb, distinct);
    const mid = middleRuns(aIds, head, midNa, bIds, head, midNb, bound.dub, bound.boundData);

    runs = [];
    const pushRun = (kind, count) => {
      if (count <= 0) return;
      const lastRun = runs[runs.length - 1];
      if (lastRun !== undefined && lastRun[0] === kind) lastRun[1] += count;
      else runs.push([kind, count]);
    };
    pushRun(KEEP, head);
    for (const r of mid) pushRun(r[0], r[1]);
    pushRun(KEEP, tail);
  }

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

  const hunks = [];
  for (const blk of blocks) {
    const cur = hunks[hunks.length - 1];
    if (cur !== undefined && blk[0] - (cur[cur.length - 1][0] + cur[cur.length - 1][2]) <= 2 * CONTEXT) cur.push(blk);
    else hunks.push([blk]);
  }

  const startsA = scanA.starts;
  const startsB = scanB.starts;
  const aBare = n > 0 && textA.charCodeAt(textA.length - 1) !== 10;
  const bBare = m > 0 && textB.charCodeAt(textB.length - 1) !== 10;
  const lineA = (i) => textA.slice(startsA[i], startsA[i + 1]);
  const lineB = (i) => textB.slice(startsB[i], startsB[i + 1]);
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
        out += '=' + lineA(at);
        if (aBare && at === n - 1) out += '\n%\n';
        at++;
      }
      for (let i = 0; i < blk[2]; i++) {
        const li = blk[0] + i;
        out += '-' + lineA(li);
        if (aBare && li === n - 1) out += '\n%\n';
      }
      for (let i = 0; i < blk[3]; i++) {
        const li = blk[1] + i;
        out += '+' + lineB(li);
        if (bBare && li === m - 1) out += '\n%\n';
      }
      at = blk[0] + blk[2];
    }
    while (at < oldTo) {
      out += '=' + lineA(at);
      if (aBare && at === n - 1) out += '\n%\n';
      at++;
    }
  }
  return out;
}
