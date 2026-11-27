// Patch builder written for the diff-speed bounty.
// Input shape: { old: string, new: string }. Output: one patch string.
//
// Kind codes used internally while computing the edit script.
const KEEP = 0;
const DEL = 1;
const INS = 2;
const OPCHAR = ['=', '-', '+'];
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

// Myers greedy search over the middle slices of the interned line ids,
// A[aOff..aOff+aLen) (old) and B[bOff..bOff+bLen) (new). Positions: x =
// index of the last consumed old
// line within the slice (-1 before the first), y = x - k for diagonal k.
// For each edit count d the furthest x on every diagonal k = -d..d (step 2)
// is kept in one Int32Array row (index (k+d)/2) stored as x+2, so the
// zero-initialised 0 means no path reaches that diagonal; all rows are
// retained so the winning path can be walked backwards at the end. At
// each step the candidate arriving by a deletion (from diagonal
// k-1) and the candidate arriving by an insertion (from diagonal k+1) are
// compared by how far into the old text they reach; on a tie the deletion
// candidate is taken. A candidate that would step past either end is not
// considered. After the step, matching lines are consumed greedily.
// Backtracking applies the same comparison to the stored rows, so it
// retraces exactly the path the forward search chose.
function middleRuns(A, aOff, aLen, B, bOff, bLen) {
  const maxD = aLen + bLen;
  const rows = [];

  // Walk the stored rows backwards from (d, k, x), collecting runs
  // newest-first, then hand them back oldest-first as [kind, count] pairs.
  const backtrack = (d, k, x) => {
    const rev = [];
    while (d > 0) {
      const i = (k + d) >> 1;
      const prev = rows[d - 1];
      const sDel = i > 0 ? prev[i - 1] : 0;
      const sIns = i < d ? prev[i] : 0;
      const delOk = sDel !== 0 && sDel <= aLen;
      const insOk = sIns !== 0 && sIns - k < bLen + 2;
      let startX;
      let kind;
      if (delOk && (!insOk || sDel + 1 >= sIns)) {
        startX = sDel - 1;
        kind = DEL;
        k -= 1;
        x = sDel - 2;
      } else {
        startX = sIns - 2;
        kind = INS;
        k += 1;
        x = sIns - 2;
      }
      // The snake after the step: the row value less where the step landed.
      const snake = rows[d][i] - 2 - startX;
      if (snake > 0) rev.push([KEEP, snake]);
      rev.push([kind, 1]);
      d -= 1;
    }
    if (x + 1 > 0) rev.push([KEEP, x + 1]);
    rev.reverse();
    return rev;
  };

  // d = 0: only the opening run of matches.
  {
    let x = -1;
    let y = -1;
    while (x + 1 < aLen && y + 1 < bLen && A[aOff + x + 1] === B[bOff + y + 1]) {
      x += 1;
      y += 1;
    }
    rows.push(new Int32Array([x + 2]));
    if (x + 1 >= aLen && y + 1 >= bLen) return backtrack(0, 0, x);
  }

  let prev = rows[0];
  for (let d = 1; d <= maxD; d++) {
    const cur = new Int32Array(d + 1);
    rows.push(cur);
    for (let k = -d, i = 0; k <= d; k += 2, i++) {
      const sDel = i > 0 ? prev[i - 1] : 0;
      const sIns = i < d ? prev[i] : 0;
      const delOk = sDel !== 0 && sDel <= aLen;
      const insOk = sIns !== 0 && sIns - k < bLen + 2;
      if (!delOk && !insOk) continue;
      let x = delOk && (!insOk || sDel + 1 >= sIns) ? sDel - 1 : sIns - 2;

      // Consume the run of equal lines just past (x, y) on this diagonal.
      let y = x - k;
      while (x + 1 < aLen && y + 1 < bLen && A[aOff + x + 1] === B[bOff + y + 1]) {
        x += 1;
        y += 1;
      }
      cur[i] = x + 2;
      if (x + 1 >= aLen && y + 1 >= bLen) return backtrack(d, k, x);
    }
    prev = cur;
  }
  throw new Error('diff search exhausted');
}

// Render one covered line: op char + line, plus a "%" line after a line
// that carries no newline of its own.
function renderLine(op, line, sink) {
  sink.push(op, line);
  if (!line.endsWith('\n')) sink.push('\n%\n');
}

export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('run expects { old, new } strings');
  }
  const A = cutLines(input.old);
  const B = cutLines(input.new);
  const n = A.length;
  const m = B.length;

  // Intern every distinct line to a small integer id, so the search below
  // compares ints instead of strings. Id equality is line equality: the
  // map keys lines by their exact code units.
  const ids = new Map();
  const aIds = new Int32Array(n);
  const bIds = new Int32Array(m);
  for (let i = 0; i < n; i++) {
    let id = ids.get(A[i]);
    if (id === undefined) {
      id = ids.size;
      ids.set(A[i], id);
    }
    aIds[i] = id;
  }
  for (let i = 0; i < m; i++) {
    let id = ids.get(B[i]);
    if (id === undefined) {
      id = ids.size;
      ids.set(B[i], id);
    }
    bIds[i] = id;
  }

  // Longest shared head, then longest shared tail of what remains.
  let head = 0;
  const headCap = n < m ? n : m;
  while (head < headCap && aIds[head] === bIds[head]) head += 1;
  let tailLen = 0;
  while (tailLen < n - head && tailLen < m - head && aIds[n - 1 - tailLen] === bIds[m - 1 - tailLen]) {
    tailLen += 1;
  }

  // Full run list: head keeps, middle script, tail keeps. Neighbouring
  // runs of the same kind are fused so later passes see maximal runs.
  const runs = [];
  const pushRun = (kind, count) => {
    if (count <= 0) return;
    const lastRun = runs[runs.length - 1];
    if (lastRun !== undefined && lastRun[0] === kind) lastRun[1] += count;
    else runs.push([kind, count]);
  };
  pushRun(KEEP, head);
  const mid = middleRuns(aIds, head, n - tailLen - head, bIds, head, m - tailLen - head);
  for (const r of mid) pushRun(r[0], r[1]);
  pushRun(KEEP, tailLen);

  // Collapse the runs into change blocks: a block gathers every deletion
  // and insertion sitting between the same pair of kept lines. Block
  // fields: [oldAt, newAt, delCount, insCount].
  const blocks = [];
  let oi = 0;
  let ni = 0;
  let totalDel = 0;
  let totalIns = 0;
  for (const [kind, count] of runs) {
    if (kind === KEEP) {
      oi += count;
      ni += count;
      continue;
    }
    let blk = blocks[blocks.length - 1];
    if (blk === undefined || blk[0] + blk[2] !== oi || blk[1] + blk[3] !== ni) {
      blk = [oi, ni, 0, 0];
      blocks.push(blk);
    }
    if (kind === DEL) {
      blk[2] += count;
      oi += count;
      totalDel += count;
    } else {
      blk[3] += count;
      ni += count;
      totalIns += count;
    }
  }

  // Group blocks into hunks: blocks separated by at most 2*CONTEXT kept
  // lines land in the same hunk.
  const hunks = [];
  for (const blk of blocks) {
    const cur = hunks[hunks.length - 1];
    if (cur !== undefined) {
      const prev = cur[cur.length - 1];
      if (blk[0] - (prev[0] + prev[2]) <= 2 * CONTEXT) {
        cur.push(blk);
        continue;
      }
    }
    hunks.push([blk]);
  }

  const parts = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${totalDel} inserted=${totalIns}\n`];
  for (const hunk of hunks) {
    const firstBlk = hunk[0];
    const lastBlk = hunk[hunk.length - 1];
    const oldFrom = Math.max(0, firstBlk[0] - CONTEXT);
    const newFrom = firstBlk[1] - (firstBlk[0] - oldFrom);
    const trailing = Math.min(CONTEXT, n - (lastBlk[0] + lastBlk[2]));
    const oldTo = lastBlk[0] + lastBlk[2] + trailing;
    const newTo = lastBlk[1] + lastBlk[3] + trailing;
    parts.push(`@ ${oldFrom + 1} ${oldTo - oldFrom} ${newFrom + 1} ${newTo - newFrom}\n`);

    let at = oldFrom;
    for (const blk of hunk) {
      while (at < blk[0]) {
        renderLine(OPCHAR[KEEP], A[at], parts);
        at += 1;
      }
      for (let i = 0; i < blk[2]; i++) renderLine(OPCHAR[DEL], A[blk[0] + i], parts);
      for (let i = 0; i < blk[3]; i++) renderLine(OPCHAR[INS], B[blk[1] + i], parts);
      at = blk[0] + blk[2];
    }
    while (at < oldTo) {
      renderLine(OPCHAR[KEEP], A[at], parts);
      at += 1;
    }
  }
  return parts.join('');
}
