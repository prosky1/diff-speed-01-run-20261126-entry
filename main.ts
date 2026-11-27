// Harness driver: read the case list from the input directory, answer
// every case with run() from solve.js, and write the answers back in
// the same order.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setFlagsFromString } from 'node:v8';

setFlagsFromString('--no-incremental-marking');

const { run } = (await import(new URL('./solve.js', import.meta.url).href)) as {
  run: (input: unknown) => unknown;
};

const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function solveAll(cases: { id: string; input: unknown }[]): unknown[] {
  const answers: unknown[] = new Array(cases.length);
  for (let i = 0; i < cases.length; i++) {
    answers[i] = run(cases[i].input);
  }
  return answers;
}

function main(): void {
  const raw = readFileSync(join(inDir, 'cases.json'), 'utf8');
  const cases = JSON.parse(raw) as { id: string; input: unknown }[];
  writeFileSync(join(outDir, 'answers.json'), JSON.stringify(solveAll(cases)));
}

main();
