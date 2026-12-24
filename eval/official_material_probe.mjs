// Evaluation-only adapter. The hash-pinned upstream TypeScript stays outside
// this repository, under its own license. No upstream source/table is embedded.
// The MIT referee does not load this adapter or obtain runtime verdicts from it.
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {stripTypeScriptTypes} from 'node:module';
import {createInterface} from 'node:readline';
import vm from 'node:vm';

const expected = '54c625716072f76b38b2b5206b87b5b1f4e1cc9a9968e16443f8a3622d156b1b';
const bytes = readFileSync(process.argv[2]);
if (createHash('sha256').update(bytes).digest('hex') !== expected) throw Error('Wrong official source');
const raw = bytes.toString('utf8');
const names = [...new Set([...raw.matchAll(/\br\.([A-Z][A-Z0-9_]*)/g)].map(m => m[1]))];
const r = Object.fromEntries(names.map((name, index) => [name, (index + 1) * 10]));
const e = {W: 1, B: 2, N: 3};
const context = vm.createContext({r, e, typeutil: {
  invertType: t => t % 10 === e.W ? t + 1 : t % 10 === e.B ? t - 1 : t,
  debugType: t => String(t),
}});
// Only erase types and replace import bindings with the piece-ID adapter above.
// All scenario matching, parity normalization and inversion run upstream code.
const executable = stripTypeScriptTypes(raw.split('\n').filter(l => !l.startsWith('import ')).join('\n'),
  {mode: 'strip'}).replaceAll('export function ', 'function ');
vm.runInContext(executable + '\nglobalThis.ref = {isScenarioInsuffMat, normalizeBishopParities, invertScenario, parse: JSON.parse};', context);
const {isScenarioInsuffMat, normalizeBishopParities, invertScenario, parse} = context.ref;

function check(counts, bounded) {
  if (counts.length !== 12 || counts.some(n => !Number.isInteger(n) || n < 0)) throw Error('Bad inventory');
  if (counts.reduce((a, b) => a + b, 2) >= 11 || counts[5] + counts[11] > 2) return false;
  const kinds = [r.QUEEN, r.ROOK, r.KNIGHT, r.BISHOP, r.BISHOP, r.PAWN];
  let scenarios = [{[r.KING + e.W]: 1, [r.KING + e.B]: 1}];
  const pawns = [];
  for (let i = 0; i < 12; i++) {
    const color = i < 6 ? e.W : e.B;
    const kind = kinds[i % 6];
    if (kind === r.PAWN) {for (let j = 0; j < counts[i]; j++) pawns.push(color); continue;}
    if (!counts[i]) continue;
    const type = kind + color;
    const s = scenarios[0];
    if (kind === r.BISHOP) {(s[type] ??= [0, 0])[i % 6 - 3] += counts[i];}
    else s[type] = counts[i];
  }
  for (const color of pawns) {
    scenarios = scenarios.flatMap(s => [r.PAWN, r.QUEEN, r.ROOK, r.KNIGHT, r.BISHOP, r.BISHOP].map((kind, i) => {
      const next = structuredClone(s), type = kind + color;
      if (kind === r.BISHOP) {(next[type] ??= [0, 0])[i - 4]++;}
      else next[type] = (next[type] ?? 0) + 1;
      return next;
    }));
  }
  return scenarios.every(s => {
    s = parse(JSON.stringify(s)); // Preserve upstream Array instanceof checks across VM realms.
    normalizeBishopParities(s);
    return isScenarioInsuffMat(s, bounded) || isScenarioInsuffMat(invertScenario(s), bounded);
  });
}

for await (const line of createInterface({input: process.stdin})) {
  const request = JSON.parse(line);
  process.stdout.write(JSON.stringify({dead_draw: check(request.counts, Boolean(request.bounded)), source_sha256: expected}) + '\n');
}
