// Les pages française et anglaise doivent garder la même structure et les mêmes textes à traduire.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import textes from '../textes.js';

const lire = (f) => readFileSync(new URL(`../${f}`, import.meta.url), 'utf8');
const squelette = (html) => [...html.matchAll(/<\/?([a-z][a-z0-9]*)[^>]*>/g)].map((m) => {
  const id = m[0].match(/\bid="([^"]+)"/)?.[1];
  return m[0].startsWith('</') ? `/${m[1]}` : m[1] + (id ? `#${id}` : '');
});

const fr = lire('index.html'), en = lire('en/index.html');
assert.deepEqual(squelette(en), squelette(fr), 'les deux pages n\'ont pas les mêmes éléments');

const forme = (o) => Object.entries(o).map(([k, v]) => [k, typeof v === 'object' ? Object.keys(v) : typeof v === 'function' ? v.length : 'texte']);
const { rang: r1, ...tfr } = textes.fr, { rang: r2, ...ten } = textes.en;
assert.deepEqual(forme(ten), forme(tfr), 'textes.js : clés ou paramètres différents');
assert.deepEqual([2, 3, 4, 11].map(r2), ['2nd', '3rd', '4th', '11th']);
assert.equal(r1(6), '6e');

for (const [page, dossier] of [[fr, ''], [en, 'en/']]) {
  for (const [, cible] of page.matchAll(/(?:src|href)="(?!https?:|#)([^"]+)"/g)) {
    assert.ok(existsSync(new URL(`../${dossier}${cible}`, import.meta.url)), `lien mort : ${dossier}${cible}`);
  }
  const image = page.match(/og:image" content="https:\/\/topk-smoothing\.vercel\.app\/([^"]+)"/)[1];
  assert.ok(existsSync(new URL(`../${image}`, import.meta.url)), `image de partage absente : ${image}`);
}
console.log('[OK] pages française et anglaise : même structure, mêmes textes, aucun lien mort');
