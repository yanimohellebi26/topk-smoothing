// Lit des cas en JSON sur l'entrée standard, écrit la perte et le gradient calculés par perte.js.
import { readFileSync } from 'node:fs';
import { entropieCroisee, perteLissee } from '../perte.js';

const cas = JSON.parse(readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(cas.map(({ scores, y, ...options }) => ({
  lissee: perteLissee(scores, y, options),
  ce: entropieCroisee(scores, y),
}))));
