// Perte hinge top-K lissée (Garcin et al., 2022, éq. 10) et entropie croisée, avec leur gradient.
// Même calcul que NoisedTopKHingeLoss.forward dans experiments/src/losses.py, pour un seul exemple ;
// experiments/tests/test_demo_js.py compare les deux avec le même bruit.

/** Indice de la k-ième plus grande valeur (k = 1 : le maximum). */
function indiceDuKieme(valeurs, k) {
  return valeurs.map((_, i) => i).sort((a, b) => valeurs[b] - valeurs[a] || a - b)[k - 1];
}

/**
 * @param {number[]} scores  un score par classe
 * @param {number} y         indice de la vraie classe
 * @param {{K: number, eps: number, bruit: number[][], marge?: number}} options
 *        bruit : B tirages gaussiens, un nombre par classe
 */
export function perteLissee(scores, y, { K, eps, bruit, marge = 1 }) {
  const lignes = eps === 0 ? [scores.map(() => 0)] : bruit;
  const tirages = lignes.map((z) => {
    const perturbes = scores.map((s, j) => s + eps * z[j]);
    const classe = indiceDuKieme(perturbes, K + 1);
    return { classe, valeur: perturbes[classe] };
  });
  const seuil = tirages.reduce((t, d) => t + d.valeur, 0) / tirages.length;
  const perte = Math.max(0, marge + seuil - scores[y]);

  // Chaque tirage ne touche qu'une classe : on compte, puis on divise, pour garder des zéros exacts.
  const comptes = scores.map(() => 0);
  if (perte > 0) {
    for (const d of tirages) comptes[d.classe] += 1;
    comptes[y] -= tirages.length;
  }
  const gradient = comptes.map((n) => n / tirages.length);
  return { perte, seuil, tirages, gradient, nonNuls: comptes.filter((n) => n !== 0).length };
}

export function entropieCroisee(scores, y) {
  const max = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - max));
  const somme = exps.reduce((a, b) => a + b, 0);
  const gradient = exps.map((e, j) => e / somme - (j === y ? 1 : 0));
  return {
    perte: Math.log(somme) - (scores[y] - max),
    gradient,
    nonNuls: gradient.filter((g) => g !== 0).length,
  };
}

/** Bruit gaussien reproductible (mulberry32 puis Box-Muller). */
export function bruitGaussien(B, L, graine) {
  let a = graine >>> 0;
  const uniforme = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normale = () => Math.sqrt(-2 * Math.log(1 - uniforme())) * Math.cos(2 * Math.PI * uniforme());
  return Array.from({ length: B }, () => Array.from({ length: L }, normale));
}
