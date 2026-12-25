// Textes écrits par page.js, dans les deux langues de la page.
// Les textes fixes sont dans index.html (français) et en/index.html (anglais).
// tests/langues.mjs vérifie que les deux langues ont les mêmes clés.

const rangAnglais = (n) => {
  const fin = n % 100 >= 11 && n % 100 <= 13 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] ?? 'th');
  return `${n}${fin}`;
};

export default {
  fr: {
    nombres: 'fr-FR',
    pourcent: ' %',
    classes: ['érable', 'chêne', 'saule', 'pin', 'palmier', 'forêt', 'montagne', 'plaine', 'nuage', 'mer',
      'renard', 'loup', 'ours', 'pomme', 'poire', 'orange', 'maison', 'château', 'pont', 'route'],
    scoreDe: (c) => `Score de ${c}`,
    rang: (n) => (n === 1 ? '1er' : `${n}e`),
    seuil: (v) => `seuil lissé ${v}`,
    seuilMarge: 'seuil + marge de 1',
    perte: (v) => `perte ${v}`,
    gradientLissee: 'gradient de la perte lissée',
    gradientCe: "gradient de l'entropie croisée",
    perteNulle: "Perte lissée nulle : la vraie classe dépasse le seuil de plus d'une marge, aucune classe ne bouge.",
    phraseLissee: (n, L, borne) => `Perte lissée : marge, plus seuil, moins score de la vraie classe. Son gradient touche <b class="bleu">${n} classe${n > 1 ? 's' : ''} sur ${L}</b>${borne ? ` (au plus B + 1 = ${borne})` : ''}.`,
    phraseCe: (n, L) => `Entropie croisée des mêmes scores. Son gradient touche <b>${n} classes sur ${L}</b>.`,
    epsVocal: (e, perte, n) => `epsilon ${e}, perte lissée ${perte}, gradient sur ${n} classe${n > 1 ? 's' : ''}`,
    et: 'et',
    lectureEps: (e, top5, top1) => `Mesure la plus proche du curseur, ε = ${e} : <b class="bleu">${top5}</b> de top-5, <b class="bleu">${top1}</b> de top-1.`,
    borne: (n) => `borne B + 1 = ${n}`,
    ce: 'entropie croisée',
    ceCourt: 'CE',
    faux: (p, taux, petit) => (p === 0 && !petit ? 'aucune étiquette fausse' : `${taux} ${petit ? 'de faux' : "d'étiquettes fausses"}`),
    methodes: {
      logit_adj: 'Logit Adjustment', ldam_drw: 'LDAM-DRW', ce: 'Entropie croisée', focal: 'Focale', ldam: 'LDAM',
      berrada: 'Berrada et al.', noised_imbal_gauss: 'Top-K lissée, déséquilibrée',
    },
    secondes: 'secondes par époque',
    ceTemps: (t) => `entropie croisée ${t} s`,
    lisseeTemps: (t) => `perte lissée ${t} s`,
    legendeEps: (E) => `Figure 2. Précision sur le jeu de test de CIFAR-100, ResNet-32, K = 5, B = ${E.B}, ${E.epoques} époques, une graine par point.`,
    legendeNnz: (E) => `Figure 3. Coordonnées non nulles du gradient par exemple, en moyenne après la première époque des entraînements de la figure 2 (B = ${E.B}, une graine).`,
    legendeBruit: (epoques, g, g02) => `Figure 4. Top-5 de test, CIFAR-100, ResNet-32, ${epoques} époques, moyenne et écart-type sur ${g} graines, ${g02} pour ε = 0,2. En noir l'entropie croisée, qui n'a pas de paramètre ε ; en bleu la perte lissée (K = 5, B = 10), aux seules valeurs de ε essayées. Une étiquette fausse reste dans la même superclasse.`,
    legendeLt: (D, min, max) => `Figure 5. Top-5 de test moyenné par classe, CIFAR-100-LT (facteur de déséquilibre 100), ResNet-32, ${D.epoques} époques, moyenne et écart-type sur ${D.graines} graines. Perte lissée à bruit gaussien, ε = 0,1 sur des scores cosinus, B = 5 ; ses trois autres variantes testées donnent ${min} à ${max}.`,
  },

  en: {
    nombres: 'en-US',
    pourcent: '%',
    classes: ['maple', 'oak', 'willow', 'pine', 'palm', 'forest', 'mountain', 'plain', 'cloud', 'sea',
      'fox', 'wolf', 'bear', 'apple', 'pear', 'orange', 'house', 'castle', 'bridge', 'road'],
    scoreDe: (c) => `Score for ${c}`,
    rang: rangAnglais,
    seuil: (v) => `smoothed threshold ${v}`,
    seuilMarge: 'threshold + margin of 1',
    perte: (v) => `loss ${v}`,
    gradientLissee: 'gradient of the smoothed loss',
    gradientCe: 'gradient of cross-entropy',
    perteNulle: 'The smoothed loss is zero: the true class clears the threshold by more than the margin, so no class moves.',
    phraseLissee: (n, L, borne) => `Smoothed loss: margin, plus threshold, minus the true class score. Its gradient reaches <b class="bleu">${n} of ${L} classes</b>${borne ? ` (at most B + 1 = ${borne})` : ''}.`,
    phraseCe: (n, L) => `Cross-entropy on the same scores. Its gradient reaches <b>${n} of ${L} classes</b>.`,
    epsVocal: (e, perte, n) => `epsilon ${e}, smoothed loss ${perte}, gradient on ${n} class${n === 1 ? '' : 'es'}`,
    et: 'and',
    lectureEps: (e, top5, top1) => `Measurement closest to the slider, ε = ${e}: <b class="bleu">${top5}</b> top-5, <b class="bleu">${top1}</b> top-1.`,
    borne: (n) => `bound B + 1 = ${n}`,
    ce: 'cross-entropy',
    ceCourt: 'CE',
    faux: (p, taux, petit) => (p === 0 && !petit ? 'no wrong labels' : `${taux} ${petit ? 'wrong' : 'wrong labels'}`),
    methodes: {
      logit_adj: 'Logit Adjustment', ldam_drw: 'LDAM-DRW', ce: 'Cross-entropy', focal: 'Focal', ldam: 'LDAM',
      berrada: 'Berrada et al.', noised_imbal_gauss: 'Smoothed top-K, imbalanced',
    },
    secondes: 'seconds per epoch',
    ceTemps: (t) => `cross-entropy ${t} s`,
    lisseeTemps: (t) => `smoothed loss ${t} s`,
    legendeEps: (E) => `Figure 2. Accuracy on the CIFAR-100 test set, ResNet-32, K = 5, B = ${E.B}, ${E.epoques} epochs, one seed per point.`,
    legendeNnz: (E) => `Figure 3. Non-zero gradient coordinates per example, averaged after the first epoch of the runs in figure 2 (B = ${E.B}, one seed).`,
    legendeBruit: (epoques, g, g02) => `Figure 4. Test top-5, CIFAR-100, ResNet-32, ${epoques} epochs, mean and standard deviation over ${g} seeds, ${g02} for ε = 0.2. Black is cross-entropy, which has no ε parameter; blue is the smoothed loss (K = 5, B = 10), only at the ε values we tried. A wrong label stays within the same superclass.`,
    legendeLt: (D, min, max) => `Figure 5. Class-averaged test top-5, CIFAR-100-LT (imbalance factor 100), ResNet-32, ${D.epoques} epochs, mean and standard deviation over ${D.graines} seeds. Smoothed loss with Gaussian noise, ε = 0.1 on cosine scores, B = 5; the three other variants we tested give ${min} to ${max}.`,
  },
};
