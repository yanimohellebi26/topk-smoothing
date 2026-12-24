import donnees from './donnees.js';
import { bruitGaussien, entropieCroisee, perteLissee } from './perte.js';

const $ = (id) => document.getElementById(id);
const NOIR = '#000', BLEU = '#1a3cc8', TRAIT = '#c9c9c9', BARRE = '#dedede';

// ── Nombres ────────────────────────────────────────────────────────────────
const nb = (x, d = 1) => {
  const t = Math.abs(x) < 0.5 * 10 ** -d ? 0 : x;
  return t.toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−');
};
const nbEps = (e) => (e === 0 ? '0' : Number(e.toPrecision(2)).toLocaleString('fr-FR', { maximumFractionDigits: 6 }));

// ── État ───────────────────────────────────────────────────────────────────
const CLASSES = ['érable', 'chêne', 'saule', 'pin', 'palmier', 'forêt', 'montagne', 'plaine', 'nuage', 'mer',
  'renard', 'loup', 'ours', 'pomme', 'poire', 'orange', 'maison', 'château', 'pont', 'route'];
const DEPART = [1.8, 3.1, 2.0, 1.4, -0.2, 2.7, 0.3, 0.6, -0.8, -1.2, -0.4, -0.9, -0.1, 0.9, 1.6, 0.2, -0.6, -1.0, -1.4, -0.5];
const TIRAGES = [1, 2, 3, 5, 10, 50];
const SCORE_MIN = -2, SCORE_MAX = 4.5;
const etat = { scores: [...DEPART], y: 0, K: 5, B: 10, eps: 0.2, graine: 7 };
let bruit = bruitGaussien(50, CLASSES.length, etat.graine);

// ── L'axe ε, commun aux figures 2 à 4 ──────────────────────────────────────
// Position 0 : ε = 0. De RUPTURE à 1 : 10⁻⁴ à 10², échelle logarithmique.
const RUPTURE = 0.08, LOG_MIN = -4, LOG_MAX = 2;
const posEps = (e) => (e === 0 ? 0 : RUPTURE + (1 - RUPTURE) * (Math.log10(e) - LOG_MIN) / (LOG_MAX - LOG_MIN));
const epsPos = (u) => (u < RUPTURE ? 0 : 10 ** (LOG_MIN + (LOG_MAX - LOG_MIN) * (u - RUPTURE) / (1 - RUPTURE)));
const MARGE = { g: 40, d: 20 };
const xEps = (e, W) => MARGE.g + posEps(e) * (W - MARGE.g - MARGE.d);

const E = donnees.epsilon;
const plusProche = (eps, points) => points.reduce((a, b) =>
  (Math.abs(posEps(b.eps) - posEps(eps)) < Math.abs(posEps(a.eps) - posEps(eps)) ? b : a));

// ── Petits outils SVG ──────────────────────────────────────────────────────
const ligne = (x1, y1, x2, y2, c = NOIR, l = 1, plus = '') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="${l}" ${plus}/>`;
const texte = (x, y, t, classe = '', ancre = 'start', plus = '') => `<text x="${x}" y="${y}" class="${classe}" text-anchor="${ancre}" ${plus}>${t}</text>`;
const rond = (x, y, r, plein, c) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${plein ? c : '#fff'}" stroke="${c}" stroke-width="2"/>`;
const trace = (pts, c, l = 2, plus = '') => `<path d="M${pts.map((p) => p.map((v) => v.toFixed(1)).join(' ')).join('L')}" fill="none" stroke="${c}" stroke-width="${l}" ${plus}/>`;

function toile(id, H) {
  const svg = $(id), W = svg.parentElement.clientWidth;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.height = `${H}px`;
  return { svg, W, petit: W < 560 };
}
const curseur = (W, H) => ligne(xEps(etat.eps, W), 0, xEps(etat.eps, W), H, BLEU, 1.5);

// ── Figure 1 : un exemple ──────────────────────────────────────────────────
let geo;           // géométrie courante, relue par les poignées
let domaineFige;   // pendant qu'on tire une barre, l'échelle ne bouge pas

function figureExemple(lis, ce) {
  const grand = innerWidth > 1080;
  const H = grand ? Math.max(400, Math.min(640, innerHeight - 316)) : 420;
  const { svg, W, petit } = toile('fig-exemple', H);
  const g = 32, L = CLASSES.length, col = (W - g) / L;
  const bandeNoms = petit ? 70 : 54, bandeGrad = 86;
  const haut = 16, bas = H - bandeNoms - bandeGrad;

  const v = lis.tirages.map((t) => t.valeur);
  const [min, max] = domaineFige ?? [
    Math.min(SCORE_MIN, ...v) - 0.2,
    Math.max(SCORE_MAX, lis.seuil + 1, ...v) + 0.2,
  ];
  const Y = (s) => bas - (s - min) / (max - min) * (bas - haut);
  geo = { g, col, haut, bas, min, max, Y };

  let o = '';
  // graduations
  const pas = [1, 2, 5, 10, 20, 50, 100].find((p) => (max - min) / p <= 7) ?? 200;
  for (let t = Math.ceil(min / pas) * pas; t <= max; t += pas) {
    o += ligne(g, Y(t), W, Y(t), t === 0 ? NOIR : '#ececec') + texte(g - 8, Y(t) + 4, nb(t, 0), 'doux', 'end');
  }
  // barres
  etat.scores.forEach((s, j) => {
    const x = g + j * col, l = col * 0.7, a = Math.min(Y(s), Y(0)), h = Math.abs(Y(s) - Y(0));
    o += `<rect x="${x + (col - l) / 2}" y="${a}" width="${l}" height="${h}" fill="${j === etat.y ? '#a6a6a6' : BARRE}"/>`;
    o += ligne(x + (col - l) / 2, Y(s), x + (col + l) / 2, Y(s), NOIR, 3);
    const cx = x + col / 2, vrai = j === etat.y;
    o += petit
      ? texte(cx + 4, bas + 8, CLASSES[j], vrai ? 'gras' : '', 'end', `transform="rotate(-90 ${cx + 4} ${bas + 8})"`)
      : texte(cx + 6, bas + 16, CLASSES[j], vrai ? 'gras' : '', 'end', `transform="rotate(-38 ${cx + 6} ${bas + 16})"`);
  });
  // seuil et marge
  const ys = Y(lis.seuil), ym = Y(lis.seuil + 1);
  o += ligne(g, ys, W, ys, BLEU, 1.5);
  o += texte(W, ys + (ys - ym > 20 ? 16 : 18), `seuil lissé ${nb(lis.seuil, 2)}`, 'b halo', 'end');
  if (ys - ym > 9) {
    o += ligne(g, ym, W, ym, BLEU, 1.5, 'stroke-dasharray="5 4"');
    if (ys - ym > 20) o += texte(W, ym - 6, 'seuil + marge de 1', 'b halo', 'end');
  }
  // nuage des tirages
  const vus = {};
  for (const t of lis.tirages) {
    const n = vus[t.classe] = (vus[t.classe] ?? 0) + 1;
    const dec = lis.tirages.length === 1 ? 0 : ((n * 0.618) % 1 - 0.5) * col * 0.55;
    o += `<circle cx="${g + (t.classe + 0.5) * col + dec}" cy="${Y(t.valeur)}" r="${petit ? 3.5 : 5}" fill="${BLEU}" fill-opacity=".72" stroke="#fff"/>`;
  }
  // la perte, comme une longueur
  if (lis.perte > 0) {
    const x = g + (etat.y + 0.5) * col, y1 = Y(etat.scores[etat.y]);
    const droite = etat.y < L * 0.7;
    o += ligne(x, y1, x, ym, BLEU, 5);
    o += texte(x + (droite ? 9 : -9), ym - 8, `perte ${nb(lis.perte, 2)}`, 'b gras halo', droite ? 'start' : 'end');
  }
  // gradients
  const zero = bas + bandeNoms + bandeGrad / 2, demi = bandeGrad / 2 - 4;
  const barre = (x, l, d, c) => (d === 0 ? '' : `<rect x="${x}" y="${d > 0 ? zero - Math.max(1.5, d * demi) : zero}" width="${l}" height="${Math.max(1.5, Math.abs(d) * demi)}" fill="${c}"/>`);
  o += ligne(g, zero, W, zero, TRAIT);
  o += texte(g - 8, zero - demi + 8, '1', 'doux', 'end') + texte(g - 8, zero + 4, '0', 'doux', 'end') + texte(g - 8, zero + demi, '−1', 'doux', 'end');
  const lb = Math.min(12, col * 0.32);
  for (let j = 0; j < L; j++) {
    const c = g + (j + 0.5) * col;
    o += barre(c - lb - 0.5, lb, lis.gradient[j], BLEU) + barre(c + 0.5, lb, ce.gradient[j], NOIR);
  }
  o += texte(W, zero + demi - 14, 'gradient de la perte lissée', 'b halo', 'end') + texte(W, zero + demi + 2, "gradient de l'entropie croisée", 'halo', 'end');
  svg.innerHTML = o;

  // poignées
  [...$('poignees').children].forEach((p, j) => {
    const s = etat.scores[j];
    p.style.cssText = `left:${g + j * col}px;width:${col}px;top:${haut}px;height:${bas - haut}px;--prise:${Y(s) - haut}px`;
    p.setAttribute('aria-valuenow', s.toFixed(1));
    p.setAttribute('aria-valuetext', nb(s, 1));
  });
}

function phrases(lis, ce) {
  const sy = etat.scores[etat.y], L = CLASSES.length;
  $('formule').innerHTML = `<span class="bleu">max(0, 1 + ${nb(lis.seuil, 2)} − ${sy < 0 ? `(${nb(sy, 2)})` : nb(sy, 2)}) = ${nb(lis.perte, 2)}</span>`;
  $('phrase-lissee').innerHTML = lis.perte === 0
    ? 'Perte lissée nulle : la vraie classe dépasse le seuil de plus d\'une marge, aucune classe ne bouge.'
    : `Perte lissée : marge, plus seuil, moins score de la vraie classe. Son gradient touche <b class="bleu">${lis.nonNuls} classe${lis.nonNuls > 1 ? 's' : ''} sur ${L}</b>${etat.eps === 0 || etat.B + 1 > L ? '' : ` (au plus B + 1 = ${etat.B + 1})`}.`;
  $('formule-ce').innerHTML = `−log <i>p</i><sub><i>y</i></sub> = ${nb(ce.perte, 2)}`;
  $('phrase-ce').innerHTML = `Entropie croisée des mêmes scores. Son gradient touche <b>${ce.nonNuls} classes sur ${L}</b>.`;
  $('rang').textContent = `${etat.K + 1}e`;
}

// ── Figure 2 : précision selon ε ───────────────────────────────────────────
function courbeEps(id, H, { cle, max, graduations, unite, serie2, dessous }) {
  const { svg, W, petit } = toile(id, H);
  const Y = (v) => H - 8 - v / max * (H - 26);
  let o = '';
  for (const t of graduations) o += ligne(MARGE.g, Y(t), W - MARGE.d, Y(t), t === 0 ? NOIR : '#e6e6e6') + texte(MARGE.g - 8, Y(t) + 4, t, 'doux', 'end');
  o += curseur(W, H);
  const proche = plusProche(etat.eps, E.points);
  const serie = (k, l) => {
    const pts = E.points.filter((p) => p.eps > 0).map((p) => [xEps(p.eps, W), Y(p[k])]);
    let s = trace(pts, BLEU, l, l < 2 ? 'stroke-dasharray="2 4" stroke-linecap="round"' : '');
    for (const p of E.points) s += rond(xEps(p.eps, W), Y(p[k]), p === proche ? 7 : 4, p === proche, BLEU);
    return s;
  };
  if (serie2) o += serie(serie2, 1.8);
  o += serie(cle, 2.5);
  // l'étiquette se met du côté opposé au trait du curseur
  const x = xEps(proche.eps, W), fin = x > W - 110 || (proche.eps > 1e-3 && xEps(etat.eps, W) > x + 1);
  const valeur = (k) => `${nb(proche[k])}${unite}`;
  if (serie2 && Math.abs(Y(proche[serie2]) - Y(proche[cle])) < 18) {   // points presque confondus : une seule étiquette
    o += texte(x + 12, Y(proche[cle]) - 20, `${valeur(cle)} et ${valeur(serie2)}`, 'b gras halo');
  } else {
    for (const k of [cle, serie2].filter(Boolean)) {
      o += texte(x + (fin ? -12 : 12), Y(proche[k]) + (dessous ? 22 : -10), valeur(k), 'b gras halo', fin ? 'end' : 'start');
    }
  }
  return { svg, W, Y, petit, o };
}

function figureEps() {
  const f = courbeEps('fig-eps', 300, { cle: 'top5', max: 100, graduations: [0, 25, 50, 75, 100], unite: ' %', serie2: 'top1' });
  const x = xEps(0.045, f.W);
  f.o += texte(x - 8, f.Y(62), 'top-5', 'b halo', 'end') + texte(xEps(0.055, f.W) + 8, f.Y(24), 'top-1', 'b halo');
  f.svg.innerHTML = f.o;
  const p = plusProche(etat.eps, E.points);
  $('lecture-eps').innerHTML = `Mesure la plus proche du curseur, ε = ${nbEps(p.eps)} : <b class="bleu">${nb(p.top5)} %</b> de top-5, <b class="bleu">${nb(p.top1)} %</b> de top-1.`;
}

// ── Figure 3 : coordonnées non nulles ──────────────────────────────────────
function figureNnz() {
  const f = courbeEps('fig-nnz', 170, { cle: 'nonNuls', max: 14, graduations: [0, 5, 10], unite: '', dessous: true });
  const y = f.Y(E.B + 1);
  f.o = ligne(MARGE.g, y, f.W - MARGE.d, y, BLEU, 1.5, 'stroke-dasharray="5 4"') + texte(MARGE.g + 4, y - 7, `borne B + 1 = ${E.B + 1}`, 'b halo') + f.o;
  f.svg.innerHTML = f.o;
}

// ── Figure 4 : étiquettes fausses ──────────────────────────────────────────
function figureBruit() {
  const h = 128, N = donnees.bruit.niveaux, H = h * N.length;
  const { svg, W, petit } = toile('fig-bruit', H);
  let o = curseur(W, H);
  const [min, max] = [68, 92];
  N.forEach((n, i) => {
    const Y = (v) => i * h + 14 + (max - v) / (max - min) * (h - 34);
    for (const t of [70, 80, 90]) o += ligne(MARGE.g, Y(t), W - MARGE.d, Y(t), '#e6e6e6') + texte(MARGE.g - 8, Y(t) + 4, t, 'doux', 'end');
    o += ligne(MARGE.g, Y(n.ce.top5), W - MARGE.d, Y(n.ce.top5), NOIR, 2.5);
    o += texte(MARGE.g + 4, Y(n.ce.top5) + 18, `${petit ? 'CE' : 'entropie croisée'} ${nb(n.ce.top5)} %`, 'gras halo');
    o += texte(W - MARGE.d, Y(70) - 6, n.p === 0 ? (petit ? '0 % de faux' : 'aucune étiquette fausse') : `${nb(n.p * 100, 0)} % ${petit ? 'de faux' : "d'étiquettes fausses"}`, 'halo', 'end');
    const pts = n.lissee.map((p) => [xEps(p.eps, W), Y(p.top5)]);
    if (pts.length > 1) o += trace(pts, BLEU, 2.5);
    n.lissee.forEach((p, k) => {
      const [x, y] = pts[k];
      const actif = Math.abs(posEps(p.eps) - posEps(etat.eps)) < 0.03;
      o += ligne(x, Y(p.top5 - p.ecart5), x, Y(p.top5 + p.ecart5), BLEU, 2) + rond(x, y, actif ? 7 : 5, actif, BLEU);
      const gauche = pts.length > 1 && k === 0;   // laisse la place au segment vers le point suivant
      o += texte(x + (gauche ? -12 : 12), y + (p.eps === 1 ? 20 : Math.max(5, Y(n.ce.top5) + 19 - y)), `${nb(p.top5)} %`, 'b gras halo', gauche ? 'end' : 'start');
    });
  });
  svg.innerHTML = o;
}

// ── L'axe lui-même ─────────────────────────────────────────────────────────
function figureAxe() {
  const { svg, W, petit } = toile('fig-axe', 84);
  const y = 34, x0 = xEps(0, W), xr = xEps(1e-4, W), x = xEps(etat.eps, W);
  let o = ligne(0, 0.5, W, 0.5, TRAIT);
  o += ligne(x0, y, xr - 22, y, NOIR, 2) + ligne(xr - 14, y, W - MARGE.d, y, NOIR, 2);
  o += ligne(xr - 25, y + 7, xr - 19, y - 7, NOIR, 1.5) + ligne(xr - 17, y + 7, xr - 11, y - 7, NOIR, 1.5);
  const cote = (e, t) => ligne(xEps(e, W), y - 6, xEps(e, W), y + 6, NOIR, 2) + texte(xEps(e, W), y + 38, t, '', 'middle');
  o += cote(0, '0');
  for (let d = LOG_MIN; d <= LOG_MAX; d++) {
    const e = 10 ** d;
    o += cote(e, petit && d < -2 ? `10<tspan dy="-5" font-size="10">−${-d}</tspan>` : nbEps(e));
    if (!petit && d < LOG_MAX) for (let m = 2; m < 10; m++) o += ligne(xEps(m * e, W), y - 3, xEps(m * e, W), y + 3, NOIR, 1);
  }
  o += ligne(x, 0, x, y, BLEU, 1.5);
  const versGauche = x > W - 130;
  o += texte(x + (versGauche ? -22 : 22), y - 11, `ε = ${nbEps(etat.eps)}`, 'b gras halo', versGauche ? 'end' : 'start', 'style="font-size:17px"');
  svg.innerHTML = o;
  const s = $('eps');
  s.style.left = `${x0 - 14}px`;
  s.style.width = `${W - MARGE.g - MARGE.d + 28}px`;
}

// ── Figures 5 et 6, sans ε ─────────────────────────────────────────────────
function figureDesequilibre() {
  const NOMS = {
    logit_adj: 'Logit Adjustment', ldam_drw: 'LDAM-DRW', ce: 'Entropie croisée', focal: 'Focale', ldam: 'LDAM',
    berrada: 'Berrada et al.', noised_imbal_gauss: 'Top-K lissée, déséquilibrée',
  };
  const M = donnees.desequilibre.methodes;
  const lignes = Object.keys(NOMS).sort((a, b) => M[b].top5 - M[a].top5);
  const pas = 34, { svg, W, petit } = toile('fig-lt', lignes.length * pas + 34);
  const g = petit ? 196 : 210, X = (v) => g + (v - 60) / 14 * (W - g - 16), bas = lignes.length * pas;
  let o = '';
  for (const t of [60, 65, 70]) o += ligne(X(t), 0, X(t), bas, '#e6e6e6') + texte(X(t), bas + 18, `${t} %`, 'doux', 'middle');
  o += ligne(X(M.ce.top5), 0, X(M.ce.top5), bas, NOIR, 1.5);
  lignes.forEach((k, i) => {
    const y = i * pas + pas / 2, m = M[k], lissee = k.startsWith('noised'), c = lissee ? BLEU : NOIR;
    o += texte(0, y + 4, NOMS[k], lissee ? 'b gras' : k === 'ce' ? 'gras' : '');
    o += ligne(X(m.top5 - m.ecart5), y, X(m.top5 + m.ecart5), y, c, 2);
    o += rond(X(m.top5), y, 6, lissee || k === 'ce', c);
    const gauche = m.top5 < M.ce.top5;
    o += texte(X(m.top5 + (gauche ? -1 : 1) * m.ecart5) + (gauche ? -11 : 11), y + 4, nb(m.top5), `${lissee ? 'b ' : ''}${lissee || k === 'ce' ? 'gras ' : ''}halo`, gauche ? 'end' : 'start');
  });
  svg.innerHTML = o;
}

function figureTemps() {
  const T = donnees.temps, H = 272, { svg, W } = toile('fig-temps', H);
  const X = (k) => 40 + (k - 5) / 45 * (W - 40 - 20), Y = (s) => H - 34 - s / 55 * (H - 50);
  let o = '';
  for (const t of [0, 20, 40]) o += ligne(40, Y(t), W - 20, Y(t), t ? '#e6e6e6' : NOIR) + texte(32, Y(t) + 4, t, 'doux', 'end');
  o += texte(40, 12, 'secondes par époque', 'doux');
  T.K.forEach((k) => { o += texte(X(k), H - 14, k === 5 ? 'K = 5' : k, 'doux', 'middle'); });
  const serie = (s, c, l, plus) => trace(s.map((v, i) => [X(T.K[i]), Y(v)]), c, l, plus);
  o += serie(T.berrada, NOIR, 2, 'stroke-dasharray="6 5"') + serie(T.ce, NOIR, 2.5) + serie(T.lissee, BLEU, 2.5);
  o += texte(X(30), Y(T.berrada[3]) - 14, 'Berrada et al.', 'halo', 'end');
  o += texte(X(50), Y(T.berrada[5]) - 10, `${nb(T.berrada[5])} s`, 'halo', 'end');
  o += texte(X(50), Y(T.ce[5]) - 10, `entropie croisée ${nb(T.ce[5])} s`, 'gras halo', 'end');
  o += texte(X(50), Y(T.lissee[5]) + 20, `perte lissée ${nb(T.lissee[5])} s`, 'b gras halo', 'end');
  svg.innerHTML = o;
}

function legendes() {
  const D = donnees.desequilibre;
  document.querySelector('[data-valeur=lissee]').textContent = nb(D.methodes.noised_imbal_gauss.top5);
  document.querySelector('[data-valeur=ce]').textContent = nb(D.methodes.ce.top5);
  $('legende-eps').textContent = `Figure 2. Précision sur le jeu de test de CIFAR-100, ResNet-32, K = 5, B = ${E.B}, ${E.epoques} époques, une graine par point.`;
  $('legende-nnz').textContent = `Figure 3. Coordonnées non nulles du gradient par exemple, en moyenne après la première époque des entraînements de la figure 2 (B = ${E.B}, une graine).`;
  $('legende-bruit').textContent = `Figure 4. Top-5 de test, CIFAR-100, ResNet-32, ${donnees.bruit.epoques} époques, moyenne et écart-type sur ${donnees.bruit.niveaux[0].ce.graines} graines, ${donnees.bruit.niveaux[0].lissee[0].graines} pour ε = 0,2. En noir l'entropie croisée, qui n'a pas de paramètre ε ; en bleu la perte lissée (K = 5, B = 10), aux seules valeurs de ε essayées. Une étiquette fausse reste dans la même superclasse.`;
  const autres = ['noised_bal', 'noised_cos_only', 'noised_imbal_gumbel'].map((k) => D.methodes[k].top5);
  $('legende-lt').textContent = `Figure 5. Top-5 de test moyenné par classe, CIFAR-100-LT (facteur de déséquilibre 100), ResNet-32, ${D.epoques} époques, moyenne et écart-type sur ${D.graines} graines. Perte lissée à bruit gaussien, ε = 0,1 sur des scores cosinus, B = 5 ; ses trois autres variantes testées donnent ${nb(Math.min(...autres))} à ${nb(Math.max(...autres))} %.`;
}

// ── Mise à jour ────────────────────────────────────────────────────────────
function selonEps() {
  const options = { K: etat.K, eps: etat.eps, bruit: bruit.slice(0, etat.B) };
  const lis = perteLissee(etat.scores, etat.y, options), ce = entropieCroisee(etat.scores, etat.y);
  figureExemple(lis, ce);
  phrases(lis, ce);
  figureAxe();
  $('eps').setAttribute('aria-valuetext', `epsilon ${nbEps(etat.eps)}, perte lissée ${nb(lis.perte, 2)}, gradient sur ${lis.nonNuls} classes`);
}
function tout() {
  selonEps();
  figureEps(); figureNnz(); figureBruit();
  figureDesequilibre(); figureTemps();
}
let prevu = false;
function redessiner() {
  if (prevu) return;
  prevu = true;
  requestAnimationFrame(() => { prevu = false; tout(); });
}

// ── Commandes ──────────────────────────────────────────────────────────────
CLASSES.forEach((c, j) => $('y').add(new Option(c, j)));
$('K').oninput = (e) => { etat.K = +e.target.value; $('K-val').textContent = etat.K; redessiner(); };
$('B').oninput = (e) => {
  etat.B = TIRAGES[+e.target.value];
  $('B-val').textContent = etat.B;
  e.target.setAttribute('aria-valuetext', etat.B);
  redessiner();
};
$('y').onchange = (e) => { etat.y = +e.target.value; redessiner(); };
$('tirer').onclick = () => { bruit = bruitGaussien(50, CLASSES.length, ++etat.graine); redessiner(); };
$('remettre').onclick = () => { etat.scores = [...DEPART]; etat.y = 0; $('y').value = 0; redessiner(); };

const reglette = $('eps');
let auDoigt = false;
reglette.value = Math.round(posEps(etat.eps) * 1000);
addEventListener('pointerdown', (e) => { auDoigt = e.target === reglette; }, true);
addEventListener('keydown', () => { auDoigt = false; }, true);
reglette.oninput = () => {
  let u = reglette.value / 1000;
  const bord = RUPTURE;
  if (u < bord) {                     // entre 0 et 10⁻⁴ il n'y a rien : on saute la coupure
    const montait = etat.eps === 0;
    u = auDoigt ? (u < bord / 2 ? 0 : bord) : (montait && u > 0 ? bord : 0);
  }
  if (auDoigt && u >= bord) {         // les décades mesurées attirent un peu le curseur
    for (let d = LOG_MIN; d <= LOG_MAX; d++) if (Math.abs(posEps(10 ** d) - u) < 0.007) u = posEps(10 ** d);
  }
  etat.eps = u === 0 ? 0 : epsPos(u);
  reglette.value = Math.round(u * 1000);
  redessiner();
};

CLASSES.forEach((c, j) => {
  const p = document.createElement('div');
  p.tabIndex = 0;
  for (const [k, v] of Object.entries({ role: 'slider', 'aria-label': `Score de ${c}`, 'aria-orientation': 'vertical', 'aria-valuemin': SCORE_MIN, 'aria-valuemax': SCORE_MAX })) p.setAttribute(k, v);
  const regler = (s) => { etat.scores[j] = Math.max(SCORE_MIN, Math.min(SCORE_MAX, s)); redessiner(); };
  p.onpointerdown = (e) => {
    const y = e.clientY - $('toile-exemple').getBoundingClientRect().top;
    // Au doigt, seul le haut de la barre se tire ; le reste de la colonne laisse défiler la page.
    if (e.pointerType === 'touch' && Math.abs(y - geo.Y(etat.scores[j])) > 24) return;
    p.setPointerCapture(e.pointerId);
    p.classList.add('tenue');
    domaineFige = [geo.min, geo.max];
    p.onpointermove = (m) => {
      const h = m.clientY - $('toile-exemple').getBoundingClientRect().top;
      regler(geo.min + (geo.bas - h) / (geo.bas - geo.haut) * (geo.max - geo.min));
    };
    p.onpointermove(e);
  };
  p.onpointerup = p.onpointercancel = () => { p.onpointermove = null; p.classList.remove('tenue'); domaineFige = undefined; redessiner(); };
  p.onkeydown = (e) => {
    const d = { ArrowUp: 0.1, ArrowRight: 0.1, ArrowDown: -0.1, ArrowLeft: -0.1, PageUp: 1, PageDown: -1 }[e.key];
    if (e.key === 'Home') regler(SCORE_MIN); else if (e.key === 'End') regler(SCORE_MAX); else if (d) regler(etat.scores[j] + d); else return;
    e.preventDefault();
  };
  $('poignees').append(p);
});

legendes();
tout();
addEventListener('resize', redessiner);
