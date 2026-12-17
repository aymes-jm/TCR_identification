# Identification de signaux TCR bord (ESA/PCSS) par réseau de neurones

Ce projet implémente la chaîne complète demandée dans `SPEC.md` :

1. **`tcr_sim.py`** — simulateur de signaux TCR (télémesure codée NRZ-L, NRZ-M ou SP-L/Manchester sur sous-porteuse, ton majeur, ton mineur, offset de porteuse, bruit) et génération des jeux de spectres moyennés + export IQ/JSON ;
2. **`tcr_nn.py`** — réseau de neurones détecteur/estimateur multi-sorties (dont le type de codage TM NRZ ou SP), entraînement, évaluation et production du rapport ;
3. **`tcr_report.py`** — figures et rapport Markdown ;
4. **`tcr_views.py`** — vues spectrales par test (canal 0 exact injecté au réseau, résultats par test, galerie HTML/PNG/CSV) ;
5. **`infer.py`** — application du détecteur à un fichier IQ réel + descripteur JSON ;
6. **`tcr_pll.py`** — estimation FFT du reliquat de porteuse (fréquence fine + phase initiale), PLL initialisée en fréquence et en phase, démodulation PM et spectre vidéo ;
7. **`tcr_gui.py`** — interface graphique (Tkinter) : ouverture d'un fichier IQ via son descripteur JSON ou simulation d'un signal, affichage du spectre, du spectre vidéo et des paramètres d'analyse ;
8. **`run_all.py`** — enchaînement des trois étapes.

## Hypothèses et modèle de signal

La spécification indique une sous-porteuse TM à « 65536 kHz ». Compte tenu des
rythmes symbole (32768, 16384, 8192, 4096 bauds), du ton majeur à 100 kHz et du
ton mineur à 20 kHz, il s'agit nécessairement de **65 536 Hz** (valeur standard
ESA/PCSS). Cette valeur est utilisée dans tout le projet (`TM_SUBCARRIER_HZ`).

Le signal complexe en bande de base est :

```
s(t) = exp(j * [2π f_off t + φ0
                + m_tm  * d(t) * cos(2π f_tm  t + φ_tm)
                + m_maj        * cos(2π f_maj t + φ_maj)
                + m_min        * cos(2π f_min t + φ_min + β(t))])
```

où :

| Paramètre | Loi de tirage |
|---|---|
| Offset de porteuse `f_off` | uniforme dans [-50, +50] kHz |
| `f_tm` | 65 536 Hz × (1 ± 10 %) |
| `f_maj` | 100 kHz × (1 ± 10 %) |
| `f_min` | 20 kHz × (1 ± 10 %) |
| Phases initiales | uniformes [0, 2π) |
| `m_tm` | uniforme [0.5, 1.5] rad |
| `m_maj` | uniforme [0.5, 1.0] rad |
| `m_min` | uniforme [0.2, 0.6] rad |
| Rythme TM | {32768, 16384, 8192, 4096, 2048} bauds (probabilités 0.28/0.28/0.22/0.16/0.06) |
| Codage TM | NRZ-L (25 %), NRZ-M (25 %), SP-L / Manchester (50 %), tiré si la TM est présente |
| SNR (bande de numérisation) | uniforme [5, 30] dB |
| Modulation basse fréquence du ton mineur | optionnelle (p=0.25), composantes à 4 kHz, 800 Hz ou 160 Hz |

Les six cas de la spécification sont tirés uniformément (porteuse pure, TM seule,
ton majeur seul, TM + majeur, TM + majeur + mineur, majeur + mineur). Un cas
« bruit seul » (sans porteuse) est ajouté avec une probabilité de 10 % pour que
la sortie « présence de la porteuse globale » ait un sens et soit évaluable.

Codage de la télémesure `d(t)` :

- **NRZ-L** : niveau = bit (`±1`) pendant tout le symbole ;
- **NRZ-M** (marque) : un bit `1` provoque une transition de niveau, un bit `0`
  conserve le niveau précédent (niveau initial aléatoire) ;
- **SP-L** (split-phase / Manchester) : une transition au milieu de chaque
  bit (première demi-période = bit, seconde = opposé).

Les labels stockés dans les jeux de données incluent `tm_encoding` (`NRZ-L`,
`NRZ-M`, `SP-L`, vide si TM absente) et `tm_sp` (`0` = NRZ, `1` = SP,
`-1` = TM absente). Le réseau est entraîné à prédire la classe binaire
**NRZ** (L ou M) contre **SP** (Manchester) ; NRZ-L et NRZ-M sont
volontairement regroupés car ils ne diffèrent que par un état différentiel,
non visible sur le seul spectre d'amplitude.

Paramètres d'acquisition par défaut :

- **`Fs` variable par signal**, tiré uniformément dans **500 kHz – 1 MHz**
  (`FS_RANGE_HZ = (500_000, 1_000_000)`), afin que le même réseau traite toute
  la plage demandée ; un Fs fixe reste possible (`--fixed-fs --fs 1000000`) ;
- `n_fft = 2048` points (résolution 244 à 488 Hz selon `Fs`) ;
- moyenne de Welch sur un nombre aléatoire de salves parmi {16, 32, 64, 128, 256},
  fenêtre de Hann, normalisation en puissance totale (RMS = 1) avant FFT ;
- entrée du réseau : spectre en dB ramené à la référence `Fs = 1 MHz`
  (`spectre_dB + 10·log10(Fs/1 MHz)`, pour que plancher de bruit et hauteur des
  raies ne dépendent que du SNR), + rampe de position fréquentielle normalisée
  `[-1, 1)`. Les fréquences cibles sont normalisées par `Fs/2` (propre à chaque
  signal) puis reconverties en Hz avec ce même `Fs` à l'inférence ;
- tous les composants (TM 65,536 kHz ±10 %, majeur 100 kHz ±10 %, mineur 20 kHz
  ±10 %, offset ±50 kHz) restent sous Nyquist (≥ 250 kHz) même à `Fs = 500 kHz`.

## Architecture du réseau

`TCRNet` est un CNN 1D multi-têtes :

- **branche locale** : convolutions dilatées (dilatations 1 à 128) à résolution
  complète (après une première convolution stride 2), champ réceptif couvrant
  toute la bande ; elle produit 4 cartes de chaleur de fréquence (une par
  composante) décodées par **soft-argmax** ;
- **branche globale** : convolutions stride 2 puis pooling moyen + maximal ;
  elle produit les 4 probabilités de présence, les 3 indices de modulation
  (sortie sigmoïde bornée), le SNR (sigmoïde), la classification du débit
  symbole TM (5 classes) et la classification du **codage TM NRZ / SP**
  (1 logit sigmoïde, seuil 0,5 ; classe `SP` si probabilité ≥ 0,5). La moyenne,
  l'écart-type et les quantiles 5 à 90 % du
  spectre lui sont aussi fournis, car le niveau du plancher de bruit porte
  l'information de SNR (le spectre est au préalable ramené à la référence
  `Fs = 1 MHz`, ce qui rend cette information indépendante du Fs) ;
- un biais positionnel par composante lève l'ambiguïté des raies symétriques
  ±f des modulations PM (la copie utile est la fréquence la plus haute).

Environ 157 000 paramètres. Perte : BCE pour les présences, entropie croisée
avec cibles gaussiennes pour les cartes de chaleur, Smooth L1 masqué pour les
fréquences/indices/SNR, entropie croisée pour le débit et BCE masquée (signaux
avec TM uniquement) pour le codage NRZ/SP.

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pour le **GPU NVIDIA (CUDA)**, installer la roue PyTorch CUDA (adapter `cu130`
à la version CUDA du pilote ; ici pilote 580 / CUDA 13.0) :

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu130
# ou avec uv :
uv pip install --python .venv/bin/python --reinstall torch --index-url https://download.pytorch.org/whl/cu130
```

Vérification : `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`.
Le code choisit automatiquement `cuda` si disponible (`--device auto`), sinon
`mps` puis `cpu`. On peut forcer `--device cpu`, `--device cuda` ou
`--device cuda:0`. L'entraînement, l'évaluation et l'inférence déplacent le
modèle et les tenseurs sur ce périphérique.

## Utilisation

### Pipeline complet (étapes 1 à 3)

```bash
python run_all.py
```

Par défaut : 1000 signaux d'entraînement, 100 signaux de test, `Fs` tiré par
signal dans 500 kHz – 1 MHz, 200 époques, export IQ du jeu de test, rapport dans
`results/report.md`. Les options `--fs-min`, `--fs-max`, `--fixed-fs`, `--fs`,
`--data`, `--models`, `--results` permettent de rejouer un run précis.

### Étape 1 — simulation

```bash
python tcr_sim.py --out data/varfs --n-train 1000 --n-test 100 \
    --seed 2032 --test-seed 2033 --p-noise 0.10 \
    --fs-min 500000 --fs-max 1000000 --export-test-iq --iq-dtype int16
```

Produit `data/varfs/train/{spectra.npz, labels.csv, meta.json}`,
`data/varfs/test/{...}` et, avec `--export-test-iq`,
`data/varfs/test/iq/sample_XXXX.{iq,json}`. Le `Fs` de chaque signal est stocké
dans la colonne `fs_hz` des labels et dans chaque descripteur JSON. Sans
`--fixed-fs`, la plage par défaut est 500 kHz – 1 MHz ; pour un Fs fixe :
`--fixed-fs --fs 1000000`.

### Étape 2 — entraînement

```bash
python tcr_nn.py train --data data/varfs/train --out models_varfs \
    --epochs 500 --patience 80 --seed 2 --device auto
```

Le jeu d'entraînement est divisé en ~85 % d'apprentissage et ~15 % de
validation (stratifié par type de signal, graine fixe). Le meilleur modèle
(perte de validation) est sauvegardé dans `models_varfs/detector.pt` avec la
normalisation, les classes de débit, la plage de `Fs` vue à l'entraînement et
les époques. Le dataset fournit au réseau le `Fs` propre à chaque spectre.

### Étape 3 — évaluation et rapport

```bash
python tcr_nn.py evaluate --train-data data/varfs/train \
    --test-data data/varfs/test --model models_varfs/detector.pt \
    --out results_varfs --device auto
```

Produit `results_varfs/metrics.json`, `results_varfs/test_predictions.csv`,
`results_varfs/figures/*.png`, `results_varfs/report.md` et, pour chaque signal
de test, une vue du spectre tel qu'injecté au réseau avec ses résultats dans
`results_varfs/test_views/` (`test_000.png` à `test_099.png`,
`results.csv` et la galerie `index.html`).

### Vues spectrales par test

```bash
python tcr_views.py --test-data data/varfs/test \
    --model models_varfs/detector.pt --out results_varfs
```

Génère `results_varfs/test_views/test_000.png` … `test_099.png` (vue exacte du
canal 0 injecté au réseau, canal 1 = rampe, fréquences vraies/estimées et
résultats sur cette vue), `results_varfs/test_views/results.csv` et la galerie
`results_varfs/test_views/index.html`. Chaque vue utilise le `Fs` de son signal.
Cette étape est aussi incluse automatiquement dans `tcr_nn.py evaluate`
(sans `--no-figures`).

### Inférence sur un fichier IQ

```bash
python infer.py --iq data/varfs/test/iq/sample_0036.json \
    --model models_varfs/detector.pt --out resultat.json --plot spectre.png
```

Le fichier binaire contient les complexes I/Q entrelacés en little endian
(`int16` ou `float32`). Le descripteur JSON contient au minimum
`sample_rate_hz` (ou `fs_hz`), `n_samples`, `dtype`, `file` (nom du binaire) ;
pour `int16`, le facteur d'échelle `int16_scale` est optionnel (32768 par
défaut). Le fichier est normalisé en puissance avant le calcul du spectre, et
le `Fs` du descripteur est utilisé pour la correction de niveau, le décodage
des fréquences et la PLL. L'estimation comprend le type de codage TM :
`tm_encoding` (`"NRZ"` ou `"SP"`), `tm_sp_prob` / `tm_encoding_prob`
(probabilité de la classe SP), `tm_encoding_probs` et l'alias français
`codage_tm`. Un avertissement est émis si le `Fs` sort de la plage
vue à l'entraînement.

### Interface graphique (Tkinter)

```bash
python tcr_gui.py
python tcr_gui.py --model models_varfs/detector.pt --device cuda \
    --iq data/varfs/test/iq/sample_0036.json
```

La fenêtre permet de :

- **ouvrir un fichier IQ** via son descripteur `.json` (ou directement le `.iq`, le
  `.json` de même radical étant alors utilisé) ;
- **simuler un signal** en choisissant le cas (`Aléatoire`, `carrier`, `tm`,
  `major`, `tm+major`, `tm+major+minor`, `major+minor`, `noise`), une graine
  optionnelle et le nombre de salves (`auto` ou entier) ; le `Fs` simulé est
  tiré dans 500 kHz – 1 MHz et affiché dans les onglets Analyse et Vérité ;
- choisir le modèle, le périphérique (`auto`/`cuda`/`cpu`), le seuil de présence
  et le nombre de salves d'analyse ;
- afficher le **spectre moyenné** (traits pleins = vérité pour une simulation,
  pointillés = estimations) et les **paramètres résultant de l'analyse**
  (porteuse, offset, SNR, TM, tons majeur/mineur, indices, fréquences, débit,
  codage NRZ/SP) ;
- lorsqu'une porteuse est détectée, estimer le **reliquat central de porteuse par FFT** :
  fréquence fine par interpolation parabolique du pic autour de l'estimation du réseau,
  puis **phase initiale à t=0** par coefficient DFT exact à cette fréquence sur les
  premiers échantillons (8192 par défaut) ; transposer ensuite le signal en bande de
  base avec une **PLL du 2e ordre initialisée en fréquence ET en phase** (fréquence
  finale et phase initiale affichées dans le titre du spectre vidéo, boucle de
  300 Hz), appliquer une **démodulation PM** (phase instantanée principale
  `np.angle`, sans dépliement — la déviation PM maximale `m_TM + m_maj + m_min
  ≤ 3,1 rad` reste inférieure à π ; un dépliement par `np.unwrap` interprétait
  les sauts légitimes > π des transitions BPSK à fort indice comme des
  glissements de cycle et créait une remontée de bruit basse fréquence en
  `1/f^n` près de 0 Hz — puis détendance linéaire)
  puis afficher le **spectre vidéo** sous le spectre initial, avec les marqueurs des
  fréquences relatives **TM**, **ton majeur** et **ton mineur** des composantes
  détectées ; l'initialisation conjointe fréquence/phase supprime le transitoire
  d'accrochage et permet de réduire les échantillons ignorés au début de 4096 à
  1024 ; sur signaux simulés, l'erreur de phase initiale mesurée est typiquement
  inférieure à 0,5° et l'erreur de fréquence fine inférieure à 0,5 Hz ; en
  l'absence de porteuse, le panneau indique que la démodulation PM n'est pas
  appliquée ;
- consulter l'onglet **Vérité simulée** (paramètres vrais du signal généré, y
  compris le codage TM NRZ-L/NRZ-M/SP-L) et
  exporter le résultat de l'analyse en JSON (incluant les informations PLL,
  le codage estimé et les fréquences des marqueurs vidéo).

Prérequis : `tkinter` (paquet système `python3-tk`) et `matplotlib` avec le
backend `TkAgg` (déjà disponibles dans l'environnement `.venv`).

## Tests

```bash
python tests/test_tcr.py
```

16 tests couvrent le simulateur (dont les trois codages TM et leur distinction),
le réseau, la perte, les métriques (dont le codage NRZ/SP), l'inférence, la GUI
et la PLL/démodulation PM.

## Résultats

### Dernier run : 1000 cas à Fs variable 500 kHz – 1 MHz avec codage TM NRZ/SP, test sur 100 nouveaux cas

Exécution sur GPU NVIDIA RTX A5000 Laptop (CUDA 13, `torch 2.14.1+cu130`) :
jeu d'entraînement `data/varfs/train` (1000 signaux, seed 2032, `Fs` tiré
uniformément dans 500–1000 kHz par signal, TM encodée NRZ-L/NRZ-M/SP-L),
test indépendant `data/varfs/test` (100 signaux stratifiés, seed 2033 :
15 par cas de signal + 10 cas bruit, `Fs` observés de 506 à 999 kHz, IQ/JSON
exportés en int16). Entraînement : 500 époques max, patience 80, graine 2
(initialisation, mélange et découpage train/validation), meilleure époque 237,
perte de validation 1,1929, **117 s** ; modèle `models_varfs/detector.pt`
(156 850 paramètres).

| Grandeur | Test nouveau (n=100) |
|---|---|
| Présences conjointes correctes | 0.960 (4 erreurs sur 400 décisions : 4 faux négatifs ton mineur ; porteuse, TM et majeur 100 %) |
| Offset de porteuse — MAE | 43 Hz (P95 137 Hz) |
| Fréquence sous-porteuse TM — MAE | 244 Hz absolue, 243 Hz relative (P95 698 Hz) |
| Fréquence ton majeur — MAE | 310 Hz absolue, 322 Hz relative (P95 387 Hz)* |
| Fréquence ton mineur — MAE | 253 Hz absolue, 259 Hz relative (P95 1497 Hz) |
| Indice TM / majeur / mineur — MAE | 0.080 / 0.036 / 0.057 rad |
| Débit symbole TM | 100 % (45/45) |
| **Codage TM NRZ / SP** | **100 % (45/45)** — NRZ-L 10/10, NRZ-M 15/15, SP-L 20/20 ; AUC 1.000 |
| SNR — MAE | 0.99 dB (biais −0.12 dB, P95 2.92 dB) |
| Succès complet (tous critères) | 0.650 |

\* La MAE du ton majeur est tirée par une erreur extrême à faible SNR
(maximum 9 060 Hz) ; le P95 reste à 387 Hz. Critères individuels du succès
complet : fréquences < 1 kHz 0.95, indices < 0.1 rad 0.85, SNR < 1 dB 0.73 ;
présences + débit + codage corrects 0.96.

Matrice de confusion du codage NRZ/SP sur le test (n=45 signaux avec TM) :
NRZ réel 25/25 classés NRZ, SP réel 20/20 classés SP ; exactitude équilibrée
1.000. La précision du codage est également de 100 % sur les tranches de SNR
5–10, 10–15, 15–20, 20–25 et 25–30 dB, et pour les trois cas avec TM
(`tm`, `tm+major`, `tm+major+minor`).

Sur le jeu d'entraînement : 100 % de présences correctes, MAE de fréquence
32/47/47/40 Hz (porteuse/TM/majeur/mineur), MAE d'indices
0.049/0.022/0.025 rad, MAE SNR 0.64 dB, débit et codage 100 %, succès complet
0.827 ; validation : 97,3 % de présences correctes, succès complet 0.673,
débit et codage 100 %. Le détail complet (par cas, par tranche de SNR, matrices
de confusion dont celle du codage, figures et 100 vues spectrales par test) est
dans [`results_varfs/report.md`](results_varfs/report.md) et
[`results_varfs/test_views/index.html`](results_varfs/test_views/index.html).

### Historique des runs

Jeux de test différents, donc à comparer avec prudence :

| Entraînement | Test | Présences | Succès complet | SNR MAE | Codage NRZ/SP |
|---|---|---|---|---|---|
| 1000 cas, Fs variable 500 kHz–1 MHz, TM NRZ/SP | `data/varfs/test` (seed 2033) | 0.960 | 0.650 | 0.99 dB | 1.000 |
| 1000 cas, Fs variable 500 kHz–1 MHz (avant codage TM) | `data/varfs/test` (seed 2033, ancien dataset) | 0.990 | 0.710 | 0.66 dB | — |
| 1000 cas, Fs fixe 1 MHz | `data/test` (seed 2027) | 1.000 | 0.800 | 0.56 dB | — |
| 2000 cas, Fs fixe 1 MHz | `data/test_new` (seed 2029) | 1.000 | 0.950 | 0.32 dB | — |
| 3000 cas, Fs fixe 1 MHz | `data/test_new2` (seed 2031) | 0.980 | 0.940 | 0.28 dB | — |

Les modèles et résultats des runs précédents à Fs fixe sont conservés
localement (dossiers ignorés par Git, non versionnés) dans `models/`,
`models_2000/`, `models_3000/`, `results/`, `results_2000/` et
`results_3000/`. Les artefacts versionnés sont le modèle et le rapport du
dernier run à Fs variable avec codage TM : `models_varfs/` et `results_varfs/`.

Commandes utilisées pour le run Fs variable avec codage TM (1000 cas + 100 tests) :

```bash
python tcr_sim.py --out data/varfs --n-train 1000 --n-test 100 \
    --seed 2032 --test-seed 2033 --p-noise 0.10 \
    --fs-min 500000 --fs-max 1000000 --export-test-iq --iq-dtype int16
python tcr_nn.py train --data data/varfs/train --out models_varfs \
    --epochs 500 --patience 80 --seed 2 --device cuda
python tcr_nn.py evaluate --train-data data/varfs/train \
    --test-data data/varfs/test --model models_varfs/detector.pt \
    --out results_varfs --device cuda
```

## Limites connues

- Sur le dernier test Fs variable, les 4 seules erreurs de présence sont des
  faux négatifs du ton mineur (aucune erreur sur porteuse, TM ou ton majeur).
  Le débit TM et le codage NRZ/SP sont corrects sur les 45 signaux avec TM.
- Le codage distingué est binaire NRZ (NRZ-L ou NRZ-M) contre SP (SP-L /
  Manchester). NRZ-L et NRZ-M ne sont pas distinguables sur le seul spectre
  d'amplitude (l'information différentielle est dans la phase) ; cette
  distinction nécessiterait des observables temporelles/phase supplémentaires.
  Le test ne contient que 45 signaux avec TM (dont 20 SP-L), donc le taux
  100 % reste à confirmer sur un jeu plus grand.
- Les échecs du critère « succès complet » (0.65) viennent surtout de la
  précision des indices (0.85 sous 0.1 rad), du SNR (0.73 sous 1 dB) et de
  rares grosses erreurs de fréquence à faible SNR. Avec seulement 1000 signaux
  d'entraînement, la précision est naturellement inférieure au run à 3000 cas
  à Fs fixe.
- L'ambiguïté côté positif/négatif des raies symétriques est résolue par
  convention (copie à fréquence la plus haute).
- Lorsque la raie de porteuse est supprimée (indice TM proche de π/2), l'offset
  de porteuse est moins observable.
- Avec 1000 signaux simulés pour 14 sorties, il s'agit d'une preuve de concept ;
  une validation sur acquisitions réelles ou des simulations plus variées reste
  nécessaire.
