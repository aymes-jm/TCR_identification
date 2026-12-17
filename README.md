# Identification de signaux TCR bord (ESA/ECSS et Intelsat/COMSAT) par réseau de neurones

Ce projet implémente la chaîne complète demandée dans `SPEC.md` :

1. **`tcr_sim.py`** — simulateur de signaux TCR pour les normes **ESA/ECSS** et
   **Intelsat/COMSAT** (télémesure codée NRZ-L, NRZ-M ou SP-L/Manchester sur
   sous-porteuse, ton majeur, ton mineur, offset de porteuse, bruit), génération
   des jeux de spectres moyennés RF + vidéo et export IQ/JSON ;
2. **`tcr_features.py`** — calcul du spectre vidéo de la phase démodulée PM sur
   une grille hybride log/linéaire, adaptée aux tons mineurs Intelsat très
   basse fréquence (35,4 Hz) et au lobe TM (débit continu) ;
3. **`tcr_nn.py`** — réseau de neurones détecteur/estimateur multi-sorties
   (branches RF + branche vidéo, norme, ton mineur Intelsat, débit discret ESA
   et débit continu, codage TM NRZ/SP), entraînement, évaluation et production
   du rapport ;
4. **`tcr_report.py`** — figures et rapport Markdown ;
5. **`tcr_views.py`** — vues spectrales par test (canal 0 exact injecté au
   réseau, résultats par test, galerie HTML/PNG/CSV) ;
6. **`infer.py`** — application du détecteur à un fichier IQ réel + descripteur
   JSON, avec PLL/démodulation PM vidéo et choix de la bande de boucle `2BL` ;
7. **`tcr_pll.py`** — estimation FFT du reliquat de porteuse (fréquence fine +
   phase initiale), PLL initialisée en fréquence et en phase, démodulation PM,
   spectre vidéo et conversion `2BL ↔ f_n` ;
8. **`tcr_pll_study.py`** — étude du compromis de bande de boucle PLL `2BL`
   (10, 30, 100, 300, 1000 et 3000 Hz) ;
9. **`tcr_gui.py`** — interface graphique (Tkinter) : ouverture d'un fichier IQ
   via son descripteur JSON ou simulation d'un signal (cas et norme), affichage
   du spectre, du spectre vidéo et des paramètres d'analyse ;
10. **`run_all.py`** — enchaînement des trois étapes.

## Hypothèses et modèle de signal

Le signal complexe en bande de base est :

```
s(t) = exp(j * [2π f_off t + φ0
                + m_tm  * d(t) * cos(2π f_tm  t + φ_tm)
                + m_maj        * cos(2π f_maj t + φ_maj)
                + m_min        * cos(2π f_min t + φ_min + β(t))])
```

Deux normes sont simulées (tirage uniforme 50/50 dans les jeux mixtes, ou
forcé par `--standard ESA|Intelsat`).

### Norme ESA/ECSS

La spécification indique une sous-porteuse TM à « 65536 kHz ». Compte tenu des
rythmes symbole (32768, 16384, 8192, 4096 bauds), du ton majeur à 100 kHz et du
ton mineur à 20 kHz, il s'agit nécessairement de **65 536 Hz** (valeur standard
ESA/PCSS). Cette valeur est conservée (`TM_SUBCARRIER_HZ`).

| Paramètre | Loi de tirage ESA/ECSS |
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

### Norme Intelsat/COMSAT

| Paramètre | Loi de tirage Intelsat/COMSAT |
|---|---|
| Ton majeur `f_maj` | exactement **1 MHz / 36 = 27 777,777… Hz** (27,777 kHz), sans erreur relative |
| Ton mineur `f_min` | **3968 Hz** (27,777 kHz / 7), **283,45 Hz** (3968 / 14) ou **35,4 Hz** (283,45 / 8) ; classes étiquetées `"3968"`, `"283.45"`, `"35.4"` |
| Sous-porteuse TM `f_tm` | uniforme dans **[50, 80] kHz** (autour de 64 kHz) |
| Débit TM `Rs` | log-uniforme entre **500 bauds** et `Rs_max` |
| Contrainte lobe / ton majeur | le lobe principal de la modulation par les données (≈ ±`Rs` en NRZ, ≈ ±2·`Rs` en SP-L) ne doit pas recouvrir le ton majeur : `f_tm - facteur·Rs ≥ f_maj + 1000 Hz`, avec en plus `Rs ≤ f_tm / 2` |
| Codage TM | mêmes probabilités que l'ESA (NRZ-L 25 %, NRZ-M 25 %, SP-L 50 %) |
| Offset, phases, indices, SNR | mêmes lois que l'ESA (offset ±50 kHz, SNR 5–30 dB) |

Le ton majeur Intelsat est très bas (27,777 kHz), très inférieur à celui de
l'ESA (100 kHz) : c'est l'observable principale de la norme. Les tons mineurs
Intelsat à 283,45 Hz et 35,4 Hz ne sont pas résolus par le spectre RF 2048
points (pas de 244 à 488 Hz à Fs = 500 kHz–1 MHz) ; ils sont donc classés à
partir d'un **spectre vidéo** calculé après démodulation PM.

### Cas et acquisition

Les six cas de la spécification sont tirés uniformément (porteuse pure, TM seule,
ton majeur seul, TM + majeur, TM + majeur + mineur, majeur + mineur). Un cas
« bruit seul » (sans porteuse) est ajouté avec une probabilité de 10 % pour que
la sortie « présence de la porteuse globale » ait un sens et soit évaluable.
Les jeux de test stratifiés équilibrent les cas, les deux normes et les trois
classes de ton mineur Intelsat.

Codage de la télémesure `d(t)` :

- **NRZ-L** : niveau = bit (`±1`) pendant tout le symbole ;
- **NRZ-M** (marque) : un bit `1` provoque une transition de niveau, un bit `0`
  conserve le niveau précédent (niveau initial aléatoire) ;
- **SP-L** (split-phase / Manchester) : une transition au milieu de chaque
  bit (première demi-période = bit, seconde = opposé).

Les labels stockés incluent `standard` (`ESA` ou `Intelsat`), `tm_encoding`
(`NRZ-L`, `NRZ-M`, `SP-L`, vide si TM absente), `tm_sp` (`0` = NRZ, `1` = SP,
`-1` = TM absente), `tm_symbol_rate` (débit continu pour Intelsat, discret pour
ESA) et `minor_tone_class` (`0` = 3968 Hz, `1` = 283,45 Hz, `2` = 35,4 Hz,
`-1` = absent). Le réseau est entraîné à prédire la classe binaire **NRZ**
(L ou M) contre **SP** (Manchester) ; NRZ-L et NRZ-M sont regroupés car ils ne
diffèrent que par un état différentiel, non visible sur le seul spectre
d'amplitude.

Paramètres d'acquisition par défaut :

- **`Fs` variable par signal**, tiré uniformément dans **500 kHz – 1 MHz**
  (`FS_RANGE_HZ = (500_000, 1_000_000)`), afin que le même réseau traite toute
  la plage demandée ; un Fs fixe reste possible (`--fixed-fs --fs 1000000`) ;
- `n_fft = 2048` points (résolution 244 à 488 Hz selon `Fs`) ;
- moyenne de Welch sur un nombre aléatoire de salves parmi {16, 32, 64, 128, 256},
  fenêtre de Hann, normalisation en puissance totale (RMS = 1) avant FFT ;
- entrée RF du réseau : spectre en dB ramené à la référence `Fs = 1 MHz`
  (`spectre_dB + 10·log10(Fs/1 MHz)`), + rampe de position fréquentielle
  normalisée `[-1, 1)`. Les fréquences cibles sont normalisées par `Fs/2`
  (propre à chaque signal) puis reconverties en Hz avec ce même `Fs` ;
- **spectre vidéo** (`tcr_features.py`) : spectre de Welch de la phase
  démodulée PM sur une grille **hybride de 2048 points** — 1024 points
  logarithmiques de 10 Hz à 30 kHz (tons mineurs Intelsat 35,4 Hz, 283,45 Hz
  et 3968 Hz) puis 1024 points linéaires de 30 à 120 kHz (pas d'environ 88 Hz,
  lobe TM et débit continu), FFT de Welch jusqu'à 65 536 points (résolution
  15–30 Hz) ;
- **PLL** (`tcr_pll.py`) : estimation FFT fine du reliquat de porteuse
  (fréquence + phase initiale), PLL du second ordre (ζ = 0,707) initialisée en
  fréquence et en phase ; bande de boucle exprimée en `2BL` avec
  `2BL = 2π·f_n·(ζ + 1/(4ζ))` (soit `2BL ≈ 6,664·f_n`). Valeurs étudiées :
  **10, 30, 100, 300, 1000 et 3000 Hz** ; valeur par défaut retenue :
  **2BL = 100 Hz** (`PLL_DEFAULT_TWO_BL_HZ = 100.0`), qui préserve les tons
  mineurs jusqu'à 35,4 Hz tout en suivant le reliquat de porteuse (voir
  section 9 du rapport et `tcr_pll_study.py`).

## Architecture du réseau

`TCRNet` est un CNN 1D multi-branches et multi-têtes :

- **branche locale RF** : convolutions dilatées (dilatations 1 à 128) à
  résolution complète (après une première convolution stride 2), champ réceptif
  couvrant toute la bande ; elle produit 4 cartes de chaleur de fréquence (une
  par composante) décodées par **soft-argmax** ;
- **branche globale RF** : convolutions stride 2 puis pooling moyen + maximal ;
  elle produit les 4 probabilités de présence, les 3 indices de modulation
  (sortie sigmoïde bornée), le SNR (sigmoïde), la classification du débit
  discret ESA (5 classes), le codage TM NRZ/SP (1 logit sigmoïde), la **norme**
  (2 classes ESA/Intelsat), la **classe de ton mineur Intelsat** (3 classes) et
  le **débit continu** (régression log-fréquence, sortie sigmoïde) ;
- **branche vidéo** : CNN 1D sur le spectre vidéo hybride 2048 points, poolée
  et concaténée aux caractéristiques RF ; elle apporte l'information des tons
  mineurs basse fréquence et du lobe TM fin ;
- la moyenne, l'écart-type et les quantiles 5 à 90 % du spectre RF et du
  spectre vidéo sont aussi fournis à la couche globale ;
- un biais positionnel par composante lève l'ambiguïté des raies symétriques
  ±f des modulations PM (la copie utile est la fréquence la plus haute).

Environ **206 944 paramètres**. Pertes : BCE pour les présences, entropie
croisée avec cibles gaussiennes pour les cartes de chaleur, Smooth L1 masqué
pour les fréquences/indices/SNR, entropie croisée pour le débit discret ESA, la
norme et le ton mineur Intelsat, BCE masquée (signaux avec TM uniquement) pour
le codage NRZ/SP, et Smooth L1 fortement pondéré (`w_rate_cont = 10`, β = 0,01)
pour le débit continu. Le meilleur modèle est sélectionné sur un **score
composite de validation** équilibrant présences, fréquences, indices, SNR,
débits discret/continu, codage, norme et ton mineur. Hyperparamètres par
défaut : `lr = 1e-3`, `weight_decay = 1e-3`, `dropout = 0.15`, patience 60.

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

Par défaut : 1000 signaux d'entraînement, 100 signaux de test (jeu mixte
ESA/Intelsat), `Fs` tiré par signal dans 500 kHz – 1 MHz, 200 époques, export
IQ du jeu de test, rapport dans `results/report.md`. Les options `--fs-min`,
`--fs-max`, `--fixed-fs`, `--fs`, `--data`, `--models`, `--results`,
`--n-train`, `--n-test` permettent de rejouer un run précis.

### Étape 1 — simulation

```bash
python tcr_sim.py --out data/varfs --n-train 2000 --n-test 200 \
    --seed 2032 --test-seed 2033 --p-noise 0.10 --standard mixed \
    --fs-min 500000 --fs-max 1000000 --export-test-iq --iq-dtype int16
```

Produit `data/varfs/train/{spectra.npz, labels.csv, meta.json}`,
`data/varfs/test/{...}` et, avec `--export-test-iq`,
`data/varfs/test/iq/sample_XXXX.{iq,json}`. Le fichier `spectra.npz` contient
`spectra` (RF, 2048 points), `video_spectra` (vidéo hybride, 2048 points),
`freqs_hz` et `video_freqs_hz`. Le `Fs` de chaque signal est stocké dans la
colonne `fs_hz` des labels et dans chaque descripteur JSON. Pour une seule
norme : `--standard ESA` ou `--standard Intelsat` ; sans `--fixed-fs`, la plage
par défaut est 500 kHz – 1 MHz ; pour un Fs fixe : `--fixed-fs --fs 1000000`.

### Étape 2 — entraînement

```bash
python tcr_nn.py train --data data/varfs/train --out models_varfs \
    --epochs 200 --patience 60 --seed 2 --device auto
```

Le jeu d'entraînement est divisé en ~85 % d'apprentissage et ~15 % de
validation stratifiée par type de signal (graine fixe). Le meilleur modèle
(score composite de validation) est sauvegardé dans `models_varfs/detector.pt`
avec la normalisation RF et vidéo, les classes de débit, la plage de `Fs` vue à
l'entraînement, l'époque, la perte et le score de validation. Le dataset fournit
au réseau le `Fs` propre à chaque spectre ; les anciens checkpoints RF seuls
restent chargés en mode rétrocompatible (`use_video = False`).

### Étape 3 — évaluation et rapport

```bash
python tcr_nn.py evaluate --train-data data/varfs/train \
    --test-data data/varfs/test --model models_varfs/detector.pt \
    --out results_varfs --device auto
```

Produit `results_varfs/metrics.json`, `results_varfs/test_predictions.csv`,
`results_varfs/pll_2bl_study.json`, `results_varfs/figures/*.png`,
`results_varfs/report.md` et, pour chaque signal de test, une vue du spectre
tel qu'injecté au réseau avec ses résultats dans `results_varfs/test_views/`
(`test_000.png` à `test_199.png`, `results.csv` et la galerie `index.html`).

### Vues spectrales par test

```bash
python tcr_views.py --test-data data/varfs/test \
    --model models_varfs/detector.pt --out results_varfs
```

Génère `results_varfs/test_views/test_000.png` … `test_199.png` (vue exacte du
canal 0 injecté au réseau, canal 1 = rampe, fréquences vraies/estimées et
résultats sur cette vue), `results_varfs/test_views/results.csv` et la galerie
`results_varfs/test_views/index.html`. Chaque vue utilise le `Fs` de son signal.
Cette étape est aussi incluse automatiquement dans `tcr_nn.py evaluate`
(sans `--no-figures`).

### Étude du réglage PLL 2BL

```bash
python tcr_pll_study.py --out results_varfs
```

Écrit `results_varfs/pll_2bl_study.json` et
`results_varfs/figures/fig_pll_2bl_study.png` avec le gain `|1 - H(f)|` des tons
mineurs Intelsat et du reliquat de porteuse pour `2BL = 10, 30, 100, 300, 1000,
3000 Hz`. Cette étude est aussi intégrée au rapport d'évaluation.

### Inférence sur un fichier IQ

```bash
python infer.py --iq data/varfs/test/iq/sample_0024.json \
    --model models_varfs/detector.pt --out resultat.json --plot spectre.png \
    --two-bl 100
```

Le fichier binaire contient les complexes I/Q entrelacés en little endian
(`int16` ou `float32`). Le descripteur JSON contient au minimum
`sample_rate_hz` (ou `fs_hz`), `n_samples`, `dtype`, `file` (nom du binaire) ;
pour `int16`, le facteur d'échelle `int16_scale` est optionnel (32768 par
défaut). Le fichier est normalisé en puissance avant le calcul du spectre, et
le `Fs` du descripteur est utilisé pour la correction de niveau, le décodage
des fréquences et la PLL. Une première passe RF estime la porteuse, puis le
spectre vidéo est calculé avec la PLL réglée par `--two-bl` (défaut 100 Hz) et
une seconde passe fournit la prédiction complète.

L'estimation comprend notamment :

- `standard` (`"ESA"` ou `"Intelsat"`), `standard_label`
  (`"ESA/ECSS"` / `"Intelsat/COMSAT"`), `standard_probs` et l'alias `norme` ;
- `tm_encoding` (`"NRZ"` ou `"SP"`), `tm_sp_prob` / `tm_encoding_prob`,
  `tm_encoding_probs` et l'alias `codage_tm` ;
- `tm_symbol_rate` (classe discrète ESA ou arrondi du débit continu),
  `tm_symbol_rate_cont_hz` et l'alias français `debit_symbole_tm_continu_hz` ;
- `minor_tone_class`, `minor_tone_class_label` (`"3968"`, `"283.45"`,
  `"35.4"`), `minor_tone_class_probs` ;
- `pll_2bl_hz`, `bande_boucle_2bl_hz` et `pll_info` (fréquence, phase initiale,
  fréquence finale, boucle naturelle `loop_hz`, `two_bl_hz`).

Un avertissement est émis si le `Fs` sort de la plage vue à l'entraînement.

### Interface graphique (Tkinter)

```bash
python tcr_gui.py
python tcr_gui.py --model models_varfs/detector.pt --device cuda \
    --iq data/varfs/test/iq/sample_0024.json
```

La fenêtre permet de :

- **ouvrir un fichier IQ** via son descripteur `.json` (ou directement le `.iq`, le
  `.json` de même radical étant alors utilisé) ;
- **simuler un signal** en choisissant le cas (`Aléatoire`, `carrier`, `tm`,
  `major`, `tm+major`, `tm+major+minor`, `major+minor`, `noise`), la **norme**
  (`Aléatoire`, `ESA/ECSS`, `Intelsat/COMSAT`), une graine optionnelle et le
  nombre de salves (`auto` ou entier) ; le `Fs` simulé est tiré dans
  500 kHz – 1 MHz et affiché dans les onglets Analyse et Vérité ;
- choisir le modèle, le périphérique (`auto`/`cuda`/`cpu`), le seuil de présence,
  le nombre de salves d'analyse et la **bande de boucle PLL 2BL** (menu 10, 30,
  100, 300, 1000, 3000 Hz) ;
- afficher le **spectre moyenné** (traits pleins = vérité pour une simulation,
  pointillés = estimations) et les **paramètres résultant de l'analyse**
  (porteuse, norme, offset, SNR, TM, tons majeur/mineur, classe de ton mineur
  Intelsat, indices, fréquences, débit discret/continu, codage NRZ/SP, `2BL`) ;
- lorsqu'une porteuse est détectée, estimer le **reliquat central de porteuse par FFT** :
  fréquence fine par interpolation parabolique du pic autour de l'estimation du réseau,
  puis **phase initiale à t=0** par coefficient DFT exact à cette fréquence sur les
  premiers échantillons (8192 par défaut) ; transposer ensuite le signal en bande de
  base avec une **PLL du 2e ordre initialisée en fréquence ET en phase** (fréquence
  finale, phase initiale, `2BL` et `f_n` affichés dans le titre du spectre vidéo),
  appliquer une **démodulation PM** (phase instantanée principale `np.angle`, sans
  dépliement — la déviation PM maximale `m_TM + m_maj + m_min ≤ 3,1 rad` reste
  inférieure à π ; un dépliement par `np.unwrap` interprétait les sauts légitimes
  > π des transitions BPSK à fort indice comme des glissements de cycle et créait
  une remontée de bruit basse fréquence en `1/f^n` près de 0 Hz — puis détendance
  linéaire) puis afficher le **spectre vidéo** sous le spectre initial, avec les
  marqueurs des fréquences relatives **TM**, **ton majeur** et **ton mineur** des
  composantes détectées ; l'initialisation conjointe fréquence/phase supprime le
  transitoire d'accrochage et permet de réduire les échantillons ignorés au début
  de 4096 à 1024 ; sur signaux simulés, l'erreur de phase initiale mesurée est
  typiquement inférieure à 0,5° et l'erreur de fréquence fine inférieure à 0,5 Hz ;
  en l'absence de porteuse, le panneau indique que la démodulation PM n'est pas
  appliquée ;
- consulter l'onglet **Vérité simulée** (paramètres vrais du signal généré, y
  compris la norme, le codage TM NRZ-L/NRZ-M/SP-L et la classe de ton mineur) et
  exporter le résultat de l'analyse en JSON (incluant les informations PLL,
  `2BL`, le codage estimé et les fréquences des marqueurs vidéo).

Prérequis : `tkinter` (paquet système `python3-tk`) et `matplotlib` avec le
backend `TkAgg` (déjà disponibles dans l'environnement `.venv`).

## Tests

```bash
python tests/test_tcr.py
```

19 tests couvrent le simulateur (plages ESA et Intelsat, contrainte
lobe/ton majeur, tons mineurs, jeu de données RF + vidéo et aller-retour),
le réseau (branches RF/vidéo, têtes étendues, rétrocompatibilité sans vidéo),
la perte, les métriques (dont codage NRZ/SP, norme, ton mineur, débit continu
et métriques par norme), l'inférence, la GUI et la PLL/démodulation PM
(initialisation phase/fréquence, `2BL`, résolution du ton 35,4 Hz).

## Résultats

### Dernier run : 2000 cas mixtes ESA/ECSS + Intelsat/COMSAT à Fs variable 500 kHz – 1 MHz, test sur 200 nouveaux cas

Exécution sur GPU NVIDIA RTX A5000 Laptop (CUDA 13, `torch 2.14.1+cu130`) :
jeu d'entraînement `data/varfs/train` (2000 signaux mixtes, seed 2032 : 989
ESA/ECSS et 1011 Intelsat/COMSAT, classes de ton mineur équilibrées, `Fs` tiré
uniformément dans 500–1000 kHz par signal, TM encodée NRZ-L/NRZ-M/SP-L),
test indépendant `data/varfs/test` (200 signaux stratifiés, seed 2033 : 30 par
cas de signal + 20 cas bruit, 102 ESA/98 Intelsat, 45/45 avec TM, 31 signaux
Intelsat avec ton mineur dont 11/10/10 classes, `Fs` observés de 500,6 à
999,4 kHz, IQ/JSON exportés en int16). Entraînement : 200 époques max, patience
60, graine 2 ; meilleure époque 158 (score composite de validation 0,939,
perte de validation 2,0788), **139 s** ; modèle `models_varfs/detector.pt`
(**206 944 paramètres**, branches RF + vidéo).

| Grandeur | Test nouveau (n=200) |
|---|---|
| Présences conjointes correctes | 0.995 (799/800 décisions ; 1 faux négatif ton majeur) |
| Offset de porteuse — MAE | 40.9 Hz (P95 131 Hz) |
| Fréquence sous-porteuse TM — MAE | 214 Hz absolue (P95 865 Hz) |
| Fréquence ton majeur — MAE | 87 Hz absolue (P95 292 Hz) |
| Fréquence ton mineur — MAE | 225 Hz absolue (P95 837 Hz) |
| Indice TM / majeur / mineur — MAE | 0.082 / 0.087 / 0.083 rad |
| SNR — MAE | 1.06 dB (RMSE 1.56 dB) |
| **Norme ESA/ECSS vs Intelsat/COMSAT** | **1.000 (120/120)** sur les cas identifiables (ton majeur ou mineur présent) ; 0 erreur |
| **Ton mineur Intelsat (3968 / 283,45 / 35,4 Hz)** | **1.000 (31/31)** — 11/11, 10/10, 10/10 |
| **Débit discret ESA (5 classes)** | **1.000 (45/45)** |
| **Débit continu (toutes normes)** | **0.733 à moins de 10 %** (n=90), erreur relative médiane 0.055, MAE log10 0.042 ; ESA/ECSS 0.956 (MAE log10 0.017), Intelsat/COMSAT 0.511 (MAE log10 0.067, médiane relative ≈ 0.10) |
| **Codage TM NRZ / SP** | **0.967 (87/90)** — NRZ réel 39/40, SP réel 48/50 ; exactitude équilibrée 0.968, AUC 0.999 |
| Succès complet (tous critères) | 0.470 (fréquences < 1 kHz 0.960, indices < 0.1 rad 0.670, SNR < 1 dB 0.710 ; présences + débit + codage 0.880) |

Le détail par norme sur le test :

| Norme | n | Présences | MAE TM | MAE majeur | MAE mineur | SNR MAE | Débit ESA | Débit continu <10 % | MAE log10(Rs) | Codage | Ton mineur |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ESA/ECSS | 102 | 0.989 | 327 Hz | 86 Hz | 264 Hz | 1.23 dB | 1.000 | 0.956 | 0.017 | 0.978 | — |
| Intelsat/COMSAT | 98 | 1.000 | 101 Hz | 89 Hz | 189 Hz | 0.89 dB | — | 0.511 | 0.067 | 0.956 | 1.000 |

Sur le jeu d'entraînement : présences 0.999, MAE de fréquence
30/53/45/56 Hz (porteuse/TM/majeur/mineur), MAE d'indices 0.048/0.054/0.048
rad, MAE SNR 0.86 dB, débit continu 0.979 à moins de 10 %, norme 1.000, ton
mineur 1.000, codage 1.000, succès complet 0.668 ; validation : présences 0.977,
MAE SNR 1.10 dB, débit continu 0.822, norme 1.000, ton mineur 1.000, codage
0.993, succès complet 0.507.

### Réglage de la bande de boucle PLL 2BL

Le compromis est quantifié par le gain `|1 - H(f)|` du résidu de phase pour un
ton à la fréquence f (1 = ton intact dans le spectre vidéo, 0 = ton absorbé par
la PLL), avec `2BL = 6,664·f_n` :

| 2BL (Hz) | f_n (Hz) | Gain 3968 Hz | Gain 283,45 Hz | Gain 35,4 Hz | Résidu 10 Hz |
|---:|---:|---:|---:|---:|---:|
| 10 | 1.50 | 1.0000 | 1.0000 | 1.0000 | 0.9998 |
| 30 | 4.50 | 1.0000 | 1.0000 | 0.9999 | 0.9801 |
| **100** | **15.01** | **1.0000** | **1.0000** | **0.9843** | **0.4059** |
| 300 | 45.02 | 1.0000 | 0.9997 | 0.5260 | 0.0493 |
| 1000 | 150.06 | 1.0000 | 0.9630 | 0.0556 | 0.0044 |
| 3000 | 450.18 | 0.9999 | 0.3686 | 0.0062 | 0.0005 |

Le réglage retenu est **2BL = 100 Hz** : il conserve les tons 35,4 Hz
(gain 0.984), 283,45 Hz et 3968 Hz tout en réduisant le résidu de porteuse à
10 Hz d'environ 60 %. Les valeurs 10 et 30 Hz préservent encore mieux les tons
mais suivent moins bien le reliquat de porteuse ; 300 Hz atténue déjà fortement
le ton 35,4 Hz, et 1000–3000 Hz l'absorbent presque complètement. Le détail
complet (par cas, par norme, par tranche de SNR, figures, spectres vidéo et 200
vues spectrales par test) est dans
[`results_varfs/report.md`](results_varfs/report.md) et
[`results_varfs/test_views/index.html`](results_varfs/test_views/index.html).

### Historique des runs

Jeux de test différents, donc à comparer avec prudence :

| Entraînement | Test | Présences | Succès complet | SNR MAE | Codage NRZ/SP |
|---|---|---|---|---|---|
| 2000 cas mixtes ESA/Intelsat, Fs variable 500 kHz–1 MHz, 2BL=100 Hz | `data/varfs/test` (seed 2033, 200 cas) | 0.995 | 0.470 | 1.06 dB | 0.967 |
| 1000 cas ESA, Fs variable 500 kHz–1 MHz, TM NRZ/SP | `data/varfs/test` (seed 2033, 100 cas, ancien jeu ESA) | 0.960 | 0.650 | 0.99 dB | 1.000 |
| 1000 cas ESA, Fs variable 500 kHz–1 MHz (avant codage TM) | ancien dataset ESA | 0.990 | 0.710 | 0.66 dB | — |
| 1000 cas ESA, Fs fixe 1 MHz | `data/test` (seed 2027) | 1.000 | 0.800 | 0.56 dB | — |
| 2000 cas ESA, Fs fixe 1 MHz | `data/test_new` (seed 2029) | 1.000 | 0.950 | 0.32 dB | — |
| 3000 cas ESA, Fs fixe 1 MHz | `data/test_new2` (seed 2031) | 0.980 | 0.940 | 0.28 dB | — |

Les modèles et résultats des runs précédents à Fs fixe sont conservés
localement (dossiers ignorés par Git, non versionnés) dans `models/`,
`models_2000/`, `models_3000/`, `results/`, `results_2000/` et
`results_3000/`. Les artefacts versionnés sont le modèle et le rapport du
dernier run mixte à Fs variable : `models_varfs/` et `results_varfs/`.

Commandes utilisées pour le run mixte ESA/Intelsat (2000 cas + 200 tests) :

```bash
python tcr_sim.py --out data/varfs --n-train 2000 --n-test 200 \
    --seed 2032 --test-seed 2033 --p-noise 0.10 --standard mixed \
    --fs-min 500000 --fs-max 1000000 --export-test-iq --iq-dtype int16
python tcr_nn.py train --data data/varfs/train --out models_varfs \
    --epochs 200 --patience 60 --seed 2 --device cuda
python tcr_nn.py evaluate --train-data data/varfs/train \
    --test-data data/varfs/test --model models_varfs/detector.pt \
    --out results_varfs --device cuda
```

## Limites connues

- La norme n'est évaluée que sur les signaux où elle est identifiable (ton
  majeur ou mineur présent) : sur une porteuse pure ou une TM seule sans ton
  majeur/mineur, ESA et Intelsat peuvent être impossibles à distinguer. Sur les
  120 cas identifiables du test, l'exactitude est de 100 %.
- Le débit continu Intelsat est tiré log-uniformément de 500 bauds à `Rs_max`.
  À 500 bauds, le lobe TM ne couvre que quelques canaux du spectre RF 2048
  points et le pas de la grille vidéo est encore grossier ; le taux à moins de
  10 % y est de 0.511 côté Intelsat (MAE log10 0.067, médiane relative ≈ 0.10),
  contre 0.956 côté ESA où les débits sont discrets et bien séparés. Le débit
  discret ESA reste exact à 100 %.
- Le codage distingué est binaire NRZ (NRZ-L ou NRZ-M) contre SP (SP-L /
  Manchester). NRZ-L et NRZ-M ne sont pas distinguables sur le seul spectre
  d'amplitude (l'information différentielle est dans la phase) ; cette
  distinction nécessiterait des observables temporelles/phase supplémentaires.
  Sur le test, 3 erreurs de codage sur 90 signaux avec TM subsistent.
- Le réglage `2BL` doit rester autour de 100 Hz pour l'inférence des tons
  mineurs Intelsat : avec 1000 ou 3000 Hz, le ton à 35,4 Hz est absorbé par la
  PLL et n'apparaît plus dans le spectre vidéo (voir section 9 du rapport).
- Les échecs du critère « succès complet » (0.47) viennent surtout de la
  précision des indices (0.67 sous 0.1 rad), du SNR (0.71 sous 1 dB) et des
  rares erreurs de débit continu Intelsat ou de fréquence à faible SNR. Le
  score composite de validation privilégie l'équilibre entre toutes les tâches
  plutôt que la seule perte de régression.
- L'ambiguïté côté positif/négatif des raies symétriques est résolue par
  convention (copie à fréquence la plus haute).
- Lorsque la raie de porteuse est supprimée (indice TM proche de π/2), l'offset
  de porteuse est moins observable.
- Les signaux sans porteuse sont inclus dans le jeu de données (classe bruit)
  afin que la sortie « présence de la porteuse » ait un sens ; ce cas n'est pas
  listé explicitement dans la spécification mais correspond à une acquisition
  sans signal.
- Avec 2000 signaux simulés pour 14 sorties, il s'agit d'une preuve de concept ;
  une validation sur acquisitions réelles ou des simulations plus variées reste
  nécessaire.
