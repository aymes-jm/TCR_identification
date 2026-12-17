# Detection et estimation de signaux TCR par reseau de neurones

Rapport genere le 2026-12-17 22:47.

## 1. Objectif et modele de signal

Deux normes de signalisations sont simulees : ESA/ECSS (sous-porteuse TM 65.536 kHz nominal, ton majeur 100 kHz, ton mineur 20 kHz, erreurs de frequence +/-10 %, debits TM discrets 2048 a 32768 bauds) et Intelsat/COMSAT (ton majeur exactement 1 MHz/36 = 27.777 kHz, tons mineurs 3968 Hz, 283.45 Hz ou 35.4 Hz, sous-porteuse TM dans 50-80 kHz, debit TM log-uniforme de 500 bauds a Rs_max). Pour Intelsat, Rs_max est borne pour que le lobe principal de la modulation (environ +/-Rs en NRZ, +/-2*Rs en SP-L) ne recouvre pas le ton majeur. La telemetrie est encodee aleatoirement en NRZ-L, NRZ-M ou SP-L (split-phase / Manchester), avec une probabilite globale de 50 % pour la classe SP ; le reseau estime le type de codage binaire NRZ ou SP. Un offset de porteuse dans [-50, +50] kHz, des phases aleatoires et un SNR dans [5, 30] dB (rapporte a la bande de numerisation) sont tires.

Le detecteur est un CNN 1D a deux branches RF : une branche locale dilatee a resolution complete qui produit des cartes de chaleur de frequence (soft-argmax), et une branche globale qui produit les probabilites de presence, les indices de modulation, le SNR, la norme, le codage TM (NRZ vs SP / Manchester), le debit discret ESA et le debit continu (regression log-frequence). Le spectre RF moyen (2048 points) ne resout pas les tons mineurs Intelsat a 283.45 Hz ni 35.4 Hz (pas de 244-488 Hz a 500 kHz-1 MHz) : un spectre video haute resolution est donc calcule apres demodulation PM par PLL (grille hybride log/lineaire 2048 points de 10 Hz a 120 kHz) et injecte dans une branche video dediee, qui alimente notamment la classification du ton mineur Intelsat. La grille video est hybride (2048 points : 1024 points logarithmiques de 10 Hz a 30 kHz pour les tons mineurs, puis 1024 points lineaires de 30 a 120 kHz, pas d'environ 88 Hz, pour le lobe TM et l'estimation du debit continu).

## 2. Jeux de donnees

| Jeu | Signaux | Role |
|---|---|---|
| Entrainement (sous-ensemble du jeu d'entrainement) | 1700 | apprentissage |
| Validation (sous-ensemble du jeu d'entrainement) | 300 | arret anticipe / suivi |
| Test | 200 | evaluation independante (nouveaux signaux) |

Repartition des cas (jeu d'entrainement) :

| Cas | Nombre |
|---|---|
| carrier | 290 |
| major | 300 |
| major+minor | 319 |
| noise | 189 |
| tm | 310 |
| tm+major | 311 |
| tm+major+minor | 281 |

Repartition des normes (jeu d'entrainement) :

| Norme | Nombre |
|---|---|
| ESA/ECSS | 989 |
| Intelsat/COMSAT | 1011 |

Repartition des classes de ton mineur Intelsat (jeu d'entrainement) :

| Classe (Hz) | Nombre |
|---|---|
| 283.45 | 108 |
| 35.4 | 95 |
| 3968 | 88 |

Plage de Fs observee : entrainement 500-1000 kHz, test 501-999 kHz.

Parametres : Fs variable par signal, tire uniformement dans 500-1000 kHz (plage de reference 500-1000 kHz), FFT = 2048 points, moyenne sur 16-256 (aleatoire) salves, p(sans signal) = 0.1.

Le spectre en dB/Hz est ramene a la reference Fs = 1 MHz en ajoutant 10*log10(Fs/1 MHz) avant normalisation : le plancher de bruit et la hauteur des raies ne dependent ainsi plus du Fs, ce qui permet au meme reseau de traiter toute la plage 500 kHz - 1 MHz. Les frequences sont normalisees par Fs/2 puis reconverties en Hz avec le Fs de chaque signal.

## 3. Entrainement

| Parametre | Valeur |
|---|---|
| Parametres du reseau | 204896 |
| Epoque retenue | 158 |
| Perte de validation | 2.0788 |
| Device | cuda |
| Duree (s) | 138.7 |

![Courbes d'entrainement](figures/fig_training.png)

## 4. Performances de detection

### Jeu train (n=1700)

| Composante | Exactitude | Precision | Rappel | F1 | AUC | TP/FP/FN/TN |
|---|---|---|---|---|---|---|
| Porteuse | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1539/0/0/161 |
| Telemesure (TM) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 767/0/0/933 |
| Ton majeur | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1029/0/0/671 |
| Ton mineur | 0.999 | 1.000 | 0.998 | 0.999 | 1.000 | 509/0/1/1190 |

### Jeu val (n=300)

| Composante | Exactitude | Precision | Rappel | F1 | AUC | TP/FP/FN/TN |
|---|---|---|---|---|---|---|
| Porteuse | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 272/0/0/28 |
| Telemesure (TM) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 135/0/0/165 |
| Ton majeur | 0.997 | 0.995 | 1.000 | 0.997 | 1.000 | 182/1/0/117 |
| Ton mineur | 0.980 | 1.000 | 0.933 | 0.966 | 0.998 | 84/0/6/210 |

### Jeu test (n=200)

| Composante | Exactitude | Precision | Rappel | F1 | AUC | TP/FP/FN/TN |
|---|---|---|---|---|---|---|
| Porteuse | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 180/0/0/20 |
| Telemesure (TM) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 90/0/0/110 |
| Ton majeur | 0.995 | 1.000 | 0.992 | 0.996 | 1.000 | 119/0/1/80 |
| Ton mineur | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 60/0/0/140 |

![Matrices de confusion](figures/fig_presence_confusion.png)

## 5. Erreurs d'estimation

### Synthese des erreurs (entrainement, validation, test)

| Jeu | n | Presence | MAE porteuse (Hz) | MAE TM (Hz) | MAE majeur (Hz) | MAE mineur (Hz) | MAE indice TM (rad) | MAE indice majeur (rad) | MAE indice mineur (rad) | MAE SNR (dB) | Exactitude debit ESA | Debit continu <10 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 1700 | 0.999 | 30.4 | 52.9 | 45.1 | 55.8 | 0.048 | 0.054 | 0.048 | 0.86 | 1.000 | 0.979 |
| val | 300 | 0.977 | 39.3 | 275.7 | 325.7 | 182.9 | 0.065 | 0.088 | 0.064 | 1.10 | 1.000 | 0.822 |
| test | 200 | 0.995 | 40.9 | 214.1 | 87.1 | 224.9 | 0.082 | 0.087 | 0.083 | 1.06 | 1.000 | 0.733 |

### Detail sur le jeu de test

#### Frequences absolues (bande de base)

| Composante | n | MAE (Hz) | RMSE (Hz) | Biais (Hz) | Ecart-type (Hz) | P95 (Hz) | Max (Hz) |
|---|---|---|---|---|---|---|---|
| Porteuse | 180 | 40.9 | 62.2 | -3.5 | 62.0 | 130.9 | 361.1 |
| Telemesure (TM) | 90 | 214.1 | 437.8 | -43.9 | 435.6 | 865.1 | 2696.0 |
| Ton majeur | 120 | 87.1 | 187.9 | -5.2 | 187.9 | 292.0 | 1117.3 |
| Ton mineur | 60 | 224.9 | 368.8 | 15.1 | 368.5 | 836.9 | 1488.3 |

### Frequences relatives a la porteuse

| Composante | n | MAE (Hz) | RMSE (Hz) | Biais (Hz) | Ecart-type (Hz) | P95 (Hz) |
|---|---|---|---|---|---|---|
| Telemesure (TM) | 90 | 225.5 | 440.8 | -52.6 | 437.7 | 848.9 |
| Ton majeur | 120 | 112.2 | 201.6 | -1.6 | 201.6 | 326.6 |
| Ton mineur | 60 | 233.3 | 383.0 | 11.8 | 382.8 | 867.1 |

### Indices de modulation et SNR

| Grandeur | n | MAE | RMSE | Biais | Ecart-type |
|---|---|---|---|---|---|
| indice TM | 90 | 0.082 | 0.112 | -0.012 | 0.111 |
| indice majeur | 120 | 0.087 | 0.114 | -0.020 | 0.112 |
| indice mineur | 60 | 0.083 | 0.103 | -0.020 | 0.101 |
| SNR (dB) | 180 | 1.06 | 1.56 | -0.11 | 1.55 |

### Debit symbole TM

Classification discrete ESA/ECSS (5 classes) : exactitude **1.000** sur n=45 signaux avec TM.

Estimation continue (regression log-frequence, ESA et Intelsat) : erreur relative mediane 0.055, MAE log10 0.042, taux a moins de 10 % : **0.733** (n=90).

| Norme | n | MAE log10(Rs) | Debit continu <10 % |
|---|---|---|---|
| ESA/ECSS | 45 | 0.017 | 0.956 |
| Intelsat/COMSAT | 45 | 0.067 | 0.511 |

![Matrice de confusion du debit](figures/fig_rate_confusion.png)

![Debit continu](figures/fig_rate_cont.png)

### Norme (ESA/ECSS vs Intelsat/COMSAT)

Exactitude : **1.000** sur n=120 signaux avec porteuse et au moins un ton majeur ou mineur (la norme n'est pas identifiable sur une porteuse pure ou une TM seule).

| Norme reelle \ predite | ESA/ECSS | Intelsat/COMSAT |
|---|---|---|
| ESA/ECSS | 61 | 0 |
| Intelsat/COMSAT | 0 | 59 |

![Matrice de confusion de la norme](figures/fig_standard_confusion.png)

### Ton mineur Intelsat (3968 / 283.45 / 35.4 Hz)

Exactitude de la classe : **1.000** sur n=31 signaux Intelsat avec ton mineur.

| Classe reelle \ predite | 3968 Hz | 283.45 Hz | 35.4 Hz |
|---|---|---|---|
| 3968 Hz | 11 | 0 | 0 |
| 283.45 Hz | 0 | 10 | 0 |
| 35.4 Hz | 0 | 0 | 10 |

| Classe | n | Rappel |
|---|---|---|
| 3968 Hz | 11 | 1.000 |
| 283.45 Hz | 10 | 1.000 |
| 35.4 Hz | 10 | 1.000 |

![Matrice de confusion du ton mineur](figures/fig_minor_tone_confusion.png)

![Spectres video ESA et Intelsat](figures/fig_video_examples.png)

### Codage TM (NRZ / SP)

Exactitude : **0.967**, exactitude equilibree : **0.968**, AUC : **0.999** sur n=90 signaux avec TM.

| Codage reel \ predit | NRZ | SP |
|---|---|---|
| NRZ | 39 | 1 |
| SP | 2 | 48 |

| Codage simule | n | Exactitude NRZ/SP | Prob. SP moyenne |
|---|---|---|---|
| NRZ-L | 21 | 1.000 | 0.000 |
| NRZ-M | 19 | 0.947 | 0.031 |
| SP-L | 50 | 0.960 | 0.971 |

![Matrice de confusion du codage](figures/fig_encoding_confusion.png)

## 6. Metriques conjointes

| Critere | Taux de reussite |
|---|---|
| 4 decisions de presence correctes | 0.995 |
| Debit TM correct (si TM presente) | 0.756 |
| Codage TM correct (si TM presente) | 0.985 |
| Presence + debit TM corrects | 0.885 |
| Presence + debit + codage corrects | 0.880 |
| Norme correcte (si porteuse) | 1.000 |
| Classe ton mineur Intelsat correcte | 1.000 |
| Presence + debit + codage + norme corrects | 0.880 |
| Frequences a moins de 1 kHz | 0.960 |
| Indices a moins de 0.1 rad | 0.670 |
| SNR a moins de 1 dB | 0.710 |
| Succes complet (tous les criteres ci-dessus) | 0.470 |

## 7. Detail par type de signal (test)

| Cas | n | Presence | MAE TM (Hz) | MAE majeur (Hz) | MAE mineur (Hz) | MAE indice TM (rad) | MAE SNR (dB) | Debit ESA | Debit continu | Codage | Norme |
|---|---|---|---|---|---|---|---|---|---|---|---|
| carrier | 30 | 1.000 | - | - | - | - | 0.46 | - | - | - | - |
| major | 30 | 1.000 | - | 29.8 | - | - | 0.56 | - | - | - | 1.000 |
| major+minor | 30 | 1.000 | - | 83.7 | 150.9 | - | 0.78 | - | - | - | 1.000 |
| noise | 20 | 1.000 | - | - | - | - | - | - | - | - | - |
| tm | 30 | 1.000 | 132.8 | - | - | 0.074 | 1.67 | 1.000 | 0.700 | 1.000 | - |
| tm+major | 30 | 0.967 | 335.0 | 141.2 | - | 0.077 | 1.22 | 1.000 | 0.967 | 0.967 | 1.000 |
| tm+major+minor | 30 | 1.000 | 174.6 | 93.5 | 299.0 | 0.093 | 1.66 | 1.000 | 0.533 | 0.933 | 1.000 |

### Detail par norme (test)

| Norme | n | Presence | MAE TM (Hz) | MAE majeur (Hz) | MAE mineur (Hz) | MAE SNR (dB) | Debit ESA | Debit continu <10 % | MAE log10(Rs) | Codage | Ton mineur |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ESA/ECSS | 90 | 0.989 | 327.3 | 85.6 | 263.9 | 1.23 | 1.000 | 0.956 | 0.017 | 0.978 | - |
| Intelsat/COMSAT | 90 | 1.000 | 101.0 | 88.5 | 188.5 | 0.89 | - | 0.511 | 0.067 | 0.956 | 1.000 |

## 8. Erreurs en fonction du SNR (test)

| SNR (dB) | n | MAE TM (Hz) | MAE majeur (Hz) | MAE mineur (Hz) | MAE indice TM (rad) | MAE SNR (dB) | Presence | Codage |
|---|---|---|---|---|---|---|---|---|
| 5-10 | 27 | 329.0 | 168.0 | 450.7 | 0.085 | 0.85 | 1.000 | 0.941 |
| 10-15 | 28 | 200.7 | 75.5 | 159.1 | 0.067 | 0.64 | 1.000 | 0.917 |
| 15-20 | 45 | 229.5 | 41.7 | 261.8 | 0.086 | 0.85 | 1.000 | 0.947 |
| 20-25 | 43 | 169.7 | 93.2 | 169.5 | 0.105 | 0.99 | 0.977 | 1.000 |
| 25-30 | 37 | 158.3 | 91.9 | 189.6 | 0.056 | 1.86 | 1.000 | 1.000 |

## 9. Reglage de la bande de boucle PLL (2BL)

La PLL du second ordre (amortissement zeta = 0.707) utilise la convention 2*B_L = 2*pi*f_n*(zeta + 1/(4*zeta)), soit 2BL = 6.664*f_n. Le gain du residu de phase |1 - H(f)| indique si un ton reste present dans le spectre video : proche de 1 il est intact, proche de 0 il est absorbe par la boucle. Le tableau ci-dessous etudie les valeurs proposees 2BL = 10, 30, 100, 300, 1000 et 3000 Hz pour les tons mineurs Intelsat et un residu de porteuse a 10 Hz.

| 2BL (Hz) | f_n (Hz) | Gain 3968 Hz | Gain 283.45 Hz | Gain 35.4 Hz | Residu 10 Hz |
|---:|---:|---:|---:|---:|---:|
| 10 | 1.50 | 1.0000 | 1.0000 | 1.0000 | 0.9998 |
| 30 | 4.50 | 1.0000 | 1.0000 | 0.9999 | 0.9801 |
| 100 | 15.01 | 1.0000 | 1.0000 | 0.9843 | 0.4059 |
| 300 | 45.02 | 1.0000 | 0.9997 | 0.5260 | 0.0493 |
| 1000 | 150.06 | 1.0000 | 0.9630 | 0.0556 | 0.0044 |
| 3000 | 450.18 | 0.9999 | 0.3686 | 0.0062 | 0.0005 |

Le reglage retenu par defaut est **2BL = 100 Hz** (f_n = 15.01 Hz) : il conserve le ton mineur de 35.4 Hz (gain 0.984) ainsi que 283.45 Hz et 3968 Hz, tout en offrant une poursuite suffisante du reliquat de porteuse (residu a 10 Hz reduit d'environ 60 %). Les valeurs 300 Hz et plus attenuent deja fortement le ton 35.4 Hz, et 1000-3000 Hz l'absorbent presque completement.

![Etude du reglage 2BL](figures/fig_pll_2bl_study.png)

## 10. Figures

![Exemples de spectres simules (un cas par panneau).](figures/fig_spectra_examples.png)

*Exemples de spectres simules (un cas par panneau).*

![Frequences absolues : estimees vs vraies (test).](figures/fig_frequency_abs.png)

*Frequences absolues : estimees vs vraies (test).*

![Frequences relatives a la porteuse : estimees vs vraies (test).](figures/fig_frequency_rel.png)

*Frequences relatives a la porteuse : estimees vs vraies (test).*

![Indices de modulation : estimes vs vrais (test).](figures/fig_index.png)

*Indices de modulation : estimes vs vrais (test).*

![SNR : estime vs vrai (test).](figures/fig_snr.png)

*SNR : estime vs vrai (test).*

![Histogrammes des erreurs de frequence (test).](figures/fig_error_hist.png)

*Histogrammes des erreurs de frequence (test).*

![Erreurs d'estimation en fonction du SNR (test).](figures/fig_error_vs_snr.png)

*Erreurs d'estimation en fonction du SNR (test).*

![Matrice de confusion du codage TM NRZ / SP (test).](figures/fig_encoding_confusion.png)

*Matrice de confusion du codage TM NRZ / SP (test).*

![Matrice de confusion de la norme ESA/ECSS vs Intelsat/COMSAT (test).](figures/fig_standard_confusion.png)

*Matrice de confusion de la norme ESA/ECSS vs Intelsat/COMSAT (test).*

![Matrice de confusion de la classe de ton mineur Intelsat (test).](figures/fig_minor_tone_confusion.png)

*Matrice de confusion de la classe de ton mineur Intelsat (test).*

![Debit TM continu estime vs vrai (ESA et Intelsat, test).](figures/fig_rate_cont.png)

*Debit TM continu estime vs vrai (ESA et Intelsat, test).*

![Exemples de spectres video demodules (ESA et Intelsat).](figures/fig_video_examples.png)

*Exemples de spectres video demodules (ESA et Intelsat).*

![Etude du compromis de bande de boucle PLL 2BL.](figures/fig_pll_2bl_study.png)

*Etude du compromis de bande de boucle PLL 2BL.*

## 11. Vues spectrales par test (entree exacte du reseau)

Pour chaque signal du jeu de test, une figure montre la vue exacte injectee au reseau : le canal 0 est le spectre en dB/Hz ramene a Fs=1 MHz (ajout de 10*log10(Fs/1 MHz)), normalise par les statistiques d'entrainement puis borne a [-8, 8] (`clip((spectre_corrige - moyenne) / ecart_type, -8, 8)`), et le canal 1 est la rampe frequentielle lineaire [-1, 1) sur 2048 points. Les traits pleins indiquent les frequences vraies et les pointilles les frequences estimees ; le panneau inferieur de chaque figure donne les resultats obtenus sur cette vue (presences, frequences, indices, SNR, debit).

- Galerie HTML des 200 tests : [test_views/index.html](test_views/index.html)
- Figures PNG individuelles : `test_views/test_000.png` a `test_views/test_199.png`
- Tableau par test : [test_views/results.csv](test_views/results.csv)


## 12. Limites et discussion

- L'ambiguite cote positif/negatif des raies symetriques d'une modulation PM est levee par convention (la composante utile est la copie a frequence la plus haute). Le modele apprend ce biais de position.
- Lorsque la raie de porteuse est fortement supprimee (indice TM proche de pi/2), l'offset de porteuse est moins observable ; l'erreur augmente sur ces cas.
- Les signaux sans porteuse sont inclus dans le jeu de donnees (classe bruit) afin que la sortie 'presence de la porteuse' ait un sens ; ce cas n'est pas liste explicitement dans la specification mais correspond a une acquisition sans signal.
- Le spectre RF 2048 points a une resolution de 244-488 Hz (Fs=500 kHz-1 MHz) : il ne peut pas separer 283.45 Hz et 35.4 Hz. Ces tons Intelsat sont donc classes a partir du spectre video hybride log/lineaire (resolution 15-30 Hz selon la duree), apres PLL et demodulation PM. Le plancher du spectre video depend de la bande de boucle 2BL ; le reglage recommande est 2BL = 100 Hz, qui preserve les tons jusqu'a 35.4 Hz tout en suivant le reliquat de porteuse. Le debit continu Intelsat est log-uniforme de 500 bauds a Rs_max : a 500 bauds, le lobe TM ne couvre que quelques canaux de la FFT 2048 points, ce qui explique un taux a moins de 10 % plus faible cote Intelsat qu'en ESA/ECSS.

- Sur le jeu de test (200 signaux, 800 decisions de presence), 1 decision(s) de presence sont erronees ; le debit discret ESA est correct dans 1.000 des cas ESA avec TM (n=45), le debit continu est a moins de 10 % dans 0.733 des cas avec TM (n=90) et le codage NRZ/SP dans 0.967 des cas.

- Le taux de succes complet sur le test est 0.470 ; les taux de respect des criteres individuels sont : SNR < 1 dB 0.710, indices < 0.1 rad 0.670, frequences < 1 kHz 0.960.

- Sur le test, le SNR est estime avec une MAE de 1.06 dB grace aux statistiques de niveau spectral ajoutees a la branche globale ; l'erreur de frequence TM depend du SNR (voir section 8).

- Avec 2000 signaux simules d'entrainement pour 14 sorties, il s'agit d'une preuve de concept ; une validation sur acquisitions reelles ou des simulations plus variees reste necessaire.
