# Detection et estimation de signaux TCR par reseau de neurones

Rapport genere le 2026-12-17 21:22.

## 1. Objectif et modele de signal

Le signal simule est un signal PM complexe en bande de base compose de la telemesure TM sur sous-porteuse (65.536 kHz nominal), du ton majeur (100 kHz) et du ton mineur (20 kHz), avec un offset de porteuse dans [-50, +50] kHz. La telemetrie est encodee aleatoirement en NRZ-L, NRZ-M ou SP-L (split-phase / Manchester), avec une probabilite globale de 50 % pour la classe SP ; le reseau estime le type de codage binaire NRZ ou SP. Les frequences des sous-porteuses sont entachees d'une erreur uniforme de +/-10 %, les phases sont aleatoires, les indices de modulation sont tires dans les plages de la specification et le SNR dans [5, 30] dB (rapporte a la bande de numerisation).

Le detecteur est un CNN 1D a deux branches : une branche locale dilatee a resolution complete qui produit des cartes de chaleur de frequence (soft-argmax), et une branche globale qui produit les probabilites de presence, les indices de modulation, le debit symbole (classification), le type de codage TM (NRZ vs SP / Manchester) et le SNR. L'entree est le spectre moyen en dB (2048 points) auquel sont adjoints un canal de position frequentielle et, pour la branche globale, des statistiques de niveau (moyenne, ecart-type, quantiles 5 a 90 %).

## 2. Jeux de donnees

| Jeu | Signaux | Role |
|---|---|---|
| Entrainement (sous-ensemble du jeu d'entrainement) | 850 | apprentissage |
| Validation (sous-ensemble du jeu d'entrainement) | 150 | arret anticipe / suivi |
| Test | 100 | evaluation independante (nouveaux signaux) |

Repartition des cas (jeu d'entrainement) :

| Cas | Nombre |
|---|---|
| carrier | 152 |
| major | 156 |
| major+minor | 141 |
| noise | 92 |
| tm | 151 |
| tm+major | 166 |
| tm+major+minor | 142 |

Plage de Fs observee : entrainement 501-999 kHz, test 506-999 kHz.

Parametres : Fs variable par signal, tire uniformement dans 501-999 kHz (plage de reference 500-1000 kHz), FFT = 2048 points, moyenne sur 16-256 (aleatoire) salves, p(sans signal) = 0.1.

Le spectre en dB/Hz est ramene a la reference Fs = 1 MHz en ajoutant 10*log10(Fs/1 MHz) avant normalisation : le plancher de bruit et la hauteur des raies ne dependent ainsi plus du Fs, ce qui permet au meme reseau de traiter toute la plage 500 kHz - 1 MHz. Les frequences sont normalisees par Fs/2 puis reconverties en Hz avec le Fs de chaque signal.

## 3. Entrainement

| Parametre | Valeur |
|---|---|
| Parametres du reseau | 156850 |
| Epoque retenue | 237 |
| Perte de validation | 1.1929 |
| Device | cuda |
| Duree (s) | 116.6 |

![Courbes d'entrainement](figures/fig_training.png)

## 4. Performances de detection

### Jeu train (n=850)

| Composante | Exactitude | Precision | Rappel | F1 | AUC | TP/FP/FN/TN |
|---|---|---|---|---|---|---|
| Porteuse | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 772/0/0/78 |
| Telemesure (TM) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 390/0/0/460 |
| Ton majeur | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 515/0/0/335 |
| Ton mineur | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 241/0/0/609 |

### Jeu val (n=150)

| Composante | Exactitude | Precision | Rappel | F1 | AUC | TP/FP/FN/TN |
|---|---|---|---|---|---|---|
| Porteuse | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 136/0/0/14 |
| Telemesure (TM) | 0.993 | 1.000 | 0.986 | 0.993 | 1.000 | 68/0/1/81 |
| Ton majeur | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 90/0/0/60 |
| Ton mineur | 0.973 | 0.932 | 0.976 | 0.953 | 0.993 | 41/3/1/105 |

### Jeu test (n=100)

| Composante | Exactitude | Precision | Rappel | F1 | AUC | TP/FP/FN/TN |
|---|---|---|---|---|---|---|
| Porteuse | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 90/0/0/10 |
| Telemesure (TM) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 45/0/0/55 |
| Ton majeur | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 60/0/0/40 |
| Ton mineur | 0.960 | 1.000 | 0.867 | 0.929 | 1.000 | 26/0/4/70 |

![Matrices de confusion](figures/fig_presence_confusion.png)

## 5. Erreurs d'estimation

### Synthese des erreurs (entrainement, validation, test)

| Jeu | n | Presence | MAE porteuse (Hz) | MAE TM (Hz) | MAE majeur (Hz) | MAE mineur (Hz) | MAE indice TM (rad) | MAE indice majeur (rad) | MAE indice mineur (rad) | MAE SNR (dB) | Exactitude debit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 850 | 1.000 | 32.3 | 47.0 | 46.6 | 40.5 | 0.049 | 0.022 | 0.025 | 0.64 | 1.000 |
| val | 150 | 0.973 | 53.0 | 246.6 | 90.2 | 724.0 | 0.083 | 0.031 | 0.048 | 0.78 | 1.000 |
| test | 100 | 0.960 | 42.7 | 244.0 | 309.8 | 253.1 | 0.080 | 0.036 | 0.057 | 0.99 | 1.000 |

### Detail sur le jeu de test

#### Frequences absolues (bande de base)

| Composante | n | MAE (Hz) | RMSE (Hz) | Biais (Hz) | Ecart-type (Hz) | P95 (Hz) | Max (Hz) |
|---|---|---|---|---|---|---|---|
| Porteuse | 90 | 42.7 | 63.8 | -7.4 | 63.4 | 137.5 | 232.4 |
| Telemesure (TM) | 45 | 244.0 | 352.8 | -30.1 | 351.5 | 698.3 | 1418.4 |
| Ton majeur | 60 | 309.8 | 1247.8 | -222.3 | 1227.8 | 386.8 | 9060.1 |
| Ton mineur | 30 | 253.1 | 549.7 | 145.8 | 530.0 | 1496.7 | 2000.2 |

### Frequences relatives a la porteuse

| Composante | n | MAE (Hz) | RMSE (Hz) | Biais (Hz) | Ecart-type (Hz) | P95 (Hz) |
|---|---|---|---|---|---|---|
| Telemesure (TM) | 45 | 243.5 | 361.7 | -23.5 | 360.9 | 664.6 |
| Ton majeur | 60 | 322.1 | 1260.2 | -220.3 | 1240.8 | 415.7 |
| Ton mineur | 30 | 258.7 | 532.9 | 149.0 | 511.6 | 1321.0 |

### Indices de modulation et SNR

| Grandeur | n | MAE | RMSE | Biais | Ecart-type |
|---|---|---|---|---|---|
| indice TM | 45 | 0.080 | 0.105 | 0.054 | 0.090 |
| indice majeur | 60 | 0.036 | 0.054 | 0.012 | 0.053 |
| indice mineur | 30 | 0.057 | 0.082 | -0.038 | 0.073 |
| SNR (dB) | 90 | 0.99 | 1.63 | -0.12 | 1.62 |

### Debit symbole TM

Exactitude : **1.000** sur n=45 signaux avec TM.

![Matrice de confusion du debit](figures/fig_rate_confusion.png)

### Codage TM (NRZ / SP)

Exactitude : **1.000**, exactitude equilibree : **1.000**, AUC : **1.000** sur n=45 signaux avec TM.

| Codage reel \ predit | NRZ | SP |
|---|---|---|
| NRZ | 25 | 0 |
| SP | 0 | 20 |

| Codage simule | n | Exactitude NRZ/SP | Prob. SP moyenne |
|---|---|---|---|
| NRZ-L | 10 | 1.000 | 0.000 |
| NRZ-M | 15 | 1.000 | 0.000 |
| SP-L | 20 | 1.000 | 1.000 |

![Matrice de confusion du codage](figures/fig_encoding_confusion.png)

## 6. Metriques conjointes

| Critere | Taux de reussite |
|---|---|
| 4 decisions de presence correctes | 0.960 |
| Debit TM correct (si TM presente) | 1.000 |
| Codage TM correct (si TM presente) | 1.000 |
| Presence + debit TM corrects | 0.960 |
| Presence + debit + codage corrects | 0.960 |
| Frequences a moins de 1 kHz | 0.950 |
| Indices a moins de 0.1 rad | 0.850 |
| SNR a moins de 1 dB | 0.730 |
| Succes complet (tous les criteres ci-dessus) | 0.650 |

## 7. Detail par type de signal (test)

| Cas | n | Presence | MAE TM (Hz) | MAE majeur (Hz) | MAE mineur (Hz) | MAE indice TM (rad) | MAE SNR (dB) | Debit | Codage |
|---|---|---|---|---|---|---|---|---|---|
| carrier | 15 | 1.000 | - | - | - | - | 0.43 | - | - |
| major | 15 | 1.000 | - | 46.2 | - | - | 0.31 | - | - |
| major+minor | 15 | 1.000 | - | 57.8 | 57.4 | - | 0.50 | - | - |
| noise | 10 | 1.000 | - | - | - | - | - | - | - |
| tm | 15 | 1.000 | 127.9 | - | - | 0.054 | 1.32 | 1.000 | 1.000 |
| tm+major | 15 | 1.000 | 316.9 | 157.2 | - | 0.084 | 2.22 | 1.000 | 1.000 |
| tm+major+minor | 15 | 0.733 | 287.1 | 977.9 | 448.8 | 0.104 | 1.15 | 1.000 | 1.000 |

## 8. Erreurs en fonction du SNR (test)

| SNR (dB) | n | MAE TM (Hz) | MAE majeur (Hz) | MAE mineur (Hz) | MAE indice TM (rad) | MAE SNR (dB) | Presence | Codage |
|---|---|---|---|---|---|---|---|---|
| 5-10 | 18 | 153.9 | 962.0 | 127.8 | 0.123 | 0.54 | 0.944 | 1.000 |
| 10-15 | 13 | 348.6 | 148.1 | 270.6 | 0.060 | 0.51 | 0.923 | 1.000 |
| 15-20 | 21 | 229.3 | 95.2 | 391.7 | 0.059 | 0.71 | 0.952 | 1.000 |
| 20-25 | 14 | 251.2 | 116.8 | 1046.5 | 0.056 | 1.61 | 1.000 | 1.000 |
| 25-30 | 24 | 274.9 | 104.3 | 53.5 | 0.096 | 1.46 | 0.958 | 1.000 |

## 9. Figures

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

## 10. Vues spectrales par test (entree exacte du reseau)

Pour chaque signal du jeu de test, une figure montre la vue exacte injectee au reseau : le canal 0 est le spectre en dB/Hz ramene a Fs=1 MHz (ajout de 10*log10(Fs/1 MHz)), normalise par les statistiques d'entrainement puis borne a [-8, 8] (`clip((spectre_corrige - moyenne) / ecart_type, -8, 8)`), et le canal 1 est la rampe frequentielle lineaire [-1, 1) sur 2048 points. Les traits pleins indiquent les frequences vraies et les pointilles les frequences estimees ; le panneau inferieur de chaque figure donne les resultats obtenus sur cette vue (presences, frequences, indices, SNR, debit).

- Galerie HTML des 100 tests : [test_views/index.html](test_views/index.html)
- Figures PNG individuelles : `test_views/test_000.png` a `test_views/test_099.png`
- Tableau par test : [test_views/results.csv](test_views/results.csv)


## 11. Limites et discussion

- L'ambiguite cote positif/negatif des raies symetriques d'une modulation PM est levee par convention (la composante utile est la copie a frequence la plus haute). Le modele apprend ce biais de position.
- Lorsque la raie de porteuse est fortement supprimee (indice TM proche de pi/2), l'offset de porteuse est moins observable ; l'erreur augmente sur ces cas.
- Les signaux sans porteuse sont inclus dans le jeu de donnees (classe bruit) afin que la sortie 'presence de la porteuse' ait un sens ; ce cas n'est pas liste explicitement dans la specification mais correspond a une acquisition sans signal.

- Sur le jeu de test (100 signaux, 400 decisions de presence), 4 decision(s) de presence sont erronees ; le debit TM est correct dans 1.000 des cas avec TM (n=45) et le codage NRZ/SP dans 1.000 des cas.

- Le taux de succes complet sur le test est 0.650 ; les taux de respect des criteres individuels sont : SNR < 1 dB 0.730, indices < 0.1 rad 0.850, frequences < 1 kHz 0.950.

- Sur le test, le SNR est estime avec une MAE de 0.99 dB grace aux statistiques de niveau spectral ajoutees a la branche globale ; l'erreur de frequence TM depend du SNR (voir section 8).

- Avec 1000 signaux simules d'entrainement pour 14 sorties, il s'agit d'une preuve de concept ; une validation sur acquisitions reelles ou des simulations plus variees reste necessaire.
