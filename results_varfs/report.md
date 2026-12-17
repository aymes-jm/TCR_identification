# Detection et estimation de signaux TCR par reseau de neurones

Rapport genere le 2026-12-17 17:02.

## 1. Objectif et modele de signal

Le signal simule est un signal PM complexe en bande de base compose de la telemesure BPSK sur sous-porteuse (65.536 kHz nominal), du ton majeur (100 kHz) et du ton mineur (20 kHz), avec un offset de porteuse dans [-50, +50] kHz. Les frequences des sous-porteuses sont entachees d'une erreur uniforme de +/-10 %, les phases sont aleatoires, les indices de modulation sont tires dans les plages de la specification et le SNR dans [5, 30] dB (rapporte a la bande de numerisation).

Le detecteur est un CNN 1D a deux branches : une branche locale dilatee a resolution complete qui produit des cartes de chaleur de frequence (soft-argmax), et une branche globale qui produit les probabilites de presence, les indices de modulation, le debit symbole (classification) et le SNR. L'entree est le spectre moyen en dB (2048 points) auquel sont adjoints un canal de position frequentielle et, pour la branche globale, des statistiques de niveau (moyenne, ecart-type, quantiles 5 a 90 %).

## 2. Jeux de donnees

| Jeu | Signaux | Role |
|---|---|---|
| Entrainement (sous-ensemble du jeu d'entrainement) | 849 | apprentissage |
| Validation (sous-ensemble du jeu d'entrainement) | 151 | arret anticipe / suivi |
| Test | 100 | evaluation independante (nouveaux signaux) |

Repartition des cas (jeu d'entrainement) :

| Cas | Nombre |
|---|---|
| carrier | 148 |
| major | 139 |
| major+minor | 125 |
| noise | 125 |
| tm | 160 |
| tm+major | 165 |
| tm+major+minor | 138 |

Plage de Fs observee : entrainement 500-1000 kHz, test 504-987 kHz.

Parametres : Fs variable par signal, tire uniformement dans 500-1000 kHz (plage de reference 500-1000 kHz), FFT = 2048 points, moyenne sur 16-256 (aleatoire) salves, p(sans signal) = 0.1.

Le spectre en dB/Hz est ramene a la reference Fs = 1 MHz en ajoutant 10*log10(Fs/1 MHz) avant normalisation : le plancher de bruit et la hauteur des raies ne dependent ainsi plus du Fs, ce qui permet au meme reseau de traiter toute la plage 500 kHz - 1 MHz. Les frequences sont normalisees par Fs/2 puis reconverties en Hz avec le Fs de chaque signal.

## 3. Entrainement

| Parametre | Valeur |
|---|---|
| Parametres du reseau | 156721 |
| Epoque retenue | 175 |
| Perte de validation | 1.1469 |
| Device | cuda |
| Duree (s) | 62.2 |

![Courbes d'entrainement](figures/fig_training.png)

## 4. Performances de detection

### Jeu train (n=849)

| Composante | Exactitude | Precision | Rappel | F1 | AUC | TP/FP/FN/TN |
|---|---|---|---|---|---|---|
| Porteuse | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 743/0/0/106 |
| Telemesure (TM) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 393/0/0/456 |
| Ton majeur | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 481/0/0/368 |
| Ton mineur | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 223/0/0/626 |

### Jeu val (n=151)

| Composante | Exactitude | Precision | Rappel | F1 | AUC | TP/FP/FN/TN |
|---|---|---|---|---|---|---|
| Porteuse | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 132/0/0/19 |
| Telemesure (TM) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 70/0/0/81 |
| Ton majeur | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 86/0/0/65 |
| Ton mineur | 0.987 | 0.975 | 0.975 | 0.975 | 0.999 | 39/1/1/110 |

### Jeu test (n=100)

| Composante | Exactitude | Precision | Rappel | F1 | AUC | TP/FP/FN/TN |
|---|---|---|---|---|---|---|
| Porteuse | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 90/0/0/10 |
| Telemesure (TM) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 45/0/0/55 |
| Ton majeur | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 60/0/0/40 |
| Ton mineur | 0.990 | 1.000 | 0.967 | 0.983 | 1.000 | 29/0/1/70 |

![Matrices de confusion](figures/fig_presence_confusion.png)

## 5. Erreurs d'estimation

### Synthese des erreurs (entrainement, validation, test)

| Jeu | n | Presence | MAE porteuse (Hz) | MAE TM (Hz) | MAE majeur (Hz) | MAE mineur (Hz) | MAE indice TM (rad) | MAE indice majeur (rad) | MAE indice mineur (rad) | MAE SNR (dB) | Exactitude debit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 849 | 1.000 | 37.7 | 48.6 | 41.6 | 44.7 | 0.032 | 0.015 | 0.019 | 0.48 | 1.000 |
| val | 151 | 0.987 | 48.9 | 199.7 | 130.5 | 181.5 | 0.065 | 0.035 | 0.038 | 0.61 | 1.000 |
| test | 100 | 0.990 | 44.6 | 193.8 | 93.1 | 1279.8 | 0.064 | 0.028 | 0.036 | 0.66 | 1.000 |

### Detail sur le jeu de test

#### Frequences absolues (bande de base)

| Composante | n | MAE (Hz) | RMSE (Hz) | Biais (Hz) | Ecart-type (Hz) | P95 (Hz) | Max (Hz) |
|---|---|---|---|---|---|---|---|
| Porteuse | 90 | 44.6 | 63.1 | -30.0 | 55.5 | 121.6 | 257.7 |
| Telemesure (TM) | 45 | 193.8 | 275.9 | -24.6 | 274.8 | 566.0 | 1089.5 |
| Ton majeur | 60 | 93.1 | 191.3 | -84.1 | 171.8 | 239.7 | 1233.4 |
| Ton mineur | 30 | 1279.8 | 6231.5 | -1154.0 | 6123.7 | 590.7 | 34112.5 |

### Frequences relatives a la porteuse

| Composante | n | MAE (Hz) | RMSE (Hz) | Biais (Hz) | Ecart-type (Hz) | P95 (Hz) |
|---|---|---|---|---|---|---|
| Telemesure (TM) | 45 | 183.8 | 268.9 | 9.3 | 268.7 | 502.7 |
| Ton majeur | 60 | 96.3 | 200.2 | -53.1 | 193.0 | 223.1 |
| Ton mineur | 30 | 1269.3 | 6184.2 | -1119.6 | 6082.0 | 578.3 |

### Indices de modulation et SNR

| Grandeur | n | MAE | RMSE | Biais | Ecart-type |
|---|---|---|---|---|---|
| indice TM | 45 | 0.064 | 0.082 | 0.038 | 0.073 |
| indice majeur | 60 | 0.028 | 0.036 | 0.004 | 0.036 |
| indice mineur | 30 | 0.036 | 0.047 | 0.009 | 0.046 |
| SNR (dB) | 90 | 0.66 | 0.99 | -0.08 | 0.98 |

### Debit symbole TM

Exactitude : **1.000** sur n=45 signaux avec TM.

![Matrice de confusion du debit](figures/fig_rate_confusion.png)

## 6. Metriques conjointes

| Critere | Taux de reussite |
|---|---|
| 4 decisions de presence correctes | 0.990 |
| Debit TM correct (si TM presente) | 1.000 |
| Presence + debit TM corrects | 0.990 |
| Frequences a moins de 1 kHz | 0.970 |
| Indices a moins de 0.1 rad | 0.900 |
| SNR a moins de 1 dB | 0.820 |
| Succes complet (tous les criteres ci-dessus) | 0.710 |

## 7. Detail par type de signal (test)

| Cas | n | Presence | MAE TM (Hz) | MAE majeur (Hz) | MAE mineur (Hz) | MAE indice TM (rad) | MAE SNR (dB) | Debit |
|---|---|---|---|---|---|---|---|---|
| carrier | 15 | 1.000 | - | - | - | - | 0.33 | - |
| major | 15 | 1.000 | - | 46.5 | - | - | 0.47 | - |
| major+minor | 15 | 1.000 | - | 53.5 | 76.0 | - | 0.40 | - |
| noise | 10 | 1.000 | - | - | - | - | - | - |
| tm | 15 | 1.000 | 122.5 | - | - | 0.055 | 0.85 | 1.000 |
| tm+major | 15 | 1.000 | 291.7 | 79.2 | - | 0.075 | 1.11 | 1.000 |
| tm+major+minor | 15 | 0.933 | 167.2 | 193.4 | 2483.6 | 0.060 | 0.78 | 1.000 |

## 8. Erreurs en fonction du SNR (test)

| SNR (dB) | n | MAE TM (Hz) | MAE majeur (Hz) | MAE mineur (Hz) | MAE indice TM (rad) | MAE SNR (dB) | Presence |
|---|---|---|---|---|---|---|---|
| 5-10 | 12 | 225.3 | 76.4 | 6905.2 | 0.106 | 0.49 | 1.000 |
| 10-15 | 25 | 256.3 | 73.3 | 180.2 | 0.075 | 0.37 | 1.000 |
| 15-20 | 19 | 126.1 | 90.5 | 257.7 | 0.045 | 0.48 | 1.000 |
| 20-25 | 19 | 264.3 | 35.4 | 94.2 | 0.087 | 0.67 | 1.000 |
| 25-30 | 15 | 130.2 | 221.7 | 55.1 | 0.034 | 1.48 | 0.933 |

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

## 10. Vues spectrales par test (entree exacte du reseau)

Pour chaque signal du jeu de test, une figure montre la vue exacte injectee au reseau : le canal 0 est le spectre en dB/Hz ramene a Fs=1 MHz (ajout de 10*log10(Fs/1 MHz)), normalise par les statistiques d'entrainement puis borne a [-8, 8] (`clip((spectre_corrige - moyenne) / ecart_type, -8, 8)`), et le canal 1 est la rampe frequentielle lineaire [-1, 1) sur 2048 points. Les traits pleins indiquent les frequences vraies et les pointilles les frequences estimees ; le panneau inferieur de chaque figure donne les resultats obtenus sur cette vue (presences, frequences, indices, SNR, debit).

- Galerie HTML des 100 tests : [test_views/index.html](test_views/index.html)
- Figures PNG individuelles : `test_views/test_000.png` a `test_views/test_099.png`
- Tableau par test : [test_views/results.csv](test_views/results.csv)


## 11. Limites et discussion

- L'ambiguite cote positif/negatif des raies symetriques d'une modulation PM est levee par convention (la composante utile est la copie a frequence la plus haute). Le modele apprend ce biais de position.
- Lorsque la raie de porteuse est fortement supprimee (indice TM proche de pi/2), l'offset de porteuse est moins observable ; l'erreur augmente sur ces cas.
- Les signaux sans porteuse sont inclus dans le jeu de donnees (classe bruit) afin que la sortie 'presence de la porteuse' ait un sens ; ce cas n'est pas liste explicitement dans la specification mais correspond a une acquisition sans signal.

- Sur le jeu de test (100 signaux, 400 decisions de presence), 1 decision(s) de presence sont erronees ; le debit TM est correct dans 1.000 des cas avec TM (n=45).

- Le taux de succes complet sur le test est 0.710 ; les taux de respect des criteres individuels sont : SNR < 1 dB 0.820, indices < 0.1 rad 0.900, frequences < 1 kHz 0.970.

- Sur le test, le SNR est estime avec une MAE de 0.66 dB grace aux statistiques de niveau spectral ajoutees a la branche globale ; l'erreur de frequence TM depend du SNR (voir section 8).

- Avec 1000 signaux simules d'entrainement pour 13 sorties, il s'agit d'une preuve de concept ; une validation sur acquisitions reelles ou des simulations plus variees reste necessaire.
