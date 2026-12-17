# Objectif du projet
L'objectif principal du projet est de créer un script python permettant d'identifier un signal satellite provenant d'un TCR bord.
Le signal est composé de :

  - la télémesure ou TM,
  - le ton majeur de ranging,
  - le ton mineur de ranging.
  
Ces signaux sont modulés sur un porteuse en PM/PSK.
On s'intéresse aux signaux de type ESA/PCSS.
Dans ce cas, la télémesure est modulée en BPSK sur une sous-porteuse à 65536 kHz.
Le rythme des symboles de télémesure est une subdivision en puissance de 2 de fréquence de la sous-porteuse soit: 32768, 16384, 8192, 4096 bauds voire moins.
L'indice de modulation de la TM est compris entre 0.5 et 1.5 radians.
Le ton majeur correspond à un sous-porteuse à 100 kHz non modulée de phase aléatoire et d'indice compris entre 0.5 et 1 rad.
Le ton mineur est une sous-porteuse à 20 kHz qui peut être modulée par des composantes dont la fréquence correspond à des divisions par 5 successsives de 20 kHz.
La phase du ton mineur est aléatoire.
L'indice de modulation du ton mineur est compris entre 0.2 et 0.6 rad .
  
Le signal peut être :
  
  - une porteuse pure non modulée,
  - la porteuse modulée par la TM seule,
  - la porteuse modulée par le ton majeur seul,
  - la porteuse modulée par la TM et le ton majeur,
  - la porteuse modulée par la TM, le ton majeur et le ton mineur,
  - la porteuse modulée par le ton majeur et le ton mineur.
  
Le script doit fournir les informations suivantes:
  
  - présence de la porteuse globale,
  - offset de fréquence de la porteuse,
  - présence de la TM,
  - indice de modulation de la TM,
  - fréquence exacte de la sous-porteuse,
  - débit symbole de la TM,
  - présence du ton majeur,
  - indice de modulation du ton majeur,
  - fréquence exacte du ton majeur,
  - présence du ton mineur,
  - indice de modulation du ton mineur,
  - fréquence exacte du ton mineur,
  - SNR du signal.
  
Le détecteur/estimateur est implémenté sous la forme d'un réseau de neurones dont les caractéristiques sont à choisir au mieux en fonction de l'objectif.
L'information d'entrée du réseau est le spectre moyenné du signal, typiquement 1024 ou 2048 pts, moyenné sur de 16 à 256 salves.
Le signal est fourni sous la forme d'un fichier de complexes IQ codés en entiers 16 bits ou de flottants 32 bits, little endian dans les 2 cas.
Le signal est décrit par un fichier descripteur de l'acquisition en json contenant la fréquence centrale, Fs, le nb d'échantillons complexes.
Ces fichiers sont normalement issu d'un système de numérisation de signaux RF (USRP par exemple).

## Etape 1 : créer un script générant des signaux TCR simulés pour l'entraînement du réseau détecteur
Le script simulateur génèrera aléatoirement les différents cas de signaux.
La porteuse générale du signal présente un offset aléatoire compris entre -50 et +50 kHz.
Les fréquences des sous-porteuse TM, ton majeur et ton mineur sont entâchées d'erreurs aléatoires de -10 à +10% de leurs valeurs nominales.
Leurs phases à l'instant initial sont aléatoires.
Les indices de modulations sont aléatoires dans les plages fixées précédemment.
Le rythme symbole TM est choisi aléatoirement parmi les valeurs précédemment décrites.
Le SNR du signal dans sa bande de numérisation est compris entre 5 et 30 dB.

# Etape 2 : entraîner le réseau de neurones détecteur
Entraîner le réseau de neurones détecteurs sur 1000 signaux / spectres TCR simulés.
Fournir la statistique des erreurs des indicateurs et estimateurs fournis en sortie du réseau.

# Etape 3 : test de pertinence du détecteur
Tester la performance de détection / Estimation sur 100 nouveaux jeux de données (signaux / spectres).



