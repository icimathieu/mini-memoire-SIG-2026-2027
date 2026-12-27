# Lire les noms gravés de Cassini : quoi tester, dans quel ordre

> État au 27 décembre 2026. Rapport fondé sur la documentation et les articles : aucun des modèles recommandés n'a encore été lancé par nous.
> **CER** : part de caractères faux. **LoRA** : ajustement léger d'un grand modèle. **Zéro-shot** : modèle utilisé tel quel. **[I]** : déduction de notre part, pas un résultat publié.

## 1. Recommandation : ajuster un petit lecteur et un modèle moyen, puis comparer

- **Aucun test publié n'a été trouvé sur les noms gravés des cartes du XVIIIe siècle**, ni sur Cassini. Le classement ci-dessous est donc un pari argumenté ; seule la feuille 52 peut trancher.
- **L'ajustement compte plus que la taille du modèle [I].** Deux candidats principaux : PP-OCRv6 historique (15,9 M de paramètres) et Qwen3.5-9B avec LoRA.
- **Pour trouver les noms sur la feuille**, partir d'un outil déjà entraîné sur des cartes : MapTextPipeline.
- **Pour relier un nom à un signe**, garder la règle géométrique comme référence (91,5 % en mode oracle) et ne retenir un modèle vision-langage que s'il corrige ses erreurs.
- **La liste nationale de noms contient les réponses de la feuille 52.** Il faut en retirer cette feuille avant tout usage, y compris pour fabriquer des images synthétiques.

### Liste courte, par priorité si le temps manque

Usages : **a** = lire un nom découpé ; **b** = trouver et lire sur la feuille ; **c** = lire le nom d'un signe donné.

| Rang | Modèle (identifiant exact) | Usage | Mémoire | Licence | Raison |
|---|---|---|---|---|---|
| 1 | PP-OCRv6 medium historique, pour kraken : [Zenodo 21788410](https://doi.org/10.5281/zenodo.21788410) | a | fichier de 64 Mo | Apache-2.0 | Déjà entraîné sur de l'historique ; ajustement très peu coûteux ; bat un modèle de 9 milliards de paramètres sur le français médiéval ([Kiessling 2026](https://arxiv.org/pdf/2609.20064)) |
| 2 | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) | a, c | 19,3 Go en 16 bits † ; **LoRA : 22 Go** ([Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune.md)) | Apache-2.0 | Le plus grand candidat ajustable sans compression sur 32 Go [I] |
| 3 | MapTextPipeline, poids `rumsey-finetune.pth` ([dépôt](https://github.com/maps-as-data/MapTextPipeline)) | b | poids de 140,8 Mo ; mémoire de calcul non publiée | AdelaiDet, non commercial | Gagnant 2024 sur les cartes Rumsey (sous le nom MapText Strong Pipeline) ; intégré à [MapReader](https://github.com/maps-as-data/MapReader) |
| 4 | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | c, a | 16-19 Go en 4 bits ; 23-26 Go en 6 bits ([Unsloth](https://unsloth.ai/docs/models/qwen3.8.md)) | Apache-2.0 | Le plus fort modèle généraliste retenu qui tienne ; zéro-shot seulement |
| 5 | [`lightonai/LightOnOCR-3-4B`](https://huggingface.co/lightonai/LightOnOCR-3-4B) | a | 9,1 Go en 16 bits † | Apache-2.0 | Meilleur petit modèle d'OCR sur documents français, selon son éditeur ([blog](https://huggingface.co/blog/lightonai/lightonocr-3)) |
| 6 | [`datalab-to/chandra-ocr-2`](https://huggingface.co/datalab-to/chandra-ocr-2) | a | 10,6 Go en 16 bits † | OpenRAIL modifiée, gratuite pour la recherche | Proche du précédent sur les « vieux scans » |
| 7 | [`stanford-oval/churro-3B`](https://huggingface.co/stanford-oval/churro-3B) | a | 7,5 Go en 16 bits † | qwen-research, restreinte | Spécialisé en documents historiques, mais entraîné sur des pages entières |
| 8 | Self-Sequencer, archive `Models.7z` ([dépôt](https://github.com/dhlab-epfl/Self-Sequencer)) | b | a tourné sur 8 Go | MIT ; détecteur inclus non commercial | Regroupe aussi les mots en noms ; installation ancienne |

† Poids seuls, calculés d'après le nombre de paramètres ; compter 2 à 6 Go de plus à l'usage.

**Ordre d'exécution** : préparer les données → zéro-shot (rangs 2, 4 à 7) → ajuster le rang 1 → ajuster le rang 2 → repérage (rangs 3 et 8) → question sur le signe → apport de la liste → test final unique. Détail en partie 7.

### Réserves et exclusions

| Modèle | Décision | Motif |
|---|---|---|
| [`PaddlePaddle/PaddleOCR-VL-1.8`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8), [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) | à relancer en 16 bits | Successeurs, de même taille, de deux modèles déjà testés |
| [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | réserve | Meilleur score indépendant trouvé sur archives ; 18 Go en 4 bits † |
| [CATMuS-Print Large](https://zenodo.org/records/10592716) (kraken, CC BY 4.0, 23 Mo) | réserve du rang 1 | Garde le s long ; référence simple |
| [`microsoft/trocr-large-printed`](https://huggingface.co/microsoft/trocr-large-printed) | réserve | 19 à 28 Go à l'entraînement ([Agbeti-Messan et al. 2026](https://arxiv.org/pdf/2604.00725)) ; licence non déclarée sur la fiche |
| [`tencent/HunyuanOCR`](https://huggingface.co/tencent/HunyuanOCR) | **exclu** | La licence ne s'applique pas dans l'Union européenne, sorties comprises ([texte](https://huggingface.co/tencent/HunyuanOCR/blob/main/LICENSE)) |
| PALETTE | **exclu** | N'est plus distribué publiquement ([dépôt](https://github.com/kartta-foundation/mapkurator-palette-doc)) |
| Ajuster un modèle de 27 milliards | **exclu** | 56 Go nécessaires en 16 bits ([Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune.md)) |

## 2. Lire un nom découpé : l'ajustement est le premier levier

### Point de départ mesuré par le projet

500 noms tirés au hasard sur la feuille 52, petits modèles, sans ajustement (versions compressées, en 4 bits pour PaddleOCR-VL et en 8 bits pour OvisOCR2) :

| Outil | Noms exacts | Au plus 20 % de lettres fausses |
|---|---|---|
| PaddleOCR-VL 1.6 | 27 % | 56 % |
| OvisOCR2 | 28 % | 52 % |
| Apple Vision | 15 % | 35 % |

- Environ un rectangle sur dix est mal placé : tous ces scores sont trop bas.
- PaddleOCR-VL et OvisOCR2 sont à égalité sur ces deux mesures. Mais OvisOCR2 fait bien plus de lettres fausses au total (CER de 52 % contre 31 %).
- Une part de l'erreur peut venir de la compression [I]. Un essai en 16 bits le dira.

### Ce que disent les études

| Matériau | Petit modèle ajusté | Grand modèle | Avantage |
|---|---|---|---|
| Français médiéval ([Kiessling 2026](https://arxiv.org/pdf/2609.20064)) | PP-OCRv6 : 3,36 % CER | Medusa-9B, ajusté : 3,74 % | petit |
| Occitan, même étude | 6,62 % | 5,70 % | grand |
| Imprimé anglais du XVIIIe s., 195 000 lignes ([Vesalainen et al. 2026](https://arxiv.org/pdf/2602.14524)) | TrOCR-large : 1,05 % | Qwen2.5-VL-7B, ajusté : 0,60 % | grand |
| Journaux luxembourgeois ([Agbeti-Messan et al. 2026](https://arxiv.org/pdf/2604.00725)) | VAN et DAN : ~1,8 % | Gemini 2.0 Flash, tel quel : 7,23 % | petit |
| Annuaires allemands, 1754-1870 ([Greif et al. 2025](https://arxiv.org/pdf/2504.00414)) | Transkribus, **non ajusté** : 3,67 % | Gemini 2.0 Flash, tel quel : 1,27 % | grand |

- **Un petit modèle ajusté bat souvent un grand modèle utilisé tel quel. Si les deux sont ajustés, le résultat est partagé.** D'où la comparaison à trois : grand tel quel, moyen ajusté, petit ajusté [I].
- **Les textes courts sont les plus durs.** Imprimé du XVIIIe s., Qwen : 3,93 % de CER sur lignes courtes, 0,54 % sur longues ([Vesalainen et al. 2026](https://arxiv.org/pdf/2602.14524)). Nos noms sont courts : attendre des erreurs bien plus fortes que les scores publiés [I].
- **Les scores sur pages modernes ne prédisent rien ici [I].** PaddleOCR-VL 1.6 obtient 96,34 sur OmniDocBench mais 23,8 sur OCRBench v2 ([fiche OvisOCR3, éditeur](https://huggingface.co/ATH-MaaS/OvisOCR3)).
- **Chandra 2 n'est pas un favori démontré.** Sur des archives uruguayennes, CER médian de 4,38 %, contre 2,01 % pour Qwen 3.6-35B, un généraliste ([étude indépendante](https://arxiv.org/pdf/2607.24077)). Sur les « vieux scans », il est presque égal à LightOnOCR-3-4B : 51,1 contre 52,5 ([éditeur de LightOnOCR](https://huggingface.co/blog/lightonai/lightonocr-3)).
- **Churro-3B a le meilleur score ouvert trouvé sur l'imprimé français ancien** : 89,6 de similarité, contre 80,2 pour Qwen2.5-VL-72B et 93,5 pour Gemini 2.5 Pro ([CHURRO](https://arxiv.org/html/2509.19768v1)).

### Gains attendus de l'ajustement

| Étude | Données réelles | Effet |
|---|---|---|
| Éditions grecques, Qwen3-VL-8B ([source](https://arxiv.org/pdf/2603.02803)) | 300 pages | CER médian 5,2 → 2,1 % ; **1,0 %** avec du synthétique d'abord |
| Mots mandchous isolés ([source](https://arxiv.org/pdf/2609.11495)) | 20 306 mots | Petit CRNN : 95,88 % de mots justes, sans synthétique ; Qwen3-VL-8B : 86,99 %, avec synthétique (recette non réglée pour lui) |
| TrOCR-large, latin du XVIe s. ([Ströbel et al. 2022](https://arxiv.org/pdf/2203.11008)) | 3 603 lignes | 2,55 % de CER |
| Mots de cartes découpés ([Weinman et al. 2019](https://weinman.cs.grinnell.edu/pubs/weinman19deep.pdf)) | 30 cartes | Synthétique imitant les cartes : 13,64 % de CER ; vrais mots : 13,03 % ; synthétique générique : 21,22 % |

- Le synthétique « façon carte » vaut presque le réel. Le projet a déjà la police et des graphies anciennes : piste peu coûteuse [I].
- Rien ne permet de prédire 80 ou 90 % de noms exacts avec 4 060 noms : l'étude la plus proche avait bien plus de mots réels [I].

### Réglages de départ

| Point | Réglage proposé | Appui |
|---|---|---|
| Hauteur d'image, PP-OCRv6 | 96 px, proportions gardées | Passer de 48 à 96 px retire 8,3 à 11,5 points de CER ([Kiessling 2026](https://arxiv.org/pdf/2609.20064)) |
| Version de kraken | 7.3, avec réentraînement | Un défaut ajoutait ~1 à 1,5 point de CER jusqu'à la 7.2 ; les modèles existants ne sont pas corrigés ([notes](https://github.com/mittagessen/kraken/releases/tag/7.3)) |
| Agrandissement, grands modèles | comparer ×3, ×4, ×6, avec marge blanche | [I] |
| Génération | température 0, ~32 jetons au plus, sans raisonnement | [I] |
| Consigne | « transcrire exactement, ne pas moderniser, ? si illisible » | Effet sans doute faible [I] : sur les abréviations, la consigne ne change rien, l'ajustement si ([test](https://huggingface.co/dh-lab-freiburg/qwen3vl-catmus-multi)) |
| Compression, Qwen3.8-27B | GGUF, AWQ ou bitsandbytes ; pas NVFP4 | NVFP4 demande une puce Blackwell ([Unsloth](https://unsloth.ai/docs/models/qwen3.8.md)) |
| LightOnOCR-3 | **consigne vide** | Tout autre texte sort de son usage prévu ([fiche](https://huggingface.co/lightonai/LightOnOCR-3-4B)) |
| LoRA Qwen3.5 | rang 16-32, taux 1e-4 à 2e-4, 3 à 5 passages, arrêt sur la validation | [I], proche de la recette [grecque](https://arxiv.org/pdf/2603.02803) |

### Risque principal : le nom plausible mais faux

- Les grands modèles modernisent sans prévenir : « Antient » devient « Ancient » ([Vesalainen et al. 2026](https://arxiv.org/pdf/2602.14524)).
- Ils remplacent un nom par un autre du même type, même quand l'image est lisible ([étude sur archives](https://arxiv.org/pdf/2607.24077)).
- **Le CER ne suffit donc pas** : compter à part les noms modernisés et les noms inventés [I].
- L'accord entre deux lecteurs différents peut servir d'indice de confiance [I]. Sur le mandchou, le vote donne 98,27 % contre 95,09 à 96,28 % pour les meilleurs modèles seuls ([source](https://arxiv.org/pdf/2609.11495)).

## 3. Trouver et lire sur la feuille : partir des outils entraînés sur cartes

### Ce qu'a montré le concours MapText

Édition 2024 : part de mots trouvés **et** lus exactement (F-score, [rapport](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)).

| Méthode | Cartes Rumsey | Cadastre français |
|---|---|---|
| MapText Strong Pipeline (DeepSolo) | **71,3** | 12,2 |
| MapTest (ajusté sur les deux) | 62,5 | **56,7** |
| TESTR, non ajusté | 32,9 | 2,9 |
| OCR générique (EasyOCR + TrOCR) | 15,5 | non soumis |

- **Un bon score sur un type de carte ne se transfère pas** : le gagnant passe de 71 à 12.
- **L'OCR générique est loin derrière.**
- En 2025, l'ajustement de TESTR sur 200 tuiles (34 518 mots) fait passer son score Rumsey de 74,6 à 89,5 ([rapport 2025](https://hal.science/hal-05288655v1/file/icdar25_maptext_report_full_v20250929.pdf)). La mesure 2025 est moins sévère : ne pas la comparer à celle de 2024.
- Rumsey est plus proche de Cassini que ce cadastre, surtout manuscrit et plein de numéros [I].

### Limites connues pour Cassini

| Difficulté | Constat | Conséquence |
|---|---|---|
| s long (ſ) | Absent des alphabets de MapTextPipeline ([code](https://github.com/maps-as-data/MapTextPipeline/blob/main/src/maptextpipeline/evaluation/text_evaluation_all.py)) et de Self-Sequencer ([article](https://assets-eu.researchsquare.com/files/rs-6330456/v1_covered_cde2491c-83d9-415e-a6fa-03b64fcbfede.pdf)) | Remplacer ſ par s avant d'entraîner et de noter [I] |
| Accents | MapTextPipeline n'a pas ç, ù ni î ; Self-Sequencer n'en a aucun (mêmes sources) | Convertir avant de noter [I] |
| Noms de plusieurs mots | Ces outils repèrent des mots, nos rectangles des noms | Fusionner les mots prédits dans chaque rectangle [I] |
| Lettres très espacées, traits sur le texte | Échecs fréquents ([PALETTE](https://arxiv.org/html/2506.15010)) | À compter à part |
| Lettres de 15 à 25 px | Le petit texte gêne MapTextPipeline ([rapport 2024](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)) | Essayer ×1, ×2, ×3 [I] |

### Un détecteur suivi d'un lecteur est la piste à privilégier

- Sur des cartes arabes **modernes** : Qwen3.5-4B seul, 12,8 ; détecteur YOLO26 puis Qwen, 61,7 ; avec Qwen ajusté, **74,4** ([ArabGeoText](https://arxiv.org/html/2611.03339)).
- Montage à tester : boîtes de MapTextPipeline, lecture par le meilleur lecteur de la partie 2 [I].
- MapReader fournit une même porte d'entrée pour MapTextPipeline et pour le détecteur de Self-Sequencer, avec découpage en tuiles et retrait des doublons ([documentation](https://github.com/maps-as-data/MapReader/blob/main/docs/source/using-mapreader/step-by-step-guide/6-spot-text.rst)).
- Self-Sequencer demande PyTorch 1.9 et CUDA 11.1 ([dépôt](https://github.com/dhlab-epfl/Self-Sequencer)) : passer par MapReader sera sans doute plus simple [I].

## 4. Demander le nom d'un signe : séparer le choix et la lecture

**Aucun banc d'essai trouvé ne pose cette question sur une carte ancienne.** Les indices viennent de cartes modernes.

| Capacité testée | Modèle | Résultat |
|---|---|---|
| Situer un nom dans une grille 3 × 3 ([MapCogBench](https://arxiv.org/html/2612.10468)) | Qwen3-VL-8B | 0,785 |
| Pointer un nom à 10 px près (même source) | Qwen3-VL-8B / 32B | **0,158 / 0,248** |
| Idem après ajustement sur ~600 000 exemples | Qwen3-VL-8B | **0,806** |
| Questions sur cartes en général ([MapQA](https://iclr.cc/virtual/2026/10013241)) | modèles ouverts | moins de 30 %, contre plus de 91 % pour l'humain |

- Le modèle sait à peu près où est un nom, pas à quelques pixels près. C'est justement la difficulté des zones denses [I].
- Le raisonnement étape par étape peut nuire : 73,12 → 51,25 % sur des relations spatiales simples, plans de métro ([MapTab](https://arxiv.org/html/2602.18600v4)). Le désactiver.

**Deux formes de question à comparer [I]**

| Forme | Question | Intérêt |
|---|---|---|
| Libre | « Quel nom désigne le signe entouré ? Ou aucun ? » | Teste lecture et choix d'un coup |
| **Numérotée** | Noms candidats encadrés et numérotés : « Quel numéro désigne le signe entouré ? Ou aucun ? » | Réponse fermée ; sépare l'erreur de choix de l'erreur de lecture |

- Toujours proposer « aucun nom » : 606 des 4 638 signes n'en ont pas.
- Modèles : Qwen3.8-27B tel quel, puis Qwen3.5-9B ajusté sur les liens nom-signe. Les modèles d'OCR (rangs 1, 5 et 6) ne conviennent pas à cette question [I].
- Regarder surtout les signes où la règle géométrique échoue : c'est là que le modèle doit apporter quelque chose [I].

## 5. Utiliser la liste de noms sans tricher : retirer d'abord la feuille 52

### La liste contient les réponses

Comptage du projet sur les deux listes nationales réunies, comparées aux noms de la [feuille 52](https://doi.org/10.25721/65a8-5q97) :

| Mesure | Valeur |
|---|---|
| Noms de la feuille 52 présents dans la liste complète | **94,4 %** |
| Idem, une fois retirés les points situés dans la feuille | **19,2 %** |
| Noms de test (est) couverts par « liste sans feuille 52 + noms d'entraînement » | 25,3 % |
| Noms de test déjà vus à l'entraînement, découpage ouest / est | 17,5 % |
| Noms de test présents dans ce lexique, avec un autre nom à une lettre près | 78,4 % |

- **Une liste fermée est exclue** : honnête, elle plafonnerait à environ 25 % de noms exacts [I].
- **Une préférence douce peut aider.** Sur des mots de cartes découpés ([Weinman et al. 2019](https://weinman.cs.grinnell.edu/pubs/weinman19deep.pdf)) :

| Usage du lexique | CER | Mots faux |
|---|---|---|
| Aucun | 13,03 % | 36,61 % |
| Fermé | 9,19 % | 23,53 % |
| **Mixte** : lexique favorisé, lecture libre permise | **8,28 %** | **21,54 %** |

- Ce gain vient de lexiques de 261 200 mots en médiane, avec les toponymes de la région. Le nôtre, une fois la feuille 52 retirée, ne couvre que 19 à 25 % des noms : ne pas attendre le même gain [I].
- Un modèle de langue **par caractères** aide aussi : CER de 9,72 à 8,23 % sur NorHand. Par mots, il dégrade nettement un des corpus ([Tarride & Kermorvant 2024](https://arxiv.org/pdf/2404.19317)).

### Règles proposées [I]

1. Retirer tous les points de la feuille 52, avec une marge pour les feuilles voisines.
2. **Appliquer ce retrait partout** : lexique, modèle de langue et noms des images synthétiques. Sinon les réponses entrent par l'entraînement.
3. Deux usages permis : modèle de langue par caractères ; mode mixte, avec un poids réglé sur la validation.
4. Publier trois lignes : sans liste ; liste sans la feuille 52 ; liste complète, étiquetée « borne haute, réponses connues ».
5. Noter à part les noms déjà vus et jamais vus.
6. Compter les noms **abîmés** par la liste (justes avant, faux après), pas seulement les noms réparés.
7. Ne pas mettre de noms de communes modernes dans la consigne. Garder la lecture brute et le nom moderne dans deux champs.

## 6. Évaluer : le nom exact d'abord, sur une zone jamais vue

### Découpage

- **Par zone, jamais au hasard [I].** Des découpes voisines partagent des traits et des noms. Weinman et al. montrent l'enjeu : retirer l'atlas testé fait monter le CER de 13,03 à 22,12 % ([source](https://weinman.cs.grinnell.edu/pubs/weinman19deep.pdf)).
- **Découpage retenu : les mêmes blocs 80 / 10 / 10 que pour la détection des signes**, soit 3 264 noms d'entraînement, 377 de validation et 419 de test sur la feuille 52. Toute la chaîne se note ainsi sur les mêmes endroits. (Les comptages « ouest / est » de la partie 5 viennent d'un autre découpage : à refaire sur celui-ci.)
- Choisir modèles et réglages sur la validation. Lancer le test une seule fois.
- Les 500 noms déjà mesurés étaient tirés sur toute la feuille : refaire ces mesures sur la validation avant de comparer.
- **Une seule feuille ne prouve pas que le modèle se généralise.** Il faudrait quelques centaines de noms d'une autre feuille.

### Trois niveaux de comparaison [I]

| Niveau | Règle | Ce qu'il mesure |
|---|---|---|
| Diplomatique | tout compte : ſ, ligatures, accents, casse | fidélité à la gravure |
| **Graphie (principal)** | ſ = s, ß = ss, ﬅ = st, retour à la ligne = espace | lecture, orthographe d'époque gardée |
| Recherche | en plus : sans casse, accents ni ponctuation | utilité pour retrouver un lieu |

- Fixer cette convention **avant** l'entraînement. Ne pas développer les abréviations.
- Publier scores normalisés et non normalisés, comme le demandent [Greif et al. 2025](https://arxiv.org/pdf/2504.00414).

### Mesures par tâche

| Tâche | Mesure principale | Mesures secondaires |
|---|---|---|
| a. Nom découpé | % de noms exacts | à une lettre près ; CER médian **et** moyen ; noms modernisés ; noms inventés |
| b. Repérage | F-score : boîte trouvée (recouvrement > 0,5) et texte exact, comme MapText 2024 | détection seule ; lecture seule sur les noms trouvés |
| c. Nom d'un signe | % de signes avec le bon nom, ou « aucun » à raison | choix seul ; lecture seule ; signes où la règle géométrique échoue |

- **« Une lettre près » veut dire « lisible, à corriger », pas « juste »** : beaucoup de noms ont un voisin à une lettre.
- Le seuil actuel de 20 % revient à une lettre fausse au plus pour un nom de 9 caractères, longueur médiane.
- Un CER moyen très supérieur au CER médian signale des sorties catastrophiques (boucles, texte inventé) [I].
- Avec 419 noms, un taux de 80 % est connu à ± 3,8 points. **Un écart de 2 ou 3 points ne prouve rien.**
- Pour la tâche c, recalculer la règle géométrique sur les mêmes signes que le modèle.

### Qualité de la vérité terrain

- Corriger ou écarter les rectangles mal placés, **surtout à l'entraînement** : sinon le modèle apprend à écrire un texte absent de l'image [I].
- Pour le test, publier deux scores : tous les noms ; seulement les rectangles vérifiés [I].
- Noter à part les 166 noms « incertains » et les 34 non visibles.
- Relire deux fois ~100 noms pour connaître l'accord humain, seul plafond réaliste [I].

## 7. Plan de test : huit étapes, avec une décision à chacune

L'ordre et les critères sont des propositions [I].

| Étape | Action | Modèles | Décision |
|---|---|---|---|
| 0. Préparer | Vérifier les rectangles, fixer la convention, découper par zone, retirer la feuille 52 de la liste | aucun | Rien ne démarre avant |
| 1. Zéro-shot | Même validation (377 noms), agrandissements ×3, ×4, ×6 | Qwen3.5-9B, Qwen3.8-27B, LightOnOCR-3, Chandra 2, Churro ; PaddleOCR-VL et OvisOCR en 16 bits | Garder les deux meilleurs |
| 2. Petit modèle | Ajuster à 96 px | PP-OCRv6 medium ; CATMuS-Print si échec | Bat-il le meilleur zéro-shot ? |
| 3. Modèle moyen | Répéter sur Qwen3.5-4B (10 Go), puis LoRA sur le 9B ; mesurer d'abord 100 pas | Qwen3.5 | Bat-il le petit modèle au-delà de la marge d'erreur ? |
| 4. Synthétique | Noms rendus sur des fonds de carte sans texte, puis données réelles | les deux modèles ajustés | Garder si la validation progresse |
| 5. Repérage | Tel quel, puis avec le lecteur gagnant, puis ajusté sur les blocs d'entraînement | MapTextPipeline, puis Self-Sequencer | Ajuster seulement si la détection est insuffisante |
| 6. Nom d'un signe | Question libre et question numérotée | Qwen3.8-27B, puis Qwen3.5-9B ajusté | Garder s'il corrige la règle géométrique |
| 7. Liste et test final | Trois lignes de la partie 5, puis test unique sur les blocs de test | la chaîne retenue | Résultat publié |

**Version minimale si le temps manque** : étapes 0, 1, 2 et 3, puis MapTextPipeline tel quel. Elle répond déjà à la question principale : petit modèle ajusté ou grand modèle ?

## 8. Ce qu'on ne sait pas

**Lacunes de la littérature** (recherches en français et en anglais, non exhaustives)

- Aucune mesure trouvée sur l'italique gravée, le s long ou les ligatures **sur une carte**.
- Aucune lecture automatique publiée des noms de Cassini. Les noms existants que nous avons trouvés ont été saisis à la main ([séminaire EHESS 2021](https://hackmd.io/@HueyNemud/BkVW0HoJd), [Perret et al. 2015](https://arxiv.org/pdf/1509.09055)).
- Aucune comparaison trouvée entre petits et grands modèles ajustés sur quelques milliers de noms courts.
- Aucune évaluation trouvée d'une liste de toponymes sur des cartes françaises.
- Ces manques sont autant de contributions possibles du mini-mémoire. Formule prudente : « nous n'avons pas trouvé de… ».

**Points techniques non vérifiés**

- Mémoire nécessaire pour ajuster MapTextPipeline : non publiée.
- Durée d'un ajustement sur notre carte graphique : à mesurer.
- Pas d'évaluation indépendante trouvée pour LightOnOCR-3, Qwen3.8-27B, OvisOCR3 et PaddleOCR-VL 1.8 sur l'historique. Leurs scores viennent des éditeurs.
- Recette d'ajustement propre à Chandra 2 ou à LightOnOCR-3 : non trouvée.
- Les liens des poids de MapTextPipeline et de Self-Sequencer répondent, mais rien n'a été installé. L'équipe de Self-Sequencer dit ne pas avoir retesté l'installation pour cette version ([Zenodo](https://zenodo.org/records/25196513)).
- Origine exacte de la liste nationale de noms : non documentée en ligne.
