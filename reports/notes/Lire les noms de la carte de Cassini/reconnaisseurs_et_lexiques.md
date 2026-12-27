# Reconnaisseurs de lignes entraînables et usage d'une liste de toponymes pour lire les noms gravés de Cassini

> État au 27 décembre 2026. Aucun modèle n'a été téléchargé ni lancé.
> CER = taux d'erreur par caractère ; WER = taux d'erreur par mot.
> « Comptage local » = simple comptage de chaînes de caractères, en lecture seule, sur les fichiers du projet (méthode décrite à la question 3).
> Les articles cités ont été ouverts (PDF), sauf mention « extrait de recherche seulement ».

## 1. Quels reconnaisseurs entraînables, avec quels poids, quelle licence, quels besoins en données ?

### Takeaway
Le meilleur point de départ ouvert est la famille **PP-OCRv6 réentraînée pour l'historique par B. Kiessling (kraken ≥ 7.1, août 2026)**, à comparer à **CATMuS-Print (kraken)** et à **TrOCR-large-printed**. Des gains nets sont publiés avec 1 600 à 3 600 lignes d'entraînement, donc 3 000 noms sont un volume crédible. Mais ces études portent sur des lignes entières, pas sur des noms courts, et aucune ne porte sur l'italique gravée d'une carte.

### Cited Findings

**Tableau des moteurs**

| Moteur | Code, licence | Poids utiles, licence | Données d'entraînement | Résultats sur l'imprimé ancien ou l'historique |
|---|---|---|---|---|
| kraken (CRNN) | [GitHub](https://github.com/mittagessen/kraken), Apache-2.0 ; version 7.3 du 4 déc. 2026 | [CATMuS-Print Large](https://zenodo.org/records/10592716), CC BY 4.0, 23 Mo | plusieurs projets, plusieurs langues, du XVIe au XXIe s. | exactitude 98,56 % inscrite dans les [métadonnées du modèle](https://zenodo.org/records/10592716) ; pas de CER par siècle |
| kraken + PP-OCRv6 | idem | [tiny](https://zenodo.org/records/21788403) / [small](https://zenodo.org/records/21788405) / [medium](https://zenodo.org/records/21788410), Apache-2.0 (0,69 / 3,24 / 15,92 M de paramètres) | ~6,2 M de lignes réelles + ~1 M synthétiques, manuscrit et imprimé ([Kiessling 2026](https://arxiv.org/pdf/2609.20064)) | medium : français 7,56 % CER, moyen français 3,41 %, latin 6,45 % ([notes de version 7.1](https://github.com/mittagessen/kraken/releases/tag/7.1)), manuscrit et imprimé mêlés |
| PaddleOCR (PP-OCRv5, v6) | [GitHub](https://github.com/PaddlePaddle/PaddleOCR), Apache-2.0 | [PP-OCRv6_medium_rec](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec), [latin_PP-OCRv5_mobile_rec](https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec), Apache-2.0 | données généralistes, dont 46 langues à alphabet latin | banc interne « latin » : 88,0 % (v6 medium) contre 81,4 % (v5 latin mobile) ([rapport PP-OCRv6](https://arxiv.org/pdf/2606.13108)) ; rien sur l'imprimé ancien français |
| TrOCR | [microsoft/unilm](https://github.com/microsoft/unilm), MIT | [trocr-large-printed](https://huggingface.co/microsoft/trocr-large-printed) (la fiche ne déclare pas de licence) ; [version française manuscrite](https://huggingface.co/agomberto/trocr-large-handwritten-fr), MIT | 687 M de lignes imprimées et ~18 M manuscrites synthétiques, en anglais ([Ströbel et al. 2022](https://arxiv.org/pdf/2203.11008)) | 1,05 % CER sur l'imprimé anglais du XVIIIe s. après ajustement sur 195 000 lignes ([Vesalainen et al. 2026](https://arxiv.org/pdf/2602.14524)) |
| Calamari | [GitHub](https://github.com/Calamari-OCR/calamari), GPL-3.0 | [modèles expérimentaux](https://github.com/Calamari-OCR/calamari_models_experimental) | >21 000 pages, dont des romans français de 1750-1800 (MiMoText) | 1,73 % CER sur 29 livres jamais vus ; 1,47 % après ajustement ([Reul et al. 2021](https://arxiv.org/pdf/2106.07881)) |
| PyLaia | [GitHub](https://github.com/jpuigcerver/PyLaia), MIT | [modèles Teklia](https://huggingface.co/Teklia/pylaia-himanis), MIT pour Himanis | surtout du manuscrit | seul moteur de la liste dont la doc décrit un décodage avec modèle de langue et lexique ([doc Teklia](https://doc.teklia.com/pylaia/usage/language_models/)) |
| PARSeq | [GitHub](https://github.com/baudm/parseq), Apache-2.0, dernier envoi mai 2024 | dans le dépôt | texte de scène | aucun résultat trouvé sur l'imprimé ancien |
| docTR | [GitHub](https://github.com/mindee/doctr), Apache-2.0 | dans la bibliothèque | documents modernes | aucun résultat trouvé sur l'imprimé ancien |
| PERO-OCR | [GitHub](https://github.com/DCGM/pero-ocr), BSD-3 | modèle des auteurs (2020) | non relevé | annuaires de Paris du XIXe s., sans ajustement : PERO 3,78 %, Tesseract 6,56 %, kraken 15,72 % ([Abadie et al. 2022](https://lre.epita.fr/dload/papers/abadie.22.das.pdf)) |

**Combien de données, quels gains**
- PP-OCRv6 pré-entraîné puis ajusté sur 25 % seulement de CATMuS (~35 000 lignes) fait mieux que le même modèle entraîné de zéro sur 100 % du corpus, sur les sept jeux de test — [Kiessling 2026](https://arxiv.org/pdf/2609.20064)
- Très peu de données (20 à 240 lignes d'un même manuscrit) : le CRNN de kraken progresse dès 20 lignes ; PP-OCRv6 régresse à 20 lignes, puis passe sous le CER du CRNN sur les quatre manuscrits à partir de 40 lignes — [Kiessling 2026](https://arxiv.org/pdf/2609.20064)
- Réglage décisif : doubler la hauteur de ligne de 48 à 96 pixels fait perdre 8,3 à 11,5 points de CER. Il faut aussi garder les proportions de l'image et abandonner le filtrage par confiance — [Kiessling 2026](https://arxiv.org/pdf/2609.20064)
- Piège logiciel : jusqu'à la 7.2, un défaut de bourrage des lots ajoutait ~1,0 à 1,5 point de CER à PP-OCR dans kraken. La 7.3 corrige le code mais pas les modèles existants ; selon l'auteur, 1 à 2 époques de réentraînement sur les données d'origine devraient « très probablement » les adapter ; l'effet d'un ajustement sur d'autres données n'est pas précisé — [notes de version 7.3](https://github.com/mittagessen/kraken/releases/tag/7.3)
- TrOCR-large ajusté sur 3 603 lignes latines du XVIe s. (une seule main) : 2,55 % CER contre 2,74 % pour HTR+ (validation), alors qu'il n'avait jamais vu de latin. L'ajustement s'arrête vers 15 époques ; la version *large* bat toujours la *base* — [Ströbel et al. 2022](https://arxiv.org/pdf/2203.11008)
- TrOCR ajusté sur 1 666 lignes (manuscrit italien du XIIIe s.) : ~8 % CER. Geler jusqu'à 3 couches de l'encodeur ou 6 du décodeur ne dégrade pas nettement ; au-delà, si. kraken-CATMuS y reste une référence solide — [Sharma et al. 2026](https://arxiv.org/pdf/2606.24302)
- Calamari : partir d'un modèle général plutôt que de zéro divise l'erreur par deux environ (1,50 % contre 2,98 %), sans GPU et en quelques heures — [Reul et al. 2021](https://arxiv.org/pdf/2106.07881)
- Texte de carte, mots découpés, 30 cartes nord-américaines : entraîner sur de vrais mots de carte donne 13,03 % CER ; sur du synthétique imitant les cartes 13,64 % ; sur du synthétique de scène (MJSynth) 21,22 %. Synthétique puis réel : 7,07 % (mode de décodage non précisé dans la phrase citée, sans doute avec lexique) — [Weinman et al. 2019](https://weinman.cs.grinnell.edu/pubs/weinman19deep.pdf)

**Conventions de transcription des poids de départ**
- CATMuS-Print garde le s long, l'usage ancien de u/v et i/j et les abréviations non résolues, mais ne transcrit pas les ligatures. Il encode les accents en caractères séparés (NFKD) — [Zenodo](https://zenodo.org/records/10592716)

### Inferences
- Ordre d'essai proposé : (1) PP-OCRv6 medium de Kiessling, kraken 7.3, 96 px ; (2) CATMuS-Print ajusté, comme référence simple ; (3) TrOCR-large-printed ajusté. Les trois tiennent largement dans 32 Go : TrOCR a occupé 19 à 28 Go à l'entraînement chez [Agbeti-Messan et al. 2026](https://arxiv.org/pdf/2604.00725), réductible en baissant la taille de lot.
- Le synthétique est une piste forte ici : le projet possède la police EB Garamond, les tailles et les positions de Didomena, et Weinman 2019 montre que du synthétique « façon carte » vaut presque du réel.
- La vérité terrain Didomena note `ß` pour ſs et `ﬅ` pour ſt, là où CATMuS défait les ligatures. Il faut fixer une seule convention avant l'entraînement, sinon le modèle apprend deux systèmes.
- Comptage local : 282 noms sur 4 060 portent un s long ou une ligature, 77 un accent, 45 un retour à la ligne. Ces cas sont trop rares pour être bien appris sans suréchantillonnage ou synthétique.

### Gaps
- Aucune étude trouvée sur l'italique gravée du XVIIIe siècle, ni en français ni ailleurs.
- Aucun CER publié de CATMuS-Print sur le français du XVIIIe siècle. L'article OCR17 (Gabay, Clérice, Reul, [HAL](https://hal.science/hal-02577236/)) n'a pas pu être ouvert (page anti-robots) ; seul son résumé a été lu.
- Aucun résultat trouvé pour PARSeq ni docTR sur l'imprimé ancien.
- La composition exacte (part d'imprimé, part du XVIIIe s.) des tests « français » de PP-OCRv6 n'est pas donnée.

## 2. Petit modèle ajusté ou grand modèle vision-langage : que disent les comparaisons ?

### Takeaway
Un petit modèle ajusté au domaine bat **souvent, mais pas toujours**, un grand modèle généraliste utilisé tel quel. Face à un grand modèle **lui aussi ajusté**, le résultat est partagé. Pour Cassini, le petit modèle est un bon pari contre le zéro-shot, mais seul un test sur la feuille peut trancher.

### Cited Findings

| Étude | Matériau | Petit modèle | Grand modèle | Gagnant |
|---|---|---|---|---|
| [Agbeti-Messan et al. 2026](https://arxiv.org/pdf/2604.00725) | lignes de journaux luxembourgeois, romain | VAN et DAN entraînés ~1,8 % ; TrOCR ajusté 3,62 % | Gemini 2.0 Flash, tel quel, 7,23 % | petit |
| idem, Fraktur | lignes | VAN et DAN ~3,0 % ; TrOCR ajusté 4,71 % | Gemini 10,50 % | petit |
| idem, paragraphes très dégradés | paragraphes | DAN 5,24 % | Gemini 6,06 % | presque égal |
| [Kiessling 2026](https://arxiv.org/pdf/2609.20064) | manuscrits médiévaux, français | PP-OCRv6 medium ajusté 3,36 % | Medusa (Qwen3.5-9B ajusté) 3,74 % | petit |
| idem, latin / espagnol | idem | 8,70 / 7,99 % | 13,07 / 11,19 % | petit |
| idem, occitan / tchèque | idem | 6,62 / 18,05 % | 5,70 / 15,73 % | grand |
| [Vesalainen et al. 2026](https://arxiv.org/pdf/2602.14524) | imprimé anglais du XVIIIe s., mêmes 195 000 lignes pour les deux | TrOCR-large ajusté 1,05 % | Qwen2.5-VL-7B ajusté 0,60 % | grand |
| [Karamolegkou et al. 2026](https://arxiv.org/pdf/2605.27750) | éditions de grec ancien | kraken du domaine 4,1 % (médiane) | LightOnOCR-1B 4,1 % | égal |
| [Greif et al. 2025](https://arxiv.org/pdf/2504.00414) | annuaires allemands, 1754-1870 | Transkribus **non ajusté** 3,67 % | Gemini 2.0 Flash 1,27 % | grand |
| [Levchenko 2025](https://arxiv.org/pdf/2510.06743) | livres russes du XVIIIe s. | TrOCR ajusté 1,83 % (autre découpage, borne haute selon l'autrice) ; PyLaia non ajusté 26,93 % | Gemini 2.5 Pro 3,36 % en pleine page | petit si ajusté |

- Réserve de l'auteur sur Medusa : les scores publiés par ses concepteurs (8,03 %, 5,24 %, 10,8 % sur les tâches 1 à 3) n'ont pas pu être reproduits avec la chaîne diffusée — [Kiessling 2026](https://arxiv.org/pdf/2609.20064)
- **Les textes courts sont les plus durs pour tous.** Sur les lignes courtes : Qwen 3,93 % ± 1,56, TrOCR 5,79 % ± 1,34 ; sur les longues : 0,54 % et 0,98 % — [Vesalainen et al. 2026](https://arxiv.org/pdf/2602.14524)
- Ligne isolée au lieu de la page entière : effet **très variable** d'un grand modèle à l'autre. Se dégradent : Gemini 2.5 Pro (3,36 → 9,35 %), Gemini 2.5 Flash (4,94 → 18,79 %), Qwen-2.5-VL (5,81 → 7,70 %). S'améliorent : Claude 3.7 (7,32 → 5,63 %), Claude 3.5 (6,79 → 5,73 %) — [Levchenko 2025, tableau 2](https://arxiv.org/pdf/2510.06743)
- Les grands modèles **modernisent en silence** : « Antient » devient « Ancient », « imploy » devient « employ », et même un nom propre est remplacé (« Artay » devient « free »). TrOCR reste plus proche des formes visibles, même quand le résultat n'existe pas — [Vesalainen et al. 2026](https://arxiv.org/pdf/2602.14524)
- L'excès inverse existe : ajout de lettres archaïques absentes de la page — [Levchenko 2025](https://arxiv.org/pdf/2510.06743)
- Quand on perturbe les caractères affichés, tous les modèles vision-langage testés s'éloignent plus du texte visible que les OCR classiques ; seuls eux produisent des répétitions en boucle — [Karamolegkou et al. 2026](https://arxiv.org/pdf/2605.27750)
- Modèle vision-langage historique ouvert : CHURRO-3B, affiné sur ~100 000 pages de 155 corpus, dépasse Gemini 2.5 Pro sur l'imprimé (82,3 contre 80,9 de similarité) — [article](https://arxiv.org/pdf/2509.19768). Licence « qwen-research », donc restreinte — [fiche](https://huggingface.co/stanford-oval/churro-3B)
- Texte de carte : au concours MapText 2025, sur le cadastre français du Val-de-Marne, la référence TESTR **ajustée** obtient 83,1 (moyenne harmonique) et 88,9 % d'exactitude par caractère ; une autre soumission plafonne à 16,6 — [tableaux officiels](https://github.com/icdar-maptext/analysis). En 2024, TESTR **non ajusté** y obtenait 2,9 de F-score — [Li et al. 2024](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf). Les deux éditions n'utilisent pas la même mesure ; l'écart est un ordre de grandeur, pas une comparaison stricte.

### Inferences
- **Réponse à l'objectif : probable contre un grand modèle utilisé tel quel (confiance moyenne), incertain contre un grand modèle ajusté sur les mêmes 3 000 noms.** Arguments pour le petit modèle : style unique, police stable, graphies que la langue ne permet pas de deviner. Arguments contre : 3 000 noms de 9 caractères font ~27 000 caractères, bien moins que les 3 600 lignes de Ströbel ; et les textes courts pénalisent davantage TrOCR que Qwen.
- Un nom propre isolé donne peu de contexte linguistique, ce qui réduit l'avantage des grands modèles et augmente leur risque d'invention.
- Comparaison à trois colonnes conseillée, sur le même test : grand modèle tel quel ; grand modèle ouvert ajusté (LoRA) ; petit modèle ajusté. Sans la deuxième colonne, on ne saura pas si le gain vient de la taille ou de l'ajustement.

### Gaps
- Aucun banc d'essai trouvé qui fasse lire des toponymes de cartes anciennes à des modèles vision-langage.
- Aucune comparaison trouvée entre petits et grands modèles ajustés avec seulement quelques milliers de mots courts. C'est une contribution possible du mini-mémoire.
- L'article « Assessing advanced handwritten text recognition engines for digitizing historical documents » (2025, [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12202554/)) n'a pas pu être ouvert (page anti-robots) : ne pas le citer pour des chiffres.

## 3. Comment utiliser une liste de noms sans tricher ?

### Takeaway
**La liste nationale contient déjà les réponses de la feuille 52** : elle couvre 94,4 % des 4 060 noms, mais seulement 19,2 % une fois retirés les points situés dans la feuille. Employée telle quelle, elle fausserait complètement le test. Employée honnêtement, elle sert de **préférence douce**, jamais de liste fermée.

### Cited Findings

**Comptage local (27 déc. 2026)**
Méthode : `data/verites_terrain/vt1234/f52.json` comparé à `france_cassini_toponyms.geojson` (29 620 points) et à la couche `villes_bourg_villages_abbayes` de `cassini.gpkg` (41 702 noms). Emprise de la F52 = rectangle des points Didomena + 200 m. « Exact » = après conversion de ſ, ß, ﬅ et `$` ; « normalisé » = en plus sans casse, accents ni ponctuation. Sources : [Didomena F52](https://doi.org/10.25721/65a8-5q97) et les fichiers du stage.

| Mesure | Valeur |
|---|---|
| Points de la liste 1 situés dans la F52 | 4 337 sur 29 620 |
| Points de la liste 2 situés dans la F52 | 273 sur 41 702 |
| Noms de la F52 présents dans les deux listes réunies | 94,4 % exact, 95,1 % normalisé |
| Idem, **sans les points de la F52** | **19,2 % exact, 20,0 % normalisé** |
| Noms de test déjà vus à l'entraînement (3 000 / 1 060 au hasard) | 21,3 % |
| Idem, découpage ouest / est | 17,5 % |
| Noms de test (est) couverts par « liste sans F52 + noms d'entraînement » | 25,3 % |
| Noms de test absents de ce lexique, mais à une lettre d'un nom qui y figure | 33,3 % |
| Noms de test présents, avec un autre nom du lexique à une lettre | 78,4 % |

**Gains publiés**
- Mots de cartes découpés, meilleure comparaison trouvée (Weinman et al. 2019, tableau IV, entraînement sur vraies cartes) — [PDF](https://weinman.cs.grinnell.edu/pubs/weinman19deep.pdf) :

| Mode de décodage | CER | WER |
|---|---|---|
| Libre, sans lexique | 13,03 % | 36,61 % |
| Fermé : seuls les mots du lexique sont possibles | 9,19 % | 23,53 % |
| **Mixte** : lexique favorisé, lecture libre permise | **8,28 %** | **21,54 %** |

- Le mode mixte compare la meilleure lecture libre à la meilleure lecture du lexique, avec un poids fixe (0,999) en faveur du lexique. Lexique médian : 261 200 mots, dont 34 400 toponymes de la région de chaque carte — [Weinman et al. 2019](https://weinman.cs.grinnell.edu/pubs/weinman19deep.pdf)
- Ces auteurs avertissent que, sur une carte, la lecture libre peut être trop éloignée du bon mot (encre parasite, symboles) pour chercher ensuite le mot le plus proche : ils contraignent donc le décodage plutôt que de corriger après — [même source](https://weinman.cs.grinnell.edu/pubs/weinman19deep.pdf)
- Reclassement par la géographie (la position de chaque nom doit s'accorder avec celle du répertoire) : −36 % d'erreurs par mot par rapport à l'OCR seul, sur 30 cartes de 1866-1927 — [Weinman 2017](https://weinman.cs.grinnell.edu/pubs/weinman17geographic.pdf)
- Version antérieure : −9 % d'erreurs par mot sur l'ensemble, −19 % sur les seuls mots présents dans le répertoire **et** parmi les hypothèses de l'OCR. 77 % des mots étaient dans le répertoire ; près d'un tiers ne pouvait pas être amélioré — [Weinman 2013](https://weinman.cs.grinnell.edu/pubs/weinman13toponym.pdf)
- Modèle de langue **par caractères** avec PyLaia : CER 9,72 → 8,23 % (NorHand), 4,57 → 3,79 % (RIMES), 8,44 → 7,50 % (IAM). Un modèle **par mots** dégrade nettement IAM (12,02 %) — [Tarride & Kermorvant 2024](https://arxiv.org/pdf/2404.19317)

**Risques documentés**
- Correction après coup par grand modèle, sans image : elle **dégrade** systématiquement les textes russes du XVIIIe s. ; avec l'image, le modèle relit au lieu de corriger, sans gain — [Levchenko 2025](https://arxiv.org/pdf/2510.06743). Résultat inverse sur des annuaires allemands : passage à 0,84 % CER avec image et OCR fournis ensemble — [Greif et al. 2025](https://arxiv.org/pdf/2504.00414)
- La surcorrection des textes déjà bien lus est un problème récurrent du concours HIPE-OCRepair 2026 (français compris) — [Ehrmann et al. 2026](https://arxiv.org/pdf/2607.08143)

**Comment les auteurs évaluent équitablement**
- Découpage par carte (validation croisée en dix blocs) et par atlas entier : retirer l'atlas testé fait monter le CER libre de 13,03 à 22,12 % — [Weinman et al. 2019](https://weinman.cs.grinnell.edu/pubs/weinman19deep.pdf)
- Séparation au niveau du livre pour éviter les fuites « typographiques ou lexicales » — [Vesalainen et al. 2026](https://arxiv.org/pdf/2602.14524)
- Contre-exemple à ne pas imiter sans le dire : la colonne « Full » du texte de scène utilise comme lexique **tous les mots du jeu de test**. TESTR y passe de 68,05 à 77,94 sur les cartes de Grinnell-UMass — [Lin & Chiang 2024](https://arxiv.org/pdf/2506.15010)

### Inferences
- **Un lexique fermé est à exclure** : avec une liste honnête, il plafonnerait à ~25 % de noms exacts, et forcerait un tiers des noms inconnus vers un voisin à une lettre.
- Deux usages honnêtes de la liste : (a) modèle de langue par caractères appris sur les noms **hors F52**, qui transmet les habitudes graphiques (« le Mas », « Chez », « -ac ») sans imposer de nom ; (b) mode mixte à la Weinman, avec le poids réglé sur la validation.
- Protocole proposé :
  1. retirer de la liste tous les points dans l'emprise de la F52, avec une marge pour les feuilles voisines ;
  2. découper train / validation / test **par zone**, pas au hasard ;
  3. publier trois lignes : sans liste ; liste sans F52 ; liste complète, étiquetée « borne haute, réponses connues » ;
  4. noter à part les noms déjà vus et les noms jamais vus ;
  5. compter les noms **abîmés** par la liste (justes avant, faux après), pas seulement les noms réparés.
- La borne haute a un vrai sens pratique : sur d'autres feuilles, si la liste des chefs-lieux y est complète, elle peut servir légitimement. Mais elle ne dit rien des hameaux, qui n'y sont pas.
- Le reclassement géographique de Weinman suppose un répertoire indépendant de la carte. La géolocalisation du projet le rend possible avec la BD TOPO ou GeoNames ; le risque est alors de moderniser la graphie : il faut garder la lecture brute et le nom moderne dans deux champs.

### Gaps
- Aucune évaluation trouvée d'un lexique de toponymes sur des cartes françaises.
- Aucun article trouvé qui mesure le taux de « mauvais nom imposé » par un répertoire.
- L'origine de la liste nationale (`france_cassini_toponyms`) n'est documentée nulle part en ligne ; à demander à B. Duménieu.

## 4. Qu'a-t-on déjà fait pour extraire les noms de Cassini et d'autres cartes françaises ?

### Takeaway
Pour Cassini, tous les noms existants ont été **saisis à la main**. Aucune lecture automatique publiée, donc aucun score, n'a été trouvée. Le seul repère chiffré français est le cadastre napoléonien du concours MapText.

### Cited Findings

| Projet | Ce qui concerne les noms | Mode | Score de lecture |
|---|---|---|---|
| Site « Des villages de Cassini aux communes d'aujourd'hui » (EHESS, BnF, CNRS, INED) | base de ~40 000 communes et 80 000 toponymes administratifs ([séminaire EHESS 2021](https://hackmd.io/@HueyNemud/BkVW0HoJd)) | dictionnaires historiques saisis | sans objet |
| Chefs-lieux et clochers de Cassini, France entière (C. Motte, M.-C. Vouloir) | nom gravé, type de symbole et typographie relevés sur toutes les planches | placement assisté depuis la BD TOPO, puis « **saisie manuelle du toponyme** » ([séminaire EHESS 2021](https://hackmd.io/@HueyNemud/BkVW0HoJd)) | non publié |
| Feuille 52 (GeoHistoricalData) | plus de 6 800 objets extraits, dont nos 4 060 noms | numérisation dans un SIG ([Duménieu et al. 2019](https://ica-abs.copernicus.org/articles/1/68/2019/)) | non publié |
| Routes et villes de Cassini | attribut « nom » des villes et des routes | saisie collaborative à distance ([Perret et al. 2015](https://arxiv.org/pdf/1509.09055)) | sans objet |
| GéoPeuple (ANR ; COGIT-IGN, LaDéHiS, LIP6, IFSTTAR) | spécification de saisie avec un champ « toponyme » par objet ([rapport L2.1-2](https://geopeuple.ign.fr/doc/rapports/L2.1-2_Contenu_de_la_carte_de_Cassini_et_sa_modelisation_en_vue_de_sa_vectorisation.pdf)) | noms à la main ; **symboles** détectés automatiquement ([rapport L3.1](https://geopeuple.ign.fr/doc/rapports/L3.1-VectorisationAutomatiqueSymboles.pdf)) | aucun pour le texte |
| SoDUCo (Paris) | annuaires imprimés du XIXe s., pas des cartes | OCR + repérage d'entités ([Abadie et al. 2022](https://lre.epita.fr/dload/papers/abadie.22.das.pdf)) | PERO 3,78 % CER |
| Cadastre napoléonien du Val-de-Marne (IGN, EPITA, EHESS) | mots annotés, largement manuscrits | concours MapText 2024 et 2025 | 2024 : 56,7 de F-score (mots parfaitement lus), 85,3 % d'exactitude par caractère au niveau des groupes ([Li et al. 2024](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)) ; 2025 : 88,9 % par caractère ([tableaux](https://github.com/icdar-maptext/analysis)) |

- Le rapport GéoPeuple rappelle que Cassini est la « première grande enquête toponymique au plan national » et que les noms viennent des usages locaux, recueillis auprès des curés et des seigneurs. Il décrit aussi des abréviations d'abbayes propres à la carte (RHOC, RDF, ROSB) — [L2.1-2](https://geopeuple.ign.fr/doc/rapports/L2.1-2_Contenu_de_la_carte_de_Cassini_et_sa_modelisation_en_vue_de_sa_vectorisation.pdf)
- L'index du site EHESS ne contient pas les hameaux ni les lieux-dits, et les noms écrits sur les feuilles n'y figurent pas en tant que tels — [présentation](http://www.archives.developpement-durable.gouv.fr/des-villages-de-cassini-aux-communes-d-aujoud-hui-a35080.html) (extrait de recherche seulement)
- L'IGN (LASTIG) et l'EHESS (CRH) ont proposé un stage visant à coupler YOLO et un modèle d'OCR pour extraire les lieux nommés de Cassini, avec évaluation d'OCR existants — [annonce IGN](https://www.ign.fr/nous-rejoindre/offres-emploi/stage-couplage-de-modeles-docr-detection-dobjets-pour-lextraction-de-lieux-nommes-1176) (extrait de recherche seulement : la page renvoie une erreur 404 au 27 déc. 2026, date inconnue)
- À l'étranger, sujet voisin : noms des feuilles saxonnes de 1780-1825, texte synthétique et MMOCR / Transkribus. Conclusion : les OCR ouverts échouent encore sur ces écritures particulières — [Tang 2022, affiche de master](https://cartographymaster.eu/wp-content/theses/2022_Tang_G_Poster.pdf) (sans score chiffré)

### Inferences
- Le mini-mémoire serait, sauf travail non publié, la première mesure chiffrée de lecture des noms de Cassini. À formuler prudemment : « nous n'avons pas trouvé de… ».
- Le stage IGN / EHESS a peut-être produit des résultats internes : question directe à poser à B. Duménieu.

### Gaps
- Carte d'état-major : aucun travail d'extraction automatique des noms trouvé.
- Le projet SoDUCo sur les plans de Paris : aucun score de lecture de noms sur carte trouvé (recherche non approfondie).
- Seuls deux rapports GéoPeuple ont été lus ; le résultat « aucun OCR de texte » vaut pour ces deux-là.
- L'article *Scientific Data* de Perret et al. n'a pas répondu (erreur 503) ; c'est sa version arXiv qui a été lue.

## 5. Quelles mesures et quels seuils ?

### Takeaway
Publier ensemble le **CER**, le **taux de noms exacts** et une version **normalisée** des deux. Aucun seuil universel de ressemblance entre toponymes n'a été trouvé : les auteurs le règlent sur leurs données.

### Cited Findings
- CER et WER sont calculés par distance de Levenshtein ; la normalisation doit être identique pour la référence et la prédiction — [Vesalainen et al. 2026](https://arxiv.org/pdf/2602.14524)
- Kiessling calcule CER et WER après normalisation NFD, ce qui compte un accent manquant comme une erreur d'un caractère — [Kiessling 2026](https://arxiv.org/pdf/2609.20064)
- Certains auteurs réduisent artificiellement leurs erreurs en n'évaluant que a-z, A-Z et 0-9 ; il faut publier les scores normalisés **et** non normalisés — [Greif et al. 2025](https://arxiv.org/pdf/2504.00414)
- Levchenko ajoute un CER sans casse, un taux de conservation des lettres anciennes (HCPR) et un taux d'insertions archaïques (AIR), ainsi que le taux de lignes exactes — [Levchenko 2025](https://arxiv.org/pdf/2510.06743)
- MapText : transcription **exacte** pour la tâche « mot » ; pour la tâche « nom complet », qualité par caractère, définie comme 1 moins la distance d'édition normalisée, parce que l'exactitude stricte est jugée trop sévère — [Li et al. 2024](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- Weinman évalue en respectant la casse — [Weinman et al. 2019](https://weinman.cs.grinnell.edu/pubs/weinman19deep.pdf)
- Rapprochement de toponymes : DeezyMatch traite la question comme un oui / non mesuré par le F-score, et la référence (Levenshtein-Damerau normalisé) voit son seuil **optimisé sur les données d'entraînement et de validation**. Le 0,25 cité dans l'article sert à fabriquer des paires difficiles, ce n'est pas un seuil de décision — [Coll Ardanuy et al. 2020](https://arxiv.org/pdf/2009.08114)

### Inferences
- Sur un nom de 9 caractères (médiane de la F52), une seule faute fait déjà 11 % de CER sur ce nom. Tolérance simple à expliquer : exact ; à une lettre près ; faux.
- Une tolérance d'une lettre n'est pas anodine : 78 % des noms de test présents dans le lexique y ont un autre voisin à une lettre. À présenter comme « lisible, à corriger », pas comme « juste ».
- Trois niveaux de comparaison proposés :

| Niveau | Règle | Ce qu'il mesure |
|---|---|---|
| Diplomatique | tout compte : ſ, ligatures, accents, casse | fidélité à la gravure |
| **Graphie (principal)** | ſ = s, ß = ss, ﬅ = st, retour à la ligne = espace | lecture du nom, orthographe d'époque gardée |
| Recherche | en plus : sans casse, accents ni ponctuation | utilité pour retrouver un lieu |

- Ne jamais développer les abréviations avant la mesure (« Chât. », « N.D. », « St ») : les compter à part.
- Donner un intervalle de confiance. Avec ~1 060 noms de test, un taux de 80 % est connu à ± 2,4 points près (loi binomiale, 95 %) : un écart de 1 ou 2 points entre modèles ne prouve rien.
- Écarter ou noter à part les 166 noms marqués « incertain » et les 34 non visibles.
- Le CER plancher n'est pas nul : la vérité terrain contient des erreurs de saisie connues. Relire deux fois ~100 noms donnerait l'accord humain, seul plafond réaliste.

### Gaps
- Les seuils chiffrés de Santos, Murrieta-Flores et Martins (*Int. J. of Digital Earth*, [doi:10.1080/17538947.2017.1371253](https://www.tandfonline.com/doi/full/10.1080/17538947.2017.1371253)) n'ont pas pu être lus (accès refusé).
- Aucun accord entre annotateurs publié pour les noms de Cassini.
