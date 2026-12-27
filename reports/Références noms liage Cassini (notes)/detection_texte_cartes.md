# Détection et lecture du texte (toponymes) sur les cartes anciennes : références à citer

Recherche du 2026-12-15. Métadonnées (auteurs, titre, actes, pages, année) **vérifiées une à une sur l'API Crossref** (`api.crossref.org/works/<DOI>`), qui renvoie la notice : le DOI existe et pointe vers la bonne publication. Contenus vérifiés sur le texte même quand c'est indiqué (rapport MapText 2024 et Weinman 2017 lus en PDF ; PALETTE lu en HTML sur arXiv). Exclus comme demandé : Petitpierre 2026 et sa thèse, MapReader, le stage CRH-EHESS.

## Quels sont les travaux de référence sur le spotting de texte dans les cartes anciennes ? (liste classée)

### Takeaway
Cinq références solides, toutes à comité de lecture et vérifiées, couvrent le sujet. Dans l'ordre : (1) le rapport de la compétition ICDAR 2024 MapText, qui sert de banc d'essai commun ; (2) PALETTE (KDD 2024), l'état de l'art du spotting sur cartes anciennes, entraîné avec des données synthétiques ; (3) mapKurator (SIGSPATIAL 2023), une chaîne complète de l'image jusqu'au lien avec une base géographique ; (4) Weinman 2017 (ICDAR), qui relie le style typographique (italique, capitales) à la catégorie du lieu ; (5) Weinman et al. 2019 (ICDAR), le premier travail d'apprentissage profond propre au texte des cartes.

### Cited Findings

**1. Li, Z., Lin, Y., Chiang, Y.-Y., Weinman, J., Tual, S., Chazalon, J., Perret, J., Duménieu, B., Abadie, N. (2024). « ICDAR 2024 Competition on Historical Map Text Detection, Recognition, and Linking ». *Document Analysis and Recognition – ICDAR 2024*, LNCS, Springer, p. 363-380. DOI : 10.1007/978-3-031-70552-6_22.**
- Métadonnées vérifiées sur Crossref — [Crossref](https://api.crossref.org/works/10.1007/978-3-031-70552-6_22)
- Accès libre : le manuscrit accepté (relu par les pairs, mais ce n'est pas la version de l'éditeur) est sur le site de Weinman — [PDF](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- Quatre tâches : détection des mots, regroupement des mots en expressions (« linking »), détection + reconnaissance des mots, et détection + reconnaissance des expressions. Deux jeux : la collection David Rumsey (936 cartes, 80 régions, 1623-2012) et les « French Land Registers » (cadastre du XIXe s., 145 images de 50 villes et villages français). 44 soumissions — [PDF du rapport](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- Difficultés relevées par les organisateurs : sur les cartes, le texte tourné ou fortement courbé est la norme ; les lettres peuvent être très espacées, avec d'autres mots ou des leurres entre elles ; fonds complexes ; styles de police variés. Le texte peut être gravé ou manuscrit (fig. 1). Regrouper les mots d'un même nom (« New York City » sur plusieurs lignes) demande de la sémantique, pas seulement de la géométrie — [PDF](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- Protocole : chaque carte est découpée en tuiles de 2K × 2K px, puis 1 ou 2 tuiles sont annotées par carte (940 tuiles pour Rumsey). Rumsey compte 128 457 mots en test ; la part de mots illisibles ou tronqués est donnée dans le tableau 1 — [PDF](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- Résultats, tâche 3 (détection + transcription exacte des mots), F-score : Rumsey, meilleure méthode 71,3 (« MapText Detection Strong Pipeline », fondée sur DeepSolo et des courbes de Bézier) ; cadastre français, meilleure méthode 56,7 (« MapTest »). La méthode gagnante sur Rumsey chute à 12,2 sur le cadastre français → **les performances dépendent fortement des données d'entraînement** — [PDF](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- La méthode de liage de MapTest est **heuristique** : elle compare distance, hauteur de boîte et angle de rotation. DS-LP utilise au contraire « LayoutPointer », un modèle de relations fondé sur LayoutLMv3 — [PDF](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- Conclusion : la détection des mots isolés est presque résolue. En revanche, « the link prediction task therefore remains largely unsolved », et la transcription « is far from being solved » : il faudrait plus de contexte, par exemple rapprocher les fragments d'un même toponyme — [PDF](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- Affiliations des organisateurs : Univ. of Minnesota, Grinnell, **IGN-ENSG LASTIG, EPITA, CRH-EHESS** (Bertrand Duménieu) — [PDF](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)

**2. Lin, Y., Chiang, Y.-Y. (2024). « Hyper-Local Deformable Transformers for Text Spotting on Historical Maps ». *Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '24)*, p. 5387-5397. DOI : 10.1145/3637528.3671589.**
- Métadonnées vérifiées sur Crossref — [Crossref](https://api.crossref.org/works/10.1145/3637528.3671589) ; version libre arXiv:2506.15010 — [arXiv](https://arxiv.org/abs/2506.15010)
- PALETTE est un spotteur de bout en bout (Deformable DETR). Son module d'« échantillonnage hyper-local » prélève des traits de l'image autour des points du contour et des centres des caractères. Il vise le texte long et incliné — [arXiv HTML](https://arxiv.org/html/2506.15010v1)
- **SynthMap+** génère des cartes synthétiques de style ancien : 73 657 images, 1 102 940 annotations. Le texte suit des objets OpenStreetMap ; polices, tailles et espacements sont tirés au hasard ; le fond est fait de textures de vraies cartes anciennes. Sur Rumsey-309, ces données synthétiques font passer le score de bout en bout de 55,9 à 69,8 — [arXiv HTML](https://arxiv.org/html/2506.15010v1)
- Résultats sur Rumsey-309, après fine-tuning : 75,87 de bout en bout, F-score de détection 90,31. PALETTE fait mieux que TESTR (+3,3 et +5,8 points selon le jeu). Il a été appliqué à plus de 60 000 cartes Rumsey, soit plus de 100 millions d'étiquettes — [arXiv HTML](https://arxiv.org/html/2506.15010v1)
- Limites signalées : texte très grand, lettres très espacées, chevauchement avec d'autres textes ou avec des traits linéaires. **Aucun jeu français** ; pas de discussion des polices italiques ou gravées, ni du chevauchement avec les pictogrammes ; pas de liage texte ↔ objet — [arXiv HTML](https://arxiv.org/html/2506.15010v1)

**3. Kim, J., Li, Z., Lin, Y., Namgung, M., Jang, L., Chiang, Y.-Y. (2023). « The mapKurator System: A Complete Pipeline for Extracting and Linking Text from Historical Maps ». *Proceedings of the 31st ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems*, p. 1-4 (article de démonstration). DOI : 10.1145/3589132.3625579.**
- Métadonnées vérifiées sur Crossref — [Crossref](https://api.crossref.org/works/10.1145/3589132.3625579) ; version libre arXiv:2306.17059 — [arXiv](https://arxiv.org/abs/2306.17059v2)
- La chaîne découpe la carte en tuiles, détecte et lit le texte de chaque tuile, fusionne les résultats, corrige l'OCR après coup (distance d'édition à un vocabulaire), puis relie les étiquettes à des entités de bases externes. Sortie : polygones + texte en GeoJSON, directement exploitable dans un SIG — [arXiv](https://arxiv.org/abs/2306.17059v2) ; le dépôt ajoute un identifiant d'entité OpenStreetMap — [GitHub](https://github.com/knowledge-computing/mapkurator-system)
- Article long qui le précède : Li, Z., Chiang, Y.-Y., Tavakkol, S., Shbita, B., Uhl, J. H., Leyk, S., Knoblock, C. A. (2020). « An Automatic Approach for Generating Rich, Linked Geo-Metadata from Historical Map Images ». *KDD '20*, p. 3290-3298. DOI : 10.1145/3394486.3403381 — [Crossref](https://api.crossref.org/works/10.1145/3394486.3403381). Point de départ : l'OCR rend des mots isolés (« Black », « Mountain ») et non des noms de lieux ; l'article les relie à des bases géographiques externes, en RDF — [arXiv:2112.01671](https://arxiv.org/abs/2112.01671)

**4. Weinman, J. (2017). « Geographic and Style Models for Historical Map Alignment and Toponym Recognition ». *14th IAPR International Conference on Document Analysis and Recognition (ICDAR 2017)*, p. 957-964. DOI : 10.1109/ICDAR.2017.160.** (Prix du meilleur article d'après la page de l'auteur)
- Métadonnées vérifiées sur Crossref — [Crossref](https://api.crossref.org/works/10.1109/icdar.2017.160) ; prépublication libre — [PDF](https://weinman.cs.grinnell.edu/pubs/weinman17geographic.pdf) ; prix — [page de recherche de Weinman](https://weinman.cs.grinnell.edu/research/maps.shtml)
- Résumé (texte du PDF) : les lignes de base courbes et le chevauchement dense avec d'autres éléments gênent la lecture des toponymes. Mais l'alignement de la carte sur une géographie connue et la cohérence typographique entre étiquettes sont « strong cues ». Un modèle probabiliste unifié exploite l'information mutuelle entre texte, style, position géographique et catégorie. Sur 30 cartes de 1866-1927 : −36 % d'erreurs de reconnaissance des mots par rapport à l'OCR seul ; −32 % d'erreurs d'appariement des toponymes quand on ajoute les liens catégorie ↔ style — [PDF](https://weinman.cs.grinnell.edu/pubs/weinman17geographic.pdf)
- Le modèle apprend, carte par carte et sans supervision, l'association entre un style latent (texture LBP, k = 16 styles) et la catégorie du lieu. Exemple donné : rivières et lacs en italique, comtés dans un autre style. Le problème y est décrit comme une **tâche de liage de données entre un SIG et l'image** — [PDF](https://weinman.cs.grinnell.edu/pubs/weinman17geographic.pdf)
- Travail plus ancien du même auteur : Weinman, J. (2013). « Toponym Recognition in Historical Maps by Gazetteer Alignment ». *12th ICDAR*, p. 1044-1048. DOI : 10.1109/ICDAR.2013.209 — [Crossref](https://api.crossref.org/works/10.1109/icdar.2013.209)

**5. Weinman, J., Chen, Z., Gafford, B., Gifford, N., Lamsal, A., Niehus-Staab, L. (2019). « Deep Neural Networks for Text Detection and Recognition in Historical Maps ». *2019 International Conference on Document Analysis and Recognition (ICDAR)*, Sydney, p. 902-909. DOI : 10.1109/ICDAR.2019.00149.**
- Métadonnées vérifiées sur Crossref (recherche par titre) — [Crossref](https://api.crossref.org/works/10.1109/icdar.2019.00149)
- Les auteurs adaptent aux cartes les méthodes de lecture de texte dans les scènes naturelles. MapTD, leur détecteur, dérive de EAST ; le code et les poids sont publics. Jeu de données annoté : 30 cartes, 33 868 polygones de texte transcrits ; évaluation en validation croisée à 10 plis — [GitHub MapTD](https://github.com/weinman/MapTD) ; [poster ICDAR 2019](https://weinman.cs.grinnell.edu/~weinman/files/icdar19poster.pdf) ; [notice Grinnell](https://digital.grinnell.edu/islandora/object/grinnell%3A23320)

**Références d'appoint (vérifiées, rang inférieur)**
- Lin, Y., Tual, S., Li, Z., Jang, L., Chiang, Y.-Y., Weinman, J., Chazalon, J., Carlinet, E., Perret, J., Abadie, N., Duménieu, B., … (2025). « ICDAR 2025 Competition on Historical Map Text Detection, Recognition, and Linking ». *ICDAR 2025*, LNCS, p. 568-585. DOI : 10.1007/978-3-032-04630-7_33 — [Crossref](https://api.crossref.org/works/10.1007/978-3-032-04630-7_33). Nouveautés de cette 2e édition : cadastre français étendu, un jeu taïwanais, des données synthétiques, de meilleures métriques de liage ; 7 équipes, plus de 25 soumissions — [résultats de recherche EPFL Infoscience / UMN](https://infoscience.epfl.ch/handle/20.500.14299/254673) (contenu lu seulement dans des extraits, voir Gaps). ⚠️ Petitpierre figure parmi les 26 coauteurs (Crossref). Ce n'est pas l'article exclu, mais à savoir.
- Lin, Y., Olson, R., Wu, J., Chiang, Y.-Y., Weinman, J. (2025). « LIGHT: Multi-Modal Text Linking on Historical Maps ». ICDAR 2025, arXiv:2506.22589. Les mots sont reliés en combinant traits linguistiques, visuels et **géométriques** (plongement des coordonnées des polygones, fusionné avec LayoutLMv3) ; le modèle prédit le mot suivant dans l'ordre de lecture — [arXiv](https://arxiv.org/abs/2506.22589). DOI non vérifié.
- Chiang, Y.-Y., Duan, W., Leyk, S., Uhl, J. H., Knoblock, C. A. (2020). *Using Historical Maps in Scientific Studies: Applications, Challenges, and Best Practices*. SpringerBriefs in Geography, Springer. DOI : 10.1007/978-3-319-66908-3 — [Crossref](https://api.crossref.org/works/10.1007/978-3-319-66908-3). Synthèse générale ; contenu non relu ici.

### Inferences
- **Pour le mini-mémoire**, citer en priorité MapText 2024 (n° 1). Ce rapport pose exactement nos deux sous-problèmes, la lecture et le liage, et conclut que le liage « reste largement non résolu ». Il est en outre coorganisé par le CRH-EHESS (Duménieu) et l'IGN, ce qui le rattache directement au contexte Cassini.
- Le liage de MapText (mot ↔ mot, pour former un nom) n'est **pas** notre liage (nom ↔ pictogramme). Mais l'heuristique gagnante (distance + taille + angle) est du même ordre que nos règles de proximité A-D en cadre oracle : c'est un bon point de comparaison.
- Weinman 2017 est la référence la plus proche de notre idée « la typographie aide au liage ». Dans Cassini, villes en capitales italiques, clochers en romaines : la typographie est corrélée à la classe du signe, comme rivières ↔ italique chez Weinman.
- PALETTE / SynthMap+ font écho à la stratégie de données synthétiques du stage (chimère QGIS). C'est un argument pour régénérer la chimère avec les étiquettes, afin d'entraîner un spotteur.
- La baisse de 71 à 12 points d'une même méthode entre Rumsey et le cadastre français annonce un écart probable si l'on applique tel quel un spotteur entraîné sur Rumsey aux italiques gravées de Cassini.

### Gaps
- Pour Weinman 2019, l'accès libre au texte intégral n'a pas été vérifié ; seuls le poster, le dépôt de code et la notice Grinnell l'ont été. Le contenu ci-dessus vient du dépôt, du poster et d'extraits de recherche, pas de l'article lu en entier.
- Le rapport MapText 2025 n'a pas été lu en entier : ses chiffres (7 équipes, plus de 25 soumissions, Bézier) viennent d'extraits de recherche. Accès libre non vérifié ; le numéro de volume LNCS (16024 ou 16027) n'est pas sûr.
- Le livre Chiang et al. 2020 n'a pas été lu : impossible de dire ce qu'il apporte précisément sur le texte.
- Le site officiel de la compétition (rrc.cvc.uab.es) est inaccessible depuis l'agent (erreur de certificat TLS).

## Que apporte chaque référence à notre problème (italique / romain gravés, étiquettes courbes ou tournées, cartes denses, liage texte ↔ objet) ?

### Takeaway
Aucune référence ne traite le liage **nom ↔ pictogramme ponctuel**. MapText 2024 et LIGHT relient des mots entre eux. mapKurator et Li et al. 2020 relient des noms à un gazetier externe. Weinman 2013/2017 relie des étiquettes à des objets SIG connus, par alignement géographique et style typographique. C'est ce dernier qui se rapproche le plus de notre T4.

### Cited Findings
- Texte courbe, tourné, très espacé, sur fond chargé, gravé : décrit comme la norme dans MapText 2024 — [PDF](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- Les meilleures méthodes produisent des polygones complexes qui épousent n'importe quelle orientation. Pour les cartes denses, une équipe découpe en tuiles qui se recouvrent puis fusionne les résultats, ce qui équivaut à SAHI — [PDF](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- Texte long et incliné : c'est le point fort revendiqué par PALETTE — [arXiv HTML](https://arxiv.org/html/2506.15010v1)
- Style typographique ↔ catégorie (italique) et étiquettes liées à des objets SIG (dont des polylignes et polygones : rivières, provinces) — [Weinman 2017, PDF](https://weinman.cs.grinnell.edu/pubs/weinman17geographic.pdf)
- Lien vers un gazetier ou une base externe (OSM, RDF) — [mapKurator](https://arxiv.org/abs/2306.17059v2) ; [Li et al. 2020](https://arxiv.org/abs/2112.01671)
- Liage par la géométrie des polygones de texte, en plus de la langue et de l'image — [LIGHT](https://arxiv.org/abs/2506.22589)

### Inferences
- Notre problème T4 (nom ↔ pictogramme) est donc **original** par rapport à cette littérature : on peut le présenter comme le prolongement de la tâche de « linking » de MapText, appliqué aux couples texte ↔ symbole plutôt que texte ↔ texte.
- Les italiques et romaines gravées de Cassini ne sont présentes dans aucun jeu de test vérifié. Rumsey contient des cartes gravées, mais les 2 tuiles par carte ne permettent pas de savoir s'il y a des cartes françaises du XVIIIe siècle.

### Gaps
- Je n'ai trouvé aucun article qui étudie explicitement la reconnaissance des **italiques gravées des XVIIe-XVIIIe s.** ni le chevauchement texte ↔ pictogramme.

## Des travaux portent-ils sur les cartes françaises ou sur le texte de Cassini ?

### Takeaway
Oui pour des cartes françaises, non pour Cassini. Le seul jeu français de texte de carte publié dans une compétition est le **cadastre napoléonien du Val-de-Marne**, en grande partie manuscrit (MapText 2024/2025). Le travail SoDUCo sur les atlas de Paris porte sur la **segmentation**, pas sur le texte. Je n'ai trouvé **aucune publication de spotting des toponymes de Cassini**.

### Cited Findings
- « French Land Registers » : cadastre du XIXe s., 145 images de 50 villes et villages (2024). Texte souvent manuscrit, numéros de parcelles (fig. 2) — [PDF MapText 2024](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf). Images = tuiles tirées du cadastre napoléonien des Archives du Val-de-Marne, publiées par l'IGN sur Zenodo — [MaRDI : IGN Test Data ICDAR'24](https://portal.mardi4nfdi.de/wiki/Dataset:6703726) ; [Zenodo 10732281](https://zenodo.org/records/10732281)
- Chazalon, J., Carlinet, E., Chen, Y., Perret, J., Duménieu, B., Mallet, C., Géraud, T., Nguyen, V., Nguyen, N., Baloun, J., Lenc, L., Král, P. (2021). « ICDAR 2021 Competition on Historical Map Segmentation ». *ICDAR 2021*, LNCS, p. 693-707. DOI : 10.1007/978-3-030-86337-1_46 — [Crossref](https://api.crossref.org/works/10.1007/978-3-030-86337-1_46) ; [Springer](https://link.springer.com/chapter/10.1007/978-3-030-86337-1_46). Données : atlas municipaux de Paris au 1/5000 (1894-1937) ; tâches de segmentation (cadre, îlots, points de graticule), **pas de texte** — [résultats de recherche](https://ar5iv.arxiv.org/html/2105.13265). Le rapport MapText 2024 le cite comme précédent — [PDF](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- Sur Cassini, la recherche n'a donné que des travaux de vectorisation ou de segmentation (routes, villes, hydrographie, occupation du sol), pas de lecture d'étiquettes — [résumé ICA 2019](https://ica-abs.copernicus.org/articles/1/68/2019/) ; [Flux, halshs-01676388](https://halshs.archives-ouvertes.fr/halshs-01676388v1/file/bonin_flux.pdf)

### Inferences
- Le mini-mémoire peut s'appuyer sur ce **manque** : Cassini, gravée au XVIIIe s., avec ses typographies italique et romaine codées par type de lieu, n'a pas de banc d'essai de spotting. La vérité terrain Didomena F52 (3 752 étiquettes positionnées) en fournirait un.
- Le résumé ICA 2019 et l'article de *Flux* n'ont pas été lus en entier : à vérifier avant de les citer.

### Gaps
- La 2e édition (2025) dit étendre le cadastre français ; je n'en ai pas vérifié les chiffres.
- Je n'ai pas cherché dans HAL un éventuel mémoire ou rapport non publié sur l'OCR de Cassini (par exemple au LASTIG ou au CRH). Une recherche plus poussée dans HAL est possible.
