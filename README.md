<p align="center">
  <a href="https://youtu.be/HAzcyTtwOkQ" target="_blank">
    <img src="https://img.youtube.com/vi/HAzcyTtwOkQ/hqdefault.jpg"
         alt="Miniature vidéo YouTube MM-CTR"
         width="240">
  </a>
  <br>
  <a href="https://youtu.be/HAzcyTtwOkQ">▶ Regarder la vidéo de présentation</a>
</p>

# MM-CTR : prédiction multimodale du taux de clic (WWW 2025)

Projet du module **Web Mining & LLMs** (Pr. El Habib Nfaoui), FSDM – Université Sidi Mohamed Ben Abdellah.

Réalisé par **Yahia Khroufi**.

Challenge : [MM-CTR sur Codabench](https://www.codabench.org/competitions/5372/) · [page officielle](https://erel-mir.github.io/challenge/mmctr-track2/) · code de base : [reczoo/WWW2025_MMCTR_Challenge](https://github.com/reczoo/WWW2025_MMCTR_Challenge) (FuxiCTR).

![Pipeline](docs/graphical_abstract_MMCTR.png)

## Approche

**Task 1, embedding multimodal (128 d)**

- Trois modalités par vidéo : texte **BERT** (768 d, fourni), image **CLIP RN50** (1024 d, fourni), et le titre chinois encodé par **multilingual-E5-base** (768 d, ajouté).
- Chaque modalité est projetée en 128 d par un MLP. Un **gate** (softmax) calcule ensuite, pour chaque vidéo, le poids de chaque modalité.
- Le gate est entraîné par **apprentissage contrastif (InfoNCE)** sur 3 M paires de vidéos consécutives des historiques d'entraînement. Il est entraîné séparément du modèle CTR (cascade), sans aucune donnée externe.
- Il est comparé, avec le même **DIN imposé**, à cinq autres embeddings : l'embedding fourni, texte seul, image seule, concaténation + PCA, et poids fixes (1/3).

**Task 2, modèle CTR TransDCN** (un seul réseau, entraîné de bout en bout)

- Un **Transformer** (2 couches, 4 têtes) lit l'historique de 50 vidéos.
- Une **attention cible** (comme DIN) résume l'historique par rapport à la vidéo candidate, avec une moyenne et le produit candidate × intérêt.
- Un réseau **DCNv2** (3 couches de croisement) fonctionne en parallèle d'un MLP 1024-512-256.

## Données

MicroLens_1M_x2, téléchargé depuis [ModelScope](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2) :

- 6 155 540 interactions d'entraînement ;
- 340 220 de validation ;
- **343 025 de test (le test est utilisé en entier)** ;
- 91 717 vidéos.

## Exécution

Kaggle Notebook → *File › Import Notebook* → `MMCTR_Kaggle_Yahia_Khroufi.ipynb` → GPU + Internet activés → *Save & Run All*.

Pour n'entraîner que sur 50 % du train (le test reste complet), mettez `TRAIN_FRACTION = 0.5` dans la 1re cellule.

| Fichier | Rôle |
|---|---|
| `MMCTR_Kaggle_Yahia_Khroufi.ipynb` | Pipeline complet, avec les sorties de l'exécution finale |
| `src/stage1_setup.py` | Installation, données, chargeur de données accéléré (pré-calcul numpy, même résultat) |
| `src/stage2_embeddings.py` | Task 1 : encodeurs, gate, apprentissage contrastif, variantes |
| `src/stage3_runner.py` | Configurations FuxiCTR, entraînement, prédiction, fichier de soumission |
| `src/TransDCN.py` | Modèle de la Task 2 |

## Résultats

Task 1, avec le DIN imposé et 3 époques (AUC de validation) :

| fourni (baseline) | texte_seul | image_seule | concat_pca | **poids_fixes** | gate |
|---|---|---|---|---|---|
| 0.7608 | 0.7373 | 0.7446 | 0.7394 | **0.7836** | 0.7836 |

La fusion BERT + CLIP + E5 gagne +0.023 d'AUC sur l'embedding fourni ; une modalité seule ou la concaténation font moins bien. Le gate apprend des poids proches de 1/3 (BERT 0.29, CLIP 0.36, E5 0.36) et égale les poids fixes.

Entraînements complets :

| Expérience | Tâche | AUC validation | AUC Codabench |
|---|---|---|---|
| DIN + embedding fourni (baseline) | — | 0.7608 | — |
| DIN + meilleur embedding | Task 1 | 0.7838 | — |
| TransDCN + embedding fourni | Task 2 | 0.7723 | — |
| **TransDCN + meilleur embedding** | **Task 1 & 2** | **0.7920** | **0.7924** |

Gains sur la baseline (AUC de validation) : embedding +0.023, TransDCN +0.012, les deux +0.031.

Nom d'utilisateur Codabench : `yahia_khroufi` (soumission 1075573, phase *Never-End Research Phase #2*, AUC test 0.7924).

Une version 2 de TransDCN (intérêt court et long terme, `MMCTR_v2_TransDCN_ameliore_Yahia_Khroufi.ipynb`) a obtenu 0.7873 en validation : moins bien que la version 1, qui reste la soumission principale.

