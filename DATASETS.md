# Datasets

No image is stored in this repository. The training data come from public datasets; the label fixes are applied by
code (`train/common_library/fa26_label_fixes.json`, `fa26_fp_audit.json`) and logged.

## Public sources

| Dataset | Use here | Where |
|---|---|---|
| ForestPersons (96,482 images, forest scenes, ground and low altitude) | train / val / test | https://huggingface.co/datasets/etri/ForestPersons |
| NOMAD (100 actors filmed by drone at 10, 30, 50, 70, 90 m, visibility levels v10–v100) | train (70 actors) / val (10) / test (20), split by actor | link given by the NOMAD authors: https://drive.google.com/drive/folders/1zRiOzedR-PzO1bps5I1vb6jtVoQHFWzg |
| HERIDAL (Kaggle copy of the Roboflow export) | empty aerial backgrounds only (dan-4nb, synb) | https://www.kaggle.com/datasets/imadeddinelassakeur/heridal |
| SARD (Sambolek and Ivašić-Kos, CC BY 4.0) | two demo clips of 24 images (notebook 89); not used for training or scoring | https://zenodo.org/records/24034563 |
| WiSARD, Okutama-Action | people cut-outs for pasting tests only (notebooks 27, 28, 37, 38, 41o; none of B-V1 to B-V3 uses them); Okutama-Action also gives demo videos (notebooks 62, 65, 70) | official project pages |

**Licenses.** NOMAD, HERIDAL (this copy) and SARD: CC BY 4.0. ForestPersons: CC BY-NC-SA 4.0, non-commercial research
only, and each user has to accept its terms on Hugging Face before downloading. Please follow the license and terms of
each dataset.

## Synthetic images

Made by Nguyen Duc Manh, not by me; only summarised here. **Technology:** Infinigen for the forest, MPFB with MakeHuman for
the people, Blender for rendering. **In short:** a forest is generated, human models are placed in it, and the scene is
rendered from drone height together with its labels. **Use in branch B:** 2,361 images with one visible person each (1920 × 1080, 15–70 m) and 89 without a person, only
for the fourth member of B-V3 (synthetic people pasted on real HERIDAL backgrounds). Kaggle dataset `drone_human_dataset`.

![Example of the synthetic data](results/figures/synthetic_example.jpg)

## Kaggle inputs of the training notebooks

The notebooks run on Kaggle and read the inputs below (**Add Input**). Four of them are linked; the others are described
here and can be rebuilt with the notebook in the last column. If a link does not open, that dataset is still private.

### Linked

| Input | Content | License | Built by |
|---|---|---|---|
| [`fa26ai71-code`](https://www.kaggle.com/datasets/tnganhkit/fa26ai71-code) | shared code, same as `train/common_library/` | AGPL-3.0 | upload of that folder |
| [`fa26-nomad`](https://www.kaggle.com/datasets/tnganhkit/fa26-nomad) | NOMAD resized to 1920 px, visibility by the midpoint rule | CC BY 4.0 | `01_stage_nomad_1_100_1290`, then `merge-nomad` |
| [`fa26-joint`](https://www.kaggle.com/datasets/tnganhkit/fa26-joint) | training and validation labels of both datasets in one file, no images | CC BY-NC-SA 4.0 | `01c_build_joint_v5` |
| [`fa26-labels-v4`](https://www.kaggle.com/datasets/tnganhkit/fa26-labels-v4) | clean labels after the logged fixes, no images | CC BY-NC-SA 4.0 | `02c_prepare_labels_cpu_v5` |

The last three are derived from the datasets of other authors:

- **NOMAD:** Russell Bernal, Scheirer and Cleland-Huang, WACV 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **ForestPersons** (labels only, in the last two): D. Kim et al., ICLR 2026,
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), so these two keep that license: non-commercial use,
  shared under the same license.
- **Changes made:** NOMAD images resized, visibility levels regrouped, labels converted to one format and corrected.

### Described only

The ForestPersons images are not shared again: accept the terms on the source page above and rebuild `fa26-forestpersons`.

| Input | Content | Made from | Built by |
|---|---|---|---|
| `fa26-forestpersons` | ForestPersons resized to 1920 px, one label format | ForestPersons | `fp-p3-1290`, then `merge-nomad` |
| Output of notebook 09 | `tn_1920/` (TN): drone frames without people, 1920 px; 340 for training | NOMAD | `09_cham_cong_bang_1920` |
| Output of notebook 15 | `dan_nguoi/` (dan-2): 1,360 images, people cut out with their box and pasted on TN frames of another place at the same height | NOMAD | `15_dan_nguoi` |
| Output of notebook 25 | `dan4/` (dan-4): 2,718 images, people cut out along their outline and pasted on TN frames at 10–50 m, with empty patches as negative examples | NOMAD, ForestPersons, a few COCO objects | `25_dan_nguoi_4` |
| Output of notebook 41 | `dan4nb/` (dan-4nb): 2,716 images, as dan-4 but on real aerial backgrounds | NOMAD, ForestPersons, HERIDAL, a few COCO objects | `41_dan_nguoi_nen_heridal` |
| Output of notebook 45 | `syn/` (syn-1): 2,450 synthetic images resized to the person size of NOMAD | Nguyen Duc Manh's images | `45_du_lieu_synthetic` |
| Output of notebook 47 | `synb/` (synb): 2,414 images, synthetic people pasted on real aerial backgrounds | Nguyen Duc Manh's images, HERIDAL, a few COCO objects | `47_synthetic_nen_heridal` |

To rebuild from zero: download the public sources, then run the notebooks of `data/01_kaggle_staging/`, `data/04_joint_set_and_labels/`,
`evaluation/kaggle_notebooks/09_cham_cong_bang_1920.ipynb` and `data/05_augmentation_and_synthetic/`, in this order.

### Which version needs which input

Every run needs the **seven common inputs**: `fa26ai71-code`, `fa26-forestpersons`, `fa26-nomad`, `fa26-joint`,
`fa26-labels-v4` and the outputs of notebooks 09 and 15.

| Version | Training notebook | Added to the seven common inputs |
|---|---|---|
| B-V1 | `16_train_Lp2tnd` | nothing |
| B-V2 (two runs, seeds 0 and 1) | `19_train_Ld4v` (`RUN = "Ld4s1v"` for seed 1) | output of notebook 25 |
| B-V3, member 1 | `50_train_V3ad20` | output of notebook 25 |
| B-V3, member 2 | `34_train_Lfin4thadms` | output of notebook 25 |
| B-V3, member 3 | `42_train_T13nb` | output of notebook 41 |
| B-V3, member 4, first stage | `46_train_V3syn` | outputs of notebooks 41 and 45 |
| B-V3, member 4, second stage | `48_train_V3synbft` | outputs of notebooks 41 and 47 |

To use the models without training, none of these inputs is needed: the seven weight files are in the
[Release](../../releases).
