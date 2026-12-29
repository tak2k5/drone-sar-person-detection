# Datasets

No image is stored in this repository. The training data come from public datasets; the label fixes are applied by
code (`train/common_library/fa26_label_fixes.json`, `fa26_fp_audit.json`) and logged.

## Public sources

| Dataset | Use here | Where |
|---|---|---|
| ForestPersons (96,482 images, forest scenes, ground and low altitude) | train / val / test | https://huggingface.co/datasets/etri/ForestPersons |
| NOMAD (100 actors filmed by drone at 10, 30, 50, 70, 90 m, visibility levels v10–v100) | train (70 actors) / val (10) / test (20), split by actor | link given by the NOMAD authors: https://drive.google.com/drive/folders/1zRiOzedR-PzO1bps5I1vb6jtVoQHFWzg |
| HERIDAL (Kaggle copy of the Roboflow export, CC BY 4.0) | empty aerial backgrounds only (dan-4nb, synb) | Kaggle |
| SARD (Sambolek and Ivašić-Kos, CC BY 4.0) | two demo clips of 24 images (notebook 89); not used for training or scoring | https://zenodo.org/records/24034563 |
| WiSARD, Okutama-Action | people cut-outs for pasting tests only (notebooks 27, 28, 37, 38, 41o; none of B-V1 to B-V3 uses them); Okutama-Action also gives demo videos (notebooks 62, 65, 70) | official project pages |

Please follow the license and terms of each dataset.

## Synthetic images

Made by Nguyen Duc Manh, not by me; only summarised here. **Technology:** Infinigen for the forest, MPFB with MakeHuman for
the people, Blender for rendering. **In short:** a forest is generated, human models are placed in it, and the scene is
rendered from drone height together with its labels. **Use in branch B:** 2,361 images with one visible person each (1920 × 1080, 15–70 m) and 89 without a person, only
for the fourth member of B-V3 (synthetic people pasted on real HERIDAL backgrounds). Kaggle dataset `drone_human_dataset`.

![Example of the synthetic data](results/figures/synthetic_example.jpg)

## Kaggle datasets used by the notebooks

Built by the staging notebooks in `data/` under the Kaggle account `tnganhkit` (they may be private; rebuild them with
the notebooks if a link does not open):

| Kaggle dataset / notebook output | Content | Built by |
|---|---|---|
| `fa26ai71-code` | shared code (`train/common_library/`) | upload |
| `fa26-forestpersons` | ForestPersons resized to 1920, labels normalised | `fp-p3-1290` ×4, `merge-nomad` |
| `fa26-nomad` (+ parts `a1-34`, `a35-67`, `a68-100`) | NOMAD resized to 1920, visibility by the midpoint rule | `01_stage_nomad_1_100_1290`, `merge-nomad` |
| `fa26-joint` | ForestPersons + NOMAD, one label format, splits kept | `01c_build_joint_v5` |
| `fa26-labels-v4` | clean labels after the logged fixes | `02c_prepare_labels_cpu_v5` |
| Output of notebook 09 | empty forest frames (TN) | `09-cham-1920` |
| Output of notebook 15 / 25 / 41 | pasted people dan-2 / dan-4 / dan-4nb | `data/05_augmentation_and_synthetic/` |
| Output of notebook 45 / 47 | synthetic training images syn-1 / synb | `data/05_augmentation_and_synthetic/` |

The original list (Vietnamese, with all links) is in [`data/dataset_links_original.txt`](data/dataset_links_original.txt).
