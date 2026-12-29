# Finding people in forests from a drone: YOLO26l-P2 (branch B)

**English** · [Tiếng Việt](README.vi.md)

Person detection in drone images of forests, for search and rescue. People are small and partly
hidden by trees: in the 1920 px frame the median person is about 15 px tall at 50 m and 8 to 9 px at 90 m. This repository holds **branch B** of the FPT University capstone
project FA26AI71 (*Human Detection for Drones Robust to Environmental Occlusion via Procedural Synthetic Data*):
a large YOLO26l-P2 detector trained on full-resolution frames. **The proposed method in this repository is my own
(Tuong Anh Kiet)**: I designed, trained and evaluated it within the team project. It is not the team's final
deliverable. The other members' work is not included; the one input I use, the synthetic images, is [credited below](#the-synthetic-images).

| | |
|---|---|
| Task | one class (person), RGB drone and low-altitude images |
| Data | ForestPersons + NOMAD (10–90 m), plus synthetic images ([credit](#the-synthetic-images)) |
| Model | YOLO26l-P2 (25.7 M weights, stride-4 head), Ultralytics 8.4 |
| Development | one process in three steps: B-V1 (one model) → B-V2 (two models fused) → B-V3 (four different models fused, WBF), the most complete |
| Main score | NOMAD AP50 at 10–50 m on 20 unseen test actors: **40.9** (ready-made YOLO26l) **→ 52.5 → 55.6 → 59.7** |
| Compute | Kaggle, 2 × T4; training logged to Weights & Biases |

> **Video:** [introduction to branch B on YouTube](https://youtu.be/i8MHuYHN7t8) (32 min, in Vietnamese), with the demo before and after training.

**Research question.** Does training a model with the support of synthetic images help it find people in drone images
better? **Answer: partly.** With the synthetic member, AP50 at 70–90 m rises from 20.9 to 22.6; at 10–50 m it hardly
changes (59.4 → 59.7), and there is no clear gain for heavily hidden people. Each setting was trained once, so more runs
are needed to confirm this. Training on real drone images matters most: +18.8 AP50 at 10–50 m over the ready-made YOLO26l.

![Branch B pipeline](results/figures/pipeline_branch_b.png)

## Results

Test sets: NOMAD, 20 actors never seen in training (8,471 images), and the ForestPersons test split. AP = AP50:95
(pycocotools) on the whole 1920 px image. Numbers from my branch B report (`docs/`, not the official team report), Section VI.

| Test set (%) | NOMAD AP | AP50 | AR | ForestPersons AP | AP50 | AR | **AP50 10–50 m** | False alarms / 100 empty frames |
|---|---|---|---|---|---|---|---|---|
| YOLO26l, ready-made (main reference) | 17.7 | 26.0 | 29.9 | 35.0 | 52.8 | 45.2 | 40.9 | – |
| YOLO26s, ready-made | 13.3 | 19.2 | 25.7 | 30.4 | 46.9 | 41.8 | 33.4 | – |
| B-V1 | 25.2 | 38.9 | 35.0 | 69.6 | 95.2 | 75.4 | 52.5 | 12 |
| B-V2 | 27.1 | 41.3 | 38.5 | 69.8 | 95.3 | 75.5 | 55.6 | 15 |
| **B-V3** | **28.4** | **45.5** | **40.2** | **70.5** | **96.4** | **76.3** | **59.7** | **8** |

- "Ready-made" = the public COCO weights, no training on our data.
- Each step is checked with a paired bootstrap over the 20 test actors: B-V3 − ready-made YOLO26l = +18.8 [11.5, 25.8]
  (P < 0.001), B-V2 − B-V1 = +3.1 [1.1, 5.4] (P < 0.001),
  B-V3 − B-V2 = +4.2 [1.0, 7.3] (P = 0.003). Every version was chosen on validation (54.4 → 58.1 → 61.7) and frozen
  before its own test score was computed. The steps that did not follow the protocol fully are listed in the report (VI.3.3).
- Far and hidden people stay the open problem: at 90 m B-V3 reaches 21.2 AP50, and heavily hidden people (v20)
  14.2 AP50.
- DINO-R50 trained with the same data recipes for 1.2 to 1.7 epochs (6 to 20 for YOLO): level with the V1 and V2 recipes,
  5.1 AP50 lower for V3 ([−8.5, −1.6]). With the same short recipe for both, DINO is about 21 points ahead, at about 8.5
  times the GPU time per pass over the data (both on 640 px crops).
- Speed on one T4 (FP16, with the flipped pass), per 1920 frame: 0.20 s (B-V1), 0.42 s (B-V2), 0.89 s (B-V3).

![Test AP50 by distance and visibility](results/figures/test_ap50_by_distance_and_visibility.png)

All numbers in machine-readable form: [`results/test_results.json`](results/test_results.json).

## Proposed method (Tuong Anh Kiet): how the three versions were built

![Why branch B](results/figures/why_branch_b.png)

- **Starting point.** A ready-made YOLO26l finds near people but loses far and hidden ones: test AP50 falls from 60.3 at
  10 m to 18.6 at 50 m and 2.2 at 90 m, and is 2.9 for the most hidden people (v20). The median person at 50 m is 15 px
  tall in the 1920 px frame, and only 5 px if the frame is shrunk to 640 px.
- **B-V1** keeps the native resolution: 960 × 960 crops of the 1920 px frame for training, the whole frame at test, and a
  stride-4 (P2) head, so an 8–11 px person still covers several cells ([one later run without this head](train/ablation_without_p2/)
  could not show whether it raises or lowers the score, report Table 20). Trained 20 epochs from COCO weights with empty
  forest frames and pasted people (dan-2).
- **B-V2** fixes what B-V1's errors showed (few distinct people): it fine-tunes B-V1 for 6 epochs with better pasted
  people (dan-4) and the validation actors, twice with two seeds, and fuses the pair with Weighted Boxes Fusion (WBF).
  The rule for dan-4 was written before any dan-4 number was known; one of its conditions (false alarms at 70–90 m) failed
  and was dropped afterwards, because the goal is 10–50 m.
- **B-V3** fights memorisation of the 70 training actors: four models trained from COCO weights, each with context
  adapters and its own technique (fewer NOMAD frames per epoch, MixStyle, new backgrounds from HERIDAL, synthetic
  people), weight averaging (SWA) in members 1, 3 and 4, fused by WBF. Members were chosen on validation only.

![B-V3](results/figures/b_v3_four_members.png)

More figures in [`results/figures/`](results/figures/); the full method is in the report.

## Repository layout

```
data/                     how the datasets were staged on Kaggle, checked and fixed (no images)
  01_kaggle_staging/        ForestPersons and NOMAD to Kaggle datasets
  02_dataset_checks/        integrity checks, statistics
  03_label_fixes/           logged label fixes (applied by code, see train/common_library/fa26_label_fixes.json)
  04_joint_set_and_labels/  joint ForestPersons + NOMAD dataset, clean labels
  05_augmentation_and_synthetic/  empty frames, pasted people (dan-2, dan-4, dan-4nb), synthetic people
  06_eda/                   exploratory data analysis
train/
  common_library/           shared code loaded by every notebook (Kaggle dataset fa26ai71-code)
  b_v1/  b_v2/  b_v3/       training notebooks of the official runs of each version
  dino_reference/           DINO-R50 with the same recipes
  ablation_without_p2/      notebook 85: the recipe of B-V1 without the P2 head
evaluation/
  kaggle_notebooks/         scoring, fusion, error analysis, verification of the three versions
  offline_analysis/         CPU scripts and result tables used by the report
  visibility_rescoring/     notebook 81: per-visibility scores re-computed with the report's rule
  pretrained_models_check/  ready-made models on the same tests (see below)
demo/                     video demo of B-V1/B-V2/B-V3, Gradio web app, frame extraction
  89_demo_bon_buoc.ipynb    the app of the video: ready-made YOLO26l next to B-V3 (counts in results_89/)
figures_code/             code of the report figures and architecture diagrams
results/                  figures and result tables
docs/                     report and slides for branch B, carried out by Tuong Anh Kiet (PDF; not the official team report)
DATASETS.md               where to get the data
```

Notebook names keep their original number (run order) and are in Vietnamese; every notebook explains itself in its
first cell.

## Reproduce

Everything runs on Kaggle ("Always use latest environment", GPU T4 × 2 or CPU). Keys are never in the code: the
notebooks read `WANDB_API_KEY` (and `KAGGLE_API_TOKEN` where needed) from Kaggle Secrets.

1. Upload `train/common_library/` as the Kaggle dataset `fa26ai71-code`.
2. Stage the data (`data/01_kaggle_staging`), check it (`02`), build the joint set and clean labels (`04`).
3. Build the added images: empty frames (notebook 09), dan-2 (15), dan-4 (25), dan-4nb (41), synthetic people (45, 47).
4. Train: B-V1 `train/b_v1/16_train_Lp2tnd.ipynb`; B-V2 `train/b_v2/19_train_Ld4v.ipynb` twice (`RUN = "Ld4v"`,
   then `RUN = "Ld4s1v"`), fuse and test with `24_wbf_fusion_and_test.ipynb`; B-V3 notebooks 50, 34, 42, 46 → 48.
5. Score and fuse B-V3 with `evaluation/kaggle_notebooks/56_kiem_chung_B.ipynb`.

Each notebook checks its inputs (dataset version, md5 of labels and pasted images) in its first cells and stops if one
is missing or different.

## Model weights

The final weights are attached to the [GitHub Release](../../releases) of this repository (with their md5):

| Version | File in the release | Training run |
|---|---|---|
| B-V1 | `b_v1_yolo26l_p2.pt` | `Lp2tnd` best.pt |
| B-V2 (two models, WBF) | `b_v2_model1_seed0.pt` | `Ld4v` best.pt |
| | `b_v2_model2_seed1.pt` | `Ld4s1v` best.pt |
| B-V3 (four models, WBF) | `b_v3_member1_adapters_swa.pt` | `V3ad20` swa.pt |
| | `b_v3_member2_adapters_mixstyle.pt` | `Lfin4thadms` best.pt |
| | `b_v3_member3_heridal_swa.pt` | `T13nb` swa.pt |
| | `b_v3_member4_synthetic_swa.pt` | `V3synbft` swa.pt |

Checksums: [`weights/CHECKSUMS.md`](weights/CHECKSUMS.md).

## The synthetic images

Made by another member of the team, Nguyen Duc Manh, not by me; only summarised here. **Technology:** Infinigen for the
forest, MPFB with MakeHuman for the people, Blender for rendering. **In short:** a forest is generated, human models are
placed in it, and the scene is rendered from drone height together with its labels. Only member 4 of B-V3 uses them.

![Example of the synthetic images](results/figures/synthetic_example.jpg)

*Example (made by Nguyen Duc Manh): a rendered forest scene with two people, enlarged in the corner, and two human models.
The images used for training show one person each.*

## Demonstration application

A web page I built with Gradio (`demo/89_demo_bon_buoc.ipynb`): pick a clip, two systems and the settings, and compare
their results frame by frame. The interface is in Vietnamese.

![Demonstration application](results/figures/demo_app.jpg)

*A NOMAD test clip at 30 m: the ready-made YOLO26l is correct in 16 of 85 frames, B-V3 in 75.*

## Ready-made models on the same tests

Made after the experiments and not used to choose any version (report Section VI.1, Table 11). Models with COCO weights
only, no training on our data (`evaluation/pretrained_models_check/`):

| AP50 (%) | NOMAD 10–50 m | NOMAD all | ForestPersons |
|---|---|---|---|
| YOLO26n | 21.7 | 12.8 | 49.1 |
| YOLO26s | 33.4 | 19.2 | 46.9 |
| YOLO26m | 40.1 | 24.0 | 52.2 |
| YOLO26l | 40.9 | 26.0 | 52.8 |
| YOLO26x | **46.8** | **30.0** | **63.0** |
| YOLOv8l | 36.4 | 22.6 | 56.1 |
| YOLO11l | 36.1 | 22.4 | 49.7 |
| B-V3 (trained) | 59.7 | 45.5 | 96.4 |

On drone images at 10–50 m YOLO26l is ahead of the other two of size l (+4.5 [1.0, 7.9] over YOLOv8l, +4.8 [2.0, 7.6] over YOLO11l, bootstrap
over actors), but on ForestPersons YOLOv8l is higher. The choice of YOLO26 was made before this check. The largest
size, x, scores highest; it was not trained because of its cost.

## The project and the team

FPT University, AI capstone project FA26AI71, group GFA26AI34, 2026.
Members: Tuong Anh Kiet (leader; author of branch B and of this repository), Nguyen Duc Manh, Quach Gia Phuc,
Nguyen Viet Anh.
Supervisor: Mr. Nguyen Xuan Huy. External supervisor: Mr. Nguyen Quoc Trung.

The team project also had a second line (branch A, variants of YOLOv11n, by other members) and a team report; neither
is part of this repository. The report and slides in `docs/` are my branch B edition, not the official report or deck of the team.

## License and data

Code: [AGPL-3.0](LICENSE) (it builds on Ultralytics, which is AGPL-3.0). The datasets keep their own licenses and are
not redistributed here; see [DATASETS.md](DATASETS.md).
