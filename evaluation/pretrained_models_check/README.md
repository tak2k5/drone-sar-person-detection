# Extra checks with ready-made models

Run in December 2026, after the experiments were finished. Their results are in Sections VI.1 and VI.2.2 of the
branch B report (Tables 11, 13 and 14), and no version was chosen from them.

| Notebook | What it does | Result file |
|---|---|---|
| 79 | YOLO26l with COCO weights, not trained on our data, on both test sets | `results/79_diem.json` |
| 80 | the same for YOLO26 n, s, m, x and YOLO11n | `results/80_diem.json` |
| 82 | the same for YOLOv8l and YOLO11l, with a bootstrap over the 20 test actors | `results/82_diem.json`, `82_boot82.py` |
| 77 | people found and false boxes at score 0.25, YOLO26l untrained against B-V3, NOMAD 10 to 50 m | `results/77_tong_ket.txt`, `77_nomad_moi_chuoi.csv` |

## Correction to notebook 77

Notebook 77 counts 5,185 people. 92 of these boxes are ignore regions (crowd boxes), which the evaluator of the report
does not count as people. Counted with the evaluator's rule:

| Distance | People | Untrained: found | false boxes | B-V3: found | false boxes |
|---|---|---|---|---|---|
| 10 m | 1,700 | 867 | 107 | 1,153 | 163 |
| 30 m | 1,697 | 565 | 50 | 910 | 72 |
| 50 m | 1,696 | 261 | 179 | 585 | 189 |
| 10-50 m | 5,093 | 1,693 | 336 | 2,648 | 424 |

Table 14 of the report counts all systems again with one script (pycocotools matching). The ready-made YOLO26l gives the same
numbers; B-V3 differs by one box (2,647 found, 425 false boxes).

The output files of the notebook are kept as they were written (5,185 people, B-V3 2,672 found).
