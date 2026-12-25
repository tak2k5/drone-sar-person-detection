p = "bc/body3.js"; s = open(p).read()
anchor = 'C.push(H2("2. Discussion"));'
assert s.count(anchor) == 1
new = r'''C.push(H3("1.7 Ablation: what the empty forest images and dan-2 add"));
C.push(P("V1 adds two kinds of data to the joint training set: empty forest images (TN, Section IV.4.4) and pasted people (dan-2, Section IV.4.5). Training one l model takes about 28.5 hours, so the ablation was not repeated at size l. It was run earlier at size m (YOLO26m-P2) with a cheaper protocol: every arm continues the **same m base model** (17 epochs from COCO on the joint dataset) for 6 epochs with one change in the added data, and is scored on the NOMAD validation split at 1920 px with flip. A third idea, shrinking NOMAD 10–50 m images to imitate farther drones (in the spirit of Scale Match), was tested at the same time. The main measure at that time was AP50 at 10–30 m; arms are compared in pairs that differ in one change only."));
C.push(CAP("Ablation of the data added in V1, at size m: NOMAD validation AP50 (%)"));
C.push(TABLE(["Arm (6 epochs from the m base)", "TN", "dan-2", "Shrink", "10–30 m", "All heights", "50 m", "70–90 m", "ForestPersons AP50"], [
  ["m base model (no fine-tune)", "–", "–", "–", "60.2", "40.9", "33.9", "24.2", "97.12"],
  ["TN + shrink", "✓", "–", "✓", "58.2", "40.6", "32.7", "26.3", "97.20"],
  ["TN + dan-2 + shrink", "✓", "✓", "✓", "60.9", "**42.9**", "**35.6**", "**28.8**", "96.98"],
  ["**TN + dan-2 (recipe of V1)**", "✓", "✓", "–", "**63.4**", "42.7", "32.9", "26.0", "97.08"],
], [27, 6, 7, 8, 9, 10, 8, 9, 16]));
C.push(NOTE("Validation NOMAD: 10 actors, 4,250 images. Paired differences and P(difference ≤ 0) are from 2,000 bootstrap draws over actors, as in Section 1.2. With only 10 validation actors, differences below about 4 points are not reliable, so these results show directions, not proofs."));
C.push(B("**dan-2 helps at every height.** With TN and shrinking fixed, adding dan-2 gives +2.7 AP50 at 10–30 m (P 0.15), +2.3 over all heights (P 0.07), +2.9 at 50 m and +2.5 at 70–90 m. The direction is the same everywhere, but no single value passes P < 0.05."));
C.push(B("**Shrinking trades near for far.** With TN and dan-2 fixed, shrinking adds +2.7 at 50 m (P 0.04) and +2.8 at 70–90 m (P 0.02) but loses 2.5 at 10–30 m. Because 10–30 m was the main range, **shrinking was not used in V1**."));
C.push(B("**TN alone is not isolated.** TN was always added together with another change (the planned TN-only arm was dropped to save quota). TN + shrink without pasted people does not help at 10–30 m (−1.9). The role of TN is to reduce false alarms on empty forest; on the empty validation and test images at score 0.5 and 10–30 m, the arms give 0.05–0.07 false alarms per image, so dan-2 does not add false alarms."));
C.push(B("**ForestPersons is unchanged** (96.98–97.20 AP50) in every arm."));
C.push(P("The recipe with the best 10–30 m result, TN + dan-2 without shrinking, was then trained at size l from COCO weights for 20 epochs and became V1. The same m arm is also the m model compared with V1 in Section IV.6. A clean l-size ablation (V1 without TN, without dan-2, and without both, with two seeds) is listed as future work in Section 3."));

C.push(H3("1.8 Examples"));
C.push(P("The figures below are taken from the error analysis of V1 (11/11). They show typical correct detections, misses and false alarms, and the difference between the pasted people of dan-2 (V1) and the mask cut-outs used by dan-4 (V2)."));
C.push(...FIG("fig7_v1_examples.png", "V1 on NOMAD test people who are at least 50 % visible, six frames per row from one video each (four test actors). Yellow corners: true box. Under each image: NOMAD visibility (%), box size in the 1920 px image, and the highest V1 score of a box that matches the person (IoU ≥ 0.5; 0.00 = no box). Green: found at the V1 operating threshold 0.115; red: missed."));
C.push(P("The first two rows are found in every frame, even at 10–20 px and next to a white building. The last two rows are missed although the person is clearly visible: in the shade of trees and among the shadows and colourful objects of a playground. This is the main type of miss behind the error budget of V1: 37 % of the misses at 10–50 m are people at least half visible, often in scenes that are rare in training (Section IV.4.6)."));
C.push(...FIG("fig8_v1_false_alarms.png", "False alarms of V1 on NOMAD validation frames (red box, no person there), with drone height and V1 score."));
C.push(P("Most false alarms are static objects that look like a standing person from above: a dark gap in a bush, a bench end, a dark object on a roof, a white pole with its shadow, a short post with a long shadow, a trunk in a puddle. Because the drone flies over the same place for many frames, the same object fires again and again: 91 % of the V1 false alarms on validation (score ≥ 0.25, far from any person) come from only 13 such objects. The empty forest images (TN) are meant to reduce this error."));
C.push(...FIG("fig9_pasted_people.png", "Real people and pasted people at 30 m. Row 1: real NOMAD training people. Row 2: dan-2 (used in V1), which pastes the whole box and leaves a visible rectangle. Rows 3–4: mask cut-outs from the preparation of dan-4 (V2): people cut along their outline with MobileSAM [5], from NOMAD 10 m frames shrunk to the 30 m scale (row 3) and from ForestPersons (row 4)."));
C.push(P("The rectangle around each dan-2 person (row 2) is a shortcut that the model can learn instead of the person, which is why dan-4 cuts people along their outline (rows 3–4) and adds empty pasted patches as negatives (Section IV.4.6). Rows 3–4 come from the preliminary set built while designing dan-4; dan-4 uses the same three sources and the same mask cut-outs, but its own images were generated on Kaggle and are not stored with the analysis files. Some masks are imperfect (row 4, dark edges), a remaining weakness of automatic cut-outs."));

'''
s = s.replace(anchor, new + anchor)
# references to later table: Table 20 -> Table 21
assert s.count("Table 20") == 1; s = s.replace("Table 20", "Table 21")
# 4.5 pointer to examples
a2 = "5,465 cut-outs of training actors are used."
assert s.count(a2) == 1; s = s.replace(a2, a2 + " Examples are shown in Figure 9 (Section VI.1.8).")
# Appendix C rows
a3 = '  ["m model of Section IV.6", "S3tnd"],'
assert s.count(a3) == 1
s = s.replace(a3, '  ["m model of Section IV.6; arm \\"TN + dan-2\\" of Table 20", "S3tnd"],\n  ["m base model of Section VI.1.7 (17 epochs from COCO)", "S3 (wandb yolo26m-p2-v5s3z)"],\n  ["Arms \\"TN + shrink\\" and \\"TN + dan-2 + shrink\\" of Table 20", "S3tz, S3tndz"],\n  ["Examples of Section VI.1.8", "error analysis of 11/11 (notebook 22), sheets test_easy, test_hard, fa_native, dan_vs_real_30m"],')
open(p, "w").write(s); print("ok")
