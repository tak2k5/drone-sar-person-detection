p='body3.js'; s=open(p).read()
def rep(a,b,cnt=1):
    global s
    n=s.count(a); assert n==cnt,(n,a[:80]); s=s.replace(a,b)
def cut(start,end):
    """remove text from start marker (inclusive) to end marker (exclusive), return removed"""
    global s
    i=s.index(start); j=s.index(end,i); t=s[i:j]; s=s[:i]+s[j:]; return t

# ---------- intro: plain-language guide
rep('''C.push(P("This part describes the two versions of the detector chosen from all runs made since the start of the project, the techniques they use, how they were trained and how they were evaluated. It is written for team members who did not follow the runs: each version is described by its techniques and its training configuration, not by its run name (run names are only in Appendix C, so that every number can be traced back to its Weights & Biases run)."));''',
'''C.push(P("This part describes the two versions of the person detector chosen from all runs made since the start of the project: what they are, which techniques they use, how they were trained and how they were evaluated. It is written for readers who did not follow the experiments. Each version is described by its techniques and settings, not by its internal run name; run names appear only in Appendix C, so that every number can be traced back to its experiment log."));''')
rep('''C.push(P("**Naming.** These versions are not the team's earlier \\"v1\\" (YOLOv11n-P2 at 1280 px, 30 epochs), which is called **\\"team v1 (YOLOv11n-P2)\\"** whenever it is mentioned. \\"Team's report\\" means the baseline report of the team (YOLOv11n, DINO and team v1)."));''',
'''C.push(P("**Naming.** These versions are not the team's earlier \\"v1\\" (YOLOv11n-P2 at 1280 px, 30 epochs), which is called **\\"team v1 (YOLOv11n-P2)\\"**. \\"Team's report\\" means the team's baseline report (YOLOv11n [3], DINO [12] and team v1)."));
C.push(P("**How to read this part.** Section 1 states the goal and the terms used. Section 2 gives the two versions at a glance and why they were chosen. Sections 3 and 4 describe the data and the techniques. Section 5 explains why this data pipeline is used, Section 6 why the model size is l, Section 7 the exact training settings and Section 8 how results are measured. All results are in Part VI."));''')

# ---------- glossary after main score paragraph
rep('''C.push(P("The main score is **NOMAD AP50 at 10–50 m**. AP, AP50, AP75 and AR of [1], and breakdowns by distance and visibility, are reported for both sources."));''',
'''C.push(P("The main score is **NOMAD AP50 at 10–50 m**. AP, AP50, AP75 and AR as defined in [1], and breakdowns by distance and visibility, are reported for both sources. Table 1 explains the terms used throughout."));
C.push(CAP("Terms used in this report"));
C.push(TABLE(["Term", "Meaning"], [
  ["AP, AP50, AP75", "average precision (area under the precision–recall curve), in %. AP50: a detection counts as correct if its box overlaps the true box by IoU ≥ 0.5; AP75: IoU ≥ 0.75; AP: mean over IoU 0.50 to 0.95 [7]. Higher is better."],
  ["AR", "average recall with at most 100 detections per image: the share of people found, averaged over IoU 0.50 to 0.95 [7]."],
  ["IoU", "intersection over union: overlap area of two boxes divided by the area of their union."],
  ["Actor", "one person filmed in NOMAD; the NOMAD splits are made by actor, so test people are never seen in training."],
  ["le2m", "label used for all ForestPersons images in the distance tables (images taken close to the ground), as in the team's report."],
  ["v20, v40, v70, v100", "visibility groups: about 20, 40, 70 and 100 % of the person is visible."],
  ["TN image", "true negative: a real forest image without any person, used to teach the model not to fire."],
  ["dan-2, dan-4", "two generations of training images in which people are cut out and pasted on empty forest backgrounds (\\"dán\\" = paste); Sections 4.5 and 4.6."],
  ["P2 head", "an extra detection output at stride 4 for very small objects (Section 4.1)."],
  ["Fine-tune", "continue training an already trained model for a few epochs, usually with a lower learning rate."],
  ["WBF", "Weighted Box Fusion [4]: merges the boxes of several models (or of a flipped image) into one set."],
  ["Twin pair", "copies of the V2 models trained without the validation actors, used for every validation number of V2 (Section 4.8)."],
  ["Bootstrap P", "probability that a difference is ≤ 0, estimated by resampling the actors 2,000 times [13]; P < 0.05 is read as significant."],
], [20, 80]));''')

# ---------- data: move complete-test-set section into 3 (as 3.3), comparability goes to VI.1.3
t54=cut('C.push(H3("5.4 Complete test sets and comparability with the papers"));','C.push(H3("5.5 Conclusion"));')
rep('C.push(H3("5.5 Conclusion"));','C.push(H3("5.4 Conclusion"));')
new33='''C.push(H3("3.3 Complete test sets"));
C.push(P("The test sets keep every test case of the source datasets, so the scores are not raised by leaving hard cases out:"));
C.push(B("**ForestPersons:** the complete test split of [1] (58 videos), 10,538 of its 10,553 images; the 15 missing images are exact duplicates. No box is deleted for being small, hidden or hard: only certain duplicate boxes are removed, and uncertain boxes become ignore regions (18 in the test split), which are neither rewarded nor penalised. Because the split and the metrics are those of [1], the ForestPersons scores can be compared with the numbers published in [1] (Section VI.1.3)."));
C.push(B("**NOMAD:** every frame with a person of the 20 test actors is kept (8,471 images, 8,455 boxes), at every distance and visibility, including the smallest and most hidden people; 271 crowd boxes are ignore regions. The actor split is this work's own: [2] reports its results mainly as plots and does not fix a test split, so NOMAD scores can be compared with [2] in definition (same kind of images, distances and visibility levels) but not as an identical test set."));
'''
rep('C.push(H2("4. Techniques of the Two Versions"));', new33+'C.push(H2("4. Techniques of the Two Versions"));')
rep('''C.push(B("**Integrity checks.** Each run records''','''C.push(B("**Integrity checks.** Each run records''')
rep("(1) the complete ForestPersons test split of [1] (10,538 images) is 7 times larger than the team's subset, keeps every hard case and is directly comparable with the paper (Section 5.4);",
    "(1) the complete ForestPersons test split of [1] (10,538 images) is 7 times larger than the team's subset, keeps every hard case and is comparable with the paper (Section 3.3);")
rep("(2) the 20-actor NOMAD test gives tighter actor-level confidence intervals; ","(2) the 20-actor NOMAD test (against 15) gives tighter confidence intervals; ")

# ---------- techniques: accuracy + citations
rep('''C.push(P("YOLO26 [3] is the latest Ultralytics detector family''','''C.push(P("YOLO26 [3] is the latest Ultralytics detector family''')
rep('The **P2 variant** adds a fourth head at stride 4 (4 × 4 pixels per cell), fed by an extra upsampling path in the neck, so a small person covers several cells.',
    'The **P2 variant** adds a fourth head at stride 4 (4 × 4 pixels per cell), fed by an extra upsampling path in the neck, so a small person covers several cells; an extra high-resolution head is a common way to detect tiny objects in drone images [14].')
rep('Training on whole 1920 px images does not fit in the memory of a T4 GPU for an l model, and shrinking',
    'Training an l model on whole 1920 px images needs much more GPU memory and time than a T4 GPU offers, and shrinking')
rep('Both versions therefore train on **960 × 960 crops cut from the 1920 px image without resizing**:',
    'Both versions therefore train on **960 × 960 crops cut from the 1920 px image without resizing**, the same idea as slicing-based training for small objects [15]:')
rep('mosaic (four crops in one image), left-right flip','mosaic (four crops in one image) [16], left-right flip')
rep('Every NOMAD image in the original dataset contains exactly one person, so the model never learns what a forest without people looks like and fires on trunks, stones and shadows. NOMAD frames in which the actor has walked out of the image are real forest images without people.',
    'Each NOMAD video follows one actor, so every labelled NOMAD training image contains a person; without empty images the model rarely sees a forest without people and fires on trunks, stones and shadows. The NOMAD frames in which the actor has walked out of the image are real forest images without people.')
rep('''C.push(P("The training set has only 70 NOMAD actors. The model learns these people and their clothes rather than the general look of a small person in a forest: its score on training images is about 34 points above its score on new people (Figure 6). Pasting people''',
    '''C.push(P("The training set has only 70 NOMAD actors, and the model learns these people better than people in general (Section VI.1.6). Pasting people''')
rep('People are cut out with MobileSAM [5] masks (the true outline of the body, not a rectangle) and pasted with soft edges,',
    'People are cut out with MobileSAM [5] masks (the true outline of the body, not a rectangle) and pasted with soft edges, as in mask-based copy-paste augmentation [17],')
rep('unlabelled person-like objects from COCO are added as distractors.','unlabelled person-like objects cut from COCO images [7] are added as distractors.')
rep('the true outline of the body, not a rectangle) and pasted','the true outline of the body, not a rectangle) and pasted')
rep('On NOMAD images, each model also predicts on the left-right flipped image, and the two sets of boxes are merged by WBF in the same way.',
    'On NOMAD images, each model also predicts on the left-right flipped image, and the two sets of boxes are merged by WBF in the same way (test-time augmentation, as in [4]).')
rep('Because the main limit is the number of distinct people, the **10 NOMAD validation actors','Because the main limit is the number of distinct people (Section VI.1.6), the **10 NOMAD validation actors')

# ---------- model size: careful wording
rep('Smaller sizes (n, s) were not kept for the final runs because far people need capacity at high resolution: the n-size team v1 reaches only 9.1 AP at 50 m and 1.9 AP at 90 m in the team\'s report.',
    'Smaller sizes (n, s) were not trained in this work; the team\'s n-size model (team v1) reaches only 9.1 AP at 50 m and 1.9 AP at 90 m in the team\'s report, which suggests (but does not prove, since its training also differs) that small models struggle with far people.')
rep('''C.push(B("**The problem is the data, not the capacity.** The training score of V1 is about 34 points above its validation score (Figure 6): the model already has enough capacity to memorise its training people. A larger x model would raise memorisation and cost more than it would add, so l is the best trade-off."));''',
    '''C.push(B("**The limit is the data, not the capacity.** V1 already scores about 34 points higher on its training people than on new people (Section VI.1.6), so it has enough capacity to fit its data. A larger x model is therefore not expected to add much on new people, while it would cost more; this expectation was not tested."));''')

# ---------- training config citations
rep('["Mixed precision, seed", "AMP on, seed 0", "Ultralytics"],','["Mixed precision, seed", "automatic mixed precision [18] on, seed 0", "Ultralytics"],')
rep('C.push(P("Both versions run in Ultralytics 8.4 [3] on Kaggle with two T4 GPUs (DistributedDataParallel).','C.push(P("Both versions run in Ultralytics 8.4 [3] on Kaggle with two T4 GPUs (PyTorch DistributedDataParallel [19]).')
rep('Two systems are compared by a **paired bootstrap over actors** (2,000 resamples','Two systems are compared by a **paired bootstrap over actors** [13] (2,000 resamples')
rep('All runs use Kaggle notebooks with two NVIDIA T4 GPUs (16 GB each). ','')

# ---------- VI: remove paper comparison from 1.1, put in 1.3
rep(' On the ForestPersons test split of [1], the paper reports for example 65.6 AP for YOLOv11n, 65.3 for DINO and 66.3 for Deformable R-CNN (Table 3 of [1]); both versions are about 4 AP higher, with the caveat that our labels are cleaned, our models are larger and use the 1920 px image.','')
rep('["YOLO26s, COCO weights, not trained"','["YOLO26s [3], COCO weights, not trained"')
rep('["Faster R-CNN v2, COCO, not trained"','["Faster R-CNN v2 [10], COCO, not trained"')
rep('["RF-DETR-S, COCO, not trained"','["RF-DETR-S [11], COCO, not trained"')
rep('C.push(H3("1.3 Comparison with the team\'s report"));','C.push(H3("1.3 Comparison with the team\'s report and the dataset paper"));')
rep("The team's report gives test results of YOLOv11n, DINO and team v1 (YOLOv11n-P2) on the team's test set. **The test sets are not the same**: the team's test set has 1,444 ForestPersons images and 15 NOMAD actors; ours has the full ForestPersons test split of [1] (10,538 images) and 20 other NOMAD actors, and the NOMAD images are processed differently (Section 5.1).",
    "Two references are used. **(a) The ForestPersons paper [1]** reports YOLOv11n and DINO on the same ForestPersons test split as this work (Section IV.3.3), so that comparison is direct. **(b) The team's report** gives test results of YOLOv11n, DINO and team v1 on the team's test set, which is **not the same test set**: it has 1,444 ForestPersons images and 15 NOMAD actors; ours has the complete ForestPersons test split (10,538 images) and 20 other NOMAD actors, and the NOMAD images are processed differently (Section IV.5.1).")
rep("The comparison below is therefore **indicative**, and it only uses metrics defined in the same way on both sides: each source separately, each drone distance, and each visibility group with the team's grouping.",
    "The comparison with the team's report is therefore **indicative**, and it only uses metrics defined in the same way on both sides: each source separately, each drone distance, and each visibility group with the team's grouping.")
rep('"Paper [1] (same ForestPersons test split as this work)",','"ForestPersons paper [1] (same ForestPersons test split as this work)",')
rep("Against the paper's own numbers on the same ForestPersons test split, both versions are higher in AP, AP50 and AP75; only the AR of DINO (77.7) is above ours (75.4–75.5).",
    "**Against the ForestPersons paper [1]** on the same test split, both versions are about 4 AP higher (69.6–69.8 against 65.6 for YOLOv11n and 65.3 for DINO) and higher in AP50 and AP75; only the AR of DINO (77.7) is above ours (75.4–75.5). Our labels are cleaned and our models are larger and use the 1920 px image, which partly explains the difference.")

# ---------- distance text precision
rep("it is plausibly due to the validation actors, seen at every height.","since dan-4 adds no people there, this part of the gain plausibly comes from the validation actors, who are seen at every height.")
rep("At 70–90 m, where dan-4 adds no people, the gain is smaller (+1.8 AP50 on test, not significant, and −0.4 on validation); since","At 70–90 m the gain is smaller and not reliable (+1.8 AP50 on test, not significant, and −0.4 on validation);")

# ---------- training behaviour: central place for the 'few distinct people' finding
rep("The validation score of V1 gains only about 1 point after epoch 15 (44.0 → 45.3 AP50) while the training score reaches about 80. The gap of about 34 points shows that the model recognises the people it has seen much better than new people: it is limited by the number of distinct people, not by training length.",
    "This is the main finding about what limits both versions. The validation score of V1 gains only about 1 point after epoch 15 (44.0 → 45.3 AP50) while the training score reaches about 80. The gap of about 34 points means that the model recognises the people it has seen much better than new people (it partly memorises the 70 training actors): it is limited by the number of distinct people, not by training length.")

# ---------- discussion: dedupe
rep('''C.push(B("**Few distinct people.** The training / validation gap of about 34 AP50 points remains in both versions (Figure 6)."));''',
    '''C.push(B("**Few distinct people.** The gap of about 34 AP50 points between training and new people remains in both versions (Section 1.6)."));''')
rep('''C.push(B("**Use of the test set.** V1 was trained after an earlier system had been tested, test samples were viewed before dan-4 was designed, one condition of the dan-4 rule was dropped after the fact, and the selection criteria of Section IV.2 were written after the test scores were known (Section IV.2)."));''',
    '''C.push(B("**Use of the test set.** Some decisions were made after test numbers had been seen; they are listed under Disclosures in Section IV.2.3, and they may make the test gains slightly optimistic."));''')
rep('''C.push(B("**Image processing.** The NOMAD gap of the joint pipeline in Section IV.5.2 is not yet explained."));''',
    '''C.push(B("**Image processing.** In the same-configuration comparison the joint pipeline was 3.8 AP lower on NOMAD; the cause is not yet separated (Section IV.5.2)."));''')
rep('''C.push(B("Report false alarms on empty images next to AP, and focus the next runs on generalisation to new people, not on longer training."));''',
    '''C.push(B("Report false alarms on empty images next to AP for every system. The next steps for new people and hidden people are in Section 4."));''')
rep("The main limit of V1 and V2 is the small number of distinct people (Section 1.6); procedural","The main limit of V1 and V2 is the small number of distinct people (Section 1.6). Procedural")

# ---------- disclosures heading so it can be referenced
rep('C.push(P("**Why V1.**','C.push(H3("2.4 Why these two versions"));\nC.push(P("**Why V1.**')
rep('C.push(P("**Disclosures.** (1)','C.push(P("**Disclosures (honest reporting).** (1)')

# ---------- references
rep('''  "[10] MPFB: MakeHuman plugin for Blender. https://static.makehumancommunity.org/mpfb.html.",''',
'''  "[10] Ren, S., He, K., Girshick, R. and Sun, J. (2015). Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. NeurIPS 2015.",
  "[11] Roboflow (2025). RF-DETR: a real-time detection transformer. https://github.com/roboflow/rf-detr.",
  "[12] Zhang, H., Li, F., Liu, S., Zhang, L., Su, H., Zhu, J., Ni, L. M. and Shum, H.-Y. (2023). DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection. ICLR 2023.",
  "[13] Efron, B. and Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.",
  "[14] Zhu, X., Lyu, S., Wang, X. and Zhao, Q. (2021). TPH-YOLOv5: Improved YOLOv5 Based on Transformer Prediction Head for Object Detection on Drone-Captured Scenarios. ICCV Workshops 2021.",
  "[15] Akyon, F. C., Altinuc, S. O. and Temizel, A. (2022). Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection. ICIP 2022.",
  "[16] Bochkovskiy, A., Wang, C.-Y. and Liao, H.-Y. M. (2020). YOLOv4: Optimal Speed and Accuracy of Object Detection. arXiv:2004.10934.",
  "[17] Ghiasi, G., Cui, Y., Srinivas, A., Qian, R., Lin, T.-Y., Cubuk, E. D., Le, Q. V. and Zoph, B. (2021). Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation. CVPR 2021.",
  "[18] Micikevicius, P., et al. (2018). Mixed Precision Training. ICLR 2018.",
  "[19] Li, S., et al. (2020). PyTorch Distributed: Experiences on Accelerating Data Parallel Training. VLDB 2020.",
  "[20] Raistrick, A., et al. (2023). Infinite Photorealistic Worlds Using Procedural Generation (Infinigen). CVPR 2023.",
  "[21] MakeHuman Community. MPFB: MakeHuman plugin for Blender. https://github.com/makehumancommunity/mpfb2.",
  "[22] Rebuffi, S.-A., Bilen, H. and Vedaldi, A. (2017). Learning Multiple Visual Domains with Residual Adapters. NeurIPS 2017.",
  "[23] Zhou, K., Yang, Y., Qiao, Y. and Xiang, T. (2021). Domain Generalization with MixStyle. ICLR 2021.",''')
rep('''  "[9] Raistrick, A., et al. (2023). Infinite Photorealistic Worlds Using Procedural Generation (Infinigen). CVPR 2023.",\n''','''  "[9] Goyal, P., et al. (2017). Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour. arXiv:1706.02677.",\n''')
rep('["Scenes and people", "Infinigen forest scenes [9], procedural human models from MPFB [10]"]','["Scenes and people", "Infinigen forest scenes [20], procedural human models from MPFB [21]"]')
rep("Two changes were already tested: context adapters on the P2 and P3 outputs of the neck (+0.3 AP50 in a fine-tune, not significant) and MixStyle in the backbone (failed its rule).",
    'Two changes were already tested: small residual \\"context adapters\\" [22] on the P2 and P3 outputs of the neck (+0.3 AP50 in a fine-tune, not significant) and MixStyle [23], a feature-style mixing layer in the backbone (it failed its rule).')
rep("(2) start every new block so that its output is zero at the start (as for the adapters),","(2) start every new block so that its output is zero at the start (zero-initialised residual branch [9], as for the adapters),")
rep('["As above + MixStyle", "1 × l", "56.4", "54.6"],','["As above + MixStyle [23]", "1 × l", "56.4", "54.6"],')

# ---------- table number refs (glossary adds 1)
for a,b in [("joint dataset (Table 3), with NOMAD","joint dataset (Table 4), with NOMAD"),("Table 4 summarises which version","Table 5 summarises which version"),("(Table 8, Figure 2)","(Table 9, Figure 2)"),("Tables 9 and 10 list","Tables 10 and 11 list"),("Table 19 summarises the package","Table 21 summarises the package")]:
    rep(a,b)
open(p,'w').write(s)
