# Qualitative comparisons

Gallery images use the local course test split (1024 × 1024 pixels) and the Swin-Large runs in the project report. The three prediction columns are RGB Mask2Former (M0), the RGB-D DA-Fusion course baseline (M1), and the complete DPSeg configuration with the current candidate merge (M4).

- Scenes 202532007, 202577005, 202553006 and 202358007 use the full scenes, aligned crops and scores in `outputs/report_styles_v30/{assets,focus_assets,case_metrics.csv}`. Repeated crops of the same annotation are counted once.
- For 202596001 and 202436006, only the RGB frame and reference annotations came from `outputs/course_showcase_test_v1/cases/`. The three predictions were read by image ID from the full-test JSONL files identified in `outputs/report_styles_v30/sources.json`. Their file hashes match the evaluation records. The selected annotations are 20259600100014 (213 pixels) and 20243600600033 (5,896 pixels). The latter is a medium-size comparison.
- All crops use the selected GT's location. For each model, the displayed score is the maximum IoU of a complete predicted instance against that GT, among predictions scoring at least 0.50. The local overlay is shown at IoU ≥ 0.50. Full-frame instance colors are assigned separately in each panel.
- `dist/gallery-data.js` lists each image ID, annotation ID, crop bounds, GT area, model IoUs and asset URLs. `node render.mjs` generates the Chinese and English HTML, including the gallery for browsers with JavaScript switched off.
