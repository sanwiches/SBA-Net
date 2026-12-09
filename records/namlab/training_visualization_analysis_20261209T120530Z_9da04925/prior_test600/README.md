# B1/R1 qualitative diagnostics

- Test split: S-EOR test, 600 images.
- Four panels per case: Original / GT / B1 / R1.
- Prediction threshold for binary diagnostics: 128/255.
- GT foreground rule: pixel value strictly greater than 128/255, matching PySODMetrics 1.6.2.
- Per-image MAE compares predictions against this binarized GT; foreground recall, background false-positive rate, precision and IoU use the same mask.
- Case selection: largest per-image MAE changes, background false-positive changes, and foreground-recall changes.
- These thresholded per-image statistics are diagnostic ranking signals only. They do not replace or alter the official 600-image PySODMetrics 1.6.2 evaluation.
- No training, checkpoint loading, checkpoint modification, or prediction generation is performed by this script.

Files:
- per_image_diagnostics.csv: all 600 image-level diagnostic rows.
- selected_cases.csv: selected case IDs and selection reasons.
- cases/: four-panel Original/GT/B1/R1 images.
- summary.json: selection metadata and macro diagnostic means.
