# Phase-2 Research Completion Plan

## Phase A — Task-7 Evidence and Submission
- Collect integration-test evidence (18 tests passed).
- Collect freeze-v1 integrity evidence (63 files verified).
- Collect strict checkpoint-loading evidence (10 checkpoints).
- Collect final MA-versus-Concat test-results evidence.
- Document verified bugs, safeguards, and provenance limitations.
- Document implementation changes.
- Submit Task-7 evidence through LMS.
- Commit and push documentation and project changes.
- Verify backup in Google Drive.

## Phase B — Evidence Corrections and Research Analysis
### Class-name verification
- Verify the numeric-to-class-name mapping using the project class-check script.
- Confirm expected validation class counts.
- Use verified class names in all figures and paper tables.

### Cell-level bootstrap
- Check whether saved final test predictions are available.
- Perform cell-level bootstrap analysis if the necessary predictions exist.
- If predictions are unavailable, regenerate predictions using frozen checkpoints.
- Analyze all cells and the test set excluding the dominant cell.
- Document protocol deviations in TEST_PROTOCOL_ADDENDUM.md.
- Do not silently alter the frozen TEST_PROTOCOL.md.

### Research figures
Generate publication-quality figures from CSV outputs:
1. Overall research workflow.
2. Sentinel-1/Sentinel-2 fusion pipeline.
3. Original, masked, and availability-mask example.
4. Missing-aware architecture diagram.
5. MA versus Concat results with uncertainty.
6. Random missingness robustness.
7. Sensor-loss results.
8. Class-wise F1 comparison.
9. Row-normalized confusion matrices.
10. Validation versus test comparison.

Figures should be exported at 300 DPI in PNG and PDF formats.

## Phase C — Demonstration and Literature Review
- Prepare the Streamlit demonstration.
- Verify normal sensor availability.
- Test Sentinel-1 missing scenarios.
- Test Sentinel-2 missing scenarios.
- Test block missingness and manual masks.
- Use validation samples for demonstrations.
- Clearly state that the demonstration uses monthly features, not raw imagery.
- Prepare screenshots or a recording as fallback evidence.
- Identify and review five relevant IEEE papers.
- Prepare a literature comparison table.

## Phase D — Final Report and IEEE Paper
### Final report
Include:
- Verified class names.
- Cell-level bootstrap analysis.
- Publication-quality figures.
- Demonstration results.
- Limitations and protocol disclosures.

### IEEE paper
Prepare sections:
1. Abstract
2. Introduction
3. Related Work
4. Dataset and Spatial Split
5. Methodology
6. Experimental Setup
7. Results
8. Ablation Analysis
9. Limitations
10. Conclusion

### Research reporting principles
- Report the MA-versus-Concat results honestly.
- Do not claim Missing-Aware Fusion is superior.
- Explain that validation improvements did not consistently reproduce on test.
- Report Sentinel-2 dominance observed in this experimental setup.
- Do not claim generalization to unseen regions without supporting evidence.
- Treat untested explanations as hypotheses, not findings.
- Disclose synthetic missingness, checkpoint-selection condition,
  dominant test cell, bootstrap limitations, and d=76 provenance limitation.

## Phase E — Presentation and Final Freeze
- Prepare a 12-slide presentation.
- Prepare viva questions and concise answers.
- Create the final reproducibility documentation.
- Verify pinned dependencies and setup instructions.
- Verify data licensing.
- Create the final artifact manifest.
- Create the final Git tag.
- Back up final artifacts to Google Drive.

## Optional Extension
If all required tasks are completed early and time permits:
- Run additional spatial splits with seeds 43–45.
- Train and evaluate MA and Concat models on these splits.
- Treat repeated-split results as supplementary analysis.
- Keep the frozen seed-42 split as the primary evaluation.

## Completion Standard
The project is complete when evidence, analysis, figures, demo, report,
paper, presentation, reproducibility instructions, final Git state, and
backup are verified and organized.
