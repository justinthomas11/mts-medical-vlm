# Full pipelines (test, DR-041)

Each model's Grad-CAM head is trained on its own image encoder. `*_center_prior`: the same row if the heatmap were a content-free centred Gaussian.

| stage | chexbert_micro_f1 | chexbert_macro_f1 | radgraph_f1 | hallucination_rate | ece | pointing_game | smr | aurc | diagnostic | reliability | explainability | mts_primary | mts_equal | mts_diagnostic_heavy | explainability_center_prior | mts_primary_center_prior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LLaVA-Med S0 | 0.1541 | 0.1151 | 0.0743 | 0.9137 | 0.1806 | — | — | — | 0.1142 | 0.4528 | 0.0000 | 0.1815 | 0.1890 | 0.1591 | — | — |
| LLaVA-Med S1 (+RAG) | 0.3093 | 0.0892 | 0.2907 | 0.8481 | 0.1034 | — | — | — | 0.3000 | 0.5242 | 0.0000 | 0.2773 | 0.2747 | 0.2849 | — | — |
| LLaVA-Med S2' (+CLIP Grad-CAM) | 0.3093 | 0.0892 | 0.2907 | 0.8481 | 0.1034 | 0.2029 | 0.1041 | — | 0.3000 | 0.5242 | 0.0607 | 0.2955 | 0.2950 | 0.2970 | 0.3137 | 0.3714 |
| LLaVA-Med S3' (+Unc., flag v2) | 0.3093 | 0.0892 | 0.2907 | 0.8481 | 0.0682 | 0.2029 | 0.1041 | 0.6287 | 0.3000 | 0.5419 | 0.0607 | 0.3008 | 0.3009 | 0.3005 | 0.3137 | 0.3767 |
| MAIRA-2 S0 | 0.4942 | 0.3545 | 0.2173 | 0.4823 | 0.0759 | — | — | — | 0.3557 | 0.7209 | 0.0000 | 0.3586 | 0.3589 | 0.3576 | — | — |
| MAIRA-2 S2' (+RAD-DINO Grad-CAM) | 0.4942 | 0.3545 | 0.2173 | 0.4823 | 0.0759 | 0.5797 | 0.2560 | — | 0.3557 | 0.7209 | 0.3540 | 0.4648 | 0.4769 | 0.4284 | 0.3137 | 0.4527 |
| MAIRA-2 S3' (+Unc., flag v2) | 0.4942 | 0.3545 | 0.2173 | 0.4823 | 0.0390 | 0.5797 | 0.2560 | 0.4114 | 0.3557 | 0.7394 | 0.3540 | 0.4703 | 0.4830 | 0.4321 | 0.3137 | 0.4582 |
