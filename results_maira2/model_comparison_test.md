# Base-model comparison (test, DR-038)

Explainability is credited to no row (E = 0), so mts_primary = 0.4*D + 0.3*R.

| stage | n_reports | bleu_4 | rouge_l | chexbert_micro_f1 | chexbert_macro_f1 | radgraph_f1 | hallucination_rate | ece | aurc_flag_v2 | flag_v2_rate | diagnostic | reliability | mts_primary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LLaVA-Med S0 | 734 | 0.0095 | 0.1506 | 0.1541 | 0.1151 | 0.0743 | 0.9137 | 0.1806 | — | — | 0.1142 | 0.4528 | 0.1815 |
| LLaVA-Med S1 (+RAG) | 734 | 0.1035 | 0.3053 | 0.3093 | 0.0892 | 0.2907 | 0.8481 | 0.1034 | — | — | 0.3000 | 0.5242 | 0.2773 |
| LLaVA-Med S3 (+RAG, +Unc.) | 734 | 0.1035 | 0.3053 | 0.3093 | 0.0892 | 0.2907 | 0.8481 | 0.0682 | 0.6287 | 0.1485 | 0.3000 | 0.5419 | 0.2826 |
| MAIRA-2 S0 | 734 | 0.0566 | 0.2404 | 0.4942 | 0.3545 | 0.2173 | 0.4823 | 0.0759 | — | — | 0.3557 | 0.7209 | 0.3586 |
| MAIRA-2 S0 (+Unc.) | 734 | 0.0566 | 0.2404 | 0.4942 | 0.3545 | 0.2173 | 0.4823 | 0.0390 | 0.4114 | 0.1880 | 0.3557 | 0.7394 | 0.3641 |
