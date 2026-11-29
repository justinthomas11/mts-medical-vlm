"""
S1 retrieval for an external cohort (DR-048): the IU TRAIN index with the DR-040 RAD-DINO + MedCPT hybrid
retriever and its val-selected alpha (results/rag_raddino/retrieval_tuning.json). Nothing is re-tuned.

Run with MTS_EXTERNAL_COHORT (and MTS_RESULTS_DIR) set: load_benchmark then holds the IU train rows plus the
external studies as "test". Embeddings are computed here (pooled RAD-DINO only, no patch tokens).
Writes <results_dir>/s1/retrieval_test.csv and retrieval_tuning.json.

Usage: MTS_EXTERNAL_COHORT=... MTS_RESULTS_DIR=results_chexpert/A python src/pipeline/external_retrieval.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import os

import numpy as np
import pandas as pd


def pooled_raddino(files, dcfg, batch_size: int = 16) -> np.ndarray:
    from src.models.rad_dino import DIM, RadDinoEncoder
    from src.pipeline.common import load_image

    enc = RadDinoEncoder()
    out = np.zeros((len(files), DIM), dtype=np.float32)
    for s in range(0, len(files), batch_size):
        imgs = [load_image(dcfg, f) for f in files[s: s + batch_size]]
        out[s: s + len(imgs)] = enc(enc.preprocess(imgs))["pooled"].float().cpu().numpy()
        if (s // batch_size) % 25 == 0:
            print(f"  RAD-DINO {s + len(imgs)}/{len(files)}", flush=True)
    return out


def main():
    from src.pipeline.common import load_benchmark, load_configs, path
    from src.rag.retriever import HybridRetriever
    from src.rag.text_encoder import MedCPTEncoder

    if not os.environ.get("MTS_EXTERNAL_COHORT"):
        raise SystemExit("set MTS_EXTERNAL_COHORT to the cohort CSV (DR-048)")
    dcfg, ecfg = load_configs()
    tuning = json.loads((PROJECT_ROOT / "results/rag_raddino/retrieval_tuning.json").read_text())
    alpha, k = float(tuning["selected_alpha"]), ecfg["rag"]["k"]
    df = load_benchmark(dcfg)
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    assert len(train) == 2566, f"IU train has {len(train)} rows, expected 2566"

    image = pooled_raddino(train["primary_image_filename"].tolist() + test["primary_image_filename"].tolist(), dcfg)
    enc = MedCPTEncoder()
    article = enc.encode_articles(train["clean_indication"].fillna("").tolist(), train["target_report"].fillna("").tolist())
    query = enc.encode_queries(test["clean_indication"].fillna("").tolist())
    retriever = HybridRetriever(train["uid"].values, image[: len(train)], article, alpha=alpha)
    uids, scores = retriever.search(image[len(train):], query, k=k)

    records = []
    for q, r_uids, r_scores in zip(test["uid"].values, uids, scores):
        rec = {"uid": int(q)}
        for j in range(k):
            rec[f"retrieved_uid_{j + 1}"] = int(r_uids[j])
            rec[f"score_{j + 1}"] = float(r_scores[j])
        records.append(rec)
    out = path(ecfg["paths"]["results_dir"]) / "s1"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out / "retrieval_test.csv", index=False)
    (out / "retrieval_tuning.json").write_text(json.dumps(
        {**tuning, "external_cohort": True, "note": "IU train index and IU-val alpha applied unchanged (DR-048)",
         "n_queries": int(len(test))}, indent=2))
    print(f"wrote {out / 'retrieval_test.csv'} ({len(records)} studies, alpha {alpha}, k {k})")


if __name__ == "__main__":
    main()
