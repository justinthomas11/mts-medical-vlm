"""
GREEN clinical-error scoring of every system on the findings section (DR-045). GPU (Kaggle).

GREEN (Ostmeier et al., 2024; StanfordAIMI/GREEN-radllama2-7b) counts clinically significant errors of a
candidate report against a reference; score = matched findings / (matched + significant errors), 0 when
nothing matches. Same pairs as the findings-only evaluation (DR-037): reference = clean_findings of the
633 test patients that have one; candidate = the text before "IMPRESSION:" of each generated report.

Sharding: run one process per GPU with CUDA_VISIBLE_DEVICES set (GREEN starts torch.distributed whenever it
sees more than one GPU). Each shard appends to its own CSV in chunks and resumes after an interruption.

Usage:
  CUDA_VISIBLE_DEVICES=0 python src/evaluation/green_eval.py --system "MAIRA-2=results_maira2/s0/generations_test.jsonl" ... --shard 0 --n-shards 2
  python src/evaluation/green_eval.py --summarize --system ...          (merge shards, bootstrap; CPU)
Outputs: results/green/green_<split>_shard<k>.csv, results/green/green_<split>.json
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

GREEN_MODEL = "StanfordAIMI/GREEN-radllama2-7b"
ERROR_COLS = {
    "(a) False report of a finding in the candidate": "err_false_finding",
    "(b) Missing a finding present in the reference": "err_missing_finding",
    "(c) Misidentification of a finding's anatomic location/position": "err_location",
    "(d) Misassessment of the severity of a finding": "err_severity",
    "(e) Mentioning a comparison that isn't in the reference": "err_false_comparison",
    "(f) Omitting a comparison detailing a change from a prior study": "err_missing_comparison",
    "Matched Findings": "matched_findings",
}


def build_pairs(systems: Dict[str, Dict[int, str]], refs: Dict[int, str]) -> List[Tuple[str, int, str, str]]:
    """(system, uid, reference, candidate) for every patient that has a findings reference, in fixed order."""
    from src.evaluation.findings_only_eval import findings_section

    uids = sorted(set(refs).intersection(*[set(g) for g in systems.values()]))
    return [(name, u, refs[u], findings_section(gens[u])) for name, gens in systems.items() for u in uids]


def shard(pairs: List, k: int, n: int) -> List:
    return pairs[k::n]


def paired_bootstrap_mean(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"delta": float(a.mean() - b.mean()), "ci95": [float(lo), float(hi)], "p_value": float(min(p, 1.0))}


def summarize(df: pd.DataFrame, target: str) -> Dict:
    wide = df.pivot(index="uid", columns="system", values="green_score").dropna()
    out = {"n_patients": int(len(wide)), "systems": {}, f"{target}_minus": {}}
    for s in wide.columns:
        sub = df[df["system"] == s]
        out["systems"][s] = {"green_mean": float(wide[s].mean()),
                             **{c: float(sub[c].mean()) for c in ERROR_COLS.values() if c in sub}}
    if target in wide:
        for s in wide.columns:
            if s != target:
                out[f"{target}_minus"][s] = paired_bootstrap_mean(wide[target].to_numpy(), wide[s].to_numpy())
    return out


def load_green(model: str, output_dir: str, split_model: bool):
    """GREEN with its defaults. split_model: same weights/dtype/batch, but layers spread over all GPUs
    (device_map="auto") and GREEN's multi-GPU torch.distributed branch hidden by reporting one device."""
    import torch
    import green_score.green as gg

    if not split_model:
        return gg.GREEN(model, output_dir=output_dir)
    real_count = torch.cuda.device_count
    orig_load = gg.AutoModelForCausalLM.from_pretrained

    def load(*a, **k):
        torch.cuda.device_count = real_count  # accelerate must see every GPU to place layers
        try:
            # equal weight share per GPU (~13 GiB FP16 in total) so every GPU keeps room for the batch-8 KV cache
            share = {i: f"{int(13.6 * 1024 / real_count()) + 200}MiB" for i in range(real_count())}
            return orig_load(*a, **{**k, "device_map": "auto", "max_memory": share})
        finally:
            torch.cuda.device_count = lambda: 1

    gg.AutoModelForCausalLM = type("AutoSplit", (), {"from_pretrained": staticmethod(load)})
    torch.cuda.device_count = lambda: 1  # stays patched: GREEN re-checks it in infer()
    scorer = gg.GREEN(model, output_dir=output_dir)
    print("GREEN layers on devices:", sorted({str(p.device) for p in scorer.model.parameters()}), flush=True)
    return scorer


def main():
    from src.evaluation.findings_only_eval import findings_references
    from src.evaluation.evaluate_stage import load_generations
    from src.pipeline.common import load_benchmark, load_configs, path

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--system", action="append", required=True, help='"NAME=path/to/generations_<split>.jsonl"')
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="first N pairs of this shard (smoke test)")
    ap.add_argument("--model", default=GREEN_MODEL)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--target", default="MAIRA-2")
    ap.add_argument("--max-chunks", type=int, default=None,
                    help="stop after N chunks; the notebook restarts the process (GPU memory grows across chunks)")
    ap.add_argument("--split-model", action="store_true",
                    help="one model copy split over all visible GPUs (fp16 7B + batch 8 does not fit one 15 GB T4)")
    args = ap.parse_args()
    dcfg, ecfg = load_configs()
    out_dir = path(ecfg["paths"]["results_dir"]) / "green"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.summarize:
        df = pd.concat([pd.read_csv(f) for f in sorted(out_dir.glob(f"green_{args.split}_shard*.csv"))])
        names = [s.split("=", 1)[0] for s in args.system]
        df = df[df["system"].isin(names)].drop_duplicates(["system", "uid"])
        res = {"split": args.split, "model": args.model, "reference": "clean_findings only (DR-037)",
               **summarize(df, args.target)}
        (out_dir / f"green_{args.split}.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return

    processed = load_benchmark(dcfg)   # IU rows; with MTS_EXTERNAL_COHORT also the external cohort (DR-053)
    systems = {}
    for spec in args.system:
        name, p = spec.split("=", 1)
        systems[name] = {r["uid"]: r["generated_report"] for r in load_generations(path(p))}
    common = sorted(set.intersection(*(set(g) for g in systems.values())))
    refs = findings_references(processed, common)
    pairs = shard(build_pairs(systems, refs), args.shard, args.n_shards)
    tag = f"_limit{args.limit}" if args.limit else ""
    out = out_dir / f"green_{args.split}_shard{args.shard}{tag}.csv"
    # pairs scored in ANY full shard file are skipped, so a later run with an extra system (which re-shards the
    # pairs) only scores the new system's pairs
    prev_files = [out] if args.limit else [f for f in out_dir.glob(f"green_{args.split}_shard*.csv") if "limit" not in f.name]
    done = set()
    for f in prev_files:
        if f.exists():
            prev = pd.read_csv(f)
            done |= set(zip(prev["system"], prev["uid"]))
    todo = [p for p in pairs if (p[0], p[1]) not in done][: args.limit]
    print(f"shard {args.shard}/{args.n_shards}: {len(pairs)} pairs, {len(done)} done, {len(todo)} to score", flush=True)
    if not todo:
        return
    import torch

    scorer = load_green(args.model, str(out_dir / f"tmp_shard{args.shard}"), args.split_model)
    import gc

    starts = list(range(0, len(todo), args.chunk))[: args.max_chunks]
    for i in starts:
        batch = todo[i:i + args.chunk]
        refs_b = [p[2] for p in batch]
        hyps_b = [p[3] if p[3].strip() else "No findings reported." for p in batch]
        oom = False
        try:
            _, _, scores, _, rdf = scorer(refs_b, hyps_b)
        except torch.OutOfMemoryError:
            oom = True
        if oom:
            # retry outside the except block, so the failed batch's tensors (held by the traceback) are freed;
            # rare very long generations: redo this chunk one pair at a time and log which pairs needed it
            gc.collect()
            torch.cuda.empty_cache()
            scorer.batch_size = 1
            _, _, scores, _, rdf = scorer(refs_b, hyps_b)
            scorer.batch_size = 8
            with open(out_dir / f"green_{args.split}_batch1_fallback.csv", "a") as fh:
                fh.writelines(f"{p[0]},{p[1]}\n" for p in batch)
            print(f"  shard {args.shard}: OOM at batch 8, chunk redone at batch 1", flush=True)
        rows = pd.DataFrame({"system": [p[0] for p in batch], "uid": [p[1] for p in batch],
                             "green_score": scores, "empty_candidate": [not p[3].strip() for p in batch],
                             "green_analysis": rdf["green_analysis"].tolist()})
        for src_col, dst_col in ERROR_COLS.items():
            if src_col in rdf:
                rows[dst_col] = rdf[src_col].tolist()
        rows.to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"  shard {args.shard}: {min(i + args.chunk, len(todo))}/{len(todo)}", flush=True)
        del rdf, scores
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
