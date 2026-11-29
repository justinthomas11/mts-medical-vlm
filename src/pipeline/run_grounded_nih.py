"""
Grounded MAIRA-2 reports for the NIH ChestX-ray14 boxed images (DR-044). GPU (Kaggle, FP16).

One greedy grounded report per image (frontal only, no indication: NIH has none), max 450 new tokens as on
the model card. Each sentence keeps its boxes mapped back to original pixels. Resumable: images already in
the output file are skipped.

Output: results/external/maira2_grounded_nih.jsonl  ({"image", "text", "sentences": [[sentence, [[x0,y0,x1,y1],...]], ...]})
Usage:  python src/pipeline/run_grounded_nih.py [--limit 3] [--deadline <unix time>]
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import time

import pandas as pd


def main():
    from PIL import Image

    from src.models.maira2 import MAIRA2_ID, Maira2Generator
    from src.pipeline.common import load_configs, path, set_seed
    from src.pipeline.eval_external_localization import NIH_TO_HEAD

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--deadline", type=float, default=None)
    args = ap.parse_args()
    dcfg, ecfg = load_configs()
    set_seed(dcfg["project"]["seed"])
    data_dir = path(dcfg["paths"]["nih_bbox_dir"])
    boxes = pd.read_csv(data_dir / "BBox_List_2017.csv").iloc[:, :6]
    boxes.columns = ["image", "label", "x", "y", "w", "h"]
    images = sorted(boxes[boxes["label"].isin(NIH_TO_HEAD)]["image"].unique())
    if args.limit:
        images = images[: args.limit]
    out_dir = path(ecfg["paths"]["results_dir"]) / "external"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ("maira2_grounded_nih" + (f"_limit{args.limit}" if args.limit else "") + ".jsonl")
    done = set()
    if out.exists():
        done = {json.loads(l)["image"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [im for im in images if im not in done]
    print(f"{len(images)} images, {len(done)} done, {len(todo)} to generate", flush=True)
    if not todo:
        return
    gen = Maira2Generator(MAIRA2_ID)
    with open(out, "a", encoding="utf-8") as f:
        for n, name in enumerate(todo):
            if args.deadline and time.time() > args.deadline:
                print(f"deadline reached after {n} images", flush=True)
                break
            img = Image.open(data_dir / "images" / name)
            t0 = time.perf_counter()
            text, sentences, info = gen.generate_grounded(img)
            f.write(json.dumps({"image": name, "width": img.size[0], "height": img.size[1], "text": text,
                                "sentences": [[s, [list(b) for b in bx]] for s, bx in sentences],
                                "latency_s": time.perf_counter() - t0, **info}) + "\n")
            f.flush()
            if info["parse_status"] != "ok":
                print(f"  {name}: parse {info['parse_status']} ({info['n_new_tokens']} new tokens)", flush=True)
            if n % 50 == 0:
                print(f"  {n + 1}/{len(todo)} | {name} | {sentences[:3]}", flush=True)


if __name__ == "__main__":
    main()
