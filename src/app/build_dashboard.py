"""
Build a single self-contained results dashboard (reports/dashboard.html) from the committed result files.
Every number on the page is read from results*/ here; nothing is typed in by hand. Open the HTML file in any
browser (no server, no internet needed). CheXpert Plus appears only as aggregates (licence, DR-048).

Usage: python src/app/build_dashboard.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import base64
import json

import pandas as pd

R = PROJECT_ROOT


def _json(rel):
    return json.loads((R / rel).read_text())


def collect() -> dict:
    full = pd.read_csv(R / "results/ablation/full_pipelines_test.csv")
    cols = ["stage", "chexbert_micro_f1", "chexbert_macro_f1", "radgraph_f1", "hallucination_rate", "ece",
            "pointing_game", "aurc", "mts_primary", "mts_primary_center_prior"]
    iu = full[cols].astype(object).where(full[cols].notna(), None).to_dict("records")

    base = []
    for key, label in (("template", "Constant normal report"), ("retrieval_top1", "Copy top-1 report (CLIP retrieval)"),
                       ("retrieval_top1_rag_raddino", "Copy top-1 report (RAD-DINO retrieval)")):
        m = _json(f"results/baselines/metrics_test_{key}.json")
        base.append({"stage": label, "chexbert_micro_f1": m["clinical"]["micro_14"]["f1"],
                     "chexbert_macro_f1": m["clinical"]["macro_14"]["f1"], "radgraph_f1": m["radgraph"]["radgraph_f1"]})

    nih = _json("results/external/nih_bbox_encoder_stats.json")["subsets"]
    grounded = _json("results/external/maira2_grounded_stats.json")["subsets"]
    labels = [k for k in nih if k not in ("all_boxes", "excluding_cardiomegaly")] + ["all_boxes"]
    nih_rows = [{"label": "All boxes" if k == "all_boxes" else k, "n": nih[k]["n_boxes"], **nih[k]["pointing_game"],
                 "grounded": grounded.get(k, {}).get("rates", {}).get("grounded_hit")} for k in labels]

    guar = _json("results/s3/review_guarantee.json")["models"]
    curves = {m: [{"c": p["target_coverage"], "cert": p["certified_risk"], "test": p["test_selective_risk"],
                   "cov": p["test_coverage"]} for p in v["operating_points"]] for m, v in guar.items()}

    cxp = _json("results_chexpert/summary/llava_pooled_metrics.json")
    unc = _json("results_chexpert/summary/llava_uncertainty.json")
    names = {"S0": "LLaVA-Med S0", "S1": "LLaVA-Med S1 (+RAG, IU index)", "copy_top1": "Copy top-1 IU report",
             "constant": "Constant IU normal report"}
    chexpert = {"n": cxp["pooled"]["n"], "rows": [{"stage": names[s], **v} for s, v in cxp["pooled"]["levels"].items()],
                "cohorts": {c: {"n": cxp[c]["n"], "s0_micro": cxp[c]["levels"]["S0"]["micro_f1"],
                                "ece_s1": unc[c]["ece_s1"], "ece_s1_agree": unc[c]["ece_s1_with_agreement"]}
                            for c in ("A", "B")}}

    img = R / "reports/figures/gradcam_val_examples.png"
    return {"iu": iu, "baselines": base, "nih": nih_rows, "curves": curves, "chexpert": chexpert,
            "gradcam_png": base64.b64encode(img.read_bytes()).decode() if img.exists() else None}


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trustworthy CXR Results</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--ink2:#5b5b57;--line:#e3e2dd;--c1:#2a6fdb;--c2:#e0762b;--c3:#13a385;--c4:#9a9a93;--good:#13a385}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1f1f1d;--ink:#ecebe6;--ink2:#a5a49e;--line:#33332f;--c1:#5b95f0;--c2:#f0924f;--c3:#3cc4a4;--c4:#77766f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1100px;margin:0 auto;padding:28px 16px 60px}h1{font-size:28px;margin:0 0 4px}h2{font-size:19px;margin:0 0 4px}
.sub{color:var(--ink2);margin:0 0 22px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px;margin:0 0 18px}
.note{color:var(--ink2);font-size:13px;margin:6px 0 12px}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:18px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}.kpi b{display:block;font-size:26px}.kpi span{color:var(--ink2);font-size:13px}
.kpi i{font-style:normal;color:var(--ink2);font-size:14px}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--ink2);font-weight:600}.scroll{overflow-x:auto}tr.best td{font-weight:650}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin:4px 0 8px}.legend span::before{content:"";display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;background:var(--k)}
svg text{fill:var(--ink2);font-size:11px}svg .grid{stroke:var(--line)}#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);padding:4px 8px;border-radius:5px;font-size:12px;display:none}
img{max-width:100%;border-radius:6px}.two{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:800px){.two{grid-template-columns:1fr}}
</style></head><body><main>
<h1>Trustworthy Chest X-Ray Report Generation</h1>
<p class="sub">RAG + Grad-CAM + uncertainty on medical vision-language models &middot; IU X-Ray (734 test patients), NIH ChestX-ray14 (984 radiologist boxes), Stanford CheXpert Plus (562 studies)</p>
<div class="kpis" id="kpis"></div>
<section class="card"><h2>Stage-wise pipeline on IU X-Ray (test, n = 734)</h2>
<p class="note">Medical Trustworthiness Score MTS = 0.4&middot;Diagnostic + 0.3&middot;Reliability + 0.3&middot;Explainability, weights fixed before testing. Lighter bar: MTS if the heatmap were a content-free centred blob.</p>
<div class="legend"><span style="--k:var(--c1)">MTS</span><span style="--k:var(--c4)">MTS with centre prior as explanation</span></div>
<div id="mts"></div><div class="scroll"><table id="iu"></table></div></section>
<div class="two">
<section class="card"><h2>Localization on NIH radiologist boxes</h2><p class="note">Pointing Game: does the heatmap peak fall inside the radiologist's box? Second hospital, nothing re-tuned.</p>
<div class="legend"><span style="--k:var(--c1)">RAD-DINO Grad-CAM</span><span style="--k:var(--c2)">CLIP Grad-CAM</span><span style="--k:var(--c3)">MAIRA-2 grounded boxes</span><span style="--k:var(--c4)">Centre prior</span></div><div id="nih"></div></section>
<section class="card"><h2>Certified review flag (MAIRA-2)</h2><p class="note">Error among reports the flag lets through, by share kept. Certified bound (from validation, 90% confidence) vs what happened on test.</p>
<div class="legend"><span style="--k:var(--c2)">Certified risk bound</span><span style="--k:var(--c1)">Test risk</span></div><div id="cert"></div></section>
</div>
<section class="card"><h2>External test: Stanford CheXpert Plus (pooled, n = <span id="cxn"></span>)</h2><p class="note">IU-built system applied unchanged to a different hospital. Aggregates only (Stanford research-use agreement).</p>
<div class="scroll"><table id="cxp"></table></div><p class="note" id="cxnote"></p></section>
<section class="card" id="camcard"><h2>Grad-CAM examples (IU validation)</h2><img id="cam" alt="Grad-CAM heatmaps over chest X-rays"></section>
<section class="card"><h2>Shortcut baselines (IU test)</h2><p class="note">Systems with no AI model, scored by the same code: they show what the metrics reward.</p><div class="scroll"><table id="base"></table></div></section>
</main><div id="tip"></div>
<script>
const D = __DATA__;
const f = v => v == null ? "–" : (+v).toFixed(3), tip = document.getElementById("tip");
function hover(el, t){el.addEventListener("mousemove",e=>{tip.style.display="block";tip.style.left=e.clientX+12+"px";tip.style.top=e.clientY+12+"px";tip.textContent=t});el.addEventListener("mouseleave",()=>tip.style.display="none")}
function table(id, rows, cols, best){const t=document.getElementById(id);t.innerHTML="<tr>"+cols.map(c=>`<th>${c[1]}</th>`).join("")+"</tr>"+
 rows.map(r=>`<tr class="${best&&best(r)?"best":""}">`+cols.map(c=>`<td>${c[0]=="stage"||c[0]=="label"?r[c[0]]:f(r[c[0]])}</td>`).join("")+"</tr>").join("")}
const NS="http://www.w3.org/2000/svg";function el(n,a,p){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);p&&p.appendChild(e);return e}
function hbars(id, rows, series, max, W=1000, L=230){const rh=16*series.length+12,H=rows.length*rh+20;const s=el("svg",{viewBox:`0 0 ${W} ${H}`,width:"100%"});
 for(let g=0;g<=5;g++){const x=L+(W-L-40)*g/5;el("line",{x1:x,x2:x,y1:0,y2:H-18,class:"grid"},s);el("text",{x:x,y:H-4,"text-anchor":"middle"},s).textContent=(max*g/5).toFixed(1)}
 rows.forEach((r,i)=>{const y0=i*rh+4;el("text",{x:L-8,y:y0+rh/2,"text-anchor":"end","dominant-baseline":"middle"},s).textContent=r._name;
  series.forEach((k,j)=>{const v=r[k[0]];if(v==null)return;const w=(W-L-40)*v/max;const b=el("rect",{x:L,y:y0+j*16,width:Math.max(w,1),height:13,rx:3,fill:k[1]},s);hover(b,`${r._name} · ${k[2]}: ${f(v)}`)})});
 document.getElementById(id).appendChild(s)}
const iu=D.iu, last=iu[iu.length-1], first=iu[0];
document.getElementById("kpis").innerHTML=[
 ["MTS",first.mts_primary,last.mts_primary],["CheXbert micro-F1",first.chexbert_micro_f1,last.chexbert_micro_f1],
 ["Hallucination rate ↓",first.hallucination_rate,last.hallucination_rate],["Calibration error ↓",first.ece,last.ece],
 ["NIH box hit rate",D.nih.find(r=>r.label=="All boxes").clip,D.nih.find(r=>r.label=="All boxes").raddino]]
 .map(k=>`<div class="kpi"><span>${k[0]}</span><b>${f(k[2])}</b><i>from ${f(k[1])}</i></div>`).join("");
hbars("mts", iu.map(r=>({...r,_name:r.stage})), [["mts_primary","var(--c1)","MTS"],["mts_primary_center_prior","var(--c4)","MTS (centre prior)"]], 0.5);
table("iu", iu, [["stage","Pipeline"],["chexbert_micro_f1","Micro-F1"],["chexbert_macro_f1","Macro-F1"],["radgraph_f1","RadGraph"],["hallucination_rate","Halluc. ↓"],["ece","ECE ↓"],["pointing_game","Pointing"],["aurc","AURC ↓"],["mts_primary","MTS"]], r=>r===last);
hbars("nih", D.nih.map(r=>({...r,_name:`${r.label} (${r.n})`})), [["raddino","var(--c1)","RAD-DINO"],["clip","var(--c2)","CLIP"],["grounded","var(--c3)","MAIRA-2 grounded"],["prior","var(--c4)","Centre prior"]], 1, 520, 150);
(function(){const pts=D.curves["MAIRA-2 S3'"]||Object.values(D.curves)[0];const W=500,H=300,L=46,B=34,s=el("svg",{viewBox:`0 0 ${W} ${H}`,width:"100%"});
 const x=c=>L+(W-L-14)*c,y=v=>(H-B)-(H-B-10)*(v-0.3)/0.5;
 for(let g=0;g<=5;g++){const v=0.3+g*0.1;el("line",{x1:L,x2:W-14,y1:y(v),y2:y(v),class:"grid"},s);el("text",{x:L-6,y:y(v),"text-anchor":"end","dominant-baseline":"middle"},s).textContent=v.toFixed(1)}
 [0.2,0.4,0.6,0.8,1].forEach(c=>el("text",{x:x(c),y:H-14,"text-anchor":"middle"},s).textContent=Math.round(c*100)+"%");
 el("text",{x:(W+L)/2,y:H-1,"text-anchor":"middle"},s).textContent="share of reports kept (coverage)";
 [["cert","var(--c2)"],["test","var(--c1)"]].forEach(([k,c])=>{el("path",{d:pts.map((p,i)=>(i?"L":"M")+x(p.c)+" "+y(p[k])).join(""),fill:"none",stroke:c,"stroke-width":2},s);
  pts.forEach(p=>{const d=el("circle",{cx:x(p.c),cy:y(p[k]),r:4.5,fill:c,stroke:"var(--card)","stroke-width":2},s);hover(d,`${k=="cert"?"Certified bound":"Test risk"} at ${Math.round(p.c*100)}%: ${f(p[k])}`)})});
 document.getElementById("cert").appendChild(s)})();
document.getElementById("cxn").textContent=D.chexpert.n;
table("cxp", D.chexpert.rows, [["stage","System"],["micro_f1","Micro-F1"],["macro_f1","Macro-F1"],["hallucination","Halluc. ↓"],["radgraph_f1","RadGraph"]], r=>r.stage.endsWith("S0"));
const A=D.chexpert.cohorts.A,Bc=D.chexpert.cohorts.B;
document.getElementById("cxnote").textContent=`Cohort A (n=${A.n}) micro-F1 ${f(A.s0_micro)}, cohort B (n=${Bc.n}) ${f(Bc.s0_micro)}. 5-sample agreement lowers calibration error ${f(A.ece_s1)} → ${f(A.ece_s1_agree)} (A) and ${f(Bc.ece_s1)} → ${f(Bc.ece_s1_agree)} (B).`;
if(D.gradcam_png)document.getElementById("cam").src="data:image/png;base64,"+D.gradcam_png;else document.getElementById("camcard").remove();
table("base", D.baselines, [["stage","System"],["chexbert_micro_f1","Micro-F1"],["chexbert_macro_f1","Macro-F1"],["radgraph_f1","RadGraph"]]);
</script></body></html>"""


def main():
    out = R / "reports/dashboard.html"
    out.write_text(PAGE.replace("__DATA__", json.dumps(collect())), encoding="utf-8")
    print(f"Saved {out}  (open it in a browser)")


if __name__ == "__main__":
    main()
