"""Build slides/AIGC5500_Final_Project_Slides.pdf (16:9, 1280 by 720) with headless Google Chrome.

    python slides/build_slides.py
"""
import html
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FIG = lambda name: "file://" + os.path.join(ROOT, "figures", name)


def budget_output():
    """The lines run_candidates_vs_budget prints (notebook section 7), rebuilt from results/candidates_vs_budget.csv."""
    import csv
    import json
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "candidates_vs_budget.csv"))))
    ok = lambda v: "ok" if v == "True" else "--"
    lines = []
    for r in rows:
        lines.append(f"{r['candidate']:42s} time {ok(r['pass_time'])} size {ok(r['pass_size'])} "
                     f"shirt {ok(r['pass_shirt_recall'])} {json.loads(r['shirt_recall_per_seed'])} "
                     f"ECE {ok(r['pass_ece'])} gap {ok(r['pass_low_contrast_gap'])} "
                     f"-> {'PASSES' if r['passes_all'] == 'True' else 'fails'}")
    return "\n".join(lines)


SLIDES = [
    {"title": "A garment tagger for a laptop", "sub": "Is there a model that meets the client's budget?",
     "bullets": ["AIGC 5500 Advanced Deep Learning, final project", "Ranjay Salmon (N10039663), with Ankit Yadav",
                 "December 13, 2026"], "kind": "title"},
    {"title": "The brief and the budget", "bullets": [
        "Resale marketplace: suggest 1 of 10 clothing categories from a photo, on the seller's laptop",
        "Rare group: Shirt, 150 of 3,930 training images. Second group: low-contrast photos",
        "Budget fixed on December 7, before any training (BRIEF.md, commit a7a22ca)"],
     "table": [["Constraint", "Limit"], ["Time per input, one thread", "median 2.0 ms, p95 5.0 ms"],
               ["Size on disk", "4.0 MB"], ["Shirt recall", "at least 0.60"], ["ECE after temperature", "at most 0.05"],
               ["Low-contrast gap", "at most 5 points"]]},
    {"title": "Foundations: Shirt is the problem from the start", "image": FIG("foundations_per_seed.png"),
     "bullets": ["SmallCNN 0.870 to 0.879, softmax regression 0.744 to 0.758",
                 "Shirt recall 0.215 to 0.31 for SmallCNN", "No BatchNorm: -3.5 points, shirts almost never predicted"]},
    {"title": "Adaptation: pretrained ResNet-18 finds shirts", "image": FIG("adaptation_accuracy_vs_cost.png"),
     "bullets": ["Full fine-tuning 0.895 to 0.903, shirt recall 0.57 to 0.605",
                 "Pretraining beats random init by 4 points", "Ranking as predicted; shirts far better than predicted"]},
    {"title": "Generated data: a negative result", "image": FIG("generated_samples.png"), "wide": True,
     "bullets": ["Conditional WGAN-GP, 55 minutes, 270 shirts, none memorized",
                 "Shirt recall: none 0.29, generated 0.36, repeated real shirts 0.57",
                 "Balance helped; new images did not"]},
    {"title": "Decision layer: the policy learned the reward, not the job", "image": FIG("decision_layer_rates.png"), "wide": True,
     "bullets": ["Reward 0.81 against 0.76 for a tuned confidence rule",
                 "But it defers 29 to 31% of listings and every predicted Shirt",
                 "Reward written before training; not changed after"]},
    {"title": "Compression and cost", "image": FIG("accuracy_vs_latency.png"),
     "bullets": ["ResNet-18: 7 to 9.5 ms and 45 MB, out of budget",
                 "Distilled student: 0.48 MB, 0.62 ms, accuracy 0.881",
                 "Int8: 0.13 MB, no faster at batch 1"]},
    {"title": "Trust: calibration and robustness", "image": FIG("robustness.png"), "wide": True,
     "bullets": ["Holdout temperature: ECE 0.010 to 0.045 for every candidate",
                 "Contrast cut to 30%: student 0.36, ResNet-18 0.81",
                 "Grad-CAM passes the randomisation check (mean Spearman -0.13 to 0.01)"]},
    {"title": "Trust: one mitigation, and what it cost", "bullets": [
        "A bias on the Shirt logit, chosen on holdout to reach shirt recall 0.65",
        "Distilled student: shirt recall 0.32 to 0.645 to 0.705 on validation",
        "Cost: shirt precision 0.88 to 0.62 to 0.65; T-shirt recall 0.95 to 0.78 to 0.83",
        "Accuracy up about a point; ECE up about 0.01, still under 0.05"]},
    {"title": "The budget table, as the code prints it", "code": budget_output(),
     "note": "project.run_candidates_vs_budget() in section 7 of notebooks/final_project.ipynb (python run.py candidates_vs_budget); validation, all 3 seeds must pass"},
    {"title": "Recommendation: the distilled student", "bullets": [
        "Float32, seed 0, temperature 1.54 and Shirt bias 1.5 from holdout",
        "Most accurate of the eight that pass (0.892), fastest (0.62 ms), 0.48 MB",
        "Committed before test was opened (1be3e5e, then 990ca0e)"],
     "table": [["On test, used once", "Value", "Budget"], ["Accuracy", "0.890", ""], ["Shirt recall", "0.675", "0.60"],
               ["Shirt precision", "0.614", ""], ["ECE", "0.025", "0.05"], ["Low-contrast gap", "1.1 points", "5"]]},
    {"title": "What we would not claim", "bullets": [
        "That it works on real seller photos: only Fashion-MNIST was tested",
        "That shirts are solved: the bias finds two thirds, and one in three Shirt tags is wrong",
        "That it is fast on the client's laptops: one laptop, one day",
        "That Grad-CAM shows what a person looks at",
        "That the decision layer is ready: it gamed its reward"]},
    {"title": "Questions a sceptical client would ask", "bullets": [
        "Was the budget set before the results? Yes: BRIEF.md, commit a7a22ca, December 7",
        "Was the model chosen on test? No: recommendation 1be3e5e (15:12) before test_once 990ca0e (15:18), December 13",
        "Why not the most accurate model? ResNet-18 is 4.8 times over the time budget and 11 times over the size budget",
        "Will one in three Shirt tags really be wrong? Yes, so the seller confirms every tag"]},
]

CSS = """
@page { size: 1280px 720px; margin: 0; }
body { margin: 0; font-family: Helvetica, Arial, sans-serif; color: #111; }
.slide { width: 1280px; height: 720px; box-sizing: border-box; padding: 48px 64px; page-break-after: always;
         position: relative; overflow: hidden; }
h1 { font-size: 40px; margin: 0 0 24px 0; }
.sub { font-size: 30px; color: #333; margin-bottom: 48px; }
.title-slide h1 { font-size: 56px; margin-top: 160px; }
ul { font-size: 26px; line-height: 1.45; padding-left: 28px; margin: 0; }
.row { display: flex; gap: 36px; align-items: flex-start; }
.row ul { flex: 0 0 470px; font-size: 24px; }
.row img { flex: 1; max-width: 680px; max-height: 560px; object-fit: contain; }
.wide ul { font-size: 24px; }
.wide img { display: block; margin: 18px auto 0 auto; max-width: 1150px; max-height: 420px; }
table { border-collapse: collapse; font-size: 24px; margin-top: 28px; }
td, th { border-top: 1px solid #000; border-bottom: 1px solid #000; padding: 6px 18px; text-align: left; }
pre { font-family: Menlo, monospace; font-size: 15px; line-height: 1.5; background: #f4f4f4; padding: 14px; }
.note { font-size: 18px; color: #333; }
.num { position: absolute; right: 40px; bottom: 24px; font-size: 16px; color: #555; }
"""


def render(slide, number):
    esc = lambda t: html.escape(t, quote=False)
    parts = [f"<h1>{esc(slide['title'])}</h1>"]
    if slide.get("sub"):
        parts.append(f"<div class='sub'>{esc(slide['sub'])}</div>")
    bullets = "<ul>" + "".join(f"<li>{esc(b)}</li>" for b in slide.get("bullets", [])) + "</ul>"
    if slide.get("image") and slide.get("wide"):
        parts.append(f"<div class='wide'>{bullets}<img src='{slide['image']}'></div>")
    elif slide.get("image"):
        parts.append(f"<div class='row'>{bullets}<img src='{slide['image']}'></div>")
    elif slide.get("bullets"):
        parts.append(bullets)
    if slide.get("table"):
        head, *body = slide["table"]
        parts.append("<table><tr>" + "".join(f"<th>{esc(c)}</th>" for c in head) + "</tr>"
                     + "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in body) + "</table>")
    if slide.get("code"):
        parts.append(f"<div class='note'>{esc(slide['note'])}</div><pre>{esc(slide['code'])}</pre>")
    cls = "slide title-slide" if slide.get("kind") == "title" else "slide"
    return f"<div class='{cls}'>{''.join(parts)}<div class='num'>{number}</div></div>"


def main():
    out_pdf = os.path.join(ROOT, "slides", "AIGC5500_Final_Project_Slides.pdf")
    html_path = out_pdf.replace(".pdf", ".html")
    with open(html_path, "w") as f:
        f.write(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"
                + "".join(render(s, i + 1) for i, s in enumerate(SLIDES)) + "</body></html>")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--allow-file-access-from-files", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", "file://" + html_path],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(html_path)
    print(out_pdf, len(re.findall(rb"/Type\s*/Page[^s]", open(out_pdf, "rb").read())), "pages")


if __name__ == "__main__":
    main()
