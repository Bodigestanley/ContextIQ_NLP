"""Build report-ready SVG from the measured retrieval and real-RAG results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
data = json.loads((ROOT / "evaluation/stage8_1/retrieval_comparison.json").read_text(encoding="utf-8"))
rag = json.loads((ROOT / "evaluation/stage8_1/rag_results_after.json").read_text(encoding="utf-8"))
sets = [
    ("Stage 8 diagnostic", data["stage8_diagnostic"]["metrics"]),
    ("Frozen additional", data["additional_frozen"]["metrics"]),
]
colors = {"tfidf": "#5167d8", "minilm": "#12a889", "rrf": "#ec9b35"}
labels = {"tfidf": "TF-IDF", "minilm": "MiniLM", "rrf": "RRF"}
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="500" viewBox="0 0 1040 500">',
       '<rect width="1040" height="500" fill="#fff"/>',
       '<style>text{font-family:Arial,sans-serif;fill:#202938}.title{font-size:22px;font-weight:bold}.subtitle{font-size:13px;fill:#596579}.group{font-size:16px;font-weight:bold}.axis{font-size:11px;fill:#697386}.legend{font-size:13px}</style>',
       '<text x="40" y="35" class="title">ContextIQ Stage 8.1 — retrieval quality and grounded answers</text>',
       '<text x="40" y="58" class="subtitle">Provisional source labels; retrieval bars use top-5. RAG counts only source-reviewed generated answers.</text>']
for i, (name, metrics) in enumerate(sets):
    x0 = 55 + i * 370
    svg.append(f'<text x="{x0}" y="98" class="group">{name}</text>')
    for grid in range(6):
        y = 390 - grid * 48
        value = grid * .2
        svg.append(f'<line x1="{x0}" y1="{y}" x2="{x0+320}" y2="{y}" stroke="#e7eaf0"/>')
        svg.append(f'<text x="{x0-8}" y="{y+4}" text-anchor="end" class="axis">{value:.1f}</text>')
    metric_names = [("precision@5", "P@5"), ("recall@5", "Recall@5"), ("hit_rate@5", "Hit@5")]
    for mi, (key, mlabel) in enumerate(metric_names):
        center = x0 + 54 + mi * 103
        svg.append(f'<text x="{center}" y="420" text-anchor="middle" class="axis">{mlabel}</text>')
        for method_idx, method in enumerate(("tfidf", "minilm", "rrf")):
            val = metrics[method][key]
            height = val * 240
            bx = center - 30 + method_idx * 20
            svg.append(f'<rect x="{bx:.1f}" y="{390-height:.1f}" width="16" height="{height:.1f}" rx="2" fill="{colors[method]}"/>')
svg.append('<text x="795" y="98" class="group">Reviewed RAG coverage</text>')
for label, val, color in (("Stage 8 baseline", 0, "#aeb6c4"), ("Stage 8.1", 2, "#12a889")):
    y = 162 if label == "Stage 8 baseline" else 250
    width = val / 4 * 180
    svg.append(f'<text x="795" y="{y-12}" class="legend">{label}: {val}/4</text>')
    svg.append(f'<rect x="795" y="{y}" width="180" height="30" rx="4" fill="#edf0f5"/>')
    if val:
        svg.append(f'<rect x="795" y="{y}" width="{width}" height="30" rx="4" fill="{color}"/>')
svg.append('<text x="795" y="322" class="subtitle">2 supported answers; 1 incomplete,</text>')
svg.append('<text x="795" y="342" class="subtitle">1 mixed/unsupported answer.</text>')
svg.append('<text x="40" y="468" class="subtitle">RRF was measured but not adopted: Stage 8 diagnostic P/R/Hit@5 did not justify its added latency. MRR is reported in the accompanying table.</text>')
svg.append('</svg>')
(ROOT / "evaluation/stage8_1/stage8_1_metrics.svg").write_text("\n".join(svg), encoding="utf-8")
