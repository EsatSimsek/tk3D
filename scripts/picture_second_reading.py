"""Blind second reading of the 2014 guideline error pictures.

``page``    writes a self-contained marking page. It shows each drawing with the points to
            mark, never the first reading. The reader downloads the answers as a JSON file.
``compare`` puts the answers next to the first reading: values, limits and whether the
            correct drawing stays inside. It changes no limit.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.poomsae_scoring.contracts import load_yaml_mapping  # noqa: E402
from src.poomsae_scoring.picture_second_reading import (  # noqa: E402
    ANSWER_KIND,
    compare_second_reading,
    public_item,
    second_reading_items,
)

RULES_DIR = ROOT / "config" / "scoring" / "technique_rules"
READINGS = RULES_DIR / "guideline_picture_readings.yaml"
GUIDE = RULES_DIR / "picture_second_reading.yaml"
GUIDELINE_PDF = ROOT / "output" / "pdf" / "scoring_sources" / "WT_Poomsae_Scoring_Guidelines_2014_43p.pdf"
PAGE_SCALE = 2.0  # the readings are pixels of the 72 dpi page drawn twice as large
STATUS_TEXT = {"same": "Aynı", "different": "Farklı", "incomplete": "Eksik", "not_marked": "İşaretlenmez"}


def page_images(pdf: Path, pages: set[int]) -> dict[int, Any]:
    import pypdfium2

    document = pypdfium2.PdfDocument(str(pdf))
    return {page: document[page - 1].render(scale=PAGE_SCALE).to_pil().convert("RGB") for page in sorted(pages)}


def build_page(items: list[dict[str, Any]], images: dict[int, Any], build_id: str) -> str:
    public = []
    for item in items:
        image = images[item["page"]]
        x, y, width, height = item["crop"]
        left, top = max(0, x), max(0, y)
        right, bottom = min(image.width, x + width), min(image.height, y + height)
        buffer = io.BytesIO()
        image.crop((left, top, right, bottom)).save(buffer, format="PNG", optimize=True)
        shown = public_item(item)
        shown["crop"] = [left, top, right - left, bottom - top]
        shown["image"] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        public.append(shown)
    data = {"kind": ANSWER_KIND, "build": build_id, "items": public}
    return PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _number(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",").replace("-", "−")


def _limits(values: list[float] | None, operator: str | None) -> str:
    if values is None:
        return "–"
    if operator == "range" or len(values) == 2:
        return f"{_number(values[0])} … {_number(values[1])}"
    return ("en az " if operator == "min" else "en çok ") + _number(values[0])


def report_markdown(report: dict[str, Any], titles: dict[str, str]) -> str:
    lines = [
        "# Kılavuz resimleri: ikinci okuma karşılaştırması", "",
        f"Okuyan: {report['reader'] or '(yazılmadı)'} · Tarih: {report['date'] or '(yazılmadı)'}", "",
        "Sınır, en hoşgörülü hata resmine okuma payı eklenip sporcunun lehine yuvarlanarak bulunur. "
        "İkinci okuma hiçbir sınırı değiştirmez; yalnız aynı yöntemin başka bir elden ne verdiğini gösterir.", "",
        "| Kural | Ölçü | İlk okuma sınırı | İkinci okuma sınırı | Fark (adım) | İkisi birlikte | Doğru çizim | Durum |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rule in report["rules"]:
        operator = rule.get("operator")
        correct = "–"
        if rule["status"] != "not_marked" and rule["correct_second"]:
            correct = "içeride" if rule["correct_inside_first"] else "**sınırın dışında**"
        lines.append("| " + " | ".join([
            rule["rule"], titles.get(rule["rule"], ""), _limits(rule["first_limits"], operator),
            _limits(rule.get("second_limits"), operator),
            "–" if not rule.get("step_change") else ", ".join(f"{step:+d}" for step in rule["step_change"]),
            _limits(rule.get("combined_limits"), operator) if rule["status"] != "not_marked" else "–",
            correct, STATUS_TEXT[rule["status"]] + (f" ({rule['note']})" if rule.get("note") else ""),
        ]) + " |")
    lines += ["", "## Resim resim", "", "| Resim | İlk okuma | İkinci okuma | Fark | Not |", "|---|---|---|---|---|"]
    for row in report["figures"]:
        lines.append(f"| {row['id']} | {' / '.join(_number(value) for value in row['first'])} | "
                     f"{_number(row['second'])} | {_number(row['difference'])} | {row['note']} |")
    summary = report["summary"]
    lines += ["", f"Özet: {summary['same']} kural aynı, {summary['different']} kural farklı, "
                  f"{summary['incomplete']} kural eksik, {summary['not_marked']} kural işaretlenmez.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind second reading of the guideline error pictures.")
    commands = parser.add_subparsers(dest="command", required=True)
    page = commands.add_parser("page", help="write the marking page")
    page.add_argument("--output", required=True, help="new folder for ikinci_okuma.html")
    page.add_argument("--guideline-pdf", default=str(GUIDELINE_PDF))
    compare = commands.add_parser("compare", help="compare a reader's answers with the first reading")
    compare.add_argument("--answers", required=True)
    compare.add_argument("--output", required=True, help="new folder for the comparison")
    args = parser.parse_args()

    target = Path(args.output).resolve()
    if target.exists():
        raise SystemExit(f"Output already exists; refusing to overwrite: {target}")
    items = second_reading_items(READINGS, GUIDE)
    if args.command == "page":
        pdf = Path(args.guideline_pdf).resolve()
        expected = next(source["sha256"] for source in load_yaml_mapping(
            RULES_DIR / "taegeuk_1_document_text.yaml", label="document text")["sources"] if source["id"] == "B")
        if _sha256(pdf) != expected:
            raise SystemExit(f"{pdf} is not the 2014 guideline the readings were made on (SHA-256 differs)")
        build_id = hashlib.sha256(json.dumps([public_item(item) for item in items], sort_keys=True).encode()).hexdigest()[:12]
        html = build_page(items, page_images(pdf, {item["page"] for item in items}), build_id)
        target.mkdir(parents=True)
        (target / "ikinci_okuma.html").write_text(html, encoding="utf-8")
        manifest = {"schema_version": 1, "build": build_id, "figures": [item["id"] for item in items], "guideline_pdf_sha256": expected,
                    "guide_sha256": _sha256(GUIDE)}
        (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(target / "ikinci_okuma.html", len(items))
        return
    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    report = compare_second_reading(READINGS, GUIDE, answers)
    titles = {rule_id: entry["title"] for rule_id, entry in load_yaml_mapping(GUIDE, label="guide")["rules"].items()}
    target.mkdir(parents=True)
    (target / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (target / "karsilastirma.md").write_text(report_markdown(report, titles), encoding="utf-8")
    print(target / "karsilastirma.md", report["summary"])


PAGE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kılavuz resimleri: kör ikinci okuma</title>
<style>
  body { font-family: Arial, sans-serif; color: #1d2b36; margin: 0; background: #f4f7f9; }
  header, main, footer { max-width: 900px; margin: 0 auto; padding: 16px; }
  h1 { color: #1b4965; font-size: 22px; margin: 8px 0; }
  .note { font-size: 14px; line-height: 1.45; }
  .card, .next { scroll-margin-top: 52px; }
  .card { background: #fff; border: 1px solid #c9d3da; border-radius: 6px; margin: 16px 0; padding: 12px; }
  .card.done { border-color: #2e7d4f; }
  .card.skip { border-color: #a35a12; }
  .head { font-weight: bold; font-size: 15px; }
  .muted { color: #5d6b76; font-size: 13px; }
  .hint { color: #8a3b73; font-size: 13px; font-weight: bold; }
  .frame { overflow: auto; border: 1px solid #c9d3da; margin: 4px 0 8px; background: #fff; max-width: 600px; }
  .frame.zoomed { max-width: none; max-height: 85vh; }
  canvas { display: block; cursor: crosshair; width: 100%; }
  .zoomed canvas { width: 250%; }
  .next { background: #e4eef5; color: #1b4965; font-weight: bold; padding: 6px 8px; font-size: 15px; max-width: 584px; }
  ol { margin: 6px 0 6px 20px; padding: 0; font-size: 14px; }
  li.current { font-weight: bold; color: #1b4965; }
  li.set { color: #2e7d4f; }
  button { font-size: 14px; margin: 2px 4px 2px 0; padding: 6px 10px; }
  .bar { position: sticky; top: 0; background: #1b4965; color: #fff; padding: 8px 16px; z-index: 2; }
  .bar button { margin-left: 8px; }
  input[type=text] { font-size: 14px; padding: 4px; width: 260px; }
</style>
</head>
<body>
<div class="bar"><span id="progress"></span><button id="download">Yanıtları indir</button>
<label style="margin-left:8px">Kayıtlı yanıtları yükle <input id="load" type="file" accept=".json"></label></div>
<header>
  <h1>Kılavuz resimleri: kör ikinci okuma</h1>
  <p class="note">Bu sayfada 2014 WTF hakem kılavuzundaki doğru çizimler ve −0,1 hata resimleri var. Her resimde
  istenen noktaları <b>sırayla</b> tıklayın. Noktalar başka biri tarafından da okundu; o okuma bu sayfada yok ve
  yanıtınızı ona göre ayarlamayın. Çizimden ne görüyorsanız onu işaretleyin.</p>
  <p class="note"><b>Nasıl?</b> Listede kalın yazan nokta sıradakidir. Yanlış tıklarsanız “Geri al”. Yalnız
  yüksekliği sayılan noktalarda yatay, yalnız yatay konumu sayılanlarda dikey bir çizgi çıkar; çizginin
  yerinde olması yeter. Küçük ayrıntılar için “Büyüt”. Bir resmi okuyamıyorsanız “Okunamıyor” deyip nedenini
  yazın. Yanıtlar bu tarayıcıda kendiliğinden saklanır. Bitince <b>Yanıtları indir</b> ile dosyayı kaydedip
  size bu sayfayı gönderen kişiye gönderin.</p>
  <p class="note">Adınız veya kodunuz: <input id="reader" type="text"></p>
</header>
<main id="items"></main>
<footer class="muted">TK3D · kör ikinci okuma · sayfa <span id="build"></span></footer>
<script>
const DATA = __DATA__;
const KEY = "tk3d-second-reading-" + DATA.build;
let state = JSON.parse(localStorage.getItem(KEY) || "null") || {reader: "", items: {}};
const save = () => { localStorage.setItem(KEY, JSON.stringify(state)); progress(); };
const entry = (id) => (state.items[id] = state.items[id] || {points: {}});
const complete = (item) => { const e = state.items[item.id];
  return !!e && (e.unreadable || item.points.every((p) => e.points[p.name])); };
document.getElementById("build").textContent = DATA.build;
const reader = document.getElementById("reader");
reader.value = state.reader || "";
reader.addEventListener("input", () => { state.reader = reader.value; save(); });

function progress() {
  const done = DATA.items.filter(complete).length;
  document.getElementById("progress").textContent = `${done} / ${DATA.items.length} resim tamam`;
  DATA.items.forEach((item) => {
    const card = document.getElementById("card-" + item.id);
    if (!card) return;
    const e = state.items[item.id];
    card.classList.toggle("done", complete(item) && !(e && e.unreadable));
    card.classList.toggle("skip", !!(e && e.unreadable));
  });
}

function card(item) {
  const box = document.createElement("section");
  box.className = "card"; box.id = "card-" + item.id;
  box.innerHTML = `<div class="head">${item.id} · ${item.side_label} · kılavuz s.${item.page}</div>
    <div>${item.title}</div><div class="muted">Resim: ${item.figure}</div>
    ${item.hint ? `<div class="hint">${item.hint}</div>` : ""}`;
  const list = document.createElement("ol");
  const frame = document.createElement("div"); frame.className = "frame";
  const nextLine = document.createElement("div"); nextLine.className = "next";
  const canvas = document.createElement("canvas"); frame.appendChild(canvas);
  const image = new Image();
  const draw = () => {
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0);
    const e = state.items[item.id] || {points: {}};
    item.points.forEach((point, index) => {
      const mark = e.points[point.name]; if (!mark) return;
      const x = mark[0] - item.crop[0], y = mark[1] - item.crop[1];
      ctx.strokeStyle = ctx.fillStyle = "#d62728"; ctx.lineWidth = 1.5; ctx.beginPath();
      if (point.mode === "y") { ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); }
      else if (point.mode === "x") { ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); }
      else { ctx.arc(x, y, 4, 0, 2 * Math.PI); }
      ctx.stroke(); ctx.font = "bold 14px Arial";
      ctx.fillText(String(index + 1), (point.mode === "y" ? 4 : x + 6), (point.mode === "x" ? 16 : y - 6));
    });
    list.innerHTML = "";
    const next = item.points.findIndex((p) => !e.points[p.name]);
    nextLine.textContent = e.unreadable ? `Okunamıyor: ${e.note || ""}` : next < 0 ? "Bu resim tamam." :
      `Sıradaki: ${next + 1}. ${item.points[next].text}` +
      (item.points[next].mode === "y" ? " (yalnız yüksekliği)" : item.points[next].mode === "x" ? " (yalnız yatay konumu)" : "");
    item.points.forEach((point, index) => {
      const li = document.createElement("li");
      const how = point.mode === "y" ? " (yalnız yüksekliği)" : point.mode === "x" ? " (yalnız yatay konumu)" : "";
      li.textContent = point.text + how;
      if (e.points[point.name]) li.className = "set"; else if (index === next && !e.unreadable) li.className = "current";
      list.appendChild(li);
    });
    progress();
  };
  image.onload = () => { canvas.width = image.naturalWidth; canvas.height = image.naturalHeight; draw(); };
  image.src = item.image;
  canvas.addEventListener("click", (event) => {
    const e = entry(item.id); if (e.unreadable) return;
    const next = item.points.find((p) => !e.points[p.name]); if (!next) return;
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) * canvas.width / rect.width + item.crop[0];
    const y = (event.clientY - rect.top) * canvas.height / rect.height + item.crop[1];
    e.points[next.name] = [Math.round(x * 2) / 2, Math.round(y * 2) / 2];
    save(); draw();
  });
  const button = (label, action) => { const b = document.createElement("button"); b.textContent = label;
    b.addEventListener("click", () => { action(); save(); draw(); }); return b; };
  const tools = document.createElement("div");
  tools.append(
    button("Geri al", () => { const e = entry(item.id);
      const last = [...item.points].reverse().find((p) => e.points[p.name]); if (last) delete e.points[last.name]; }),
    button("Bu resmi sıfırla", () => { state.items[item.id] = {points: {}}; }),
    button("Okunamıyor", () => { const why = prompt("Neden okunamıyor?") ;
      if (why !== null) state.items[item.id] = {points: {}, unreadable: true, note: why}; }),
    button("Büyüt / küçült", () => frame.classList.toggle("zoomed")),
  );
  box.append(list, nextLine, frame, tools);
  return box;
}

const main = document.getElementById("items");
DATA.items.forEach((item) => main.appendChild(card(item)));
progress();

document.getElementById("download").addEventListener("click", () => {
  const items = {};
  DATA.items.forEach((item) => { const e = state.items[item.id];
    if (e && e.unreadable) items[item.id] = {unreadable: true, note: e.note || ""};
    else if (complete(item)) items[item.id] = {points: e.points}; });
  const answers = {schema_version: 1, kind: DATA.kind, build: DATA.build, reader: state.reader || "",
    date: new Date().toISOString().slice(0, 10), items};
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(answers, null, 2)], {type: "application/json"}));
  link.download = `ikinci_okuma_${answers.date}.json`; link.click();
});
document.getElementById("load").addEventListener("change", (event) => {
  const file = event.target.files[0]; if (!file) return;
  file.text().then((text) => { const answers = JSON.parse(text);
    if (answers.kind !== DATA.kind) { alert("Bu dosya bu sayfanın yanıtı değil."); return; }
    state = {reader: answers.reader || "", items: {}};
    Object.entries(answers.items).forEach(([id, e]) => { state.items[id] = {points: e.points || {}, unreadable: !!e.unreadable, note: e.note || ""}; });
    reader.value = state.reader; save(); location.reload(); });
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
