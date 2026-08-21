"""
make_screenshots.py
Calls the running Flask API to get real results, then renders static
(no-JS-required) HTML snapshots of the UI in different states so they can be
captured with wkhtmltoimage (which does not support fetch()/modern JS).
This documents actual engine output, not mock data.
"""
import requests
import subprocess
import html

BASE = "http://localhost:5000"
SHOT_DIR = "/home/claude/writing_assistant/screenshots"

CSS = open("/home/claude/writing_assistant/templates/index.html").read()
CSS = CSS.split("<style>")[1].split("</style>")[0]


def render_snapshot(name, text, spelling_issues, grammar_issues, suggested_full,
                     next_words, rewrite_variants, model="gru"):
    def esc(s): return html.escape(s)

    highlighted = esc(text)
    for issue in spelling_issues:
        w = issue["word"]
        highlighted = highlighted.replace(w, f'<mark class="spell">{w}</mark>', 1)
    for g in grammar_issues:
        pass  # grammar phrase highlighting kept simple for the static snapshot

    issues_html = ""
    for i in spelling_issues:
        issues_html += (f'<div class="issue"><span class="tag spell">spelling</span>'
                         f'"{esc(i["word"])}" &rarr; <span class="fix">{esc(i["suggestion"])}</span></div>')
    for g in grammar_issues:
        issues_html += f'<div class="issue"><span class="tag grammar">grammar</span>{esc(g["message"])}</div>'
    if suggested_full:
        issues_html += (f'<div class="issue"><span class="tag grammar">suggestion</span>'
                         f'Full correction: <span class="fix">{esc(suggested_full)}</span></div>')
    if not issues_html:
        issues_html = '<span class="empty">no issues found &mdash; nice work!</span>'

    chips = "".join(
        f'<div class="chip">{esc(w["word"])}<small>{w["probability"]*100:.1f}%</small></div>'
        for w in next_words
    ) or '<span class="empty">no predictions</span>'

    variants_html = "".join(
        f'<div class="variant"><span class="vlabel">Variant {i+1}</span>{esc(v)}</div>'
        for i, v in enumerate(rewrite_variants)
    ) or '<span class="empty">click "rewrite sentence" to see alternatives</span>'

    page = f"""<!DOCTYPE html><html><head><meta charset="UTF-8">
<style>{CSS}
mark.spell, mark.grammar {{ color: inherit !important; }}
</style></head><body>
<header>
  <div class="brand"><h1>Inkwell</h1><div class="tag">AI Writing Assistant — prototype</div></div>
  <div class="model-toggle">LANGUAGE MODEL:
    <select><option {'selected' if model=='gru' else ''}>GRU</option>
    <option {'selected' if model=='lstm' else ''}>LSTM</option></select></div>
</header>
<main>
  <section class="sheet">
    <div id="editor-wrap">
      <div id="highlight-layer" style="color:#20242b; position:static;">{highlighted}</div>
    </div>
    <div class="toolbar">
      <button>Check writing</button>
      <button class="secondary">Auto-correct</button>
      <button class="secondary">Rewrite sentence</button>
      <label class="switch"><input type="checkbox" checked> live suggestions while typing</label>
    </div>
    <div class="legend">
      <span><span class="dot spell"></span>spelling</span>
      <span><span class="dot grammar"></span>grammar</span>
    </div>
  </section>
  <aside>
    <div class="panel"><h2>Next word</h2><div id="next-words">{chips}</div></div>
    <div class="panel"><h2>Issues &amp; suggestions</h2><div id="issues-list">{issues_html}</div></div>
    <div class="panel"><h2>Rewrite</h2><div id="rewrite-out">{variants_html}</div></div>
  </aside>
</main>
<footer>Educational prototype &mdash; GRU / LSTM next-word model + rule-based grammar &amp; statistical spelling correction.</footer>
</body></html>"""

    path = f"/tmp/{name}.html"
    with open(path, "w") as f:
        f.write(page)
    subprocess.run([
        "wkhtmltoimage", "--width", "1400", "--height", "900", "--quality", "90",
        path, f"{SHOT_DIR}/{name}.png"
    ], check=True, capture_output=True)
    print(f"Saved {SHOT_DIR}/{name}.png")


def get(url, text):
    return requests.post(f"{BASE}{url}", json={"text": text}).json()


scenarios = [
    ("02_spelling_grammar", "I is goin to the marekt to buy some vegtables"),
    ("03_agreement_fix", "She have a car and he are happy with it"),
    ("04_next_word", "I would like to order a cup of"),
    ("05_clean_text", "The teacher explained the lesson very clearly to the students"),
]

for name, text in scenarios:
    check = get("/api/check", text)
    nw = get("/api/next_words", text)
    rw = get("/api/rewrite", text)
    render_snapshot(
        name, text,
        check["spelling_issues"], check["grammar_issues"], check["suggested_full_correction"],
        nw["suggestions"], rw["variants"],
    )

print("All snapshots generated.")
