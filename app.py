"""
app.py
Flask web server for the AI Writing Assistant.

Endpoints:
  GET  /                 -> serves the single-page UI
  POST /api/next_words   -> multiple next-word suggestions (GRU/LSTM LM)
  POST /api/check        -> spelling + grammar issue detection (for highlighting)
  POST /api/autocorrect  -> full auto-corrected text (spelling + grammar)
  POST /api/rewrite      -> sentence rewriting variants
  POST /api/switch_model -> swap between GRU and LSTM at runtime
"""
import sys
sys.path.insert(0, "src")

from flask import Flask, request, jsonify, render_template
from engine import WritingAssistantEngine

app = Flask(__name__)
engine = WritingAssistantEngine(cell="gru")
CURRENT_MODEL = {"cell": "gru"}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/next_words", methods=["POST"])
def next_words():
    data = request.get_json(force=True)
    text = data.get("text", "")
    top_k = int(data.get("top_k", 5))
    suggestions = engine.predict_next_words(text, top_k=top_k)
    return jsonify({"suggestions": suggestions, "model": CURRENT_MODEL["cell"]})


@app.route("/api/check", methods=["POST"])
def check():
    data = request.get_json(force=True)
    text = data.get("text", "")
    spelling_issues = engine.check_spelling(text)
    grammar_result = engine.check_grammar(text)
    suggestion = grammar_result["corrected_text"] if grammar_result["changed"] else None
    return jsonify({
        "spelling_issues": spelling_issues,
        "grammar_issues": grammar_result["issues"],
        "suggested_full_correction": suggestion,
    })


@app.route("/api/autocorrect", methods=["POST"])
def autocorrect():
    data = request.get_json(force=True)
    text = data.get("text", "")
    result = engine.full_correct(text)
    return jsonify(result)


@app.route("/api/rewrite", methods=["POST"])
def rewrite():
    data = request.get_json(force=True)
    text = data.get("text", "")
    result = engine.rewrite_sentence(text)
    return jsonify(result)


@app.route("/api/switch_model", methods=["POST"])
def switch_model():
    global engine
    data = request.get_json(force=True)
    cell = data.get("cell", "gru")
    if cell not in ("gru", "lstm"):
        return jsonify({"error": "cell must be 'gru' or 'lstm'"}), 400
    engine = WritingAssistantEngine(cell=cell)
    CURRENT_MODEL["cell"] = cell
    return jsonify({"status": "ok", "model": cell})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
