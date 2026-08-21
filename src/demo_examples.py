"""
demo_examples.py
Runs the engine end-to-end on 10 example sentences (spelling errors, grammar
errors, next-word prediction context, and rewriting) and saves a Markdown
report of inputs/outputs — the "5-10 example sentences" deliverable.
"""
import sys
sys.path.insert(0, "/home/claude/writing_assistant/src")
from engine import WritingAssistantEngine

examples = [
    "I is goin to the marekt",
    "She have a car and he are happy",
    "I would like to order a cup of",
    "He are a good studnet and she is smart",
    "could of gone to the party yesterday",
    "The teacher explained the lesson very clearly",
    "They is playing footbal in the park",
    "I am very good at writting essays",
    "We has finished the report allready",
    "The company plans to launch a new",
]

engine = WritingAssistantEngine(cell="gru")
lines = ["# Example Sentences — Engine Output\n",
         "Each example shows: spelling issues, grammar issues, the fully "
         "corrected sentence, top next-word predictions, and rewrite variants.\n"]

for i, text in enumerate(examples, 1):
    full = engine.full_correct(text)
    nw = engine.predict_next_words(text, top_k=5)
    rw = engine.rewrite_sentence(text)
    lines.append(f"## {i}. \"{text}\"\n")
    lines.append(f"- **Spelling issues:** " +
                 (", ".join(f'{s["word"]} → {s["suggestion"]}' for s in full["spelling_issues"]) or "none"))
    lines.append(f"- **Grammar issues:** " +
                 (", ".join(g["message"] for g in full["grammar_issues"]) or "none"))
    lines.append(f"- **Fully corrected:** {full['final_text']}")
    lines.append(f"- **Next-word predictions:** " +
                 ", ".join(f'{s["word"]} ({s["probability"]*100:.1f}%)' for s in nw))
    lines.append(f"- **Rewrite variants:** " + " | ".join(rw["variants"]))
    lines.append("")

out_path = "/home/claude/writing_assistant/report/example_sentences.md"
with open(out_path, "w") as f:
    f.write("\n".join(lines))
print("Saved", out_path)
print("\n".join(lines))
