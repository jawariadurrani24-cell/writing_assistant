const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, AlignmentType, ImageRun
} = require("docx");
const fs = require("fs");

const PAGE = { width: 12240, height: 15840 }; // US Letter

function h1(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 300, after: 150 } });
}
function h2(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 240, after: 120 } });
}
function p(text, opts = {}) {
  return new Paragraph({ children: [new TextRun({ text, ...opts })], spacing: { after: 120 } });
}
function bullet(text) {
  return new Paragraph({ text, bullet: { level: 0 }, spacing: { after: 60 } });
}
function code(text) {
  const lines = text.split("\n");
  return lines.map(line => new Paragraph({
    children: [new TextRun({ text: line || " ", font: "Courier New", size: 19 })],
    spacing: { after: 0 },
    shading: { type: ShadingType.CLEAR, fill: "F2F2F2" },
  }));
}

function makeTable(headers, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const headerRow = new TableRow({
    children: headers.map((h, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: "1F4B43" },
      children: [new Paragraph({ children: [new TextRun({ text: h, bold: true, color: "FFFFFF" })] })],
    })),
  });
  const bodyRows = rows.map(r => new TableRow({
    children: r.map((cell, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      children: [new Paragraph({ children: [new TextRun({ text: String(cell) })] })],
    })),
  }));
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows: [headerRow, ...bodyRows] });
}

function imageParagraph(path, width, height) {
  const data = fs.readFileSync(path);
  return new Paragraph({
    children: [new ImageRun({ data, type: "png", transformation: { width, height } })],
    spacing: { after: 200 },
    alignment: AlignmentType.CENTER,
  });
}

const comparison = JSON.parse(fs.readFileSync("/home/claude/writing_assistant/models/comparison.json"));

const children = [];

// Title page
children.push(
  new Paragraph({
    children: [new TextRun({ text: "Inkwell", bold: true, size: 64, color: "1F4B43" })],
    spacing: { before: 800, after: 40 },
  }),
  new Paragraph({
    children: [new TextRun({ text: "An AI-Powered Writing Assistant — Architecture Report", size: 30, italics: true, color: "565F6B" })],
    spacing: { after: 40 },
  }),
  new Paragraph({
    children: [new TextRun({ text: "Educational prototype inspired by Grammarly · Deep-learning next-word prediction (GRU/LSTM) · Statistical spelling correction · Grammar rules re-ranked by a language model", size: 20, color: "565F6B" })],
    spacing: { after: 400 },
  }),
);

// 1. Overview
children.push(h1("1. Project Overview"));
children.push(p(
  "Inkwell is a small, self-contained AI writing assistant built as an educational prototype. " +
  "It demonstrates how classic NLP techniques and a lightweight deep-learning language model can " +
  "work together to detect spelling and grammar mistakes, suggest corrections, predict the next word " +
  "as a user types, and rewrite sentences. The system is not intended to reproduce commercial " +
  "Grammarly-scale coverage; it is scoped to run entirely offline, train in under a minute on a single " +
  "CPU core, and clearly expose each component's role for teaching purposes."
));
children.push(p("Minimum requirements addressed:"));
[
  "Text input — a live textarea editor in the browser.",
  "Spelling correction — frequency/edit-distance based checker (pyspellchecker), augmented with the model's own vocabulary.",
  "Grammar correction — hand-written agreement/usage rules whose output is re-ranked by the language model's fluency score before being applied.",
  "Next-word prediction — a 2-layer recurrent network (GRU, with an LSTM variant for comparison) trained on a local corpus.",
  "Suggestion interface — inline underlines for spelling/grammar issues, a click-to-accept suggestion panel, and a next-word chip tray.",
  "AI/ML component — the recurrent language model is deep learning based; it is also used to score/re-rank rule-based grammar edits and to drive the generative rewrite variant, so the system is not \"only if-else rules\".",
].forEach(t => children.push(bullet(t)));

children.push(p("Additional features implemented beyond the minimum requirements:", { bold: true }));
["Multiple next-word suggestions (top-5, with probabilities)",
 "Auto-correction while typing (one-click full-sentence correction)",
 "Sentence rewriting (synonym-substitution variant + LM-guided generative variant)"]
  .forEach(t => children.push(bullet(t)));

// 2. Architecture
children.push(h1("2. System Architecture"));
children.push(p("The application follows a simple three-tier design:"));
children.push(...code(
  "Browser (HTML/CSS/JS)\n" +
  "   |  fetch() calls\n" +
  "   v\n" +
  "Flask REST API (app.py)\n" +
  "   |  /api/next_words  /api/check  /api/autocorrect  /api/rewrite  /api/switch_model\n" +
  "   v\n" +
  "WritingAssistantEngine (src/engine.py)\n" +
  "   |-- SpellChecker (pyspellchecker)         [classic statistical NLP]\n" +
  "   |-- Grammar rule engine (regex + dict)     [rule-based]\n" +
  "   |-- NextWordRNN (PyTorch GRU / LSTM)       [deep learning]\n" +
  "   `-- LM-based fluency scorer                [re-ranks rule output, drives rewriting]"
));
children.push(new Paragraph({ text: "", spacing: { after: 150 } }));
children.push(p(
  "The frontend is a single page (templates/index.html) with a textarea overlaid by a transparent " +
  "highlight layer that draws wavy underlines beneath detected spelling (red) and grammar (blue) issues, " +
  "a chip tray for next-word predictions, an issues/suggestions panel with click-to-fix, and a rewrite panel."
));

// 3. Dataset & model
children.push(h1("3. Dataset and Model"));
children.push(h2("3.1 Dataset"));
children.push(p(
  "No external corpus download service (e.g. Project Gutenberg, NLTK data servers, Hugging Face Hub) was " +
  "reachable from the offline build sandbox used for this project, so a self-contained English corpus was " +
  "generated (src/build_corpus.py): 425 sentences combining ~200 hand-written sentences spanning everyday, " +
  "academic, business and narrative topics, plus template-generated subject/verb/object sentences to widen " +
  "vocabulary coverage. The corpus (data/corpus.txt) yields a vocabulary of 869 tokens after tokenization. " +
  "In a production setting this pipeline would instead point at a larger public corpus (e.g. WikiText or a " +
  "domain-specific writing dataset); the training code is corpus-agnostic and only the data file would change."
));
children.push(h2("3.2 Next-word prediction model"));
children.push(p(
  "A 2-layer recurrent network (embedding → 2×GRU/LSTM, hidden size 160 → dropout → linear classifier over " +
  "the vocabulary) is trained with a sliding context window of 5 words predicting the 6th, using cross-entropy " +
  "loss, Adam (lr=2e-3), gradient clipping, and early stopping on validation loss."
));
children.push(makeTable(
  ["Metric", "GRU", "LSTM"],
  [
    ["Parameters", comparison.gru.params.toLocaleString(), comparison.lstm.params.toLocaleString()],
    ["Best epoch (early stop)", comparison.gru.best_epoch, comparison.lstm.best_epoch],
    ["Training time (25 epochs, CPU)", comparison.gru.train_time_sec + "s", comparison.lstm.train_time_sec + "s"],
    ["Validation loss", comparison.gru.val_loss, comparison.lstm.val_loss],
    ["Validation perplexity", comparison.gru.val_perplexity, comparison.lstm.val_perplexity],
    ["Top-1 next-word accuracy", (comparison.gru.top1_accuracy*100).toFixed(1) + "%", (comparison.lstm.top1_accuracy*100).toFixed(1) + "%"],
    ["Top-3 next-word accuracy", (comparison.gru.top3_accuracy*100).toFixed(1) + "%", (comparison.lstm.top3_accuracy*100).toFixed(1) + "%"],
  ],
  [3200, 2600, 2600]
));
children.push(new Paragraph({ text: "", spacing: { after: 150 } }));
children.push(p(
  "Brief model comparison: on this small corpus, GRU and LSTM reach comparable validation perplexity " +
  "(~24, both converging by epoch 3 under early stopping). LSTM achieves a marginally lower validation " +
  "loss/perplexity, reflecting its extra gate (separate cell state) giving it slightly more capacity to " +
  "model dependencies, but GRU actually edges out LSTM on next-word accuracy on this dataset (48.0% vs. " +
  "43.6% top-1) while using ~16% fewer parameters and training ~19% faster. This flip between the loss-" +
  "based metric and the accuracy-based metric is a good illustration of why a single metric can be " +
  "misleading on a small corpus — with only 425 sentences, the extra LSTM capacity does not reliably " +
  "translate into better predictions, and the lighter, faster GRU is the better default for this " +
  "resource-constrained prototype. Both models clearly overfit past epoch ~3 on this small corpus " +
  "(training loss keeps falling while validation loss rises), which early stopping corrects for; with a " +
  "larger corpus this gap would narrow and the two architectures would likely converge more closely."
));

// 4. Correction pipeline detail
children.push(h1("4. Spelling, Grammar and Rewriting Pipeline"));
children.push(h2("4.1 Spelling correction"));
children.push(p(
  "Uses pyspellchecker, a Levenshtein-distance + word-frequency model over a large English dictionary, " +
  "extended with the language model's own vocabulary so that in-domain words are not flagged. For each " +
  "out-of-dictionary token the engine returns the best correction and up to five alternative candidates."
));
children.push(h2("4.2 Grammar correction"));
children.push(p(
  "A bank of regex/dictionary rules targets common error classes: subject-verb agreement (I/He/She/It/They/" +
  "We/You + am/is/are/has/have), article usage (a/an before vowel vs. consonant sounds), and frequent " +
  "confusions (\"could of\" → \"could have\", \"goin\" → \"going\", etc.). Rather than applying rule output " +
  "unconditionally, the engine scores both the original and the rule-corrected sentence with the trained " +
  "language model's average log-probability (sentence_log_prob) and only reports the fix as an improvement " +
  "when it is at least as fluent — this is the \"AI/ML component\" requirement satisfied for the grammar " +
  "module: the deep-learning model actively participates in the decision, rather than the system relying " +
  "purely on if-else logic."
));
children.push(h2("4.3 Sentence rewriting"));
children.push(p(
  "Two rewrite variants are produced: (1) a synonym-substitution variant using a small thesaurus, with " +
  "article agreement re-applied afterward, and (2) a generative variant where the trained language model " +
  "greedily extends the (corrected) sentence a few tokens using top-k sampling over its own softmax output, " +
  "showcasing the generative use of the RNN."
));

// 5. API / Deliverables
children.push(h1("5. API Reference"));
children.push(makeTable(
  ["Endpoint", "Method", "Purpose"],
  [
    ["/", "GET", "Serves the single-page UI"],
    ["/api/next_words", "POST", "Returns top-k next-word predictions with probabilities"],
    ["/api/check", "POST", "Returns spelling + grammar issues for highlighting"],
    ["/api/autocorrect", "POST", "Returns the fully auto-corrected sentence"],
    ["/api/rewrite", "POST", "Returns rewrite variants"],
    ["/api/switch_model", "POST", "Swaps the active language model between GRU and LSTM"],
  ],
  [3000, 1600, 4800]
));

// 6. Screenshots
children.push(h1("6. Screenshots"));
children.push(p("Initial application state:"));
children.push(imageParagraph("/home/claude/writing_assistant/screenshots/01_initial.png", 580, 373));
children.push(p("Spelling and grammar detection on a sentence with multiple typos:"));
children.push(imageParagraph("/home/claude/writing_assistant/screenshots/02_spelling_grammar.png", 580, 373));
children.push(p("Subject-verb agreement correction:"));
children.push(imageParagraph("/home/claude/writing_assistant/screenshots/03_agreement_fix.png", 580, 373));
children.push(p("Next-word prediction with probabilities for an incomplete sentence:"));
children.push(imageParagraph("/home/claude/writing_assistant/screenshots/04_next_word.png", 580, 373));
children.push(p("Clean sentence with no issues, plus rewrite suggestions:"));
children.push(imageParagraph("/home/claude/writing_assistant/screenshots/05_clean_text.png", 580, 373));

// 7. Limitations
children.push(h1("7. Limitations and Future Work"));
[
  "The corpus (425 sentences, 869-word vocabulary) is intentionally small for a fast, fully offline demo; predictions and grammar coverage are correspondingly narrow. Training on a larger corpus (millions of tokens) would substantially improve fluency and reduce overfitting.",
  "Grammar correction is rule-based for detection (with LM re-ranking for acceptance) rather than a full seq2seq grammar-error-correction model (e.g. a transformer trained on parallel error/correction pairs), which was out of scope for a CPU-only, offline prototype.",
  "The generative rewrite variant can occasionally produce a slightly awkward continuation since the language model has limited training data; this is expected and improves directly with corpus size.",
  "The current model re-trains from scratch each time train_lm.py is run; a production system would checkpoint and fine-tune incrementally as new writing data becomes available.",
].forEach(t => children.push(bullet(t)));

children.push(h1("8. How to Run"));
children.push(...code(
  "cd writing_assistant\n" +
  "pip install torch flask pyspellchecker --break-system-packages\n" +
  "python3 src/build_corpus.py     # generate data/corpus.txt\n" +
  "python3 src/train_lm.py         # trains GRU + LSTM, saves to models/\n" +
  "python3 app.py                  # serves the app on http://localhost:5000"
));

const doc = new Document({
  sections: [{
    properties: { page: { size: PAGE, margin: { top: 1000, bottom: 1000, left: 1200, right: 1200 } } },
    children,
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("/home/claude/writing_assistant/report/Inkwell_Architecture_Report.docx", buf);
  console.log("Report written.");
});
