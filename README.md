# Inkwell — AI Writing Assistant (Educational Prototype)

A small, self-contained AI-powered writing assistant inspired by Grammarly.
Detects spelling and grammar mistakes, predicts the next word as you type,
suggests multiple corrections, auto-corrects, and rewrites sentences —
built with a GRU/LSTM deep-learning language model plus classic NLP.

## Deliverables in this package

| Deliverable | Location |
|---|---|
| Source code | `app.py`, `src/`, `templates/` |
| Dataset | `data/corpus.txt` |
| Pretrained models | `models/gru_model.pt`, `models/lstm_model.pt`, `models/vocab.json`, `models/comparison.json` |
| Working application | Flask app — see "How to run" below |
| Architecture report | `report/Inkwell_Architecture_Report.docx` |
| Screenshots | `screenshots/*.png` |
| Example sentences | `report/example_sentences.md` |
| Model comparison | inside the architecture report, section 3.2, and `models/comparison.json` |

## Features

**Minimum requirements**
- Text input (live browser textarea)
- Spelling correction (statistical, pyspellchecker)
- Grammar correction (rule-based, re-ranked by the language model's fluency score)
- Next-word prediction (2-layer GRU / LSTM recurrent network, trained from scratch)
- Suggestion interface (inline underlines + click-to-accept panel)
- Genuine AI/ML component (deep-learning LM used for prediction, grammar re-ranking, and generative rewriting — not pure if-else)

**Added features**
- Multiple next-word suggestions (top-5 with probabilities)
- Auto-correction while typing (one click)
- Sentence rewriting (synonym-substitution + LM-guided generative variant)
- Live GRU ⇄ LSTM model switch in the UI, for direct comparison

## How to run

```bash
cd writing_assistant
pip install torch flask pyspellchecker --break-system-packages

# 1. (optional — corpus + models are already included, but this is how they were built)
python3 src/build_corpus.py      # regenerate data/corpus.txt
python3 src/train_lm.py          # retrain GRU + LSTM, saves to models/

# 2. Run the app
python3 app.py
# open http://localhost:5000
```

Other scripts:
- `src/demo_examples.py` — regenerates `report/example_sentences.md`
- `src/make_screenshots.py` — regenerates `screenshots/*.png` (requires the Flask app running and `wkhtmltoimage` installed)
- `src/build_report.js` — regenerates the architecture report (`node src/build_report.js`, requires the `docx` npm package)

## Project structure

```
writing_assistant/
├── app.py                    # Flask backend (REST API)
├── templates/index.html      # single-page UI
├── src/
│   ├── build_corpus.py       # generates the training corpus
│   ├── train_lm.py           # trains GRU + LSTM next-word models
│   ├── engine.py             # core NLP engine (spelling/grammar/next-word/rewrite)
│   ├── demo_examples.py      # generates example-sentence report
│   ├── make_screenshots.py   # generates documentation screenshots
│   └── build_report.js       # generates the architecture report (docx)
├── data/corpus.txt           # training corpus (425 sentences)
├── models/                   # trained GRU/LSTM weights + vocab + comparison metrics
├── screenshots/              # UI screenshots
└── report/                   # architecture report + example sentences
```

## Notes on scope

This is an educational prototype, not a production system. Because the
sandbox used to build it cannot reach external corpus/model-hub servers
(e.g. Project Gutenberg, Hugging Face Hub, NLTK data servers), the training
corpus was generated locally rather than downloaded, and the language model
was trained from scratch on that corpus. See section 7 ("Limitations and
Future Work") of the architecture report for details and how this would be
scaled up.
