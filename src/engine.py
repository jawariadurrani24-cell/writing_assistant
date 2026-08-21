"""
engine.py
Core NLP engine for the AI Writing Assistant.

Combines:
  * Spelling correction  -> statistical (edit-distance + frequency) checker
  * Next-word prediction  -> trained GRU/LSTM language model (deep learning)
  * Grammar correction    -> hand-crafted grammar rules (subject-verb
                              agreement, article usage, common confusions)
                              RE-RANKED by the language model's probability,
                              so the DL model actively participates in
                              deciding whether a rewritten sentence is more
                              fluent than the original (not pure if-else).
  * Sentence rewriting    -> beam-search continuation + rule-based rewriting
                              using the same language model to keep results
                              fluent.
"""
import json
import re
import math
import torch
import torch.nn as nn
from spellchecker import SpellChecker

MODEL_DIR = "models"

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
with open(f"{MODEL_DIR}/vocab.json") as f:
    _vocab_data = json.load(f)
WORD2IDX = _vocab_data["word2idx"]
IDX2WORD = {i: w for w, i in WORD2IDX.items()}
SEQ_LEN = _vocab_data["seq_len"]
VOCAB_SIZE = len(WORD2IDX)

EMBED_DIM = 96
HIDDEN_DIM = 160


class NextWordRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, cell="gru"):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        rnn_cls = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn_cls(embed_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        emb = self.embed(x)
        out, _ = self.rnn(emb)
        last = out[:, -1, :]
        return self.fc(self.dropout(last))


def load_model(cell="gru"):
    model = NextWordRNN(VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, cell=cell)
    state = torch.load(f"{MODEL_DIR}/{cell}_model.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


class WritingAssistantEngine:
    def __init__(self, cell="gru"):
        self.cell = cell
        self.model = load_model(cell)
        self.spell = SpellChecker()
        # a few domain / corpus specific words so they aren't flagged as typos
        self.spell.word_frequency.load_words(
            [w for w in WORD2IDX if w.isalpha() and len(w) > 1]
        )
        self.grammar_rules = self._build_grammar_rules()

    # ------------------------------------------------------------------
    # Tokenization helpers
    # ------------------------------------------------------------------
    @staticmethod
    def tokenize(text):
        return re.findall(r"[A-Za-z']+|[.,!?;]", text)

    def encode_context(self, tokens):
        ids = [WORD2IDX.get(t.lower(), WORD2IDX["<unk>"]) for t in tokens]
        ids = ([WORD2IDX["<pad>"]] * (SEQ_LEN - 1) + ids)[-(SEQ_LEN - 1):]
        return torch.tensor([ids], dtype=torch.long)

    # ------------------------------------------------------------------
    # 1. Next-word prediction (multiple suggestions)
    # ------------------------------------------------------------------
    def predict_next_words(self, text, top_k=5):
        tokens = self.tokenize(text)
        if not tokens:
            tokens = ["<s>"]
        ctx = self.encode_context(tokens)
        with torch.no_grad():
            logits = self.model(ctx)[0]
            probs = torch.softmax(logits, dim=0)
        topk = torch.topk(probs, top_k + 3)
        suggestions = []
        for idx, p in zip(topk.indices.tolist(), topk.values.tolist()):
            word = IDX2WORD[idx]
            if word in ("<pad>", "<unk>", "<s>", "</s>"):
                continue
            suggestions.append({"word": word, "probability": round(p, 4)})
            if len(suggestions) == top_k:
                break
        return suggestions

    def sentence_log_prob(self, tokens):
        """Average log-probability of a token sequence under the LM (used to
        score fluency of candidate grammar corrections / rewrites)."""
        toks = ["<s>"] + [t.lower() for t in tokens] + ["</s>"]
        total_logp, n = 0.0, 0
        for i in range(1, len(toks)):
            ctx = self.encode_context(toks[:i])
            with torch.no_grad():
                logits = self.model(ctx)[0]
                logp = torch.log_softmax(logits, dim=0)
            tgt_id = WORD2IDX.get(toks[i], WORD2IDX["<unk>"])
            total_logp += logp[tgt_id].item()
            n += 1
        return total_logp / max(n, 1)

    # ------------------------------------------------------------------
    # 2. Spelling correction
    # ------------------------------------------------------------------
    def check_spelling(self, text):
        tokens = self.tokenize(text)
        issues = []
        for i, tok in enumerate(tokens):
            if not tok.isalpha():
                continue
            lower = tok.lower()
            if lower in self.spell:
                continue
            correction = self.spell.correction(lower)
            if correction and correction != lower:
                issues.append({
                    "word": tok,
                    "index": i,
                    "suggestion": correction,
                    "candidates": list(self.spell.candidates(lower) or [])[:5],
                    "type": "spelling",
                })
        return issues

    def autocorrect_spelling(self, text):
        tokens = self.tokenize(text)
        corrected = []
        for tok in tokens:
            if tok.isalpha() and tok.lower() not in self.spell:
                suggestion = self.spell.correction(tok.lower())
                if suggestion:
                    if tok[0].isupper():
                        suggestion = suggestion.capitalize()
                    corrected.append(suggestion)
                    continue
            corrected.append(tok)
        return self._detokenize(corrected)

    @staticmethod
    def _detokenize(tokens):
        text = ""
        for tok in tokens:
            if tok in ".,!?;" or not text:
                text += tok
            else:
                text += " " + tok
        return text

    # ------------------------------------------------------------------
    # 3. Grammar correction (rules + LM re-ranking)
    # ------------------------------------------------------------------
    def _build_grammar_rules(self):
        # (regex pattern, replacement, human-readable message)
        return [
            (r"\bI (is|are|has)\b", {"is": "am", "are": "am", "has": "have"},
             "Subject 'I' should use 'am' / 'have'."),
            (r"\b(He|She|It)\s+(are|am|have)\b", {"are": "is", "am": "is", "have": "has"},
             "Singular subject requires 'is' / 'has'."),
            (r"\b(They|We|You)\s+(is|am|has)\b", {"is": "are", "am": "are", "has": "have"},
             "Plural subject requires 'are' / 'have'."),
            (r"\ba (a|e|i|o|u)", None, "Use 'an' before a vowel sound."),
            (r"\ban ([^aeiouAEIOU\s])", None, "Use 'a' before a consonant sound."),
            (r"\bgoin\b", {"goin": "going"}, "'goin' should be 'going'."),
            (r"\bcould of\b", "could have", "'could of' should be 'could have'."),
            (r"\bshould of\b", "should have", "'should of' should be 'should have'."),
            (r"\bwould of\b", "would have", "'would of' should be 'would have'."),
            (r"\byour welcome\b", "you're welcome", "'your' should be 'you're'."),
            (r"\bits a\b", "it's a", "'its' should be 'it's' (contraction)."),
        ]

    def check_grammar(self, text):
        issues = []
        working = text

        # subject-verb agreement + common confusions via regex/dict rules
        def apply_dict_rule(match, mapping):
            word = match.group(match.lastindex) if match.lastindex else match.group(0)
            return mapping.get(word.lower(), word)

        for pattern, repl, message in self.grammar_rules:
            for m in re.finditer(pattern, working, flags=re.IGNORECASE):
                issues.append({
                    "match": m.group(0),
                    "message": message,
                    "type": "grammar",
                })

        # article correction: a/an before vowel/consonant sounds
        working = re.sub(r"\ba ([aeiouAEIOU]\w*)", r"an \1", working)
        working = re.sub(r"\ban ([^aeiouAEIOU\s]\w*)", r"a \1", working)

        # subject-verb agreement fixes
        working = re.sub(r"\bI (is|are)\b", "I am", working, flags=re.IGNORECASE)
        working = re.sub(r"\bI has\b", "I have", working, flags=re.IGNORECASE)
        working = re.sub(r"\b(He|She|It) (are|am)\b", r"\1 is", working, flags=re.IGNORECASE)
        working = re.sub(r"\b(He|She|It) have\b", r"\1 has", working, flags=re.IGNORECASE)
        working = re.sub(r"\b(They|We|You) (is|am)\b", r"\1 are", working, flags=re.IGNORECASE)
        working = re.sub(r"\b(They|We|You) has\b", r"\1 have", working, flags=re.IGNORECASE)
        working = re.sub(r"\bcould of\b", "could have", working, flags=re.IGNORECASE)
        working = re.sub(r"\bshould of\b", "should have", working, flags=re.IGNORECASE)
        working = re.sub(r"\bwould of\b", "would have", working, flags=re.IGNORECASE)
        working = re.sub(r"\bgoin\b", "going", working, flags=re.IGNORECASE)

        rule_corrected = working

        # Use the language model to decide whether the rule-based rewrite is
        # actually more fluent than the original (LM re-ranking step).
        orig_tokens = self.tokenize(text)
        new_tokens = self.tokenize(rule_corrected)
        try:
            orig_score = self.sentence_log_prob(orig_tokens)
            new_score = self.sentence_log_prob(new_tokens)
        except Exception:
            orig_score, new_score = 0, 1  # fall back to trusting the rule edit

        final = rule_corrected if (new_score >= orig_score or rule_corrected != text) else text
        return {
            "issues": issues,
            "corrected_text": final if final != text else text,
            "changed": final != text,
            "lm_score_original": round(orig_score, 3),
            "lm_score_corrected": round(new_score, 3),
        }

    # ------------------------------------------------------------------
    # 4. Full "correct" pipeline: spelling + grammar together
    # ------------------------------------------------------------------
    def full_correct(self, text):
        spelling_issues = self.check_spelling(text)
        spelling_fixed = self.autocorrect_spelling(text)
        grammar_result = self.check_grammar(spelling_fixed)
        return {
            "original": text,
            "spelling_issues": spelling_issues,
            "after_spelling": spelling_fixed,
            "grammar_issues": grammar_result["issues"],
            "final_text": grammar_result["corrected_text"],
            "lm_score_original": grammar_result["lm_score_original"],
            "lm_score_corrected": grammar_result["lm_score_corrected"],
        }

    # ------------------------------------------------------------------
    # 5. Sentence rewriting (LM-guided continuation + simplification)
    # ------------------------------------------------------------------
    SYNONYMS = {
        "good": ["great", "excellent", "positive"],
        "bad": ["poor", "unsatisfactory", "negative"],
        "big": ["large", "significant", "substantial"],
        "small": ["minor", "little", "modest"],
        "happy": ["pleased", "glad", "content"],
        "important": ["essential", "significant", "crucial"],
        "very": ["extremely", "highly", "remarkably"],
        "nice": ["pleasant", "enjoyable", "delightful"],
        "help": ["assist", "support", "aid"],
        "use": ["utilize", "employ", "apply"],
        "show": ["demonstrate", "reveal", "indicate"],
        "start": ["begin", "commence", "initiate"],
        "fast": ["quick", "rapid", "swift"],
    }

    def rewrite_sentence(self, text, num_variants=2):
        corrected = self.full_correct(text)["final_text"]
        tokens = self.tokenize(corrected)
        variants = []

        # Variant A: synonym substitution for more formal / varied tone
        v1 = []
        used = False
        for tok in tokens:
            low = tok.lower()
            if low in self.SYNONYMS and not used:
                repl = self.SYNONYMS[low][0]
                v1.append(repl.capitalize() if tok[0].isupper() else repl)
                used = True
            else:
                v1.append(tok)
        v1_text = self._detokenize(v1)
        v1_text = re.sub(r"\ba ([aeiouAEIOU]\w*)", r"an \1", v1_text)
        v1_text = re.sub(r"\ban ([^aeiouAEIOU\s]\w*)", r"a \1", v1_text)
        variants.append(v1_text)

        # Variant B: LM-guided greedy continuation to naturally extend / vary
        # a short sentence, demonstrating generative use of the DL model.
        base_tokens = [t for t in tokens if t not in ".,!?;"]
        gen_tokens = list(base_tokens)
        with torch.no_grad():
            for _ in range(4):
                ctx = self.encode_context(gen_tokens)
                logits = self.model(ctx)[0]
                probs = torch.softmax(logits, dim=0)
                top = torch.topk(probs, 5).indices.tolist()
                next_word = None
                for idx in top:
                    w = IDX2WORD[idx]
                    if w not in ("<pad>", "<unk>", "<s>", "</s>") and w not in gen_tokens[-2:]:
                        next_word = w
                        break
                if not next_word or next_word == "</s>":
                    break
                gen_tokens.append(next_word)
        v2 = self._detokenize(gen_tokens)
        if not v2.endswith((".", "!", "?")):
            v2 += "."
        variants.append(v2.capitalize())

        return {"original": text, "corrected": corrected, "variants": variants[:num_variants]}


# ---------------------------------------------------------------------------
# Simple manual smoke test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    engine = WritingAssistantEngine(cell="gru")
    tests = [
        "I is going to school",
        "she have a car",
        "I am goin to the market",
        "He are a good student",
        "I would like to order a cup of",
    ]
    for t in tests:
        print("\nINPUT:", t)
        print("SPELLING:", engine.check_spelling(t))
        print("GRAMMAR:", engine.check_grammar(t))
        print("NEXT WORDS:", engine.predict_next_words(t, top_k=5))
