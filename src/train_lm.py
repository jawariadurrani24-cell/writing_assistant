"""
train_lm.py
Trains two small recurrent language models (GRU and LSTM) on the local
corpus for next-word prediction, and reports/saves a comparison of their
performance (loss, perplexity, top-1 / top-3 accuracy, parameter count,
training time). Both models are saved to disk so the web app can load
whichever one is selected (GRU is used by default, per the "GRU or LSTM
- either is fine" instruction).
"""
import json
import re
import time
import math
import random
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

random.seed(42)
torch.manual_seed(42)

DATA_PATH = "/home/claude/writing_assistant/data/corpus.txt"
MODEL_DIR = "/home/claude/writing_assistant/models"
SEQ_LEN = 6          # number of context words used to predict the next word
EMBED_DIM = 96
HIDDEN_DIM = 160
BATCH_SIZE = 64
EPOCHS = 25
LR = 2e-3

# ---------------------------------------------------------------------------
# 1. Load + tokenize corpus, build vocabulary
# ---------------------------------------------------------------------------
def tokenize(line):
    line = line.lower()
    tokens = re.findall(r"[a-z']+|[.,!?;]", line)
    return tokens

with open(DATA_PATH) as f:
    lines = [l.strip() for l in f if l.strip()]

all_tokens = []
sentence_tokens = []
for line in lines:
    toks = ["<s>"] + tokenize(line) + ["</s>"]
    sentence_tokens.append(toks)
    all_tokens.extend(toks)

counter = Counter(all_tokens)
vocab = ["<pad>", "<unk>"] + [w for w, c in counter.most_common()]
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for w, i in word2idx.items()}
VOCAB_SIZE = len(vocab)
print(f"Vocabulary size: {VOCAB_SIZE}")

with open(f"{MODEL_DIR}/vocab.json", "w") as f:
    json.dump({"word2idx": word2idx, "seq_len": SEQ_LEN}, f)

# ---------------------------------------------------------------------------
# 2. Build training examples: sliding window (context -> next word)
# ---------------------------------------------------------------------------
def encode(tok):
    return word2idx.get(tok, word2idx["<unk>"])

examples = []
for toks in sentence_tokens:
    ids = [encode(t) for t in toks]
    padded = [word2idx["<pad>"]] * (SEQ_LEN - 1) + ids
    for i in range(SEQ_LEN - 1, len(padded)):
        context = padded[i - (SEQ_LEN - 1): i]
        target = padded[i]
        examples.append((context, target))

random.shuffle(examples)
split = int(len(examples) * 0.9)
train_examples, val_examples = examples[:split], examples[split:]
print(f"Training examples: {len(train_examples)}, validation: {len(val_examples)}")

class NextWordDataset(Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        ctx, tgt = self.data[idx]
        return torch.tensor(ctx, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)

train_loader = DataLoader(NextWordDataset(train_examples), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(NextWordDataset(val_examples), batch_size=BATCH_SIZE)

# ---------------------------------------------------------------------------
# 3. Model definitions
# ---------------------------------------------------------------------------
class NextWordRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, cell="gru"):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        rnn_cls = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn_cls(embed_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.cell = cell

    def forward(self, x):
        emb = self.embed(x)
        out, _ = self.rnn(emb)
        last = out[:, -1, :]
        last = self.dropout(last)
        return self.fc(last)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ---------------------------------------------------------------------------
# 4. Train + evaluate helper
# ---------------------------------------------------------------------------
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total_correct1, total_correct3, n = 0.0, 0, 0, 0
    with torch.no_grad():
        for ctx, tgt in loader:
            logits = model(ctx)
            loss = criterion(logits, tgt)
            total_loss += loss.item() * ctx.size(0)
            top3 = logits.topk(3, dim=1).indices
            total_correct1 += (top3[:, 0] == tgt).sum().item()
            total_correct3 += (top3 == tgt.unsqueeze(1)).any(dim=1).sum().item()
            n += ctx.size(0)
    avg_loss = total_loss / n
    return avg_loss, math.exp(avg_loss), total_correct1 / n, total_correct3 / n

def train_model(cell):
    model = NextWordRNN(VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, cell=cell)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    start = time.time()
    history = []
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, n = 0.0, 0
        for ctx, tgt in train_loader:
            optimizer.zero_grad()
            logits = model(ctx)
            loss = criterion(logits, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item() * ctx.size(0)
            n += ctx.size(0)
        train_loss = total_loss / n
        val_loss, val_ppl, top1, top3 = evaluate(model, val_loader, criterion)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                         "val_ppl": val_ppl, "top1_acc": top1, "top3_acc": top3})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        if epoch % 5 == 0 or epoch == 1:
            print(f"[{cell.upper()}] epoch {epoch:2d} | train_loss {train_loss:.3f} | "
                  f"val_loss {val_loss:.3f} | val_ppl {val_ppl:.2f} | "
                  f"top1 {top1:.3f} | top3 {top3:.3f}")
    elapsed = time.time() - start

    # restore best (early-stopped) checkpoint before final evaluation / saving
    model.load_state_dict(best_state)
    final_loss, final_ppl, final_top1, final_top3 = evaluate(model, val_loader, criterion)

    torch.save(model.state_dict(), f"{MODEL_DIR}/{cell}_model.pt")
    summary = {
        "cell": cell,
        "params": count_params(model),
        "train_time_sec": round(elapsed, 2),
        "best_epoch": best_epoch,
        "val_loss": round(final_loss, 4),
        "val_perplexity": round(final_ppl, 3),
        "top1_accuracy": round(final_top1, 4),
        "top3_accuracy": round(final_top3, 4),
        "history": history,
    }
    return summary

print("\n=== Training GRU model ===")
gru_summary = train_model("gru")
print("\n=== Training LSTM model ===")
lstm_summary = train_model("lstm")

comparison = {"gru": gru_summary, "lstm": lstm_summary}
with open(f"{MODEL_DIR}/comparison.json", "w") as f:
    json.dump(comparison, f, indent=2)

print("\n=== Final comparison ===")
for cell in ("gru", "lstm"):
    s = comparison[cell]
    print(f"{cell.upper():5s} | params={s['params']:,} | time={s['train_time_sec']}s | "
          f"val_ppl={s['val_perplexity']} | top1={s['top1_accuracy']} | top3={s['top3_accuracy']}")
