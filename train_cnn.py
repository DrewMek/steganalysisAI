"""
train_cnn.py - trains a small 1D CNN to tell clean clips (label 0) from stego clips (label 1)

What it does:
  1. reads data/manifest.csv
  2. trains on the data marked ;train'
  3. checks accuracy on the val data after every epoch and saves the best version
  4. tests that best version and checks it on the test split, and thats our final result!

50% accuracy is our baseline, since itll be right half of the time no matter what.

Run:   python train_cnn.py
"""

import csv
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from scratch import read_audio

# Settings
DATA = "data/arctic"           # folder with manifest.csv, cover/ and lsb_1.0/
METHOD = "lsb_replace"   # which stego files to train on, make sure it matches whats in the manifest
CLIP_LEN = 16000         # just dont touch this shit
BATCH_SIZE = 32          # how many clips get looked at before learning rate applies
EPOCHS = 10              # how many loops over the training clips
LEARNING_RATE = 1e-3     # how big each weight update is, be careful if you tune this part its important
SEED = 4240
FEATURES = "lsb"         # how a chunk becomes CNN input (see make_input). "lsb" = last bit + clipped residual


# ---------------------------------------------------------------------------
# Turning a chunk of audio into CNN input. Each hiding method leaves a different kind of
# trace, so each kind of input gets its own branch here. New kind of input -> new branch
# + its channel count in IN_CHANNELS, then set FEATURES. Nothing else needs to change.
# ---------------------------------------------------------------------------
IN_CHANNELS = {"lsb": 2}  # how many channels each kind of input has


def make_input(chunk):
    if FEATURES == "lsb":
        # Give the CNN two views of the chunk (2 "channels", like left/right in stereo):
        # 1: the last bit of the sample
        # 2: the residual, or a diff of diffs (how much changed vs how much the change changed)

        x = chunk.astype(np.int64)
        residual = np.zeros_like(x)
        residual[1:-1] = -x[:-2] + 2 * x[1:-1] - x[2:]
        last_bit = (x & 1) * 2 - 1
        return np.stack([last_bit, np.clip(residual, -3, 3)])  # (2, CLIP_LEN)
    raise ValueError(f"unknown FEATURES setting: {FEATURES}")


# ---------------------------------------------------------------------------
# The data: turns rows of the manifest into (audio chunk, label) pairs
# ---------------------------------------------------------------------------
class StegoDataset(Dataset):
    """PyTorch asks this for item 0, item 1, ... and gets back (audio chunk, label)."""

    def __init__(self, split, train):
        with open(f"{DATA}/manifest.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        # keep this split's clean clips plus the stego clips made with METHOD
        self.rows = [r for r in rows if r["split"] == split and r["method"] in ("none", METHOD)]
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        audio, _ = read_audio(f"{DATA}/{row['path']}")

        # The CNN needs every example to be the same length, so cut out a CLIP_LEN chunk
        if len(audio) < CLIP_LEN:  # shorter than one chunk: pad the end with zeros
            audio = np.pad(audio, (0, CLIP_LEN - len(audio)))
        if self.train:
            start = random.randint(0, len(audio) - CLIP_LEN)  # random spot: more variety to learn from
        else:
            start = (len(audio) - CLIP_LEN) // 2              # middle: same chunk every time we check
        chunk = audio[start:start + CLIP_LEN]

        x = torch.tensor(make_input(chunk), dtype=torch.float32)
        y = int(row["label"])
        return x, y

    def all_chunks(self, i):
        """Every CLIP_LEN chunk of clip i, back to back, so a whole clip can be scored at once."""
        row = self.rows[i]
        audio, _ = read_audio(f"{DATA}/{row['path']}")
        if len(audio) < CLIP_LEN:
            audio = np.pad(audio, (0, CLIP_LEN - len(audio)))
        starts = list(range(0, len(audio) - CLIP_LEN + 1, CLIP_LEN))
        if starts[-1] + CLIP_LEN < len(audio):  # one more chunk ending at the very end, so no audio is skipped
            starts.append(len(audio) - CLIP_LEN)
        x = np.stack([make_input(audio[s:s + CLIP_LEN]) for s in starts])
        return torch.tensor(x, dtype=torch.float32), int(row["label"]), row["speaker"]


# The model and stuff.  need to review before final as parts are heavily ai assisted
class StegoCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # The learned layers. Each block:
        #   Conv1d      - slides small filters along the audio, looking for patterns
        #   BatchNorm1d - keeps the numbers in a sensible range to control the stability of training
        #   ReLU        - zeroes out negatives
        #   AvgPool1d   - shrinks the length by 4, so later layers see a wider stretch of audio
        self.features = nn.Sequential(
            nn.Conv1d(IN_CHANNELS[FEATURES], 16, kernel_size=5, padding=2), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=5, padding=2), nn.BatchNorm1d(16), nn.ReLU(),
            nn.AvgPool1d(4),                                      # 16000 -> 4000 long
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AvgPool1d(4),                                      # 4000 -> 1000
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AvgPool1d(4),                                      # 1000 -> 250
            nn.Conv1d(64, 128, kernel_size=5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),                              # average over the whole chunk -> 128 numbers
        )
        # Final layer: 128 numbers -> 2 scores (clean, stego). The bigger score is the guess.
        self.classifier = nn.Linear(128, 2)

    def forward(self, x):          # x: (batch, channels, CLIP_LEN)
        x = self.features(x)       # (batch, 128, 1)
        x = x.flatten(1)           # (batch, 128)
        return self.classifier(x)  # (batch, 2)



# Training and checking
def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()  # turns on training behaviour
    total_loss, correct, count = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        scores = model(x)              # 1. guess?
        loss = loss_fn(scores, y)      # 2. if wrong, how wrong?
        optimizer.zero_grad()          # 3. clear the last batch's gradients
        loss.backward()                # 4. work out which way to nudge every weight
        optimizer.step()               # 5. nudge them
        total_loss += loss.item() * len(y)
        correct += (scores.argmax(1) == y).sum().item()
        count += len(y)
    return total_loss / count, correct / count


def evaluate(model, dataset, device):
    model.eval()  # turns off training behaviour
    right, total = defaultdict(int), defaultdict(int)
    with torch.no_grad():  # just measuring, no gradient tracking (ai fix, investigate further later)
        for i in range(len(dataset)):
            x, y, speaker = dataset.all_chunks(i)
            p_stego = torch.softmax(model(x.to(device)), dim=1)[:, 1].mean().item()
            right[speaker] += int((p_stego > 0.5) == y)
            total[speaker] += 1
    per_speaker = {s: right[s] / total[s] for s in sorted(total)}
    return sum(right.values()) / sum(total.values()), per_speaker


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"  # uses an NVIDIA GPU if there is one (YOU REALLY WANT TO USE ONE)

    train_loader = DataLoader(StegoDataset("train", train=True), batch_size=BATCH_SIZE, shuffle=True)
    val_set = StegoDataset("val", train=False)
    test_set = StegoDataset("test", train=False)
    print(f"device: {device} | clips: train {len(train_loader.dataset)}, "
          f"val {len(val_set)}, test {len(test_set)}")

    model = StegoCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()  # standard loss for "pick one of these classes"
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # shrink the learning rate smoothly toward 0 over the run, so the model settles down
    # instead of bouncing around at the end
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val = 0.0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_acc, _ = evaluate(model, val_set, device)
        line = f"epoch {epoch:2d} | train loss {train_loss:.3f}, acc {train_acc:.1%} | val acc {val_acc:.1%}"
        if val_acc > best_val:  # keep the version that does best on val, not just the last one
            best_val = val_acc
            torch.save(model.state_dict(), f"{DATA}/best_model.pt")  # data/ is in .gitignore
            line += "  <- best so far, saved"
        print(line)
        scheduler.step()

    model.load_state_dict(torch.load(f"{DATA}/best_model.pt"))
    val_acc, val_per_speaker = evaluate(model, val_set, device)
    test_acc, test_per_speaker = evaluate(model, test_set, device)
    print(f"\nTEST accuracy (best model, whole clips): {test_acc:.1%}")
    for name, per in (("val", val_per_speaker), ("test", test_per_speaker)):
        print(f"{name} per speaker: " + ", ".join(f"{s} {a:.1%}" for s, a in per.items()))


if __name__ == "__main__":
    main()
