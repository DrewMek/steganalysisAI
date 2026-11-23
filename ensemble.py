"""
ensemble.py run every test clip through all 3 specialists and call it stego if ANY of them say it is


Run:   python ensemble.py      uses the models from the first runs (seed 4240) you can add a number after the .py to customize the seed

"""

import sys
from collections import defaultdict

import torch

import train_cnn as T

MODELS = {"lsb_replace": "lsb", "echo": "wave", "wavmark": "wave", "all": "both"}
SPLIT = "test"
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 4240


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    T.METHOD = "all"
    data = T.StegoDataset(SPLIT, train=False)  # all of the same clips that the generalist sees

    models = {}
    for name, features in MODELS.items():
        T.FEATURES = features
        model = T.StegoCNN().to(device)
        model.load_state_dict(torch.load(f"{T.DATA}/best_{name}_s{SEED}.pt"))
        model.eval()
        models[name] = (model, features)

    right = defaultdict(lambda: defaultdict(int))  # right[model][true method] represents how many it got right
    total = defaultdict(int)                       # total[true method]
    with torch.no_grad():
        for i in range(len(data)):
            row = data.rows[i]
            is_stego = row["label"] == "1"
            said_stego = {}
            for name, (model, features) in models.items():
                T.FEATURES = features  # sets it so each model gets the input it was trained on
                x, _, _ = data.all_chunks(i)
                said_stego[name] = torch.softmax(model(x.to(device)), dim=1)[:, 1].mean().item() > 0.5
            said_stego["ensemble"] = said_stego["lsb_replace"] or said_stego["echo"] or said_stego["wavmark"]
            total[row["method"]] += 1
            for name, guess in said_stego.items():
                right[name][row["method"]] += int(guess == is_stego)

    cols = ["none", "lsb_replace", "echo", "wavmark"]
    print(f"seed {SEED} models, {SPLIT} clips: " + ", ".join(f"{c} {total[c]}" for c in cols))
    print(f"{'model':22s} {'clean ok':>9s} {'lsb caught':>11s} {'echo caught':>12s} {'wavmark caught':>15s} {'overall':>8s}")
    labels = {"lsb_replace": "lsb specialist", "echo": "echo specialist", "wavmark": "wavmark specialist",
              "ensemble": "ensemble (any of 3)", "all": "generalist"}
    for name in ("lsb_replace", "echo", "wavmark", "ensemble", "all"):
        r = right[name]
        overall = sum(r.values()) / sum(total.values())
        print(f"{labels[name]:22s} " + " ".join(f"{r[c] / total[c]:>{w}.1%}" for c, w in zip(cols, (9, 11, 12, 15)))
              + f" {overall:>8.1%}")


if __name__ == "__main__":
    main()
