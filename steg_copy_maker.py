"""
steg_copy_maker.py - makes an LSB stego copy of every clean clip in data/manifest.csv

For each clean clip its gonna:
  1. read the clip
  2. makes a random secret message      so thats like rate times the amount of bits
  3. hides it                           calls embed_lsb or any other function we write
  4. saves the copy to data/lsb_<RATE>/
  5. adds a row for the copy to the manifest so we keep everything nice and organized

data prep gotta be ran first tho this is like step 2 or 3
"""

import csv
import os
import numpy as np
from scratch import read_audio, write_audio, embed_lsb

# config settins
DATA = "data/arctic"   # folder with csv
RATE = 1.0      # what fraction amount of samples that hide a bit, so like 1.0 is every single one (true value of about 50% because binary is 0s and 1s and so theres a 50% chance the bit is already correct and doesnt need to be changed holy fuck this is a long comment
SEED = 6767     # same seed means we (and others) can reproduce our results

FIELDS = ["path", "label", "method", "rate", "cover_id", "speaker", "split"]
#         folder   0-1      steg     samples  clip num    person     60/10/30

def main():
    # open the manifest, read the manifest, cut off anything that isn't a clean clip if it exists
    with open(f"{DATA}/manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    clean = [row for row in rows if row["method"] == "none"]

    folder = f"lsb_{RATE}"
    os.makedirs(f"{DATA}/{folder}", exist_ok=True)

    # lowk an ai fix but this is for making sure duplicate stuff isn't written if this gets ran more than once
    rows = [row for row in rows if not row["path"].startswith(folder + "/")]

    print(f"making stego copies of {len(clean)} clean clips at rate {RATE}...")

    rng = np.random.default_rng(SEED)  # seed 6767 (or not maybe, idfc)

    for row in clean:
        audio, parameters = read_audio(f"{DATA}/{row['path']}")

        bits = rng.integers(0, 2, size=round(RATE * len(audio)), dtype=np.uint8)
        stego = embed_lsb(audio, bits, rng)

        path = f"{folder}/{row['cover_id']}.wav"
        write_audio(f"{DATA}/{path}", stego, parameters)

        rows.append({
            "path": path,
            "label": 1,                  # 1 = has hidden data
            "method": "lsb_replace",
            "rate": RATE,
            "cover_id": row["cover_id"],
            "speaker": row["speaker"],   # same speaker and split as the clean clip,
            "split": row["split"],       # so each pair always stays together
        })

    # writes everything back
    with open(f"{DATA}/manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"done, wrote {len(clean)} files to {DATA}/{folder}/")


if __name__ == "__main__":
    main()
