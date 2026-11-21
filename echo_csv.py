import csv
import os
import numpy as np
from scratch import read_audio, write_audio
from echo import embed_echo

#config settings
DATA = "data/arctic"
RATE = 1.0      # what fraction amount of samples that hide a bit, so like 1.0 is every single one (true value of about 50% because binary is 0s and 1s and so theres a 50% chance the bit is already correct and doesnt need to be changed holy fuck this is a long comment
SEED = 6767     # same seed means we (and others) can reproduce our results]
FRAME = 2048

FIELDS = ["path", "label", "method", "rate", "cover_id", "speaker", "split"]
#         folder   0-1      steg     samples  clip num    person     60/10/30

def main():
    with open(f"{DATA}.csv", "w", newline="") as f:
        rows = list(csv.DictReader(f))
    clean = [row for row in rows if row["method"] == "none"]

    folder = f"echo_{RATE}"
    os.makedirs(f"{DATA}/{folder}", exist_ok=True)

    # makes sure duplicate stuff isn't written if this gets ran more than once
    rows = [row for row in rows if not row["path"].startswith(folder + "/")]

    print(f"making echo copies of {len(clean)} clean clips at rate {RATE}")

    rng = np.random.default_rng(SEED)

    made = 0
    for row in clean:
        audio, paramaters = read_audio(f"{DATA}/{row['path']}")

        #echo hides 1 bit per frame so the most we can fit is len(audio) // frame total bits
        n_bits = round(RATE * (len(audio) // FRAME))\

        #if audio is too short to hide anything it continues so it doesn't copy
        if n_bits < 1:
            continue

        bits = rng.integers(0,2, size = n_bits, dtype = np.unit8)
        stego = embed_echo(audio, bits)

        path = f"{folder}/{row['cover_id']}.wav"
        write_audio(f"{DATA}/{path}", stego, paramaters)

        rows.append({
            "path": path,
            "label": 1,     #1 = has hidden data
            "method": "echo",
            "rate": RATE,
            "cover_id": row['cover_id'],
            "speaker": row['speaker'],
            "split": row['split'],
        })
        made += 1

    #write everything back
    with open(f"{DATA}/manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"done, wrote {len(clean)} files to {DATA}/{folder}/")

if __name__ == "__main__":
    main()