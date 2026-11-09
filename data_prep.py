#authors:


"""
'meh meh meh im concerned that your data collection isnt done yet' yeah ok buddy
this awesome file will do nice things and organize the data to use soon after

it will do 4 things
  it will find every librespeech flac file
  it will use ffmpeg to convert the flac into 16-bit wav format ( data/cover/<clip_id>.wav )
  it splits the speakers into the 60/10/30 training data sections while keeping speakers together and not mixed
  it writes data/manifest.csv with one row per cover file

Step 2 (the LSB embedding script) reads this manifest and adds a row for each
stego file it makes, copying the cover's speaker and split.
the intention is that the lsb embedding script will read the manifest and then add a row for each
stego file that it makes across from the cover (original) file

u can do this:
  python prepare_data.py

  or this to run it:
  python prepare_data.py --librispeech LibriSpeech/dev-clean --out data --seed 4240
"""

import argparse
import csv
import random
import shutil
import subprocess
import sys
from pathlib import Path
#holy libraries


# Column orderings for manifest.csv (should be same as manifest_template.csv)
FIELDS = ["path", "label", "method", "rate", "cover_id", "speaker", "split"]

# we love wav here man
def convert_to_wav(flac_path, wav_path):
    #this part is doing a really smart thing and naming it a temp name first so we can catch unfinished junk
    tmp_path = wav_path.with_suffix(".tmp.wav")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
         "-i", str(flac_path), "-c:a", "pcm_s16le", str(tmp_path)],
        check=True,  #e rror if ffmpeg fails instead of silently continuing
    )
    tmp_path.replace(wav_path)


def speaker_of(path):
    # LibriSpeech: <speaker>-<chapter>-<utterance>.flac   ARCTIC: cmu_us_<speaker>_arctic/wav/arctic_a0001.wav
    if path.suffix == ".flac":
        return path.stem.split("-")[0]
    return path.parent.parent.name.split("_")[2]


def split_speakers(speakers, seed, val_frac=0.15, test_frac=0.15):
    #yeah so this is gonna be using a pretty simple random seed.
    # identical seeds will keep shuffles identical across runs and machines
    speakers = sorted(speakers)  # sort first so the shuffle is reproducible (ts is an ai fix i didnt catch this)
    random.Random(seed).shuffle(speakers)
    n_val = round(len(speakers) * val_frac)
    n_test = round(len(speakers) * test_frac)

    split_of = {}
    for i, spk in enumerate(speakers):
        if i < n_test:
            split_of[spk] = "test"
        elif i < n_test + n_val:
            split_of[spk] = "val"
        else:
            split_of[spk] = "train"
    return split_of


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--librispeech", default="LibriSpeech/dev-clean")
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=4240)
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("Error: ffmpeg not found. Install it and make sure it's on your PATH.")

    src = Path(args.librispeech)
    out = Path(args.out)
    (out / "cover").mkdir(parents=True, exist_ok=True)

    flacs = sorted(src.rglob("*.flac")) + sorted(src.rglob("*.wav"))
    print(f"converting {len(flacs)} files...")

    # LibriSpeech file names are <speaker>-<chapter>-<utterance>.flac
    speakers = {speaker_of(f) for f in flacs}
    split_of = split_speakers(speakers, args.seed)

    rows = []
    for flac in flacs:
        clip_id = flac.stem if flac.suffix == ".flac" else f"{speaker_of(flac)}-{flac.stem}"  # e.g. "1272-128104-0000"
        speaker = clip_id.split("-")[0]      # e.g. "1272"
        wav = out / "cover" / f"{clip_id}.wav"

        if not wav.exists():                 # skip finished files so reruns are fast
            convert_to_wav(flac, wav)

        rows.append({
            "path": f"cover/{clip_id}.wav",  # relative path so the folder can be moved, common fail point
            "label": 0,                      # 0 = clean cover, anything else is steg'd
            "method": "none",
            "rate": 0,
            "cover_id": clip_id,
            "speaker": speaker,
            "split": split_of[speaker],
        })

    # ai fix apparently makes sure windows wont add a blank line between rows, seems true to me
    # but if theres formatting issues look here first
    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # quick printed summary to make sure the split works
    for name in ("train", "val", "test"):
        n_spk = sum(1 for s in split_of.values() if s == name)
        print(f"{name}: {n_spk} speakers")
    print(f"wrote {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()