#ok basically this makes a wavmark copy of each CLEAN ORIGINAL clip in manifest.csv. it is essentially copied from steg_copy_maker.py just calls the wavmark method instead of lsb (obviously)
#for each clip it will hide random 16 bit payload using wavmark encode, save to wavmark folder, check payload decodes (basically checks if it HAS a payload), then adds row to manifest.csv
#note: will save its progress incase it gets stopped for whatever reason. can just run again and itll continue where it left at

#imports!
import csv
import os
import soundfile as sf
import wavmark
from wavmark_method import DEFAULT_SEED, load_wavmark_model, wavmark_encode_file

# config / constnts
#folder with manifest.csv i lowkey copied from steg_copy_maker.py and train_cnn.py
DATA = "data/arctic"
#drops copies into wavmark folder
FOLDER = "wavmark"
#sets method type (wavemark)
METHOD = "wavmark" 
#seed 
SEED = DEFAULT_SEED
#decode copy to make sure it actually has a payload (might be able to just comment this part out idk if its necesary)
CHECK_DECODE = True 
#skips already ran clips
RESUME = True 
#write manifest and .csv file every this many clips just in case pc explodes while this is running
SAVE_EVERY = 25  
FIELDS = ["path", "label", "method", "rate", "cover_id", "speaker", "split"]
PAYLOAD_FIELDS = ["cover_id", "payload", "encoded_sections", "skip_sections", "snr", "decoded", "ber"]

#writes csv file with given path, fieldnames, rows
def write_csv(path, fieldnames, rows):
    #writes to temp file first incase corruption while writing
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    #replace temp file w actual file
    os.replace(tmp, path)

#main func
def main():
    #paths + makes wavemark folder if it isnt alr there
    manifest_path = f"{DATA}/manifest.csv"
    payloads_path = f"{DATA}/{FOLDER}/payloads.csv"
    os.makedirs(f"{DATA}/{FOLDER}", exist_ok=True)
    #read manifest.csv & filter out data with NO method which have no payloads (assumedly)
    with open(manifest_path, newline="") as f:
        rows = list(csv.DictReader(f))
    clean = [row for row in rows if row["method"] == "none"]

    # a clip counts as finished only if it has a manifest row, a payloads.csv row AND the file exists.
    # if data_prep.py got rerun (which wipes stego rows) those clips just get redone
    payload_rows = []
    if RESUME and os.path.exists(payloads_path):
        with open(payloads_path, newline="") as f:
            old_payloads = {r["cover_id"]: r for r in csv.DictReader(f)}
        in_manifest = {r["cover_id"] for r in rows if r["path"].startswith(FOLDER + "/")}
        done = {cid for cid in old_payloads
                if cid in in_manifest and os.path.exists(f"{DATA}/{FOLDER}/{cid}.wav")}
        payload_rows = [old_payloads[cid] for cid in sorted(done)]
    else:
        done = set()
    #drops extra rows that arent done if running is cancelled in case something explodes when it running
    rows = [row for row in rows
            if not row["path"].startswith(FOLDER + "/") or row["cover_id"] in done]
    todo = [row for row in clean if row["cover_id"] not in done]
    #shows how far it has progresesd so far and what is left todo
    print(f"{len(done)} clips already done, making wavmark copies of {len(todo)} more...")
    #load model!!!!!!!!
    model = load_wavmark_model()
    skipped = []
    not_decoded = 0

    #save progress to .csv files
    def save():
        write_csv(manifest_path, FIELDS, rows)
        write_csv(payloads_path, PAYLOAD_FIELDS, payload_rows)

    #this makes wavemark copies of clean clips & drops into wavemark folder
    for n, row in enumerate(todo, 1):
        path = f"{FOLDER}/{row['cover_id']}.wav"
        #checks if file is alr there and ksips if so
        try:
            payload, info = wavmark_encode_file(model, f"{DATA}/{row['path']}", f"{DATA}/{path}", SEED)
        #checks if file is too quiet to actually watermark and if exception it skips
        except ValueError as err:
            skipped.append((row["cover_id"], str(err)))
            continue

        # if no encoed clip, then it removes that file/skips
        if info["encoded_sections"] == 0:
            os.remove(f"{DATA}/{path}")
            skipped.append((row["cover_id"], "no part of the clip could be watermarked"))
            continue
        #reads steg file to check watermark
        stego, _ = sf.read(f"{DATA}/{path}", dtype="float64")

        #this checks to make sure watermark wasnt rounded out bc wavmark uses 16 bit so it can be quiet enough to literally disappear when saved. will remove or skip in this case
        cover, _ = sf.read(f"{DATA}/{row['path']}", dtype="float64")
        if (stego == cover).all():
            os.remove(f"{DATA}/{path}")
            skipped.append((row["cover_id"], "watermark was rounded away when saving as 16 bit"))
            continue

        #decodes watermark to check it has a payload and if it doesnt then it doesnt decode. still adds tho
        decoded_str, ber = "", ""
        if CHECK_DECODE:
            decoded, _ = wavmark.decode_watermark(model, stego, show_progress=False)
            if decoded is None:
                not_decoded += 1
            else:
                decoded_str = "".join(map(str, decoded))
                ber = f"{float((payload != decoded).mean()):.4f}"

        #appends row to csv with details
        rows.append(
            {
            "path": path,
            #label, 1 if has hidden data or 0 if not 
            "label": 1,                   
            #method (waveamark)
            "method": METHOD,
            #rate + payload bits per sample
            "rate": 16 / len(stego),   
            #unique id
            "cover_id": row["cover_id"],
            #same spearker/split vars for og clip
            "speaker": row["speaker"],       
            "split": row["split"],          
        })

        #appends same rows and details to payload csv
        payload_rows.append(
            {
            "cover_id": row["cover_id"],
            "payload": "".join(map(str, payload)),
            "encoded_sections": info["encoded_sections"],
            "skip_sections": info["skip_sections"],
            "snr": f"{info['snr']:.2f}",
            "decoded": decoded_str,
            "ber": ber,
        })

        #saves progress and references the save period config at top of this file
        if n % SAVE_EVERY == 0:
            save()
            print(f"  {n}/{len(todo)} done, progress saved")

    #final save after done w all clips
    save()
    #prints summary of everything copied and what skipped or didnt decode
    print(f"done, {len(payload_rows)} wavmark files in {DATA}/{FOLDER}/")
    if skipped:
        print(f"skipped {len(skipped)} clips, first few:")
        for cover_id, reason in skipped[:5]:
            print(f"  {cover_id}: {reason}")
    #decode check
    if CHECK_DECODE:
        print(f"{not_decoded} new copies had no watermark found when decoding (still kept, see payloads.csv)")

#main function for execution
if __name__ == "__main__":
    main()