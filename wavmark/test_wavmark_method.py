#tests for wavmark_method.py

#imports
import sys
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import wavmark
from wavmark_method import load_wavmark_model, make_payload, wavmark_encode_file

#quick test to run wavmark_method on 1 clip
def main():
    #parse command arguments
    if len(sys.argv) != 2:
        sys.exit("usage: python test_wavmark_method.py <cover.wav>")
    #the clip to test
    cover_path = Path(sys.argv[1])
    #load model + make payloat
    model = load_wavmark_model()
    cover, _ = sf.read(cover_path, dtype="float64")
    #payload function
    with tempfile.TemporaryDirectory() as tmp:
        #encodes to temp file then rereads to check decodeability(?)
        stego_path = Path(tmp) / f"{cover_path.stem}.wav"
        payload, _ = wavmark_encode_file(model, cover_path, stego_path)
        stego, sr = sf.read(stego_path, dtype="float64")

        #cheeck the saved file has the right format and length
        info = sf.info(stego_path)
        #this checks the sample rate, num of channels, subtype, and length of encoded file o make sure itm atches og
        assert sr == 16000, f"sample rate is {sr}"
        assert info.channels == 1, f"{info.channels} channels"
        assert info.subtype == "PCM_16", f"subtype is {info.subtype}"
        assert len(stego) == len(cover), "length changed"
        print("format and length: are ok")

        #only small audio change check ( should not be identical to cover but is similar)
        noise = stego - cover
        assert np.any(noise != 0), "stego is identical to cover"
        #snr check, should be ab 30 db+
        snr = 10 * np.log10(np.sum(cover ** 2) / np.sum(noise ** 2))
        print(f"SNR: {snr:.1f} dB")
        if snr < 30:
            print("  warning: SNR is lower than expected")

        #decode watermark + check if matches payload
        decoded, _ = wavmark.decode_watermark(model, stego, show_progress=False)
        assert decoded is not None, "no watermark found in stego file"
        ber = float((payload != decoded).mean())
        #prints
        print(f"payload: {''.join(map(str, payload))}")
        print(f"decoded: {''.join(map(str, decoded))}")
        print(f"bit error rate: {ber:.3f}")
        assert ber == 0, "payload didn't decode exactly"

        #makes sure cover clip doesnt decode to anything so no accident misreads
        cover_decoded, _ = wavmark.decode_watermark(model, cover, show_progress=False)
        assert cover_decoded is None, "watermark detected in the clean cover"
        print("clean cover not detected: ok")

    #checks that payloads are actually reproduceable with same seed + id but not w/ different seeds!!!!!!
    assert np.array_equal(make_payload("a-b-c"), make_payload("a-b-c"))
    assert not np.array_equal(make_payload("a-b-c", seed=1), make_payload("a-b-c", seed=2))
    print("payload seeding: ok")
    #quick print to confirm it passed (above n below)
    print("\nall tests passed")

#this is the same as the main() in wavmark_copy_maker.py + extra checks
if __name__ == "__main__":
    main()
