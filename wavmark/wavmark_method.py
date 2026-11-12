#WAVMARK encoding method. 
# quick notes on implementation:
#need input into here, encodes, then spits out the encoded method. 
#random message encoding so it's not easily guessable. also randomize where the hidden message is placed in the encoded output, not always right at the beginning

#slow notes on actual method:
# 1st, audio segment goes through an STFT to become a spectrogram. The 32-bit message is expanded by a linear layer to the same length, then gets the same STFT
# 8 invertible blocks mix the audio and message branches.
# audio branch is converted back to a waveform, athen throw away final message branch 
#it should uses 16 of the 32 bits as a fixed pattern to identify the watermark, leaving 16 for the secret payload. 
# decoder slides along the audio and uses the pattern bits to check whether each attempt is valid
#this process can also be reversed

#zlib for random seed
import zlib
#pathlib for file path handler
from pathlib import Path
#numpy because it faster
import numpy as np
# used for reading/writing audio files
import soundfile as sf
#pytorch library for ai implementation in encoding/decoding
import torch
#library w tools for wavemark encoding/decoding
import wavmark

#need to get randomized var for seeding. !!!THIS MIGHT HAVE TO BE A FIXED SEED FOR REPRODUCIBILITY? MAYBE PASS SEED THROUGH AS AN ARGUMENT
#rng = np.random.default_rng(42)

#seed constant
DEFAULT_SEED = 4240
#this makes it require 16khz audio
SAMPLE_RATE = 16000
#keeps sample from being shorter than 1 secon d
MIN_SAMPLES = 17600


#need gpu processing line & model loading implementation. will use cpu if doesnt have gpui
def load_wavmark_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return wavmark.load_model().to(device)


#makes 16 bit payload for this speciifcic clip
def make_payload(clip_id, seed=DEFAULT_SEED):
    #turns the clip id to a num
    clip_seed = zlib.crc32(clip_id.encode())
    #combine seed + clip to random gen
    rng = np.random.default_rng([seed, clip_seed])
    #retirm secret msg of 16 bits, each either 0 or 1
    return rng.integers(0, 2, size=16)


#actual encoding function
def wavmark_encode_file(model, in_path, out_path, seed=DEFAULT_SEED):
    #convert both paths to path objects so string & path both work fine
    in_path, out_path = Path(in_path), Path(out_path)
    #reads audio as decimal samples between -1.0 and 1.0 and sr = samplerate
    signal, sr = sf.read(in_path, dtype="float64")

    #wavmark needs 16 kHz mono audio that's at least 1.1 seconds long
    if sr != SAMPLE_RATE or signal.ndim != 1:
        raise ValueError(f"{in_path}: expected 16 kHz mono audio")
    if len(signal) < MIN_SAMPLES:
        raise ValueError(f"{in_path}: shorter than 1.1 seconds, too short for wavmark")

    #random payload
    payload = make_payload(in_path.stem, seed)

    #wavmark hides payload into aduio
    stego, info = wavmark.encode_watermark(model, signal, payload, show_progress=False)

    #output folder
    out_path.parent.mkdir(parents=True, exist_ok=True)

    #limit samples to valid audio range + save as 16 kHz 16bit WAV
    sf.write(out_path, np.clip(stego, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    #returns payload & the library's info dict
    return payload, info
