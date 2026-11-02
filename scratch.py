import argparse
import sys
import wave
import numpy as np

DataTypes = {
    1: (np.dtype("u1"), np.dtype("u1")),
    2: (np.dtype("<i2"), np.dtype("u2")),
    4: (np.dtype("<i4"), np.dtype("u4"))
}
def read_audio(path):
    with wave.open(path, "rb") as AudioSegment:
        parameters = AudioSegment.getparams()
        sample_width = AudioSegment.getsampwidth()
        frames = AudioSegment.getnframes()
        raw = AudioSegment.readframes(frames)

    if parameters.comptype != "NONE":
        raise ValueError("Unsupported audio format")
    if sample_width not in DataTypes:
        raise ValueError("Unsupported sample width")

    audio = np.frombuffer(raw, dtype=DataTypes[sample_width][0]).copy()
    return audio, parameters

def write_audio(path, audio, parameters):
    with wave.open(path, "wb") as output_file:
        output_file.setparams(parameters)
        output_file.writeframes(audio.tobytes())


def embed_lsb(audio, bits):
    """TODO the LSB part, hide bits in the least significant bits of audio
    i am NOT doing ts part, but heres my interpretation?

    audio:  numpy array of samples from read_audio
    bits:   numpy array of 0s and 1s, len(bits) <= len(audio)
    return: a NEW array with the same shape and dtype as `audio`, but with bits hidden in it

    .py should call this once per cover file unless we just want more copies??? idk
    """
    raise NotImplementedError("embed_lsb in scratch.py isn't written yet")

def main():
    lsbparse = argparse.ArgumentParser()
    try:
        lsbparse.add_argument("path")
    except (ValueError, OSError, wave.Error) as err:
        sys.exit(f"Error: {err}")

if __name__ == "__main__":
    main()
