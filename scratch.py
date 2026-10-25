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

    if parameters.comptype is None:
        raise ValueError("Unsupported audio format")
    if sample_width not in DataTypes:
        raise ValueError("Unsupported sample width")

    audio = np.array(AudioSegment.from_file(path))
    return audio

def write_audio(path, audio):
    with open(path, "wb") as output_file:
        output_file.write(bytes(audio))

def main():
    lsbparse = argparse.ArgumentParser()
    try:
        lsbparse.add_argument("path")
    except (ValueError, OSError, wave.Error) as err:
        sys.exit(f"Error: {err}")

if __name__ == "__main__":
    main()
