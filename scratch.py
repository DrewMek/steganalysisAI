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


def embed_lsb(audio, bits, rng):
    
    stego = audio.copy()
    bits = np.asarray(bits)
    
    if len(bits) > len(stego):
        raise ValueError("Message is too large for the audio")

    n = len(bits)
    stego[:n] = (stego[:n] & ~1) | bits  # clear each last bit  then set it to the message bit (replacement)
    return stego #holy guacamole that is so much faster


def main():
    audio = np.array([100, 101, 102, 103, 104], dtype=np.int16)
    message_bits = [1, 0, 1, 0, 1]

    rng = np.random.default_embed_lsb()
    stego = embed_lsb(audio, message_bits, rng)

    print("Original audio:", audio)
    print("Message bits:", message_bits)
    print("Stego audio:", stego)

    extracted_bits = [int(sample) & 1 for sample in stego]
    print("Extracted bits:", extracted_bits)

    assert extracted_bits == message_bits

    difference = np.abs(
        stego.astype(np.int32) - audio.astype(np.int32)
    )
    assert np.all(difference <= 1)

    print("LSB replacement test passed!")

if __name__ == "__main__":
    main()