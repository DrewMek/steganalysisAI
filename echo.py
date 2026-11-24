"""
This is for the echo hiding method. It has the Echo hiding embedder
"""

import numpy as np

def add_echo(x, delay, v):
    delayed = np.zeros_like(x) #blank array
    delayed[delay:] = x[:-delay]
    return x + v * delayed      #returns the x with echo attached to it

def embed_echo(audio, bits, frame = 2048, d0 = 16, d1 = 24, v = 0.3, fade = 512):
    """
    frame is how much audio carries 1 hidden bit.
    d0 and d1 are the delay of the echos
    v is the volume of the echo (it is less than 1 to blend it better)
    fade smooths the switch between frames 
    """

    #Checks audio
    if audio.ndim != 1:
        raise ValueError("Audio must be 1-dimensional")

    # Checks capacity. should be 1 bit in each frame
    n = len(audio)
    capacity = n // frame
    if len(bits) > capacity:
        raise ValueError(f"Too large the capacity is {capacity} bits")

    for bit in bits:
        if bit not in (0,1):
            raise ValueError("Bits must be 0 or 1")

    #so numbers don't get rounded while doing math
    x = audio.astype(np.float64)

    #call helper
    echo0 = add_echo(x, d0, v)
    echo1 = add_echo(x, d1, v)

    #Masks - Should be a 1 where a frame uses an echo and 0 everywhere else
    mask0 = np.zeros(n)
    mask1 = np.zeros(n)

    #actually setting up the masks
    for i, bit in enumerate(bits):
        start, end = i * frame, (i + 1) * frame
        if bit == 0:
            mask0[start:end] = 1
        else:
            mask1[start:end] = 1

    #smothing the masks out
    kernel = np.ones(fade) / fade
    mask0 = np.convolve(mask0, kernel, mode="same")
    mask1 = np.convolve(mask1, kernel, mode="same")

    #combines everything into one
    out = x * (1 - mask0 - mask1) + echo0 * mask0 + echo1 * mask1

    #returns the modified audio
    info = np.iinfo(audio.dtype)
    return np.clip(np.round(out), info.min, info.max).astype(audio.dtype)
