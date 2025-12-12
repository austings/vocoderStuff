import numpy as np
import sounddevice as sd

# ====== CONFIG ======
SAMPLE_RATE = 16000
BLOCK_SIZE = 1024          # frames per block
NUM_BANDS = 16             # number of vocoder bands
CARRIER_GAIN = 0.4         # output volume scaling (avoid clipping)
LOW_FREQ = 300.0           # lowest band freq (Hz)
HIGH_FREQ = 4000.0         # highest band freq (Hz)

# Hann window for smoother FFT/IFFT
window = np.hanning(BLOCK_SIZE).astype(np.float32)

# Precompute band ranges in FFT bin indices
# rfft has (BLOCK_SIZE // 2 + 1) bins
freqs = np.fft.rfftfreq(BLOCK_SIZE, d=1.0 / SAMPLE_RATE)

# Log-spaced band edges
band_edges = np.geomspace(LOW_FREQ, HIGH_FREQ, NUM_BANDS + 1)
band_bins = []
for i in range(NUM_BANDS):
    f_start = band_edges[i]
    f_end = band_edges[i + 1]
    idx = np.where((freqs >= f_start) & (freqs < f_end))[0]
    if len(idx) == 0:
        # ensure at least one bin per band
        idx = np.array([np.argmin(np.abs(freqs - (0.5 * (f_start + f_end))))])
    band_bins.append(idx)


def vocoder_process(input_block: np.ndarray) -> np.ndarray:
    """
    Basic channel-vocoder style processing:
    - Analyze speech envelope in bands
    - Apply to noise carrier
    """

    # Mono input (take first channel if stereo)
    if input_block.ndim > 1:
        x = input_block[:, 0]
    else:
        x = input_block

    # Ensure correct length (just in case)
    if len(x) != BLOCK_SIZE:
        if len(x) < BLOCK_SIZE:
            x = np.pad(x, (0, BLOCK_SIZE - len(x)))
        else:
            x = x[:BLOCK_SIZE]

    # Analysis: FFT of windowed input
    X = np.fft.rfft(x * window)

    # Get band envelopes from magnitude of input
    envelopes = []
    mag_X = np.abs(X)
    for idx in band_bins:
        if len(idx) == 0:
            envelopes.append(0.0)
        else:
            envelopes.append(np.mean(mag_X[idx]))
    envelopes = np.array(envelopes)

    # Carrier: white noise
    noise = np.random.randn(BLOCK_SIZE).astype(np.float32) * 0.3
    N = np.fft.rfft(noise * window)

    # Apply envelopes to noise magnitude per band
    mag_N = np.abs(N)
    phase_N = np.angle(N)

    for band_env, idx in zip(envelopes, band_bins):
        if len(idx) == 0:
            continue
        # Avoid division by zero
        mag_N[idx] = band_env

    # Reconstruct carrier spectrum with new magnitude and original phase
    Y = mag_N * np.exp(1j * phase_N)

    # Back to time domain
    y = np.fft.irfft(Y)
    y = np.real(y).astype(np.float32)

    # Apply overall gain and window again (simple smoothing)
    y *= window * CARRIER_GAIN

    return y


def audio_callback(indata, outdata, frames, time, status):
    if status:
        print(status)

    # Handle variable frame sizes robustly
    in_block = indata[:, 0]  # use first channel (mono)

    # If needed, pad/truncate to BLOCK_SIZE
    if len(in_block) < BLOCK_SIZE:
        padded = np.zeros(BLOCK_SIZE, dtype=np.float32)
        padded[:len(in_block)] = in_block
        in_block = padded
    elif len(in_block) > BLOCK_SIZE:
        in_block = in_block[:BLOCK_SIZE]

    y = vocoder_process(in_block)

    # Now y is length BLOCK_SIZE. Match the frames that PortAudio asked for.
    if frames < BLOCK_SIZE:
        outdata[:frames, 0] = y[:frames]
    else:
        outdata[:, 0] = y[:frames]


def main():
    print("Starting real-time vocoder. Press Ctrl+C to stop.")
    with sd.Stream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        dtype="float32",
        channels=1,         # mic input: mono
        callback=audio_callback
    ):
        # Keep stream open
        while True:
            sd.sleep(1000)


if __name__ == "__main__":
    main()
