import numpy as np
import sounddevice as sd
import librosa

# ===== CONFIG =====
SAMPLE_RATE = 16000
BLOCK_SIZE = 2048            # bigger block => more latency, fewer underflows
PITCH_SHIFT_SEMITONES = 3.0  # +3 is a slight upward shift (more "feminine")

# Simple high-pass to remove low rumble (male chest resonance)
HPF_CUTOFF = 150.0
RC = 1.0 / (2 * np.pi * HPF_CUTOFF)
ALPHA = RC / (RC + 1.0 / SAMPLE_RATE)

# State for high-pass filter (for continuity between blocks)
prev_x = 0.0
prev_y = 0.0


def highpass_block(x: np.ndarray) -> np.ndarray:
    global prev_x, prev_y
    y = np.empty_like(x)
    # 1st-order high-pass: y[n] = alpha * (y[n-1] + x[n] - x[n-1])
    for i in range(len(x)):
        xn = x[i]
        yn = ALPHA * (prev_y + xn - prev_x)
        y[i] = yn
        prev_x = xn
        prev_y = yn
    return y


def pitch_shift_block(x: np.ndarray) -> np.ndarray:
    """Pitch shift one block by PITCH_SHIFT_SEMITONES, preserving duration."""
    # librosa wants float64 and 1D
    x64 = x.astype(np.float64)
    y = librosa.effects.pitch_shift(
        x64,
        sr=SAMPLE_RATE,
        n_steps=PITCH_SHIFT_SEMITONES,
    )
    # Ensure same length as input block
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    elif len(y) > len(x):
        y = y[:len(x)]
    return y.astype(np.float32)


def process_block(x: np.ndarray) -> np.ndarray:
    # High-pass to thin out low-end
    x_hp = highpass_block(x)
    # Pitch shift up
    y = pitch_shift_block(x_hp)
    # Optional overall gain trim to avoid clipping
    y *= 0.9
    return y


def audio_callback(indata, outdata, frames, time, status):
    if status:
        # You might see occasional underflows/overflows; as long as it's not constant, it's fine.
        print(status)

    # Use first channel (mono)
    x = indata[:, 0]

    # Pad/truncate to BLOCK_SIZE
    if len(x) < BLOCK_SIZE:
        padded = np.zeros(BLOCK_SIZE, dtype=np.float32)
        padded[:len(x)] = x
        x = padded
    elif len(x) > BLOCK_SIZE:
        x = x[:BLOCK_SIZE]

    y = process_block(x)

    # Match what PortAudio asked for
    if frames < BLOCK_SIZE:
        y = y[:frames]

    # Output mono (same shape as outdata)
    outdata[:, 0] = y


def main():
    # Warm up librosa (so the first heavy call doesn't happen inside callback)
    _ = pitch_shift_block(np.zeros(BLOCK_SIZE, dtype=np.float32))

    print("Starting real-time pitch shifter (+3 semitones). Press Ctrl+C to stop.")
    with sd.Stream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        dtype="float32",
        channels=1,        # duplex mono
        callback=audio_callback,
        latency="high",    # give the system more breathing room
    ):
        while True:
            sd.sleep(1000)


if __name__ == "__main__":
    main()
