import subprocess
import time
import sys
import threading

import numpy as np
import sounddevice as sd
import librosa

# ===== CONFIG =====
SAMPLE_RATE = 32000
BLOCK_SIZE = 4096
PITCH_SHIFT_SEMITONES = 2.0  # tune this
HPF_CUTOFF = 150.0

RC = 1.0 / (2 * np.pi * HPF_CUTOFF)
ALPHA = RC / (RC + 1.0 / SAMPLE_RATE)

prev_x = 0.0
prev_y = 0.0

pacat_proc = None
pacat_lock = threading.Lock()


# ---------- PulseAudio helpers ----------

def run_pactl(args):
    try:
        result = subprocess.run(
            ["pactl"] + args,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception as e:
        print("pactl error:", e)
        return ""


def ensure_virtual_devices():
    # Create null sink if missing
    sinks = run_pactl(["list", "short", "sinks"])
    if "modulated_out" not in sinks:
        print("Creating virtual sink 'modulated_out'...")
        run_pactl([
            "load-module", "module-null-sink",
            "sink_name=modulated_out",
            "sink_properties=device.description=Modulated_Output"
        ])
        time.sleep(0.5)

    # Create remap-source if missing
    sources = run_pactl(["list", "short", "sources"])
    if "modulated_mic" not in sources:
        print("Creating virtual source 'modulated_mic'...")
        run_pactl([
            "load-module", "module-remap-source",
            "master=modulated_out.monitor",
            "source_name=modulated_mic",
            "source_properties=device.description=Modulated_Mic"
        ])
        time.sleep(0.5)


# ---------- Device selection (mic only) ----------

def select_mic_device():
    devices = sd.query_devices()
    default_in, _ = sd.default.device

    mic_index = default_in
    # if default is bogus or virtual, pick first real input
    def is_real_input(dev):
        name = dev["name"].lower()
        if dev["max_input_channels"] <= 0:
            return False
        if "monitor" in name:
            return False
        if "modulated_mic" in name:
            return False
        if "null" in name:
            return False
        return True

    if mic_index is None or mic_index < 0 or not is_real_input(devices[mic_index]):
        mic_index = None
        for i, dev in enumerate(devices):
            if is_real_input(dev):
                mic_index = i
                break

    if mic_index is None:
        raise RuntimeError("No suitable physical input (mic) device found.")

    print("Using mic device index:", mic_index, "-", devices[mic_index]["name"])
    return mic_index


# ---------- Audio processing ----------

def highpass_block(x: np.ndarray) -> np.ndarray:
    global prev_x, prev_y
    y = np.empty_like(x)
    for i in range(len(x)):
        xn = x[i]
        yn = ALPHA * (prev_y + xn - prev_x)
        y[i] = yn
        prev_x = xn
        prev_y = yn
    return y


def pitch_shift_block(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    y = librosa.effects.pitch_shift(
        x64,
        sr=SAMPLE_RATE,
        n_steps=PITCH_SHIFT_SEMITONES,
    )
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    elif len(y) > len(x):
        y = y[:len(x)]
    return y.astype(np.float32)


def process_block(x: np.ndarray) -> np.ndarray:
    x_hp = highpass_block(x)
    y = pitch_shift_block(x_hp)
    y *= 0.9
    return y


# ---------- pacat writer ----------

def start_pacat():
    global pacat_proc
    cmd = [
        "pacat",
        "--rate", str(SAMPLE_RATE),
        "--channels", "1",
        "--format", "float32le",
        "--device", "modulated_out",
    ]
    print("Starting pacat:", " ".join(cmd))
    pacat_proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def stop_pacat():
    global pacat_proc
    with pacat_lock:
        if pacat_proc is not None:
            try:
                pacat_proc.stdin.close()
            except Exception:
                pass
            pacat_proc.terminate()
            pacat_proc = None


def write_to_pacat(y: np.ndarray):
    global pacat_proc
    with pacat_lock:
        if pacat_proc is None or pacat_proc.stdin is None:
            return
        try:
            # float32 little-endian
            pacat_proc.stdin.write(y.astype("<f4").tobytes())
            pacat_proc.stdin.flush()
        except BrokenPipeError:
            print("pacat pipe broken.")
            pacat_proc = None


# ---------- sounddevice callback (input only) ----------

def input_callback(indata, frames, time_info, status):
    if status:
        print(status, file=sys.stderr)

    x = indata[:, 0]

    # Pad/truncate to BLOCK_SIZE
    if len(x) < BLOCK_SIZE:
        padded = np.zeros(BLOCK_SIZE, dtype=np.float32)
        padded[:len(x)] = x
        x = padded
    elif len(x) > BLOCK_SIZE:
        x = x[:BLOCK_SIZE]

    y = process_block(x)

    # Send processed audio to PulseAudio null sink
    write_to_pacat(y)


# ---------- main ----------

def main():
    print("Ensuring virtual PulseAudio devices exist...")
    ensure_virtual_devices()

    print("Selecting mic device...")
    mic_index = select_mic_device()

    # Warm up librosa
    _ = pitch_shift_block(np.zeros(BLOCK_SIZE, dtype=np.float32))

    # Start pacat writer
    start_pacat()

    print()
    print("Starting modulated virtual mic.")
    print(" - Script reads from your physical mic")
    print(" - Processes (pitch/EQ)")
    print(" - Sends to Pulse sink 'modulated_out'")
    print(" - 'modulated_mic' exposes that as a microphone")
    print("Select 'Modulated_Mic' as your microphone in Discord / games.")
    print("Press Ctrl+C to stop.")
    print()

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            device=mic_index,
            channels=1,
            callback=input_callback,
            latency="high",
        ):
            while True:
                sd.sleep(1000)
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        stop_pacat()


if __name__ == "__main__":
    main()
