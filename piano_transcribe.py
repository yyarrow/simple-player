import sys
from math import gcd
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
import torch
from scipy.signal import resample_poly
from piano_transcription_inference import PianoTranscription, sample_rate

CHECKPOINT_PATH = (
    Path.home()
    / "piano_transcription_inference_data"
    / "note_F1=0.9677_pedal_F1=0.9186.pth"
)
CHECKPOINT_URL = (
    "https://zenodo.org/record/4034264/files/"
    "CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
)


def ensure_checkpoint():
    if CHECKPOINT_PATH.exists() and CHECKPOINT_PATH.stat().st_size > 1.6e8:
        return
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading model checkpoint (~165 MB) to {CHECKPOINT_PATH}...")
    with requests.get(CHECKPOINT_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(CHECKPOINT_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)


def load_audio(path, target_sr):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        g = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // g, sr // g).astype(np.float32)
    return audio


def main():
    if len(sys.argv) < 2:
        print("Usage: python piano_transcribe.py <input_audio> [output.mid]")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    output_path = (
        Path(sys.argv[2]) if len(sys.argv) > 2 else input_path.with_suffix(".mid")
    )

    # This library only uses the GPU on CUDA; on Mac it runs CPU-only.
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ensure_checkpoint()

    print(f"Loading {input_path} (device={device})...")
    audio = load_audio(str(input_path), sample_rate)

    print("Transcribing piano...")
    transcriptor = PianoTranscription(device=device, checkpoint_path=str(CHECKPOINT_PATH))
    transcriptor.transcribe(audio, str(output_path))

    print(f"Done. MIDI written to {output_path}")


if __name__ == "__main__":
    main()
