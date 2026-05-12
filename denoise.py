import sys
import noisereduce as nr
import soundfile as sf
from pathlib import Path

def main():
    if len(sys.argv) < 2:
        print("Usage: python denoise.py <input.wav> [output.wav]")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else input_path.with_stem(input_path.stem + "_clean")

    print(f"Loading {input_path}...")
    data, rate = sf.read(input_path)

    print("Denoising...")
    reduced = nr.reduce_noise(y=data.T, sr=rate, stationary=False)

    print(f"Saving to {output_path}...")
    sf.write(output_path, reduced.T, rate)
    print("Done.")

if __name__ == "__main__":
    main()
