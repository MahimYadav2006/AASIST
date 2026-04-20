"""
Test whether M4A compression is causing false positives.
Convert M4A to clean WAV first, then test the WAV version.
"""
import subprocess, sys, os
import numpy as np
import soundfile as sf
import torch
from pathlib import Path

sys.path.insert(0, ".")
from inference import (
    _load_with_ffmpeg, load_and_preprocess_audio, 
    Model, MODEL_CONFIG, ensure_model_runtime_buffers, FFMPEG_PATH, SAMPLE_RATE
)

# Step 1: Convert M4A to WAV using ffmpeg (lossless from this point)
m4a_file = Path("test_audios/Mahim_Original.m4a")
wav_converted = Path("test_audios/Mahim_Original_converted.wav")

print("=" * 80)
print("TEST: Does M4A compression cause false positives?")
print("=" * 80)

# Convert M4A -> WAV (16kHz mono, same as training data format)
cmd = [
    FFMPEG_PATH,
    "-i", str(m4a_file.resolve()),
    "-acodec", "pcm_s16le",
    "-ac", "1",
    "-ar", "16000",
    "-y",
    str(wav_converted.resolve()),
]
subprocess.run(cmd, capture_output=True, timeout=30,
               creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)

print(f"\nConverted: {m4a_file.name} -> {wav_converted.name}")

# Step 2: Load and compare both versions
wav_m4a = load_and_preprocess_audio(m4a_file)
wav_clean = load_and_preprocess_audio(wav_converted)

print(f"\nM4A waveform:  rms={np.sqrt(np.mean(wav_m4a**2)):.6f}, peak={np.max(np.abs(wav_m4a)):.6f}")
print(f"WAV waveform:  rms={np.sqrt(np.mean(wav_clean**2)):.6f}, peak={np.max(np.abs(wav_clean)):.6f}")
print(f"Difference:    max_diff={np.max(np.abs(wav_m4a - wav_clean)):.8f}")
print(f"Are identical: {np.allclose(wav_m4a, wav_clean, atol=1e-5)}")

# Step 3: Run both through model
device = torch.device("cpu")
model = Model(MODEL_CONFIG).to(device)
ensure_model_runtime_buffers(model)
ckpt = torch.load("results/aasist_l_run/checkpoints/best.pt", map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state"], strict=True)
ensure_model_runtime_buffers(model)
model.eval()

for name, wav in [("M4A (original)", wav_m4a), ("WAV (converted)", wav_clean)]:
    tensor = torch.from_numpy(wav).unsqueeze(0).to(device)
    with torch.inference_mode():
        _, logits = model(tensor, Freq_aug=False)
        probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()
    verdict = "BONAFIDE" if probs[1] > 0.5 else "SPOOF"
    print(f"\n{name}:")
    print(f"  Spoof prob:    {probs[0]:.6f}")
    print(f"  Bonafide prob: {probs[1]:.6f}")
    print(f"  Verdict:       {verdict}")

# Step 4: Also test Mario_Original as WAV directly (this passes - why?)
print("\n" + "=" * 80)
print("COMPARISON: Mario_Original.wav (passes) vs Mahim_Original.m4a (fails)")
print("=" * 80)

wav_mario = load_and_preprocess_audio(Path("test_audios/Mario_Original.wav"))
print(f"\nMario_Original: rms={np.sqrt(np.mean(wav_mario**2)):.6f}, peak={np.max(np.abs(wav_mario)):.6f}, std={np.std(wav_mario):.6f}")
print(f"Mahim_Original: rms={np.sqrt(np.mean(wav_m4a**2)):.6f}, peak={np.max(np.abs(wav_m4a)):.6f}, std={np.std(wav_m4a):.6f}")

# Cleanup
if wav_converted.exists():
    os.remove(wav_converted)
    print(f"\nCleaned up {wav_converted.name}")
