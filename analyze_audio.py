"""Quick analysis of test audio files to debug misclassifications."""
import soundfile as sf
import numpy as np
import os, sys

files = [
    ("Mahim_AI.wav",       "SPOOF (expected)"),
    ("Mahim_Original.wav", "BONAFIDE (expected)"),  
    ("Mario_Original.wav", "BONAFIDE (expected)"),
    ("Mario_Spoofed.wav",  "SPOOF (expected)"),
    ("Recording.m4a",      "UNKNOWN"),
]

print("=" * 105)
print("AUDIO FILE ANALYSIS")
print("=" * 105)

header = "{:<22} {:>6} {:>3} {:>9} {:>10} {:>10} {:>8} {:>8}  {}".format(
    "File", "SR", "Ch", "Duration", "Samples", "Subtype", "RMS", "Peak", "Label"
)
print(header)
print("-" * 105)

for fname, label in files:
    path = os.path.join("test_audios", fname)
    try:
        info = sf.info(path)
        data, sr = sf.read(path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        rms = np.sqrt(np.mean(data**2))
        peak = np.max(np.abs(data))
        row = "{:<22} {:>6} {:>3} {:>8.2f}s {:>10} {:>10} {:>8.4f} {:>8.4f}  {}".format(
            fname, info.samplerate, info.channels, info.duration, 
            len(data), info.subtype, rms, peak, label
        )
        print(row)
    except Exception as e:
        print("{:<22} (soundfile can't read: {})".format(fname, e))

# Now check what happens after preprocessing
print("\n" + "=" * 105)
print("AFTER PREPROCESSING (what the model actually sees)")
print("=" * 105)

sys.path.insert(0, ".")
from inference import load_and_preprocess_audio, SAMPLE_RATE, MAX_LEN
from pathlib import Path

for fname, label in files:
    path = Path("test_audios") / fname
    try:
        wav = load_and_preprocess_audio(path)
        rms = np.sqrt(np.mean(wav**2))
        peak = np.max(np.abs(wav))
        mean = np.mean(wav)
        std = np.std(wav)
        zeros = np.sum(np.abs(wav) < 1e-6) / len(wav) * 100
        row = "{:<22} len={:>6} rms={:.4f} peak={:.4f} mean={:.6f} std={:.4f} silence={:.1f}%  {}".format(
            fname, len(wav), rms, peak, mean, std, zeros, label
        )
        print(row)
    except Exception as e:
        print("{:<22} ERROR: {}".format(fname, e))

# Detailed model output analysis
print("\n" + "=" * 105)
print("DETAILED MODEL PROBABILITIES")
print("=" * 105)

import torch
from inference import Model, MODEL_CONFIG, ensure_model_runtime_buffers

device = torch.device("cpu")
model = Model(MODEL_CONFIG).to(device)
ensure_model_runtime_buffers(model)

ckpt_path = "results/aasist_l_run/checkpoints/best.pt"
checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
if isinstance(checkpoint, dict) and "model_state" in checkpoint:
    model.load_state_dict(checkpoint["model_state"], strict=True)
else:
    model.load_state_dict(checkpoint, strict=True)
ensure_model_runtime_buffers(model)
model.eval()

print("{:<22} {:>12} {:>12} {:>10} {:>10}  {}".format(
    "File", "Spoof_Prob", "Bonaf_Prob", "Raw_L0", "Raw_L1", "Label"
))
print("-" * 105)

for fname, label in files:
    path = Path("test_audios") / fname
    try:
        wav = load_and_preprocess_audio(path)
        tensor = torch.from_numpy(wav).unsqueeze(0).to(device)
        with torch.inference_mode():
            _, logits = model(tensor, Freq_aug=False)
            probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()
            logits_np = logits.squeeze(0).cpu().numpy()
        
        row = "{:<22} {:>12.6f} {:>12.6f} {:>10.4f} {:>10.4f}  {}".format(
            fname, probs[0], probs[1], logits_np[0], logits_np[1], label
        )
        print(row)
    except Exception as e:
        print("{:<22} ERROR: {}".format(fname, e))
