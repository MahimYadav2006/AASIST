<p align="center">
  <h1 align="center">🛡️ AASIST-L — Audio Deepfake Detector</h1>
  <p align="center">
    <em>Lightweight Graph Attention Network for Real-Time Audio Anti-Spoofing</em>
  </p>
  <p align="center">
    <a href="#-quick-start"><img src="https://img.shields.io/badge/Quick_Start-▶-brightgreen?style=for-the-badge" alt="Quick Start"></a>
    <a href="#-training"><img src="https://img.shields.io/badge/Training-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Training"></a>
    <a href="#-results"><img src="https://img.shields.io/badge/EER-2.27%25-blue?style=for-the-badge" alt="EER"></a>
    <a href="#-model-architecture"><img src="https://img.shields.io/badge/Params-85K-orange?style=for-the-badge" alt="Parameters"></a>
  </p>
</p>

---

A production-ready implementation of **AASIST-L** (Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks — Lightweight variant), trained on the [ASVspoof 2019 LA](https://www.asvspoof.org/) dataset. This project provides end-to-end training on Kaggle GPUs and a robust local inference pipeline that classifies audio files as **bonafide (real human speech)** or **spoof (AI-generated / deepfake / synthetic)**.

> **Paper Reference:** *"AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks"* — Jee-weon Jung et al., ICASSP 2022.
> Copyright (c) 2021-present NAVER Corp. MIT License.

---

## 📑 Table of Contents

- [✨ Highlights](#-highlights)
- [🏗️ Model Architecture](#️-model-architecture)
- [📁 Project Structure](#-project-structure)
- [⚙️ Installation](#️-installation)
- [🚀 Quick Start](#-quick-start)
- [🎯 Training](#-training)
- [📊 Results](#-results)
- [🔧 Inference API](#-inference-api)
- [🎵 Supported Audio Formats](#-supported-audio-formats)
- [📝 Configuration Reference](#-configuration-reference)
- [🤝 Acknowledgments](#-acknowledgments)
- [📄 License](#-license)

---

## ✨ Highlights

| Feature | Details |
|---|---|
| **Ultra-Lightweight** | Only **85,306 trainable parameters** — orders of magnitude smaller than typical deepfake detectors |
| **State-of-the-Art Accuracy** | **2.27% EER** on ASVspoof 2019 LA evaluation set, **0.072 min t-DCF** |
| **Multi-Format Support** | WAV, FLAC, OGG, MP3, MP4, M4A, AAC, WMA, OPUS — all auto-converted |
| **Zero-Config Inference** | Drop audio files into `test_audios/` and run one command |
| **GPU + CPU Support** | CUDA-accelerated inference with automatic CPU fallback |
| **Kaggle-Optimized Training** | Full training notebook with AMP, TF32, auto GPU compatibility checks |
| **Production-Ready** | Colored CLI output, JSON export, batch processing, configurable thresholds |

---

## 🏗️ Model Architecture

AASIST-L leverages a novel **heterogeneous stacking graph attention** mechanism to model spoofing artifacts across both spectral and temporal domains simultaneously — without requiring an ensemble of multiple systems.

```
                        ┌─────────────────────────────────────────────┐
                        │              Raw Audio Waveform             │
                        │            (16kHz, mono, ~4 sec)            │
                        └──────────────────┬──────────────────────────┘
                                           │
                                           ▼
                        ┌─────────────────────────────────────────────┐
                        │          SincConv (Learnable Filters)       │
                        │         70 filters, kernel_size=128         │
                        │       Mel-scale initialized bandpass        │
                        └──────────────────┬──────────────────────────┘
                                           │
                                           ▼
                        ┌─────────────────────────────────────────────┐
                        │        Residual Encoder (6 blocks)          │
                        │     Conv2D + BatchNorm + SELU + MaxPool     │
                        │         Filters: 1→32→32→24→24→24           │
                        └──────────┬───────────────────┬──────────────┘
                                   │                   │
                          max(abs, dim=time)    max(abs, dim=freq)
                                   │                   │
                                   ▼                   ▼
                        ┌──────────────────┐ ┌──────────────────┐
                        │   Spectral GAT   │ │  Temporal GAT    │
                        │   (GAT-S)        │ │  (GAT-T)         │
                        │ + Positional Enc │ │                  │
                        └────────┬─────────┘ └────────┬─────────┘
                                 │   Graph Pooling     │
                                 ▼                     ▼
                        ┌─────────────────────────────────────────────┐
                        │     Heterogeneous GAT Layers (HS-GAL)       │
                        │   Two parallel inference streams with       │
                        │   learnable master nodes for cross-domain   │
                        │   spectro-temporal attention fusion         │
                        └──────────────────┬──────────────────────────┘
                                           │
                                  Element-wise Max Fusion
                                           │
                                           ▼
                        ┌─────────────────────────────────────────────┐
                        │         Readout: [T_max, T_avg,             │
                        │          S_max, S_avg, master]              │
                        │         → Linear(160, 2) → softmax          │
                        └─────────────────────────────────────────────┘
                                           │
                                           ▼
                                  bonafide / spoof
```

### Key Architectural Components

| Component | Description |
|---|---|
| **SincConv** | Raw waveform front-end with 70 learnable sinc-function bandpass filters, initialized on the Mel scale. Replaces handcrafted features. |
| **Residual Encoder** | 6 residual blocks with 2D convolutions, batch normalization, SELU activation, and max pooling for hierarchical feature extraction. |
| **GAT-S / GAT-T** | Graph Attention layers that independently model spectral and temporal patterns with attention-based node aggregation. |
| **HS-GAL** | Heterogeneous Stacking Graph Attention Layers that fuse spectral and temporal views through cross-domain attention with learnable master nodes. |
| **Graph Pooling** | Attention-based top-k pooling to retain the most informative nodes at each layer. |

---

## 📁 Project Structure

```
AASIST-L/
├── 📓 Trained_Model.ipynb      # Full training notebook (Kaggle-optimized)
├── 🐍 inference.py             # Local inference script (CLI)
├── 🐍 data_utils.py            # Dataset classes & audio utilities
├── 🐍 analyze_audio.py         # Audio debugging & analysis tool
├── 🐍 test_compression.py      # Codec compression impact tester
├── 🐍 download_dataset.py      # ASVspoof 2019 LA dataset downloader
├── 📋 requirements.txt         # Python dependencies
├── 📋 .gitignore               # Git exclusions
├── 📋 readme.md                # This file
│
├── 📂 results/
│   └── aasist_l_run/
│       ├── checkpoints/
│       │   └── best.pt         # Best model checkpoint (epoch 15)
│       ├── scores/             # Per-epoch + best score files
│       ├── final_summary.json  # Training results summary
│       ├── history.json        # Full epoch-by-epoch training log
│       ├── history.csv         # CSV version of training history
│       └── run_config.json     # Exact training configuration
│
└── 📂 test_audios/             # Drop audio files here for inference
    ├── Mahim_AI.wav
    ├── Mahim_Original_V2.mp3
    ├── Mario_Original.wav
    └── Mario_Spoofed.wav
```

---

## ⚙️ Installation

### Prerequisites

- **Python** 3.8+
- **PyTorch** 2.0+ (CPU or CUDA)

### Install Dependencies

```bash
pip install torch torchaudio soundfile numpy imageio-ffmpeg
```

> **Note:** `imageio-ffmpeg` bundles an FFmpeg binary for MP3/MP4/M4A support. If you only use WAV/FLAC files, this dependency is optional.

### Verify Installation

```bash
python -c "import torch; print(f'PyTorch {torch.__version__} — CUDA: {torch.cuda.is_available()}')"
```

---

## 🚀 Quick Start

### 1. Test All Audio Files in the Default Folder

```bash
# Place your audio files in ./test_audios/ and run:
python inference.py
```

### 2. Test a Single Audio File

```bash
python inference.py --input path/to/suspicious_audio.wav
```

### 3. Test a Custom Folder

```bash
python inference.py --input my_recordings/
```

### 4. Adjust Decision Threshold

```bash
# More conservative (fewer false positives)
python inference.py --threshold 0.6

# More sensitive (fewer false negatives)
python inference.py --threshold 0.4
```

### 5. Export Results to JSON

```bash
python inference.py --output results.json
```

### Example Output

```
======================================================================
   AASIST-L Audio Deepfake Detector
   Spoofed vs Bonafide Audio Classification
======================================================================

  [OK] FFmpeg found: C:\Users\...\imageio_ffmpeg\ffmpeg.exe

  > Loading Model
  Loading model from: results\aasist_l_run\checkpoints\best.pt
  Checkpoint epoch: 14, Best dev EER: 1.574%
  Model parameters: 85,306
  Device: cpu
  Model loaded in 0.42s

  > Running Inference

  [1/4] [!!] Mahim_AI.wav
  [2/4] [OK] Mahim_Original_V2.mp3
  [3/4] [OK] Mario_Original.wav
  [4/4] [!!] Mario_Spoofed.wav

  > Results

  File                  Duration    Verdict       Confidence    Spoof Score
  --------------------  ----------  ------------  ------------  ----------------
  Mahim_AI.wav          8.6s        [!!] SPOOF    100.0%        0.999993
  Mahim_Original_V2.mp3 2.5s        [OK] REAL     99.2%         0.007835
  Mario_Original.wav    3.8s        [OK] REAL     98.6%         0.013512
  Mario_Spoofed.wav     3.7s        [!!] SPOOF    99.9%         0.999142

  Summary: 4 file(s) processed
    [OK] Bonafide (Real): 2
    [!!] Spoofed (Fake): 2
```

---

## 🎯 Training

The model is trained end-to-end using the Kaggle notebook `Trained_Model.ipynb`. The notebook is fully self-contained and designed to run on a **Kaggle T4 GPU** with no manual configuration required.

### Training Pipeline

```
ASVspoof 2019 LA Dataset (121,461 utterances)
         │
         ├── Train:  25,380 files (2,580 bonafide + 22,800 spoof)
         ├── Dev:    24,844 files (2,548 bonafide + 22,296 spoof)
         └── Eval:   71,237 files (7,355 bonafide + 63,882 spoof)
```

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam (β₁=0.9, β₂=0.999) |
| Learning Rate | 1e-4 → 5e-6 (cosine decay) |
| Weight Decay | 1e-4 |
| Batch Size | 32 |
| Epochs | 25 |
| Loss | CrossEntropy (weights: [0.1, 0.9]) |
| Gradient Clipping | 5.0 (L2 norm) |
| Mixed Precision | AMP (FP16) |
| Frequency Augmentation | Enabled (random spectral masking) |
| Input Length | 64,600 samples (~4.04s at 16kHz) |

### Training Features

- **🔄 Auto GPU Compatibility:** Detects CUDA architecture mismatches, auto-reinstalls PyTorch if needed, or gracefully falls back to CPU
- **⚡ Mixed Precision (AMP):** ~2x speedup with automatic loss scaling
- **🔧 TF32 + cuDNN Benchmark:** Enabled by default for Ampere/Turing GPUs
- **📈 Cosine LR Schedule:** Smooth learning rate decay across all training steps
- **💾 Best + Last Checkpointing:** Saves both the best dev EER checkpoint and a crash-recovery checkpoint after every epoch
- **📊 Full History Logging:** JSON + CSV epoch-by-epoch metrics with throughput, GPU memory, and time estimation
- **🎲 Reproducibility:** Seeded (SEED=1234) with deterministic worker initialization

### How to Train

1. Go to [Kaggle](https://www.kaggle.com/) and create a new notebook
2. Enable **GPU** (Settings → Accelerator → GPU T4 x2)
3. Add the [ASVspoof 2019 LA dataset](https://datashare.ed.ac.uk/handle/10283/3336) as an input
4. Upload `Trained_Model.ipynb` and click **Run All**
5. Download the checkpoints from `/kaggle/working/aasist_l_run/checkpoints/`

> **Training Time:** ~4h 51m on a single Tesla T4 GPU (14.6 GB VRAM).

---

## 📊 Results

### Performance Metrics

| Split | EER (%) ↓ | min t-DCF ↓ | Loss | Files |
|---|---|---|---|---|
| **Dev** | **1.574** | — | 0.069 | 24,844 |
| **Eval** | **2.270** | **0.072** | 0.131 | 71,237 |

> **EER** (Equal Error Rate): The point where false acceptance rate equals false rejection rate. Lower is better.
>
> **min t-DCF** (minimum tandem Detection Cost Function): The official ASVspoof metric measuring cost in a cascaded ASV + CM system. Lower is better.

### Training Convergence

| Epoch | Train Loss | Dev EER (%) | Dev Loss | Notes |
|---|---|---|---|---|
| 1 | 0.677 | 19.470 | 0.755 | Initial |
| 5 | 0.169 | 3.376 | 0.090 | Rapid convergence |
| 10 | 0.101 | 2.863 | 0.047 | |
| **15** | **0.072** | **1.574** | **0.069** | **← Best checkpoint** |
| 20 | 0.055 | 1.687 | 0.032 | |
| 25 | 0.050 | 2.315 | 0.031 | Final |

### Runtime Performance

| Metric | Value |
|---|---|
| Training Speed | ~36 samples/sec (T4 GPU) |
| Peak GPU Memory | 6.66 GB |
| Inference Speed (CPU) | ~0.4s per file |
| Inference Speed (CUDA) | ~0.05s per file |
| Model Size on Disk | ~1.5 MB |

---

## 🔧 Inference API

### Command-Line Arguments

```
python inference.py [OPTIONS]
```

| Argument | Short | Default | Description |
|---|---|---|---|
| `--input` | `-i` | `./test_audios/` | Path to audio file or folder |
| `--checkpoint` | `-c` | `results/aasist_l_run/checkpoints/best.pt` | Path to model checkpoint |
| `--threshold` | `-t` | `0.5` | Decision threshold for bonafide classification |
| `--output` | `-o` | None | Save results to JSON file |
| `--device` | `-d` | `auto` | Device: `auto`, `cpu`, or `cuda` |

### Python API

You can also use the inference module directly in your own scripts:

```python
from pathlib import Path
import torch
from inference import (
    Model, MODEL_CONFIG, load_and_preprocess_audio,
    ensure_model_runtime_buffers, SAMPLE_RATE
)

# Load model
device = torch.device("cpu")
model = Model(MODEL_CONFIG).to(device)
ensure_model_runtime_buffers(model)

checkpoint = torch.load("results/aasist_l_run/checkpoints/best.pt",
                        map_location=device, weights_only=False)
model.load_state_dict(checkpoint["model_state"], strict=True)
ensure_model_runtime_buffers(model)
model.eval()

# Run inference
waveform = load_and_preprocess_audio(Path("my_audio.wav"))
tensor = torch.from_numpy(waveform).unsqueeze(0).to(device)

with torch.inference_mode():
    _, logits = model(tensor, Freq_aug=False)
    probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()

spoof_prob = probs[0]
bonafide_prob = probs[1]
verdict = "BONAFIDE" if bonafide_prob > 0.5 else "SPOOF"

print(f"Verdict: {verdict} (confidence: {max(probs)*100:.1f}%)")
```

---

## 🎵 Supported Audio Formats

| Format | Extension | Method | Notes |
|---|---|---|---|
| WAV | `.wav` | `soundfile` | ✅ Recommended — lossless, no extra deps |
| FLAC | `.flac` | `soundfile` | ✅ Recommended — lossless, compressed |
| OGG | `.ogg` | `soundfile` | Good quality |
| MP3 | `.mp3` | `ffmpeg` | Requires `imageio-ffmpeg` |
| M4A | `.m4a` | `ffmpeg` | Requires `imageio-ffmpeg` |
| MP4 | `.mp4` | `ffmpeg` | Audio track extracted |
| AAC | `.aac` | `ffmpeg` | Requires `imageio-ffmpeg` |
| WMA | `.wma` | `ffmpeg` | Requires `imageio-ffmpeg` |
| OPUS | `.opus` | `ffmpeg` | Requires `imageio-ffmpeg` |

### Audio Preprocessing Pipeline

All audio is automatically preprocessed before inference:

1. **Format Decoding** — Loaded via `soundfile` or FFmpeg subprocess
2. **Channel Conversion** — Stereo/multi-channel → mono (mean of channels)
3. **Resampling** — Any sample rate → 16kHz (via `torchaudio` or linear interpolation)
4. **Length Normalization** — Padded (tile repeat) or trimmed to 64,600 samples (~4.04 seconds)
5. **Type Casting** — Converted to `float32` NumPy array

> **Note:** For best results, use **16kHz mono WAV or FLAC** files. Lossy compression (MP3, M4A) may introduce codec artifacts that can affect classification accuracy.

---

## 📝 Configuration Reference

### Environment Variables (Training)

The training notebook supports extensive configuration via environment variables:

| Variable | Default | Description |
|---|---|---|
| `AASIST_SEED` | `1234` | Random seed for reproducibility |
| `AASIST_BATCH_SIZE` | Auto (32 for T4) | Training batch size |
| `AASIST_EVAL_BATCH_SIZE` | Auto | Evaluation batch size |
| `AASIST_NUM_EPOCHS` | `25` | Number of training epochs |
| `AASIST_BASE_LR` | `1e-4` | Initial learning rate |
| `AASIST_MIN_LR` | `5e-6` | Minimum learning rate (cosine) |
| `AASIST_WEIGHT_DECAY` | `1e-4` | L2 regularization |
| `AASIST_GRAD_CLIP_NORM` | `5.0` | Gradient clipping (L2) |
| `AASIST_NUM_WORKERS` | `4` (Kaggle) | DataLoader workers |
| `AASIST_USE_AMP` | `True` (GPU) | Mixed precision training |
| `AASIST_FREQ_AUG` | `True` (GPU) | Frequency masking augmentation |
| `AASIST_DATASET_ROOT` | Auto-detected | Override dataset root path |
| `AASIST_RESUME_CHECKPOINT` | None | Resume training from checkpoint |

### Model Configuration

```python
MODEL_CONFIG = {
    "nb_samp": 64600,         # Input length in samples
    "first_conv": 128,        # SincConv kernel size
    "filts": [70, [1, 32], [32, 32], [32, 24], [24, 24]],
    "gat_dims": [24, 32],     # GAT layer dimensions
    "pool_ratios": [0.4, 0.5, 0.7, 0.5],  # Graph pooling ratios
    "temperatures": [2.0, 2.0, 100.0, 100.0],  # Attention temperatures
}
```

---

## 🛠️ Utility Scripts

### `analyze_audio.py`
Debug tool for inspecting audio file properties before and after preprocessing. Shows sample rate, channels, RMS energy, peak amplitude, and model-level probabilities.

```bash
python analyze_audio.py
```

### `test_compression.py`
Tests whether lossy codec compression (M4A → WAV) affects classification accuracy. Useful for understanding codec artifact impact.

```bash
python test_compression.py
```

### `download_dataset.py`
Downloads the ASVspoof 2019 LA dataset from the official Edinburgh DataShare mirror (~3.5 GB).

```bash
python download_dataset.py
```

---

## 🤝 Acknowledgments

- **AASIST Paper:** Jee-weon Jung, Hee-Soo Heo, Hemlata Tak, Hye-jin Shim, Joon Son Chung, Bong Jin Lee, Ha Jin Yu, Nicholas Evans — *"AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks"*, ICASSP 2022
- **Original Implementation:** [NAVER Corp. — clovaai/aasist](https://github.com/clovaai/aasist) (MIT License)
- **Dataset:** [ASVspoof 2019](https://www.asvspoof.org/) — Logical Access (LA) scenario
- **Training Infrastructure:** [Kaggle](https://www.kaggle.com/) — Tesla T4 GPU notebooks

---

## 📄 License

This project builds upon the AASIST implementation by NAVER Corp., released under the **MIT License**.

```
AASIST
Copyright (c) 2021-present NAVER Corp.
MIT license
```

---

<p align="center">
  <sub>Built with 🎙️ by Mahim Yadav — Detecting deepfakes, one waveform at a time.</sub>
</p>
