"""
AASIST-L Local Inference Script
================================
Classify audio files as bonafide (real) or spoof (deepfake/synthetic).

Usage:
    python inference.py                          # Test all audio in ./test_audios/
    python inference.py --input path/to/folder   # Test audio from custom folder
    python inference.py --input path/to/file.wav # Test a single audio file
    python inference.py --threshold 0.5          # Custom decision threshold

Supported audio formats:
    .wav, .flac, .ogg, .mp3, .m4a, .mp4, .aac, .wma, .opus

Requirements:
    pip install torch torchaudio soundfile numpy
    pip install pydub imageio-ffmpeg  (for MP3/MP4/M4A support)

Audio specifications:
    - Sample rate: 16000 Hz (auto-resampled if different)
    - Channels: Mono (auto-converted if stereo)
    - Duration: Any length (auto-padded/trimmed to ~4 seconds internally)
    - Bit depth: Any (converted to float32 internally)
"""

import argparse
import json
import os
import sys
import time
import warnings
import locale
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

warnings.filterwarnings("ignore")

# ─── Auto-detect ffmpeg for MP3/MP4/M4A support ──────────────────────
FFMPEG_PATH = None

def _find_ffmpeg():
    """Find ffmpeg binary, checking imageio_ffmpeg first, then system PATH."""
    global FFMPEG_PATH
    # 1. Try imageio_ffmpeg (bundled binary)
    try:
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
        if path and os.path.isfile(path):
            FFMPEG_PATH = path
            return path
    except (ImportError, Exception):
        pass
    # 2. Try system PATH
    import shutil
    path = shutil.which("ffmpeg")
    if path:
        FFMPEG_PATH = path
        return path
    return None

_find_ffmpeg()

# Fix Windows console encoding
try:
    sys.stdout.reconfigure(encoding='utf-8')
except (AttributeError, Exception):
    pass

# ─────────────────────────────────────────────────────────────────────
# Constants (must match training config)
# ─────────────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
MAX_LEN = 64600  # ~4.04 seconds at 16kHz

MODEL_CONFIG = {
    "nb_samp": MAX_LEN,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 24], [24, 24]],
    "gat_dims": [24, 32],
    "pool_ratios": [0.4, 0.5, 0.7, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".mp4", ".aac", ".wma", ".opus"}

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = SCRIPT_DIR / "results" / "aasist_l_run" / "checkpoints" / "best.pt"
DEFAULT_INPUT_DIR = SCRIPT_DIR / "test_audios"


# ─────────────────────────────────────────────────────────────────────
# AASIST-L Model Architecture (exact copy from training notebook)
# ─────────────────────────────────────────────────────────────────────

class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = self._init_new_params(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = kwargs.get("temperature", 1.0)

    def forward(self, x):
        x = self.input_drop(x)
        att_map = self._derive_att_map(x)
        x = self._project(x, att_map)
        x = self._apply_BN(x)
        x = self.act(x)
        return x

    def _pairwise_mul_nodes(self, x):
        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)
        return x * x_mirror

    def _derive_att_map(self, x):
        att_map = self._pairwise_mul_nodes(x)
        att_map = torch.tanh(self.att_proj(att_map))
        att_map = torch.matmul(att_map, self.att_weight)
        att_map = att_map / self.temp
        att_map = F.softmax(att_map, dim=-2)
        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)
        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)
        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        self.att_weight11 = self._init_new_params(out_dim, 1)
        self.att_weight22 = self._init_new_params(out_dim, 1)
        self.att_weight12 = self._init_new_params(out_dim, 1)
        self.att_weightM = self._init_new_params(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = kwargs.get("temperature", 1.0)

    def forward(self, x1, x2, master=None):
        num_type1 = x1.size(1)
        num_type2 = x2.size(1)
        x1 = self.proj_type1(x1)
        x2 = self.proj_type2(x2)
        x = torch.cat([x1, x2], dim=1)
        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)
        x = self.input_drop(x)
        att_map = self._derive_att_map(x, num_type1, num_type2)
        master = self._update_master(x, master)
        x = self._project(x, att_map)
        x = self._apply_BN(x)
        x = self.act(x)
        x1 = x.narrow(1, 0, num_type1)
        x2 = x.narrow(1, num_type1, num_type2)
        return x1, x2, master

    def _update_master(self, x, master):
        att_map = self._derive_att_map_master(x, master)
        master = self._project_master(x, master, att_map)
        return master

    def _pairwise_mul_nodes(self, x):
        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)
        return x * x_mirror

    def _derive_att_map_master(self, x, master):
        att_map = x * master
        att_map = torch.tanh(self.att_projM(att_map))
        att_map = torch.matmul(att_map, self.att_weightM)
        att_map = att_map / self.temp
        att_map = F.softmax(att_map, dim=-2)
        return att_map

    def _derive_att_map(self, x, num_type1, num_type2):
        att_map = self._pairwise_mul_nodes(x)
        att_map = torch.tanh(self.att_proj(att_map))
        att_board = torch.zeros_like(att_map[:, :, :, 0]).unsqueeze(-1)
        att_board[:, :num_type1, :num_type1, :] = torch.matmul(
            att_map[:, :num_type1, :num_type1, :], self.att_weight11)
        att_board[:, num_type1:, num_type1:, :] = torch.matmul(
            att_map[:, num_type1:, num_type1:, :], self.att_weight22)
        att_board[:, :num_type1, num_type1:, :] = torch.matmul(
            att_map[:, :num_type1, num_type1:, :], self.att_weight12)
        att_board[:, num_type1:, :num_type1, :] = torch.matmul(
            att_map[:, num_type1:, :num_type1, :], self.att_weight12)
        att_map = att_board
        att_map = att_map / self.temp
        att_map = F.softmax(att_map, dim=-2)
        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)
        return x1 + x2

    def _project_master(self, x, master, att_map):
        x1 = self.proj_with_attM(torch.matmul(
            att_map.squeeze(-1).unsqueeze(1), x))
        x2 = self.proj_without_attM(master)
        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)
        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class GraphPool(nn.Module):
    def __init__(self, k: float, in_dim: int, p: Union[float, int]):
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=p) if p > 0 else nn.Identity()
        self.in_dim = in_dim

    def forward(self, h):
        Z = self.drop(h)
        weights = self.proj(Z)
        scores = self.sigmoid(weights)
        new_h = self.top_k_graph(scores, h, self.k)
        return new_h

    def top_k_graph(self, scores, h, k):
        _, n_nodes, n_feat = h.size()
        n_nodes = max(int(n_nodes * k), 1)
        _, idx = torch.topk(scores, n_nodes, dim=1)
        idx = idx.expand(-1, -1, n_feat)
        h = h * scores
        h = torch.gather(h, 1, idx)
        return h


class CONV(nn.Module):
    @staticmethod
    def to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    @staticmethod
    def to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)

    def __init__(self, out_channels, kernel_size, sample_rate=16000,
                 in_channels=1, stride=1, padding=0, dilation=1,
                 bias=False, groups=1, mask=False):
        super().__init__()
        if in_channels != 1:
            raise ValueError(
                "SincConv only support one input channel (here, in_channels = {%i})" % in_channels)
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate
        if kernel_size % 2 == 0:
            self.kernel_size = self.kernel_size + 1
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.mask = mask
        if bias:
            raise ValueError('SincConv does not support bias.')
        if groups > 1:
            raise ValueError('SincConv does not support groups.')

        NFFT = 512
        f = int(self.sample_rate / 2) * np.linspace(0, 1, int(NFFT / 2) + 1)
        fmel = self.to_mel(f)
        fmelmax = np.max(fmel)
        fmelmin = np.min(fmel)
        filbandwidthsmel = np.linspace(fmelmin, fmelmax, self.out_channels + 1)
        filbandwidthsf = self.to_hz(filbandwidthsmel)

        self.mel = filbandwidthsf
        self.hsupp = torch.arange(
            -(self.kernel_size - 1) / 2,
            (self.kernel_size - 1) / 2 + 1,
            dtype=torch.float32,
        )
        self.register_buffer(
            "band_pass",
            torch.zeros(self.out_channels, self.kernel_size, dtype=torch.float32),
        )
        window = torch.from_numpy(np.hamming(self.kernel_size).astype(np.float32))
        for i in range(len(self.mel) - 1):
            fmin = self.mel[i]
            fmax = self.mel[i + 1]
            hHigh = (2 * fmax / self.sample_rate) * \
                np.sinc(2 * fmax * self.hsupp / self.sample_rate)
            hLow = (2 * fmin / self.sample_rate) * \
                np.sinc(2 * fmin * self.hsupp / self.sample_rate)
            hideal = hHigh - hLow
            self.band_pass[i, :] = window * torch.as_tensor(
                hideal, dtype=torch.float32
            )

    def forward(self, x, mask=False):
        band_pass_filter = self.band_pass.to(device=x.device, dtype=x.dtype)
        filters = band_pass_filter.view(self.out_channels, 1, self.kernel_size)
        return F.conv1d(x, filters, stride=self.stride, padding=self.padding,
                        dilation=self.dilation, bias=None, groups=1)


class Residual_block(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first
        if not self.first:
            self.bn1 = nn.BatchNorm2d(num_features=nb_filts[0])
        self.conv1 = nn.Conv2d(in_channels=nb_filts[0], out_channels=nb_filts[1],
                               kernel_size=(2, 3), padding=(1, 1), stride=1)
        self.selu = nn.SELU(inplace=True)
        self.bn2 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.conv2 = nn.Conv2d(in_channels=nb_filts[1], out_channels=nb_filts[1],
                               kernel_size=(2, 3), padding=(0, 1), stride=1)
        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            self.conv_downsample = nn.Conv2d(in_channels=nb_filts[0], out_channels=nb_filts[1],
                                             padding=(0, 1), kernel_size=(1, 3), stride=1)
        else:
            self.downsample = False
        self.mp = nn.MaxPool2d((1, 3))

    def forward(self, x):
        identity = x
        if not self.first:
            out = self.bn1(x)
            out = self.selu(out)
        else:
            out = x
        out = self.conv1(x)
        out = self.bn2(out)
        out = self.selu(out)
        out = self.conv2(out)
        if self.downsample:
            identity = self.conv_downsample(identity)
        out += identity
        out = self.mp(out)
        return out


class Model(nn.Module):
    def __init__(self, d_args):
        super().__init__()
        self.d_args = d_args
        filts = d_args["filts"]
        gat_dims = d_args["gat_dims"]
        pool_ratios = d_args["pool_ratios"]
        temperatures = d_args["temperatures"]

        self.conv_time = CONV(out_channels=filts[0], kernel_size=d_args["first_conv"], in_channels=1)
        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)
        self.selu = nn.SELU(inplace=True)

        self.encoder = nn.Sequential(
            nn.Sequential(Residual_block(nb_filts=filts[1], first=True)),
            nn.Sequential(Residual_block(nb_filts=filts[2])),
            nn.Sequential(Residual_block(nb_filts=filts[3])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4])))

        self.pos_S = nn.Parameter(torch.randn(1, 23, filts[-1][-1]))
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))

        self.GAT_layer_S = GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperature=temperatures[0])
        self.GAT_layer_T = GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperature=temperatures[1])
        self.HtrgGAT_layer_ST11 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST12 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST21 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST22 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperature=temperatures[2])

        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.pool_hS1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hS2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)

        self.out_layer = nn.Linear(5 * gat_dims[1], 2)

    def forward(self, x, Freq_aug=False):
        x = x.unsqueeze(1)
        x = self.conv_time(x, mask=Freq_aug)
        x = x.unsqueeze(dim=1)
        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)

        e = self.encoder(x)

        e_S, _ = torch.max(torch.abs(e), dim=3)
        e_S = e_S.transpose(1, 2) + self.pos_S

        gat_S = self.GAT_layer_S(e_S)
        out_S = self.pool_S(gat_S)

        e_T, _ = torch.max(torch.abs(e), dim=2)
        e_T = e_T.transpose(1, 2)

        gat_T = self.GAT_layer_T(e_T)
        out_T = self.pool_T(gat_T)

        master1 = self.master1.expand(x.size(0), -1, -1)
        master2 = self.master2.expand(x.size(0), -1, -1)

        out_T1, out_S1, master1 = self.HtrgGAT_layer_ST11(out_T, out_S, master=self.master1)
        out_S1 = self.pool_hS1(out_S1)
        out_T1 = self.pool_hT1(out_T1)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST12(out_T1, out_S1, master=master1)
        out_T1 = out_T1 + out_T_aug
        out_S1 = out_S1 + out_S_aug
        master1 = master1 + master_aug

        out_T2, out_S2, master2 = self.HtrgGAT_layer_ST21(out_T, out_S, master=self.master2)
        out_S2 = self.pool_hS2(out_S2)
        out_T2 = self.pool_hT2(out_T2)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST22(out_T2, out_S2, master=master2)
        out_T2 = out_T2 + out_T_aug
        out_S2 = out_S2 + out_S_aug
        master2 = master2 + master_aug

        out_T1 = self.drop_way(out_T1)
        out_T2 = self.drop_way(out_T2)
        out_S1 = self.drop_way(out_S1)
        out_S2 = self.drop_way(out_S2)
        master1 = self.drop_way(master1)
        master2 = self.drop_way(master2)

        out_T = torch.max(out_T1, out_T2)
        out_S = torch.max(out_S1, out_S2)
        master = torch.max(master1, master2)

        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)
        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)

        last_hidden = torch.cat([T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)
        last_hidden = self.drop(last_hidden)
        output = self.out_layer(last_hidden)
        return last_hidden, output


# ─────────────────────────────────────────────────────────────────────
# Audio Loading & Preprocessing
# ─────────────────────────────────────────────────────────────────────

def _load_with_ffmpeg(audio_path: Path) -> tuple:
    """
    Load audio using ffmpeg directly via subprocess.
    Converts any audio format to 16kHz mono float32 PCM.
    Returns (waveform_numpy, sample_rate).
    """
    import subprocess
    import struct

    ffmpeg_exe = FFMPEG_PATH
    if not ffmpeg_exe:
        raise RuntimeError("FFmpeg not found. Install: pip install imageio-ffmpeg")

    audio_path_str = str(Path(audio_path).resolve())

    # Use ffmpeg to convert to raw 16-bit PCM WAV via stdout pipe
    cmd = [
        ffmpeg_exe,
        "-i", audio_path_str,
        "-f", "wav",           # output format: WAV
        "-acodec", "pcm_s16le",  # 16-bit signed little-endian PCM
        "-ac", "1",            # mono
        "-ar", str(SAMPLE_RATE),  # resample to 16kHz
        "-v", "quiet",         # suppress ffmpeg output
        "-y",                  # overwrite
        "pipe:1",              # output to stdout
    ]

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
    except FileNotFoundError:
        raise RuntimeError(f"FFmpeg binary not found at: {ffmpeg_exe}")

    if result.returncode != 0:
        stderr_msg = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg failed (code {result.returncode}): {stderr_msg[:200]}")

    wav_data = result.stdout
    if len(wav_data) < 44:
        raise RuntimeError(f"FFmpeg produced empty output for '{audio_path.name}'")

    # Parse WAV from the pipe output using soundfile (reads from bytes)
    import io
    waveform, sr = sf.read(io.BytesIO(wav_data), dtype="float32")

    return waveform, sr


def load_and_preprocess_audio(audio_path: Path) -> np.ndarray:
    """
    Load an audio file and preprocess it for AASIST-L inference.
    Supports: WAV, FLAC, OGG, MP3, MP4, M4A, AAC, WMA, OPUS
    - Converts to mono if stereo
    - Resamples to 16kHz if needed
    - Pads/trims to MAX_LEN (64600 samples = ~4.04 seconds)
    """
    audio_path = Path(audio_path)
    ext = audio_path.suffix.lower()
    waveform = None
    sr = None

    # === Strategy 1: soundfile (best for WAV, FLAC, OGG) ===
    if ext in {".wav", ".flac", ".ogg"}:
        try:
            waveform, sr = sf.read(str(audio_path), dtype="float32")
        except Exception:
            pass

    # === Strategy 2: ffmpeg subprocess (best for MP3, MP4, M4A, AAC, etc.) ===
    if waveform is None:
        try:
            waveform, sr = _load_with_ffmpeg(audio_path)
        except Exception as e_pydub:
            # === Strategy 3: torchaudio fallback ===
            try:
                import torchaudio
                waveform_tensor, sr = torchaudio.load(str(audio_path))
                waveform = waveform_tensor.numpy()
                if waveform.ndim == 2:
                    waveform = waveform.mean(axis=0)
            except Exception as e_ta:
                raise RuntimeError(
                    f"Cannot load '{audio_path.name}'.\n"
                    f"  pydub error: {e_pydub}\n"
                    f"  torchaudio error: {e_ta}\n"
                    f"  Fix: pip install pydub imageio-ffmpeg"
                )

    # Convert to mono
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=-1) if waveform.shape[-1] <= waveform.shape[0] else waveform.mean(axis=0)

    waveform = np.asarray(waveform, dtype=np.float32)

    if waveform.size == 0:
        raise ValueError(f"Empty audio file: {audio_path}")

    # Resample to 16kHz if needed
    if sr != SAMPLE_RATE:
        try:
            import torchaudio
            waveform_tensor = torch.from_numpy(waveform).unsqueeze(0)
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=SAMPLE_RATE)
            waveform_tensor = resampler(waveform_tensor)
            waveform = waveform_tensor.squeeze(0).numpy()
        except ImportError:
            # Manual resampling (basic linear interpolation)
            duration = len(waveform) / sr
            target_len = int(duration * SAMPLE_RATE)
            indices = np.linspace(0, len(waveform) - 1, target_len)
            waveform = np.interp(indices, np.arange(len(waveform)), waveform).astype(np.float32)
            print(f"  Warning: Resampled {audio_path.name} from {sr}Hz to {SAMPLE_RATE}Hz (basic interpolation)")

    # Pad or trim to MAX_LEN
    x_len = waveform.shape[0]
    if x_len >= MAX_LEN:
        waveform = waveform[:MAX_LEN]
    else:
        repeats = int(np.ceil(MAX_LEN / x_len))
        waveform = np.tile(waveform, repeats)[:MAX_LEN]

    return waveform


def rebuild_sinc_conv_buffer(module):
    """Rebuild the SincConv band_pass buffer (needed when loading checkpoints)."""
    required_attrs = ("out_channels", "kernel_size", "sample_rate")
    if not all(hasattr(module, attr) for attr in required_attrs):
        return False

    kernel_size = int(module.kernel_size)
    out_channels = int(module.out_channels)
    sample_rate = int(module.sample_rate)
    hsupp = torch.arange(
        -(kernel_size - 1) / 2,
        (kernel_size - 1) / 2 + 1,
        dtype=torch.float32,
    )
    freqs = int(sample_rate / 2) * np.linspace(0, 1, int(512 / 2) + 1)
    to_mel = getattr(module, "to_mel")
    to_hz = getattr(module, "to_hz")
    mel = to_hz(np.linspace(np.min(to_mel(freqs)), np.max(to_mel(freqs)), out_channels + 1))
    window = torch.from_numpy(np.hamming(kernel_size).astype(np.float32))
    band_pass = torch.zeros(out_channels, kernel_size, dtype=torch.float32)

    for idx in range(len(mel) - 1):
        fmin = mel[idx]
        fmax = mel[idx + 1]
        high = (2 * fmax / sample_rate) * np.sinc(2 * fmax * hsupp.numpy() / sample_rate)
        low = (2 * fmin / sample_rate) * np.sinc(2 * fmin * hsupp.numpy() / sample_rate)
        band_pass[idx, :] = window * torch.from_numpy((high - low).astype(np.float32))

    module.mel = mel
    module.hsupp = hsupp
    if "band_pass" in module._buffers:
        module._buffers["band_pass"] = band_pass
    else:
        module.register_buffer("band_pass", band_pass)
    return True


def ensure_model_runtime_buffers(model):
    """Ensure SincConv band_pass buffers are correctly initialized."""
    for module_name, module in model.named_modules():
        if not hasattr(module, "sample_rate"):
            continue
        band_pass = getattr(module, "band_pass", None)
        expected_shape = (int(module.out_channels), int(module.kernel_size))
        if isinstance(band_pass, torch.Tensor) and tuple(band_pass.shape) == expected_shape:
            continue
        rebuild_sinc_conv_buffer(module)


# ─────────────────────────────────────────────────────────────────────
# Console Output Formatting
# ─────────────────────────────────────────────────────────────────────

# ANSI color codes
class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"

    BG_RED = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_YELLOW = "\033[43m"
    BG_BLUE = "\033[44m"


def print_header():
    """Print a styled header banner."""
    print()
    print(f"{Colors.CYAN}{Colors.BOLD}{'=' * 70}{Colors.RESET}")
    print(f"{Colors.CYAN}{Colors.BOLD}   AASIST-L Audio Deepfake Detector{Colors.RESET}")
    print(f"{Colors.CYAN}{Colors.BOLD}   Spoofed vs Bonafide Audio Classification{Colors.RESET}")
    print(f"{Colors.CYAN}{Colors.BOLD}{'=' * 70}{Colors.RESET}")
    print()


def print_result_table(results):
    """Print results in a clean formatted table."""
    if not results:
        print(f"{Colors.YELLOW}  No audio files found to process.{Colors.RESET}")
        return

    # Column widths
    name_width = min(max(len(r["filename"]) for r in results), 40)
    dur_width = 10
    verdict_width = 12
    conf_width = 12
    score_width = 16

    # Table header
    header = (
        f"  {'File':<{name_width}}  "
        f"{'Duration':<{dur_width}}  "
        f"{'Verdict':<{verdict_width}}  "
        f"{'Confidence':<{conf_width}}  "
        f"{'Spoof Score':<{score_width}}"
    )
    separator = f"  {'-' * name_width}  {'-' * dur_width}  {'-' * verdict_width}  {'-' * conf_width}  {'-' * score_width}"

    print(f"{Colors.BOLD}{header}{Colors.RESET}")
    print(f"{Colors.DIM}{separator}{Colors.RESET}")

    bonafide_count = 0
    spoof_count = 0
    error_count = 0

    for r in results:
        filename = r["filename"]
        if len(filename) > name_width:
            filename = filename[:name_width - 3] + "..."

        if "error" in r:
            error_count += 1
            print(
                f"  {filename:<{name_width}}  "
                f"{'--':<{dur_width}}  "
                f"{Colors.YELLOW}{'ERROR':<{verdict_width}}{Colors.RESET}  "
                f"{'--':<{conf_width}}  "
                f"{Colors.DIM}{r['error'][:score_width]}{Colors.RESET}"
            )
            continue

        duration = r["duration"]
        verdict = r["predicted_label"].upper()
        confidence = r["confidence"]
        spoof_prob = r["spoof_probability"]

        dur_str = f"{duration:.1f}s"
        conf_str = f"{confidence:.1f}%"
        score_str = f"{spoof_prob:.6f}"

        if verdict == "BONAFIDE":
            bonafide_count += 1
            verdict_colored = f"{Colors.GREEN}{Colors.BOLD}{'[OK] REAL':<{verdict_width}}{Colors.RESET}"
            conf_colored = f"{Colors.GREEN}{conf_str:<{conf_width}}{Colors.RESET}"
        else:
            spoof_count += 1
            verdict_colored = f"{Colors.RED}{Colors.BOLD}{'[!!] SPOOF':<{verdict_width}}{Colors.RESET}"
            conf_colored = f"{Colors.RED}{conf_str:<{conf_width}}{Colors.RESET}"

        print(
            f"  {filename:<{name_width}}  "
            f"{dur_str:<{dur_width}}  "
            f"{verdict_colored}  "
            f"{conf_colored}  "
            f"{Colors.DIM}{score_str:<{score_width}}{Colors.RESET}"
        )

    # Summary
    total = len(results)
    print(f"\n{Colors.DIM}  {'-' * (name_width + dur_width + verdict_width + conf_width + score_width + 12)}{Colors.RESET}")
    print(f"{Colors.BOLD}  Summary:{Colors.RESET} {total} file(s) processed")
    if bonafide_count > 0:
        print(f"    {Colors.GREEN}[OK] Bonafide (Real): {bonafide_count}{Colors.RESET}")
    if spoof_count > 0:
        print(f"    {Colors.RED}[!!] Spoofed (Fake): {spoof_count}{Colors.RESET}")
    if error_count > 0:
        print(f"    {Colors.YELLOW}[?] Errors: {error_count}{Colors.RESET}")
    print()


# ─────────────────────────────────────────────────────────────────────
# Main Inference Pipeline
# ─────────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: Path, device: torch.device):
    """Load AASIST-L model from a training checkpoint."""
    print(f"  Loading model from: {Colors.CYAN}{checkpoint_path}{Colors.RESET}", flush=True)

    model = Model(MODEL_CONFIG).to(device)
    ensure_model_runtime_buffers(model)

    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"], strict=True)
        epoch = checkpoint.get("epoch", "?")
        best_eer = checkpoint.get("best_dev_eer", "?")
        if isinstance(best_eer, float):
            best_eer = f"{best_eer:.3f}%"
        print(f"  Checkpoint epoch: {epoch}, Best dev EER: {best_eer}")
    else:
        model.load_state_dict(checkpoint, strict=True)

    ensure_model_runtime_buffers(model)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {param_count:,}")
    print(f"  Device: {Colors.CYAN}{device}{Colors.RESET}")

    return model


def predict_single(audio_path: Path, model: nn.Module, device: torch.device, threshold: float = 0.5):
    """Run inference on a single audio file."""
    # Load and preprocess
    waveform = load_and_preprocess_audio(audio_path)

    # Get audio duration from original file
    try:
        info = sf.info(str(audio_path))
        duration = info.duration
    except Exception:
        try:
            # Use ffmpeg to get duration by loading a tiny decode
            waveform_dur, sr_dur = _load_with_ffmpeg(audio_path)
            duration = len(waveform_dur) / sr_dur
        except Exception:
            duration = len(waveform) / SAMPLE_RATE

    # Run model inference
    tensor = torch.from_numpy(waveform).unsqueeze(0).to(device)

    with torch.inference_mode():
        _, logits = model(tensor, Freq_aug=False)
        probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()

    spoof_prob = float(probs[0])
    bonafide_prob = float(probs[1])

    # Apply threshold
    predicted_label = "bonafide" if bonafide_prob >= threshold else "spoof"
    confidence = bonafide_prob * 100 if predicted_label == "bonafide" else spoof_prob * 100

    return {
        "filename": audio_path.name,
        "audio_path": str(audio_path),
        "duration": duration,
        "spoof_probability": spoof_prob,
        "bonafide_probability": bonafide_prob,
        "predicted_label": predicted_label,
        "confidence": confidence,
        "threshold": threshold,
    }


def discover_audio_files(input_path: Path) -> list:
    """Discover audio files from a directory or return a single file."""
    if input_path.is_file():
        if input_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [input_path]
        else:
            print(f"{Colors.YELLOW}  Warning: '{input_path.name}' has unsupported extension.{Colors.RESET}")
            print(f"  Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
            return []

    if not input_path.is_dir():
        print(f"{Colors.RED}  Error: '{input_path}' is not a valid file or directory.{Colors.RESET}")
        return []

    audio_files = []
    for ext in SUPPORTED_EXTENSIONS:
        audio_files.extend(input_path.glob(f"*{ext}"))
        audio_files.extend(input_path.glob(f"*{ext.upper()}"))

    # Remove duplicates and sort
    audio_files = sorted(set(audio_files), key=lambda p: p.name.lower())

    return audio_files


def main():
    parser = argparse.ArgumentParser(
        description="AASIST-L Audio Deepfake Detector - Local Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python inference.py                              # Test all audio in ./test_audios/
  python inference.py --input my_recordings/       # Test from custom folder
  python inference.py --input suspicious_call.wav  # Test a single file
  python inference.py --threshold 0.6              # More conservative threshold

Supported Audio Formats:
  .wav   - Waveform Audio (recommended)
  .flac  - Free Lossless Audio Codec (recommended)
  .ogg   - Ogg Vorbis
  .mp3   - MPEG Audio Layer III
  .mp4   - MPEG-4 Video/Audio
  .m4a   - MPEG-4 Audio
  .aac   - Advanced Audio Coding
  .wma   - Windows Media Audio
  .opus  - Opus Audio

Audio Requirements:
  - Any sample rate (auto-resampled to 16kHz)
  - Any number of channels (auto-converted to mono)
  - Any duration (auto-padded/trimmed internally)
  - 16kHz mono WAV or FLAC recommended for best results
        """
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=str(DEFAULT_INPUT_DIR),
        help=f"Path to audio file or folder (default: {DEFAULT_INPUT_DIR})"
    )
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help=f"Path to model checkpoint (default: {DEFAULT_CHECKPOINT})"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.5,
        help="Decision threshold for bonafide classification (default: 0.5)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Save results to JSON file"
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use for inference (default: auto)"
    )

    args = parser.parse_args()

    print_header()

    # ── Check ffmpeg availability ──
    if FFMPEG_PATH:
        print(f"  {Colors.GREEN}[OK]{Colors.RESET} FFmpeg found: {Colors.DIM}{FFMPEG_PATH}{Colors.RESET}")
    else:
        print(f"  {Colors.YELLOW}[!] FFmpeg not found. MP3/MP4/M4A support may not work.{Colors.RESET}")
        print(f"  {Colors.DIM}    Fix: pip install imageio-ffmpeg{Colors.RESET}")
    print()

    # ── Device setup ──
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # ── Validate checkpoint ──
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"{Colors.RED}  [X] Checkpoint not found: {checkpoint_path}{Colors.RESET}")
        print(f"  Make sure you have the trained model in:")
        print(f"    {DEFAULT_CHECKPOINT}")
        sys.exit(1)

    # ── Load model ──
    print(f"{Colors.BOLD}  > Loading Model{Colors.RESET}")
    t0 = time.perf_counter()
    model = load_model(checkpoint_path, device)
    load_time = time.perf_counter() - t0
    print(f"  Model loaded in {load_time:.2f}s")
    print()

    # ── Discover audio files ──
    input_path = Path(args.input)
    print(f"{Colors.BOLD}  > Scanning for Audio Files{Colors.RESET}")
    print(f"  Input: {Colors.CYAN}{input_path}{Colors.RESET}")

    audio_files = discover_audio_files(input_path)

    if not audio_files:
        print(f"\n{Colors.YELLOW}  [!] No audio files found!{Colors.RESET}")
        print(f"  Place audio files (.wav, .flac, .mp3, .mp4, .m4a, .ogg, .aac) in:")
        print(f"    {Colors.CYAN}{DEFAULT_INPUT_DIR}{Colors.RESET}")
        print()
        sys.exit(0)

    print(f"  Found {Colors.GREEN}{len(audio_files)}{Colors.RESET} audio file(s)")
    print(f"  Threshold: {args.threshold}")
    print()

    # ── Run inference ──
    print(f"{Colors.BOLD}  > Running Inference{Colors.RESET}")
    print()

    results = []
    t0 = time.perf_counter()
    for i, audio_file in enumerate(audio_files, 1):
        try:
            result = predict_single(audio_file, model, device, threshold=args.threshold)
            results.append(result)
            # Progress indicator
            label = result["predicted_label"].upper()
            icon = "OK" if label == "BONAFIDE" else "!!"
            color = Colors.GREEN if label == "BONAFIDE" else Colors.RED
            print(f"  [{i}/{len(audio_files)}] {color}[{icon}]{Colors.RESET} {audio_file.name}")
        except Exception as e:
            results.append({"filename": audio_file.name, "error": str(e)})
            print(f"  [{i}/{len(audio_files)}] {Colors.YELLOW}[?]{Colors.RESET} {audio_file.name}: {e}")

    inference_time = time.perf_counter() - t0
    print(f"\n  Inference completed in {inference_time:.2f}s ({inference_time / max(len(audio_files), 1):.2f}s per file)")
    print()

    # ── Print results table ──
    print(f"{Colors.BOLD}  > Results{Colors.RESET}")
    print()
    print_result_table(results)

    # ── Save results ──
    if args.output:
        output_path = Path(args.output)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Results saved to: {Colors.CYAN}{output_path}{Colors.RESET}")
        print()


if __name__ == "__main__":
    main()
