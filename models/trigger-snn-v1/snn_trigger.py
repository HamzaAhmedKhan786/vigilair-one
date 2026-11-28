"""Acoustic trigger SNN v1 (drone yes/no), self-contained inference.

LIF spiking network (snntorch) that reads a 5 s, 16 kHz mono WAV and returns the probability
that a drone is audible. Single model (seed 0); the decision threshold was chosen on the
Challenge 05 validation split so that all 13 validation drones are detected (recall 1.0).
It is a high-recall pre-filter: false alarms are expected and must be filtered downstream (CNN / YOLO).

Weights: snn_seed0.pt (0.2 MB) in this folder, checked against package.json (sha256) on load.
It is a plain tensor state dict, loaded with torch.load(weights_only=True) and strict key checking.
The loader accepts several artifacts in package.json; their probabilities are then averaged (ensemble).

Usage (from the repository root):
    python models/trigger-snn-v1/snn_trigger.py path/to/clip.wav [more.wav ...]
    python models/trigger-snn-v1/snn_trigger.py --dir path/to/wavs --out predictions.jsonl

Training code and experiments: separate audio-models project (Finn), version tag v1-challenge-only.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import snntorch as snn
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from snntorch import surrogate

HERE = Path(__file__).resolve().parent
PACKAGE = json.loads((HERE / "package.json").read_text(encoding="utf-8"))
SR = 16000
CLIP_SAMPLES = 5 * SR
N_MELS, HOP, WINDOW_STEPS = 64, 320, 50  # 20 ms per time step, 1 s window = 50 steps


class LogMel(nn.Module):
    """Log-Mel with per-clip level normalization: one scalar (mean over all bands and frames) is subtracted,
    so gain/AGC only shift that scalar while the spectral shape (rotor harmonics) is kept."""

    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=1024, win_length=640, hop_length=HOP,
                                                        n_mels=N_MELS, f_min=50, f_max=8000, power=2.0)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = torch.log(self.mel(wav) + 1e-8)  # [B, 64, 251]
        return (x - x.mean(dim=(1, 2), keepdim=True)) / 4.0


class TriggerSNN(nn.Module):
    """Log-Mel frames as input current -> Linear -> LIF (256) -> Linear -> non-spiking LIF readout.
    Output: readout membrane averaged per 1 s window, maximum over the five windows (one logit per clip)."""

    def __init__(self, hidden: int = 256, beta: float = 0.9, slope: float = 25.0):
        super().__init__()
        grad = surrogate.fast_sigmoid(slope=slope)
        self.frontend = LogMel()
        self.fcs = nn.ModuleList([nn.Linear(N_MELS, hidden)])
        self.lifs = nn.ModuleList([snn.Leaky(beta=beta, spike_grad=grad, learn_beta=True, learn_threshold=False)])
        self.drop = nn.Dropout(0.0)
        self.fc_out = nn.Linear(hidden, 1)
        self.readout = snn.Leaky(beta=beta, learn_beta=True, reset_mechanism="none")
        self.last_spike_rate = None

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.frontend(wav)
        batch, _, steps = x.shape
        mem = self.lifs[0].init_leaky()
        mem_out = self.readout.init_leaky()
        outs, spikes = [], 0.0
        for t in range(steps):
            h, mem = self.lifs[0](self.fcs[0](x[:, :, t]), mem)
            spikes = spikes + h.mean(1)
            _, mem_out = self.readout(self.fc_out(h), mem_out)
            outs.append(mem_out[:, 0])
        self.last_spike_rate = spikes / steps
        out = torch.stack(outs, dim=1)
        n = steps // WINDOW_STEPS * WINDOW_STEPS
        return out[:, :n].reshape(batch, -1, WINDOW_STEPS).mean(-1).max(1).values


def load_ensemble(device: str = "cpu") -> list[TriggerSNN]:
    models = []
    for artifact in PACKAGE["artifacts"]:
        path = HERE.parent / artifact["path"]
        if not path.is_file():
            raise SystemExit(f"Missing weight file {path}. Run 'git lfs pull' or copy it into {HERE}.")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != artifact["sha256"]:
            raise SystemExit(f"Checksum mismatch for {path.name}: {digest}")
        model = TriggerSNN()
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
        models.append(model.to(device).eval())
    return models


def read_clip(path: Path) -> torch.Tensor:
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr} Hz (resample first)")
    wav = wav.mean(axis=1)  # mono
    wav = np.pad(wav, (0, max(0, CLIP_SAMPLES - len(wav))))[:CLIP_SAMPLES]
    return torch.from_numpy(wav)


def predict(models: list[TriggerSNN], wavs: torch.Tensor) -> np.ndarray:
    probs = [torch.sigmoid(m(wavs)) for m in models]
    return torch.stack(probs).mean(0).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("wavs", nargs="*", type=Path)
    p.add_argument("--dir", type=Path, help="predict every *.wav in this folder")
    p.add_argument("--out", type=Path, help="write one JSON line per clip")
    p.add_argument("--threshold", type=float, default=PACKAGE["provenance"]["validation_threshold"])
    args = p.parse_args()
    files = list(args.wavs) + (sorted(args.dir.glob("*.wav")) if args.dir else [])
    if not files:
        p.error("no WAV files given")
    models = load_ensemble()
    rows = []
    for i in range(0, len(files), 32):
        chunk = files[i:i + 32]
        probs = predict(models, torch.stack([read_clip(f) for f in chunk]))
        for f, prob in zip(chunk, probs):
            rows.append({"id": f.stem, "drone_probability": round(float(prob), 6),
                         "wake_triggered": bool(prob >= args.threshold), "threshold": args.threshold})
    for r in rows:
        print(json.dumps(r))
    if args.out:
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

