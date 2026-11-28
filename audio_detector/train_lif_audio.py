"""Train a binary LIF spiking classifier on the Challenge 05 audio WAVs."""

import argparse
import copy
import io
import json
import os
import tarfile
import wave
import zipfile
from contextlib import ExitStack
from math import gcd
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SAMPLE_RATE = 16_000
CLIP_SAMPLES = 5 * SAMPLE_RATE
N_FFT = 512
HOP = 320
MELS = 48
FRAMES_PER_STEP = 5
HIDDEN = 96
CHECKPOINT_VERSION = 1
DATASET_MEMBER = "Acoustic-to-Visual Drone Detection.tar.gz"


def read_wav(source):
    """Read a PCM WAV, combine channels, and resample to the training rate."""
    with wave.open(source, "rb") as audio:
        if audio.getsampwidth() != 2:
            raise ValueError("Use a 16-bit PCM WAV file.")
        rate = audio.getframerate()
        raw = audio.readframes(audio.getnframes())
        channels = audio.getnchannels()
    samples = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
    if not len(samples):
        raise ValueError("The WAV file is empty.")
    mono = samples.mean(axis=1, dtype=np.float32) / 32768.0
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor)
    return mono


class LogMel:
    def __init__(self):
        self.window = torch.hann_window(N_FFT)
        frequencies = torch.linspace(0, SAMPLE_RATE / 2, N_FFT // 2 + 1)
        mel = 2595 * torch.log10(1 + frequencies / 700)
        edges = torch.linspace(float(mel[0]), float(mel[-1]), MELS + 2)
        up = (mel[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
        down = (edges[2:] - mel[:, None]) / (edges[2:] - edges[1:-1])
        self.bank = torch.minimum(up, down).clamp_min(0)

    def __call__(self, clips):
        """Convert a small batch of WAV windows to sequences of log-Mel frames."""
        windows = np.zeros((len(clips), CLIP_SAMPLES), dtype=np.float32)
        for index, clip in enumerate(clips):
            if len(clip) > CLIP_SAMPLES:
                raise ValueError("Each feature window must be at most five seconds.")
            windows[index, :len(clip)] = clip
        spectrum = torch.stft(
            torch.from_numpy(windows), N_FFT, HOP, window=self.window,
            pad_mode="constant", return_complex=True,
        )
        power = spectrum.abs().square().transpose(1, 2)[:, :-1, :]
        mel = 10 * torch.log10((power @ self.bank).clamp_min(1e-10))
        return mel.reshape(len(clips), -1, FRAMES_PER_STEP, MELS).mean(dim=2)


class AudioLIF(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(MELS))
        self.register_buffer("feature_std", torch.ones(MELS))
        self.input_projection = nn.Sequential(nn.Linear(MELS, HIDDEN), nn.LayerNorm(HIDDEN))
        self.readout = nn.Linear(HIDDEN, 1)

    def forward(self, features):
        inputs = self.input_projection((features - self.feature_mean) / self.feature_std)
        membrane = torch.zeros_like(inputs[:, 0])
        spike_count = torch.zeros_like(membrane)
        for current in inputs.unbind(dim=1):
            membrane = 0.85 * membrane + current
            above_threshold = membrane - 1.0
            hard_spike = (above_threshold >= 0).to(membrane.dtype)
            # Use hard spikes forward and a smooth surrogate derivative backward.
            surrogate = above_threshold / (1 + 2 * above_threshold.abs())
            spike_count = spike_count + hard_spike + (surrogate - surrogate.detach())
            membrane = membrane - hard_spike
        return self.readout(spike_count / inputs.size(1)).squeeze(-1)


def read_dataset(archive_path):
    """Read train/valid manifests and WAVs directly from ZIP or TAR.GZ."""
    clips = {}
    labels = {}
    with ExitStack() as stack:
        if archive_path.suffix.lower() == ".zip":
            archive = stack.enter_context(zipfile.ZipFile(archive_path))
            entries = [name for name in archive.namelist() if PurePosixPath(name).name == DATASET_MEMBER]
            if len(entries) != 1:
                raise ValueError(f"Expected exactly one {DATASET_MEMBER} in {archive_path.name}.")
            stream = stack.enter_context(archive.open(entries[0]))
        else:
            stream = stack.enter_context(archive_path.open("rb"))
        bundle = stack.enter_context(tarfile.open(fileobj=stream, mode="r|gz"))
        for member in bundle:
            path = PurePosixPath(member.name)
            split = path.parent.name
            if not member.isfile() or split not in ("train", "valid"):
                continue
            if path.name == "labels.jsonl":
                with bundle.extractfile(member) as rows:
                    labels[split] = [json.loads(line) for line in rows if line.strip()]
            elif path.suffix.lower() == ".wav" and path.parts[-3:-2] == ("audio",):
                with bundle.extractfile(member) as audio:
                    clips[str(PurePosixPath(*path.parts[-3:]))] = audio.read()
    if set(labels) != {"train", "valid"}:
        raise ValueError("The archive is missing its train or valid label manifest.")
    return clips, labels


def make_features(clips, labels, transform):
    features = []
    targets = []
    for offset in range(0, len(labels), 16):
        samples = []
        for row in labels[offset:offset + 16]:
            target = row["has_drone_audio"]
            if not isinstance(target, bool):
                raise ValueError(f"Expected a true/false drone-audio label for {row['id']}.")
            decoded = read_wav(io.BytesIO(clips[row["audio"]]))
            if len(decoded) != CLIP_SAMPLES:
                raise ValueError(f"Expected a five-second clip for {row['id']}.")
            samples.append(decoded)
            targets.append(float(target))
        features.append(transform(samples))
    if not features:
        raise ValueError("A label manifest is empty.")
    return torch.cat(features), torch.tensor(targets)


def split_training(targets, seed):
    generator = torch.Generator().manual_seed(seed)
    fit = []
    tune = []
    for target in (0, 1):
        indices = torch.where(targets == target)[0]
        if len(indices) < 2:
            raise ValueError("Training needs at least two clips in each class.")
        shuffled = indices[torch.randperm(len(indices), generator=generator)]
        tune_count = max(1, round(0.2 * len(shuffled)))
        tune.append(shuffled[:tune_count])
        fit.append(shuffled[tune_count:])
    return torch.cat(fit), torch.cat(tune)


def scores_at(scores, targets, threshold):
    predictions = scores >= threshold
    positives = targets.bool()
    tp = int((predictions & positives).sum())
    tn = int((~predictions & ~positives).sum())
    fp = int((predictions & ~positives).sum())
    fn = int((~predictions & positives).sum())
    return {
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def train(args):
    if args.epochs < 1:
        raise ValueError("Use at least one epoch.")
    torch.manual_seed(args.seed)
    print("Reading labeled WAV files from the archive...", flush=True)
    clips, labels = read_dataset(args.archive)
    transform = LogMel()
    train_x, train_y = make_features(clips, labels["train"], transform)
    valid_x, valid_y = make_features(clips, labels["valid"], transform)
    del clips
    fit, tune = split_training(train_y, args.seed)
    print(f"Fit: {len(fit)} clips. Tune: {len(tune)} clips. Official validation: {len(valid_y)} clips.", flush=True)

    model = AudioLIF()
    model.feature_mean.copy_(train_x[fit].mean(dim=(0, 1)))
    model.feature_std.copy_(train_x[fit].std(dim=(0, 1), unbiased=False).clamp_min(1e-4))
    positives = train_y[fit].sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(fit) - positives) / positives)
    loader = DataLoader(TensorDataset(train_x[fit], train_y[fit]), batch_size=32, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best_loss = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        for features, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(features), target)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            tune_loss = float(loss_fn(model(train_x[tune]), train_y[tune]))
        if tune_loss < best_loss:
            best_loss = tune_loss
            best_state = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs}  tuning loss {tune_loss:.4f}", flush=True)

    if best_state is None:
        raise ValueError("Training produced no finite tuning loss.")
    model.load_state_dict(best_state)
    with torch.inference_mode():
        tune_scores = model(train_x[tune]).sigmoid()
        valid_scores = model(valid_x).sigmoid()
    candidates = []
    for percent in range(5, 96):
        threshold = percent / 100
        metrics = scores_at(tune_scores, train_y[tune], threshold)
        candidates.append((metrics["f1"], metrics["precision"], -abs(threshold - 0.5), threshold))
    threshold = max(candidates)[-1]
    result = scores_at(valid_scores, valid_y, threshold)
    print(f"Threshold selected on tuning clips: {threshold:.2f}")
    print("Validation metrics (organizer's valid split): " + json.dumps(result))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": CHECKPOINT_VERSION, "model": best_state, "threshold": threshold}, args.out)
    print(f"Saved checkpoint: {args.out.resolve()}")


def load_audio_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != CHECKPOINT_VERSION:
        raise ValueError("This checkpoint version is incompatible with the script.")
    model = AudioLIF().eval()
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint["threshold"]


def score_audio_windows(model, samples):
    transform = LogMel()
    final_start = max(0, len(samples) - CLIP_SAMPLES)
    starts = list(range(0, final_start + 1, CLIP_SAMPLES // 2))
    if starts[-1] != final_start:
        starts.append(final_start)

    scores = []
    with torch.inference_mode():
        for offset in range(0, len(starts), 16):
            batch = [samples[start:start + CLIP_SAMPLES] for start in starts[offset:offset + 16]]
            scores.extend(model(transform(batch)).sigmoid().tolist())
    return [{"start_s": start / SAMPLE_RATE,
             "end_s": min(start + CLIP_SAMPLES, len(samples)) / SAMPLE_RATE,
             "score": score} for start, score in zip(starts, scores)]


def predict(args):
    model, threshold = load_audio_model(args.model)
    windows = score_audio_windows(model, read_wav(str(args.wav)))
    positive = [{key: round(value, 4 if key == "score" else 3) for key, value in window.items()}
                for window in windows if window["score"] >= threshold]
    print(json.dumps({
        "drone_sound_detected": bool(positive),
        "highest_window_score": round(max(window["score"] for window in windows), 4),
        "threshold": threshold,
        "positive_windows": positive,
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train from the organizer's WAV archive")
    training.add_argument("--archive", required=True, type=Path)
    training.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out" / "drone_lif.pt")
    training.add_argument("--epochs", type=int, default=30)
    training.add_argument("--seed", type=int, default=42)
    training.set_defaults(run=train)
    scoring = commands.add_parser("predict", help="score a 16-bit PCM WAV recording")
    scoring.add_argument("--wav", required=True, type=Path)
    scoring.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "out" / "drone_lif.pt")
    scoring.set_defaults(run=predict)
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, EOFError, wave.Error, zipfile.BadZipFile, tarfile.TarError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
