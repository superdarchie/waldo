"""Run the pinned OpenVPI SOME inference modules outside Waldo's module namespace."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml
from librosa.filters import mel


def main(root: Path, wave: Path, output: Path):
    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        raise RuntimeError("Use a matching PyTorch and torchaudio pair >=2.6 for SOME checkpoint loading.")
    # Import only inference components. The upstream utils package initializer
    # imports the training framework, which is not required for decoding.
    sys.path.insert(0, str(root))
    from modules.model.Gmidi_conform import midi_conforms

    spec = importlib.util.spec_from_file_location("decoder", root / "utils/infer_utils.py")
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    net = midi_conforms(cfg)
    state = torch.load(root / "model.ckpt", map_location="cpu", weights_only=True)["state_dict"]
    net.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("model.")})
    del state
    net.eval().to(device)
    sr, fft, hop = cfg["audio_sample_rate"], cfg["win_size"], cfg["hop_size"]
    bank = torch.tensor(mel(sr=sr, n_fft=fft, n_mels=cfg["units_dim"],
                            fmin=cfg["fmin"], fmax=cfg["fmax"], htk=True), device=device)
    window = torch.hann_window(fft, device=device)
    x = np.load(wave, allow_pickle=False)
    spans = []
    with torch.inference_mode():
        for i in range(0, len(x), sr * 18):
            a, b = max(0, i - sr), min(len(x), i + 19 * sr)
            audio = torch.tensor(x[None, a:b], device=device)
            if b - a < fft:
                audio = torch.nn.functional.pad(audio, (0, fft - (b - a)))
            mag = torch.stft(audio, fft, hop, window=window, return_complex=True).abs()
            feat = (bank @ mag).clamp_min(1e-5).log().transpose(1, 2)
            f0 = torch.zeros(feat.shape[:2], device=device)
            mask = torch.ones_like(f0, dtype=torch.bool)
            probs, bd = net(x=feat, f0=f0, mask=mask, sig=True)
            aligned = decoder.decode_bounds_to_alignment(bd, use_diff=False)
            pitches, rest = decoder.decode_gaussian_blurred_probs(
                probs, cfg["midi_min"], cfg["midi_max"], cfg["midi_prob_deviation"], cfg["rest_threshold"])
            notes, lengths, voiced = decoder.decode_note_sequence(aligned, pitches, ~rest)
            start = a / sr
            for p, length, keep in zip(notes[0].tolist(), lengths[0].tolist(), voiced[0].tolist()):
                end = start + length * hop / sr
                left, right = max(start, i / sr), min(end, i / sr + 18, len(x) / sr)
                if keep and right > left and np.isfinite(p):
                    spans.append([left, right, p])
                start = end
    output.write_text(json.dumps(spans, allow_nan=False), encoding="ascii")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
