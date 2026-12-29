"""Character-level CTC forced alignment of known words to the lead-vocal stem.

Model: torchaudio `WAV2VEC2_ASR_LARGE_LV60K_960H` (fairseq wav2vec 2.0 large, LV-60k
pre-training + LibriSpeech 960 h CTC fine-tuning; MIT-licensed fairseq weights served by
download.pytorch.org). 20 ms frames, vocabulary A-Z ' and | (word boundary).

Sung vowels are long and the model is a speech model, so the emission is combined with an
energy prior from the stem: in frames where the lead stem is near-silent every non-blank
token is penalised, which keeps characters out of instrumental gaps and stops alignments
from drifting across long rests.
"""
from __future__ import annotations

import numpy as np

from rb3f.vocals.common import SR16, log, release_gpu, torch_device
from rb3f.vocals.lyrics import ctc_text

FPS = 50.0                       # wav2vec2 frame rate (320-sample stride at 16 kHz)


class CTCAligner:
    def __init__(self, device: str | None = None):
        import torch
        import torchaudio

        self.torch = torch
        self.F = torchaudio.functional
        b = torchaudio.pipelines.WAV2VEC2_ASR_LARGE_LV60K_960H
        self.device = device or torch_device(1500)
        self.model = b.get_model().to(self.device).eval()
        self.half = self.device == "cuda"
        if self.half:
            self.model = self.model.half()
        self.labels = b.get_labels()
        self.idx = {c: i for i, c in enumerate(self.labels)}
        self.blank = 0
        self.sep = self.idx["|"]

    def close(self):
        del self.model
        release_gpu()

    # ------------------------------------------------------------------ emissions
    def emissions(self, x16: np.ndarray, chunk_s: float = 20.0, ctx_s: float = 1.0) -> np.ndarray:
        """Log-probabilities [T, C] for the whole signal, T = ceil(len / 320)."""
        torch = self.torch
        n_out = int(np.ceil(len(x16) / 320))
        out = np.full((n_out, len(self.labels)), -30.0, np.float32)
        out[:, self.blank] = 0.0
        ch, cx = int(chunk_s * SR16), int(ctx_s * SR16)
        pos = 0
        with torch.inference_mode():
            while pos < len(x16):
                a0, a1 = max(0, pos - cx), min(len(x16), pos + ch + cx)
                seg = x16[a0:a1].astype(np.float32)
                if np.max(np.abs(seg)) < 1e-4:
                    pos += ch
                    continue
                seg = seg / (np.std(seg) + 1e-7) * 0.1           # level normalise (model expects ~speech level)
                t = torch.from_numpy(seg).unsqueeze(0).to(self.device)
                if self.half:
                    t = t.half()
                em, _ = self.model(t)
                lp = torch.log_softmax(em.float(), dim=-1)[0].cpu().numpy()
                f0 = (pos - a0) // 320
                g0 = pos // 320
                n = min(ch // 320, lp.shape[0] - f0, n_out - g0)
                if n > 0:
                    out[g0:g0 + n] = lp[f0:f0 + n]
                pos += ch
        return out

    # ------------------------------------------------------------------ alignment
    def align_words(self, logp: np.ndarray, words: list[str], f0: int, f1: int,
                    silent: np.ndarray | None = None) -> list[dict] | None:
        """Align `words` inside emission frames [f0, f1). Returns per word
        {"t0", "t1", "chars": [(char_index_in_ctc_text, t0, t1)], "score"} or None if impossible."""
        torch = self.torch
        toks, owner = [], []
        texts = [ctc_text(w) for w in words]
        for wi, tx in enumerate(texts):
            if not tx:
                continue
            if toks:
                toks.append(self.sep)
                owner.append((-1, -1))
            for ci, c in enumerate(tx):
                toks.append(self.idx[c])
                owner.append((wi, ci))
        if not toks:
            return None
        f0, f1 = max(0, f0), min(len(logp), f1)
        em = logp[f0:f1].copy()
        if silent is not None:
            s = silent[f0:f1]
            em[s, 1:] -= 6.0
            em[s, self.blank] = np.maximum(em[s, self.blank], -0.05)
        # CTC needs T >= L + repeats
        reps = sum(1 for a, b in zip(toks, toks[1:]) if a == b)
        if em.shape[0] < len(toks) + reps:
            return None
        lp = torch.from_numpy(em).unsqueeze(0)
        tg = torch.tensor([toks], dtype=torch.int32)
        try:
            ali, scores = self.F.forced_align(lp, tg, blank=self.blank)
        except Exception:
            return None
        spans = self.F.merge_tokens(ali[0], scores[0].exp())
        # spans are in token order, one per target token
        if len(spans) != len(toks):
            return None
        res: list[dict | None] = [None] * len(words)
        for sp, (wi, ci) in zip(spans, owner):
            if wi < 0:
                continue
            t0 = (f0 + sp.start) / FPS
            t1 = (f0 + sp.end) / FPS
            r = res[wi]
            if r is None:
                r = res[wi] = {"t0": t0, "t1": t1, "chars": [], "score": []}
            r["t1"] = max(r["t1"], t1)
            r["chars"].append((ci, t0, t1))
            r["score"].append(float(sp.score))
        for r in res:
            if r is not None:
                r["score"] = float(np.mean(r["score"])) if r["score"] else 0.0
        return res


def silent_mask(db10: np.ndarray, ref_db: float, n_frames: int, rel: float = -42.0) -> np.ndarray:
    """10 ms dB frames -> 20 ms boolean 'stem is silent' mask of length n_frames."""
    m = db10 < ref_db + rel
    k = np.arange(n_frames) * 2
    k = np.minimum(k, len(m) - 1)
    k2 = np.minimum(k + 1, len(m) - 1)
    return m[k] & m[k2]


def chars_to_ctc_index(word: str) -> list[int]:
    """For each character of `word`, its index in ctc_text(word) (or -1 if dropped)."""
    out, j = [], 0
    for c in word:
        if ctc_text(c):
            out.append(j)
            j += 1
        else:
            out.append(-1)
    return out


def log_alignment_stats(name: str, aligned: list) -> None:
    ok = [a for a in aligned if a]
    if ok:
        log(f"{name}: aligned {len(ok)}/{len(aligned)} words, mean char score {np.mean([a['score'] for a in ok]):.2f}")
