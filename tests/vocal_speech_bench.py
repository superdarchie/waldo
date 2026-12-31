"""Opt-in control using synthesized speech from FFmpeg's local Flite filter.

Clock each isolated syllable from its own energy before adding reflections.
This challenges vowel placement with consonants. It does not test recognition.
"""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from test_vocal_handoffs import TM, phrase_source, render, roundtrip, word
from rb3f.vocals import pitch


def speak(voice, token):
    stream = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
        f"flite=text={token}:voice={voice}", "-ar", "16000", "-f", "f32le", "-"])
    x = np.frombuffer(stream, dtype="<f4").copy()
    x *= .6/np.max(abs(x))
    samples = x[:len(x)//160*160].reshape(-1, 160)
    power = np.mean(samples**2, axis=1)
    frames = np.flatnonzero(power > np.max(power)*.025)
    return x, .01*frames[0], .01*(frames[-1]+1)


def run(seed, folder):
    clips = [speak(v, t) for v in ("slt", "kal16", "awb", "rms")
             for t in ("may", "law", "me", "nah", "we", "low", "yay", "mow")]
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(clips))) + list(rng.permutation(len(clips)))
    audio = rng.normal(0, .0008, 16000*63)
    expected = []
    groups = []
    for i, idx in enumerate(order):
        a = 3 + .9*i
        x, first, last = clips[idx]
        f = int(round(a*16000))
        audio[f:f+len(x)] += x
        for delay, mix in ((.057,.12), (.123,.08),(.21,.045)):
            j = f + int(round(delay*16000))
            audio[j:j+len(x)] += mix*x
        onset = a+first
        delta = 0. if i<32 else rng.choice([1., -1.])*rng.uniform(.065,.135)
        if i%4 == 0:
            groups.append([])
        groups[-1].append(word(onset+delta,a+last-.025))
        expected.append((onset, a+last))
    audio = audio.astype(np.float32)
    d = pitch.track(audio, tracker="fcpe", device="cpu")
    d["midi_s"] = pitch.smooth_midi(d["midi"], 5)
    e = pitch.track(audio, tracker="swift", device="cpu")
    vj = phrase_source(groups, d)
    for use_e in [False, True]:
        _, parts = render(vj, e, None, use_e)
        ch = roundtrip(parts, Path(folder)/"test.mid")
        events = [(TM.tick_to_sec(n.tick), TM.tick_to_sec(n.tick+n.dur), "+" in n.flags) for n in ch.parts["vocals"].notes]
        starts = [a for a,b,cont in events if not cont]
        missing = sum(b-a for a,b in expected)
        outside = 0.
        unsupported = 0
        for a,b,_ in events:
            overlap = sum(max(0.,min(b,v)-max(a,u)) for u,v in expected)
            missing -= overlap
            outside += b-a-overlap
            unsupported += int(overlap==0)
        print(seed, "E" if use_e else "D", "events",len(events), "attacks",len(starts),
              "outside",round(outside,2),"missed",round(missing,2),"unsupported",unsupported)
        for t, group in enumerate([expected[:32],expected[32:]]):
            errors = np.array([min(abs(s-u) for s in starts) for u,v in group])
            print("shifted" if t else "control", np.sum(errors<=.05), "median", round(np.median(errors)*1000,1),
                  "p90",round(np.quantile(errors,.9)*1000,1))


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        run(321, folder)
