"""Vocals area: lead/backing vocal stems -> analysis/vocals.json -> chart.json vocal parts.

Modules: pipeline (the `vocals` stage), asr (+ asr_worker, faster-whisper in R:\\envs\\asr),
align (wav2vec2 CTC), words, syllables, pitch (FCPE or SwiftF0), notes, phrases, harmony, lyrics (RB3
lyric token rules), tochart (`vocals_to_chart`), check, compare, evaluate. See docs/VOCALS_NOTES.md.
Heavy dependencies are imported lazily. Lyric text is never printed.
"""
