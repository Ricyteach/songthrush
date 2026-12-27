# Technical notes

How this project got its results, for whoever continues it. All numbers are measurements from December 26 and 27, 2026, on a shared server with 2 cores (Xeon, 2.3 GHz) and no graphics processor, in Chrome 159 unless said otherwise. The server was busy, so processor time is the fairer measure. Nothing has been measured on a real low-power laptop.

## Choice of models (cards read December 26, 2026)
- Used: Kokoro-82M (text, melody, fine stage), Faster Kokoro v1 (31M head), Vocos. The voices and mixtures of Kokoro keep working.
- Not used: Kitten TTS 2 nano (10 English voices), Kale nano (10 voices), Kokoro-7M-Distill (one voice), Supertonic 3 (OpenRAIL, about 400 MB), Pocket TTS (CC BY 4.0, voice cloning), MOSS-TTS-Nano (one step per sound, 100M).

## Speed
| | Processor time | Same, AVX off | Lines of 1.7, 2.4 and 6.2 s, elapsed |
|---|---|---|---|
| Kokoro, 8 bits, ONNX Runtime Web, one thread | 0.8 to 0.9x | 0.8x | 3.2, 4.8, 12.5 s |
| Quick stage | 8.8 to 9.2x | 4.4 to 4.6x | 0.36, 0.54, 1.2 s |
| Fine stage | 2.1 to 2.3x | 0.9x | 1.9, 2.4, 5.2 s |

First sound with streaming at load 9: 0.49, 0.59, 0.46 s, and 0.72 s for one sentence of 8.4 s without commas. Memory: 80 MB, about 320 MB with the helper and the fine stage. Files: 58.4 MB, and 40.1 MB for the fine stage. Kitten TTS 2 nano 2.9 to 3.5x and Kokoro-7M 6.3 to 7.1x in ONNX Runtime Web.

## Quality (64 lines, 16 speakers, bench by Whisper base, UTMOS and a speaker model)
| | Word errors | Naturalness | Likeness to Kokoro in full precision |
|---|---|---|---|
| Kokoro, full precision | 2.5% | 4.10 | 1 |
| Kokoro, 8 bits, ONNX Runtime | 2.2% | 4.05 | .950 |
| Fine stage | 2.3% | 4.07 | .956 |
| Quick stage before rounding (PyTorch) | 1.8% | 4.03 | .914 |
| Quick stage | 1.8% | 4.01 | .914 |
| Quick stage with this library's words | 2.0% | 4.01 | .909 |

- Rounding: 8-bit weights with 7-bit inputs lost 0.13 in naturalness. Inputs in 8 bits, weights in 7, and a factor for every input (tools/calibrate.py) brought it back. Weights in fewer bits (46.4 MB) were slightly but measurably worse; 39.6 MB clearly worse.
- Two stages: different lines of one speaker .820 (both Kokoro), .793 (one quick, one fine); different speakers .118.
- The first part of a long line made alone (src/core.js, quick): naturalness -0.014 (-0.032 to +0.003), likeness .994.
- Guesser: 67.9% of 10,265 unseen words exactly right, 7.2% of sounds wrong.
- One listener compared 16 lines without labels (quick stage against 8-bit Kokoro): about the same 12, quick stage better 2, 8-bit Kokoro better 2.
- The two speakers for whom the listener preferred 8-bit Kokoro (one line each) were looked at: same words, length, pitch curve and ending. The quick stage is 2 dB quieter above 5 kHz for one of them (am_onyx .75, am_michael .25), on all lines; for the other (af_heart) only in that line, about 1.5 dB from 5 to 8 kHz. A correction of the mel frames for each speaker (fitted on 18 lines, checked on 10 others) removed most of the 2 dB, but naturalness did not rise (-0.02 and -0.02) and likeness did not rise (-.001 and .000), so it was not kept. The fine stage does not have this difference.

## The engine
- Weights are stored 64 higher than their value (1 to 127), because the relaxed dot product needs one input without a sign. Rows of input are scaled to -128..127 as they arrive.
- `head(from, upto)` works on the average of all frames that it is given; the vocoder sees 27 frames to each side, so its pieces are exactly the whole.
- `fine()` repeats two habits of the original: no noise source (as in the ONNX file), and a half turn of the tone where the next frame of pitch is below zero.
- `engine/build.sh` needs clang with wasm-ld. Do not rebuild while a test is reading dist/.

## Working folder
`lab/` is not in the repository: public weights (`lab/dl`), Python tools, test sounds and results. Python 3.13 with torch, transformers, `kokoro` without its text side, safetensors, onnxruntime, sherpa-onnx. UTMOS needs the SpeechMOS code and weights (MIT).

## Open
Results from real low-power laptops and phones; Safari and Firefox; WebGPU; threads; a fine stage that can be streamed.
