# Songthrush

**Natural English text-to-speech that runs entirely in the browser.** Songthrush is a small C engine compiled to WebAssembly, with a plain JavaScript library around it. It makes speech on the visitor's own computer, and it was built to be fast on inexpensive laptops that have no graphics processor.

- **No server, no API key, no cost per word.** Everything is static files that you host yourself. The text never leaves the computer.
- **Works offline** after the first visit.
- **Fast without a GPU.** About 9 seconds of speech for each second of processor time on one 2.3 GHz server core, compared with about 0.9 for 8-bit Kokoro-82M in ONNX Runtime Web on the same machine. The first sound of a line usually comes in about half a second.
- **Natural voices.** It uses the voices of [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), American and British, and can mix them to make new ones.
- **Expression.** Eleven styles (joyful, angry, sad, whisper and others), with control of pace, pitch, energy and the apparent age of the speaker.
- **No special headers.** It does not need `SharedArrayBuffer`, cross-origin isolation, WebGPU or a build step.
- **Permissive license.** Apache-2.0, with no GPL parts. It does its own text-to-phoneme conversion and does not use eSpeak NG.

**Try it:** [live demo](https://songthrush.teachey.org/demo/) (downloads about 58 MB on the first visit)

## When it is useful
- Reading text aloud on a website, in a study tool, or for people who have difficulty reading
- Games and interactive stories with many characters
- Browser extensions, kiosks and installable web apps that must work without a connection
- Chromebooks and other computers whose built-in voices sound robotic
- Any page where text should stay private

## When to choose something else
- **You need a language other than English.** Only American and British English are supported.
- **58 MB is too large for a first visit.** The browser's own `speechSynthesis` downloads nothing.
- **You want to copy a real person's voice.** Songthrush does not do this.

## Try it on your computer
```
git clone https://github.com/Ricyteach/songthrush.git
cd songthrush
python3 -m http.server 8000
```
Then open <http://localhost:8000/demo/>. Type a line, choose a voice and press Speak.

## Use
```js
import { Songthrush } from './src/index.js';
const voice = await Songthrush.load({ base: '/voice/', onprogress: (got, of) => {} });

const line = voice.speak('I never said that you could *open* the door.', { voice: 'bm_george', style: 'angry' });
await line.done;            // made. line.played is ready when it has been heard; line.cancel() stops it

voice.make('The next line.', { voice: { bf_emma: .6, af_heart: .4 }, priority: 1 });   // prepared, not played
voice.words({ zephyrine: 'zˈɛfɚɹˌiːn' });    // how to say a name (IPA)
```
There is nothing to install or build. Copy `src/` and `site/` to your website and point `base` at the copy of `site/`. Serve them over HTTP or HTTPS, because browsers do not load modules from `file://`.

### Songthrush.load(options)
| Option | Meaning | If left out |
|---|---|---|
| `base` | address of the voice's files | `../site/` beside `src/` |
| `worker` | address of `worker.js` | beside `index.js` |
| `lang` | word lists to load at the start: `'us'`, `'gb'` or `'both'` | `'us'`; the other is loaded when needed |
| `fine` | the finer sound stage for prepared lines: `true`, `false` or `'auto'` | `'auto'`: where the computer is quick enough |
| `helper` | a second worker, so that a line that is needed at once never waits for prepared ones: `true`, `false` or `'auto'` | `'auto'`: with four processors and 4 GB of memory or more |
| `store`, `limit` | keep finished lines in the browser, and how many bytes | on, 120 MB |
| `words` | your own words: `{ us: {...}, gb: {...} }` | none |
| `keep` | ask the browser not to remove the files by itself | on |

### make(text, options) and speak(text, options)
`voice` is a name or a mixture. `style` is a feeling (`joyful angry sad afraid surprised tender stern sleepy bored shout whisper`), an object with `pace`, `pitch` (half steps), `range`, `energy`, `whisper` and `size` (more than 1 is a smaller, younger speaker), or a list of both. `now: true` puts a line before all others and uses the quick sound stage (`speak` always does this). `fine` chooses the stage for one line. `onsound(pcm, rate, last)` receives each piece as soon as it exists. `done` gives `{ pcm, rate, seconds, first, took, fine, stored, cancelled }`.

`voice.speed` holds the measured speeds, in times real time: `{ now, fine }`. Types are in `src/index.d.ts`.

## How it works
1. **Words** (`src/numbers.js`, `homographs.js`, `words.js`, `guesser.js`): numbers, dates, money and abbreviations become words; then a list of 126,000 words, rules for words with two sounds, and a small network for the rest. American and British.
2. **Text and melody** (Kokoro-82M): the length of every sound, then pitch and energy. `src/expression.js` changes this plan, so feeling is made in the speech itself.
3. **Sound**, in one of two ways: the quick stage (Faster Kokoro head and Vocos) in pieces, or the fine stage (Kokoro's own decoder), which takes about four times as long.

`engine/engine.c` does steps 2 and 3 in about 70 KB of WebAssembly, with 7-bit weights and 8-bit inputs. `tools/calibrate.py` evens out the inputs so that this rounding cannot be told apart from full precision in our measurements (see `NOTES.md`).

The library learns the speed of the computer while it works. When a long first sentence would take more than 0.8 seconds to begin, its first part is made alone; on a slow computer it is also cut before a joining word.

## Measurements
On a shared server with two Xeon cores at 2.3 GHz and no GPU, in Chrome. Speed is seconds of speech for each second of processor time. Quality was scored by programs over 64 lines and 16 speakers.

| | Speed | Speed without AVX (imitates an older processor) | Word errors | Naturalness (UTMOS) |
|---|---|---|---|---|
| Kokoro-82M, 8 bits, ONNX Runtime Web | 0.8 to 0.9 | 0.8 | 2.2% | 4.05 |
| Songthrush, quick stage | 8.8 | 4.4 | 1.8% | 4.01 |
| Songthrush, fine stage | 2.3 | 0.9 | 2.3% | 4.07 |

One listener compared 16 unlabeled pairs of the quick stage and 8-bit Kokoro: 12 sounded about the same, and each was preferred twice. That is a small test, so please judge with your own ears in the demo.

**Not yet known:** speed on real low-power laptops, phones and tablets, and behavior in Safari and Firefox. It has been tested only in Chrome. Reports are welcome; please open an issue with your device, browser and what the demo shows.

## Folders
| Folder | Contents |
|---|---|
| `src/` | the library |
| `site/` | the voice files, ready to host (95 MB, of which 40 MB is the optional fine stage) |
| `demo/` | a page to try it |
| `engine/` | the C source and `build.sh` (needs clang and wasm-ld) |
| `tools/` | conversion and calibration of the weights, training of the pronunciation guesser |
| `test/`, `bench/` | tests (`node test/words.test.mjs`) and speed measurements |
| `dist/` | intermediate files used by `tools/site.py` and the tests |

## Rebuilding the voice files
The finished files are already in `site/`. You need this only to change them. The public weights go into `lab/dl`: `kokoro/`, `fk/`, `vocos/` as named in `tools/model.py`. Then:
```
cc -O2 -shared -fPIC -o tools/rans.so tools/rans.c
python tools/calibrate.py LINES.json cal.npz            && CAL=cal.npz python tools/convert.py model
FINE=1 python tools/calibrate.py LINES.json calfine.npz && FINE=1 CAL=calfine.npz python tools/convert.py fine
python tools/pack.py VOICES WORDS && python tools/site.py model site fine
```

## License and credits
Apache-2.0. Songthrush depends on the work of others: Kokoro-82M by hexgrad, Faster Kokoro by AkinVox, Vocos by Charactr, and the CMU Pronouncing Dictionary. `NOTICE` says what was used and changed, and the license texts are in `licenses/`.

The code and documentation were written by Claude, an AI made by Anthropic, at the request of Ricky Teachey, who maintains the repository.

Speech made with Songthrush is synthetic. Please say so where a listener could mistake it for a real person.
