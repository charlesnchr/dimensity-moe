# Dimensity MoE

### Programming MediaTek's undocumented NPU to run a 35B model on a phone

This is an inference engine for Qwen4 35B A3B, a mixture-of-experts model, on the NPU of the Dimensity 9500 (MT6993). It runs on an unmodified OPPO Find X9 Pro, without root and without a network connection.

I found no public documentation of the chip's instruction set or of its compressed weights, and MediaTek's API can only choose experts at run time by copying them. So the engine writes the chip's machine code, weights and command lists itself.

**To try it on a phone**, install [Palmwright](https://github.com/charlesnchr/palmwright), an Android app with a coding agent. It has this engine inside and fetches the model by itself.

![A phone answers a Python question with Qwen4 35B A3B: 202 tokens in 3.0 seconds. Beside it a square fills for every token, and lines run from the newest token to the 8 of 256 experts it chooses. The median speed is 66 tokens a second.](docs/images/demo.svg)

<sub>66 is the median of five HumanEval prompts. This is an animation of the app's own screens with one answer from the phone: 0.9 s to read the question, then 202 tokens in 3.0 s, evenly spread. The engine got the question alone, without an agent's system prompt. The lower board shows one of the 40 layers, with lines for one token in 16. The choices are real, worked out on a PC with the phone's weights, and experts that are often chosen together sit side by side. The app is [Palmwright](https://github.com/charlesnchr/palmwright).</sub>

[Results](#results) · [How it works](#how-it-works) · [Try it](#try-it) · [Source files](npu/README.md) · [Lab notes](docs/notes.md)

## What stood in the way

![Five limits and what replaced them. Undocumented instruction set: a custom assembler for the matrix unit. MediaTek's API stops at INT4 weights: 2-bit weights via the hardware Huffman decoder. Runtime expert selection needs a copy: zero-copy expert switching. One fixed program per loaded network: programs hot-swapped in 0.03 ms. DeltaNet updates its state every token: prompts processed in 128-token blocks.](docs/images/breakthroughs.svg)

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img width="100%" src="docs/images/speed-light.svg" alt="Tokens a second. Python tasks 66, sums 53, open questions 33. For Python tasks 37 with 128 experts of each layer in memory, 58 with 165 to 188 and 66 with 196 to 200. MobiInfer on a Snapdragon reaches 41.9 with 128.">
</picture>

Memory decides most of this. The more of a layer's 256 experts are in memory, the less the NPU waits for flash. Speculative decoding helps most on code, which is easy to guess, and least on open questions.

| | Tokens a second | |
|---|---:|---|
| Short Python tasks, HumanEval | 66 | five prompts, median of three rounds on battery, 7 to 8 GB of the phone's 16 free at the start. 61 while it charged at 18% |
| Sums, GSM8K | 53 | the same |
| Open questions, MT-Bench | 33 | the same |
| Reading a prompt of 260 tokens | 240 to 290 | up to 372 at best, and less when Android slows the cores down |
| With 4.3 GB of memory free | 23 to 24 | writing code and prose, with 80 experts of each layer in memory |
| Chats beyond 2,048 tokens | 16 to 20 | with 80 or 96 experts of each layer in memory |

**Against a Snapdragon.** [MobiInfer](https://github.com/IPADS-SAI/Mobiinfer-Android) runs the same model on the Snapdragon 8 Elite Gen 5. On the same five HumanEval prompts and with the same 128 experts in memory, this engine writes 37 tokens a second and MobiInfer 41.9. On the Chinese version of the prompts it is 36 against 45.6. MobiInfer gives no figure for these prompts with more experts. With 192 it lists up to 76.7 in interactive use.

**Quality.** With about 2 bits a weight the model predicts text about as well as the original: a loss of 0.635 against 0.630 on 816 words, and the same first choice 81% of the time. It solved 38 of 47 HumanEval problems.

## How it works

### Experts chosen without a copy

![Expert 71 is replaced by expert 195. In the load command of the NPU nine address words change, and nothing else.](docs/images/choosing.svg)

The NPU's command list is mapped in the engine's own process. Choosing an expert means writing nine addresses per matrix into it before a run: where its eight streams of weights begin, and where the last one ends. That is twice as fast as Neuron's `GATHER`, which copies. The picture shows [a real program, before and after](results/npu/program.txt). [More](docs/notes.md#choosing-experts-at-run-time)

### Weights below 4 bits

The matrix unit has a hardware decoder for Huffman codes. [`huffman.py`](npu/huffman.py) writes its format, byte for byte as MediaTek's compiler does. The 48 most used experts of a layer take 2.13 bits a weight and the others 1.82, or 2.2 and 1.9 with all overhead. [More](docs/notes.md#weights-below-4-bits)

### One network runs the programs of others

A program compiled for another number of tokens or experts is written into the lists of a network that is already loaded. It takes 0.03 ms, and 0.47 GB of duplicates are never loaded. [More](docs/notes.md#one-loaded-network-runs-the-programs-of-others)

### Prompts in blocks of 128 tokens

DeltaNet's state changes with every token. The NPU computes what the tokens read from the old state, and the CPU's matrix unit works out what they change for each other. [More](docs/notes.md#reading-a-prompt)

### Less waiting

* While the NPU runs one layer, the CPU guesses which experts the next one will want and reads them from flash. [Measurements](results/npu/ahead.txt)
* The drafter DFlash2 proposes up to seven tokens, and one pass checks them all.

There is also [custom code for the vector unit](docs/notes.md#our-own-code-on-the-vector-unit), built with stock clang and hand-encoded vector instructions. The engine does not use it, because writing addresses turned out faster.

## Try it

### With the app

[Palmwright](https://github.com/charlesnchr/palmwright#get-it) runs the engine as a part of itself, without a computer, adb or root. It needs a phone with the MT6993 and downloads 20 GB. The app is a project of its own and also runs smaller models on other phones.

### From a computer

You need Linux on x86-64, [uv](https://docs.astral.sh/uv/), the Android NDK (r30 here), `adb`, and a phone with the MT6993. I have tested one phone, a CPH2791 with Android 17. Other chips will not work without changes.

```sh
git clone https://github.com/charlesnchr/dimensity-moe && cd dimensity-moe
uv sync                                          # also fetches MediaTek's SDK, see below
export NDK=/path/to/android-ndk-r30
bash npu/build.sh
.venv/bin/python -m unittest tests.test_npu      # on the PC, no phone needed
```

Then some small programs on the phone. Each takes seconds and removes its files afterwards. If several devices are connected, set `ADB` to a script that calls `adb -s SERIAL "$@"`.

```sh
.venv/bin/python npu/trial.py edit               # change a constant in the machine code
.venv/bin/python npu/trial.py experts            # original Qwen4 experts, 6 MB each
.venv/bin/python npu/selection.py lanes address gather   # vector code, choosing 12 of 48
```

#### The whole model

The finished files are on Hugging Face: [charlesnchr/Qwen4-35B-A3B-Dimensity-9500](https://huggingface.co/charlesnchr/Qwen4-35B-A3B-Dimensity-9500). They take 27 GB on the PC and 20 GB on the phone. The difference is empty space, which `send` leaves out.

```sh
.venv/bin/hf download charlesnchr/Qwen4-35B-A3B-Dimensity-9500 --local-dir build/npu/model
.venv/bin/python npu/converse.py send            # if it breaks off, run it again
.venv/bin/python npu/converse.py ask 256 200 "Why is the sky blue?"
.venv/bin/python npu/converse.py clean           # removes everything from the phone
```

In `ask`, 256 is the most experts of a layer to keep in memory and 200 the length of the reply in tokens.

`npu/app.py start` runs the same engine as a server for other programs on the phone. [Palmwright's notes](https://github.com/charlesnchr/palmwright/blob/main/docs/engine.md#the-engines-protocol) describe its protocol.

#### From the original weights

This is how the finished files were made, not a one-command install. I ran the scripts over several days and have not run them again from an empty folder. Expect some hours, about 65 GB for the original weights and as much again for what is made from them.

1. Fetch the weights: `npu/model.py fetch` for Qwen4, [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for the drafter, and `qwen4_ple.tarkh` from [RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) for the table of n-grams, into `build/npu/model/tarkh`.
2. Bring your own calibration texts, as token numbers, in `build/npu/model/texts.json` and `build/npu/model/calib/texts.json`. Mine are not included. `npu/capture.py` records which experts chats pick.
3. Follow the commands under [The whole model](docs/notes.md#the-whole-model) and [Writing a reply](docs/notes.md#writing-a-reply), then `npu/grams.py`.

## Before you run it

* It relies on behaviour that nobody promises. A system update can break it.
* Nothing checks the addresses that these programs write. A wrong one makes the run fail, usually with error 5 after a second or more, and the next run works again.
* The engine takes most of the phone's memory. It gives experts back when other apps need room, but Android may still close some.
* A minute of writing warms the phone from 38 to 41 degrees, and then everything slows down.

## How this was found

By compiling small models with the public SDK and comparing the files, changing bits and running the result, and reading headers, symbol names and log messages. Claude Opus 5.6 worked out most of the hard parts, with me steering. [The notes](docs/notes.md) have the formats, the measurements and the mistakes.

## MediaTek's software and licence

This is an independent research project. MediaTek has not endorsed it and is not connected with it.

* None of MediaTek's libraries, headers or tools are in this repository. `uv sync` downloads their SDK from its public package, under MediaTek's own licence. Read it before you use the SDK. The MIT licence here covers only the code in this repository.
* It is for MediaTek chips only. The programs run on a phone with a Dimensity 9500, through the MediaTek libraries already on it.
* The phone stays as it is. It needs no root and no unlocked bootloader, and nothing changes the system's files.
* Compiled networks come from MediaTek's compiler, so its licence may apply to them. That includes the ones on Hugging Face, which hold the model's weights and the commands for this chip, and none of MediaTek's libraries.
* Do not share vector programs that you build. They contain MediaTek's start-up code.

If you work for MediaTek and something here concerns you, please open an issue or write to me. I will answer quickly.

## Related work

* [MDLA Codegen](https://github.com/ran-yue/mdla-codegen) generates and links command streams for some FP16 projections on the Dimensity 9300+ (MT6989).
* [npu-ops](https://github.com/dr3334/npu-ops) runs a compiled command stream on the MT6897 through the driver, without MediaTek's runtime.
* [mediatek-npu-dimensity9500](https://github.com/frogg435/mediatek-npu-dimensity9500) (in Chinese) shows how to compile networks for this chip with the public tools and run them without root.

None of their code is used here.

## Credits

* [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team, and the drafter DFlash2 by RadixArk, both under Apache 2.0
* [Tarkh](https://github.com/RubenTorney/tarkh) by Ruben Torney. Its source taught me how the parts of the model fit together, it was the first check of the results, and its 2-bit table of n-grams is what the phone reads
* [MobiInfer](https://github.com/IPADS-SAI/Mobiinfer-Android), the Snapdragon project whose results set the target

## Licence

MIT, see [LICENSE](LICENSE). One file differs: `npu/capture.py` changes Tarkh's source and is under [AGPL 3.0](LICENSES/AGPL-3.0.txt).

This project is not affiliated with MediaTek, OPPO or Qwen.
