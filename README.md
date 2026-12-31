# MediaTek NPU Engine

### Reverse engineering an undocumented NPU to run a 35B model on a phone

An unmodified OPPO Find X9 Pro ran Qwen4 35B A3B offline at **66 tokens/s on short Python tasks** and **33 tokens/s on open questions**. The phone had 16 GB of RAM, of which 7 to 8 GB was free.

This independent project targets the MediaTek Dimensity 9500. It includes an [assembler for the matrix unit](npu/mdla.py), a [weight encoder](npu/huffman.py) and an inference engine for Qwen4 35B A3B.

[Try it in Palmwright](https://github.com/charlesnchr/palmwright#get-it) · [Check your phone](#which-phones-can-run-it) · [What stood in the way](#what-stood-in-the-way) · [Results](#results) · [Lab notes](docs/notes.md)

![A phone answers a Python question with Qwen4 35B A3B: 202 tokens in 3.0 seconds. Beside it a square fills for every token, and lines run from the newest token to the 8 of 256 experts it chooses. The five coding prompts averaged 66 tokens a second.](docs/images/demo.svg)

<sub>This animation shows one answer in Palmwright. The phone took 0.9 s to read the question alone, without the agent's system prompt, then wrote 202 tokens in 3.0 s. The animation spaces them evenly. The board shows one layer's expert choices for every sixteenth token, replayed on a PC with the phone's weights.</sub>

## What stood in the way

At four bits per weight, 35 billion weights alone would take about 17.5 GB. Qwen4 is a mixture of experts, so it needs only a fraction of those weights at a time. For each token, each of its 40 layers picks eight small networks called experts from a pool of 256. The catch is that you only learn which eight you need as the layer runs.

MediaTek's Neuron API could gather the chosen weights into a new buffer. In a [test with 12 experts](results/npu/vector_code.txt), that meant copying 18 MiB even when all the weights were already in memory. Could the NPU read them where they already were?

![Five limits and what replaced them. Undocumented instruction set: a custom assembler for the matrix unit. MediaTek's API stops at INT4 weights: 2-bit weights via the hardware Huffman decoder. Runtime expert selection needs a copy: zero-copy expert switching. One fixed program per loaded network: programs hot-swapped in 0.03 ms. DeltaNet updates its state every token: prompts processed in 128-token blocks.](docs/images/breakthroughs.svg)

I couldn't find a public instruction manual for the matrix unit. I compiled tiny networks, changed one thing at a time and compared the bytes. In [one experiment](results/npu/trials.txt) I changed a constant in the compiled program from `0.5` to `-1`. The phone returned the predicted answer, `4.695`. That gave me a way to test what each field meant.

The breakthrough came when I found the NPU's command list in the app's own memory. The app could change it between runs. In [two consecutive passes](results/npu/program.txt), expert 195 took the place of expert 71. For one matrix, **only nine of 145 words changed**. Those nine addresses let the NPU read a million different weights in place.

The second discovery was a [Huffman decoder inside the matrix unit](results/npu/compact.txt). Once we knew its format, we could store expert weights in about two bits each and let the chip unpack them as it worked. Every extra expert that fits in RAM saves a trip to flash when the model picks it.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img width="100%" src="docs/images/speed-light.svg" alt="Tokens a second. Python tasks 66, sums 53, open questions 33. For Python tasks 37 with 128 experts of each layer in memory, 58 with 165 to 188 and 66 with 196 to 200. MobiInfer on a Snapdragon reaches 41.9 with 128.">
</picture>

For each of the first three benchmarks I ran five prompts three times on battery. I took the median speed for each prompt, then averaged the five medians. The [recorded runs](results/npu/decode.txt) show how much faster code is to generate. The draft model guesses more of it correctly, so each pass produces more tokens.

| Workload | Tokens/s | Conditions |
|---|---:|---|
| Short Python tasks, HumanEval | 66 | 7 to 8 GB free at the start. A [fresh build with the downloaded model](docs/notes.md#writing-a-reply) gave 61 while charging |
| Sums, GSM8K | 53 | 7 to 8 GB free on battery |
| Open questions, MT-Bench | 33 | 7 to 8 GB free on battery |
| Reading a prompt of 260 tokens | 240 to 290 | up to 372 at best, and less when Android slows the cores down |
| With 4.3 GB of memory free | 23 to 24 | writing code and prose, with 80 experts of each layer in memory |
| Chats beyond 2,048 tokens | 16 to 20 | with 80 or 96 experts of each layer in memory |

**Against a Snapdragon.** [MobiInfer](https://github.com/IPADS-SAI/Mobiinfer-Android) runs the same model on the Snapdragon 8 Elite Gen 5. On the same five HumanEval prompts and with the same 128 experts in memory, this engine writes 37 tokens a second and MobiInfer 41.9. On the Chinese version of the prompts it is 36 against 45.6. MobiInfer gives no figure for these prompts with more experts. With 192 it lists up to 76.7 in interactive use.

On a sample of 816 words, the compressed model had a loss of 0.635 against 0.630 for the original. Both picked the same next word 81% of the time. With greedy decoding it [solved 38 of 47 HumanEval problems](results/npu/drawing.txt).

## How it works

[Guide to the source files](npu/README.md) · [Build and run the engine](#try-it)

### Experts chosen without a copy

![Expert 71 is replaced by expert 195. In the load command of the NPU nine address words change, and nothing else.](docs/images/choosing.svg)

Each matrix has eight streams of weights. The first eight addresses mark their starts and the ninth marks the end of the last stream. In the [test with 12 experts](docs/notes.md#choosing-experts-at-run-time), selecting and running the experts took 0.71 to 0.86 ms this way and 1.45 to 1.65 ms with Neuron's `GATHER`. Both gave the same outputs.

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

## Which phones can run it?

I tested the engine on an **OPPO [Find X9 Pro](https://www.oppo.com/en/smartphones/series-find-x/find-x9-pro/specs/)** (CPH2791, 16 GB, Android 17). The following phones also have a MediaTek Dimensity 9500. **All are untested.** The links confirm the chip. Drivers and available RAM can differ.

| Manufacturer | Other phones with the Dimensity 9500 |
|---|---|
| OPPO | [Find X9](https://www.oppo.com/en/smartphones/series-find-x/find-x9/specs/), [Find X9s Pro](https://www.oppo.com/cn/smartphones/series-find-x/find-x9s-pro/specs/) |
| vivo | [X300](https://www.vivo.com/in/products/param/x300), [X300 Pro](https://www.vivo.com/in/products/param/x300-pro), [X300s](https://www.vivo.com.cn/vivo/param/x300s) |
| OnePlus | [Ace 6 Ultra](https://www.oneplus.com/cn/ace-6-ultra/specs) |
| HONOR | [Magic8 Pro Air](https://www.honor.com/cn/phones/honor-magic8-pro-air/spec/) |

Check your exact variant. For example, the [Find X9s](https://www.oppo.com/en/smartphones/series-find-x/find-x9s/specs/) uses the 9500s, a different chip. If you have ADB, run `adb shell getprop ro.soc.model`. Palmwright checks that the part before the first hyphen is `MT6993`.

If you try another device, please [report what happened](https://github.com/charlesnchr/palmwright/issues/new?template=phone.yml), including failures.

## Try it

### With the app

[Palmwright](https://github.com/charlesnchr/palmwright#get-it) runs the engine as a part of itself, without a computer, adb or root. It needs a phone with the MT6993 and downloads 20 GB. On other chips it can [run smaller models](https://github.com/charlesnchr/palmwright#models).

### From a computer

You need Linux on x86-64, [uv](https://docs.astral.sh/uv/), the Android NDK (r30 here), `adb`, and a phone with the MT6993.

```sh
git clone https://github.com/charlesnchr/mediatek-npu-engine && cd mediatek-npu-engine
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

The [assembler matched the compiler](results/npu/program.txt) on 1,200 random dense layers apart from addresses the driver fills in. Even that left room for mistakes. The first complete model wrote fluent English while an internal result differed by up to 42% from the reference. [Replaying real text one layer at a time](docs/notes.md#the-whole-model) exposed four errors the random inputs had missed.

I also used headers, symbol names and log messages from the public SDK. Claude Opus 5.6 worked out most of the hard parts, with me steering. [The notes](docs/notes.md) have the formats, the measurements and the mistakes.

## MediaTek's software and licence

This is an independent research project. MediaTek has not endorsed it and is not connected with it.

* None of MediaTek's libraries, headers or tools are in this repository. `uv sync` downloads their SDK from its public package, under MediaTek's own licence. Read the bundled `LICENSE AGREEMENT.pdf` before using the SDK. Section 1.1 permits benchmarking. Section 2.1 restricts reverse engineering of the SDK and disclosure of the findings it covers. The MIT licence here covers only the code in this repository.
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
