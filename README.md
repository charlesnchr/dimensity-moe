# Running a 35B MoE model on an undocumented MediaTek NPU

Qwen4 35B A3B runs on the NPU of an OPPO Find X9 Pro (Dimensity 9500, MT6993), without root and without a network connection. I found no public documentation of the chip's instruction set or of its compressed weights, and MediaTek's API can only choose experts at run time by copying them. So the programs here write the chip's machine code, weights and command lists directly.

![Five blockers and what replaced them. Undocumented instruction set: a custom assembler for the matrix unit. MediaTek's API stops at INT4 weights: 2-bit weights via the hardware Huffman decoder. Runtime expert selection needs a copy: zero-copy expert switching. One fixed program per loaded network: programs hot-swapped in 0.03 ms. DeltaNet updates its state every token: prompts processed in 128-token blocks. 66 tokens/s on HumanEval prompts, on a stock phone without root.](docs/breakthroughs.png)

## Speed

| | Tokens a second | |
|---|---:|---|
| Short Python tasks, HumanEval | 66 | five prompts, median of three rounds, with 196 to 200 of the 256 experts of each layer in memory |
| Sums, GSM8K | 53 | the same |
| Open questions, MT-Bench | 33 | the same |
| Reading a prompt of 260 tokens | 240 to 290 | six times in a row. In a second run, with Android holding the cores back, 65 to 256. The best so far was 372 |
| With 4.3 GB of memory free | 23 to 24 | writing code and prose, with 80 of the 256 experts of each layer in memory |
| Chats beyond 2,048 tokens | 16 to 20 | with 80 or 96 experts of each layer in memory |

Memory decides most of this. The first three rows had 7 to 8 GB of the phone's 16 free at the start. Speculative decoding helps most on code, which is easy to guess, and least on open questions.

### Against a Snapdragon

[MobiInfer](https://github.com/IPADS-SAI/Mobiinfer-Android) runs the same model on the Snapdragon 8 Elite Gen 5. These are the same five HumanEval prompts from its benchmark, in tokens a second:

| Experts of each layer in memory | This engine, Dimensity 9500 | MobiInfer, 8 Elite Gen 5 |
|---:|---:|---:|
| 128 | 37 | 41.9 |
| 165 to 188 | 58 | |
| 196 to 200 | 66 | |

With the same number of experts in memory this engine is about 11% slower on these prompts, and 20% slower on their Chinese version (36 against 45.6). MobiInfer gives no figure for them with more experts. With 192 it lists 58.3 for Chinese coding and up to 76.7 in interactive use, for texts that it does not name. Its figures are single published runs on another phone, and its weights have another format, so the same number of experts need not be the same amount of memory.

### Quality

With about 2 bits a weight the model predicts text about as well as the original: a loss of 0.627 against 0.630 on 816 words, and the same first choice 82% of the time. Those two were measured with an earlier set of weights, whose rarest experts had 1.5 bits and not 1.82, and not again since. The present weights solved 38 of 47 HumanEval problems.

## How it works

* **Weights below 4 bits.** The matrix unit has a hardware decoder for Huffman codes. [`huffman.py`](npu/huffman.py) writes its format, byte for byte as MediaTek's compiler does. The 48 most used experts of a layer take 2.13 bits a weight and the others 1.82, or 2.2 and 1.9 with all overhead. [More](docs/notes.md#weights-below-4-bits)
* **Experts chosen without a copy.** The chip's command list is mapped in our own process. Choosing an expert means writing nine addresses per matrix into it before a run. That is twice as fast as Neuron's `GATHER`. [A real program, before and after](results/npu/program.txt). [More](docs/notes.md#choosing-experts-at-run-time)
* **One network runs the programs of others.** A program compiled for another number of tokens or experts is written into the lists of a network that is already loaded. It takes 0.03 ms, and 0.47 GB of duplicates are never loaded. [More](docs/notes.md#one-loaded-network-runs-the-programs-of-others)
* **Experts read ahead.** While the NPU runs one layer, the CPU guesses which experts the next one will want and reads them from flash. [Measurements](results/npu/ahead.txt)
* **Prompts in lots of 128 tokens.** DeltaNet's state changes with every token. The NPU computes what the tokens read from the old state, and the CPU's matrix unit works out what they change for each other. [More](docs/notes.md#reading-a-prompt)
* **Guesses checked together.** The drafter DFlash2 proposes up to seven tokens, and one pass checks them all.
* **Our own code on the vector unit.** Stock clang plus hand-encoded vector instructions. It works, but the engine does not use it, because writing addresses turned out faster. [More](docs/notes.md#our-own-code-on-the-vector-unit)

## Try it

You need Linux on x86-64, [uv](https://docs.astral.sh/uv/), the Android NDK (r30 here), `adb`, and a phone with the MT6993. I have tested one phone, a CPH2791 with Android 17. Other chips will not work without changes.

```sh
uv sync                                          # also fetches MediaTek's compiler, under MediaTek's own licence
export NDK=/path/to/android-ndk-r30
bash npu/build.sh
.venv/bin/python -m unittest tests.test_npu      # on the PC, no phone needed
```

Then some small programs on the phone. Each takes seconds and removes its files afterwards. If several devices are connected, set `ADB` to a script that calls `adb -s SERIAL "$@"`.

```sh
.venv/bin/python npu/trial.py edit               # change a constant in the machine code and predict the result
.venv/bin/python npu/trial.py experts            # original Qwen4 experts on the matrix unit, 6 MB each from Hugging Face
.venv/bin/python npu/selection.py lanes address gather    # our vector code, then two ways to choose 12 of 48 experts
```

### The whole model

This part is not a one-command install. The scripts are the ones I used, over several days, and I have not run them again from an empty folder. Expect some hours, about 65 GB for the original weights and as much again for what is made from them, and about 21 GB on the phone.

1. Fetch the weights: `npu/model.py fetch` for Qwen4, [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for the drafter, and `qwen4_ple.tarkh` from [RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) for the table of n-grams, into `build/npu/model/tarkh`.
2. Bring your own calibration texts, as token numbers, in `build/npu/model/texts.json` and `build/npu/model/calib/texts.json`. Mine are not included. `npu/capture.py` records which experts chats pick.
3. Follow the commands under [The whole model](docs/notes.md#the-whole-model) and [Writing a reply](docs/notes.md#writing-a-reply), then `npu/grams.py`.
4. `npu/converse.py send`, and then `npu/converse.py ask 256 200 "Why is the sky blue?"`.

`npu/app.py` starts the same engine as a server for other programs on the phone.

## Before you run it

* It relies on behaviour that nobody promises. A system update can break it.
* Nothing checks the addresses that these programs write. A wrong one makes the run fail, usually with error 5 after a second or more, and the next run works again.
* The engine takes most of the phone's memory. It gives experts back when other apps need room, but Android may still close some.
* A minute of writing warms the phone from 38 to 41 degrees, and then everything slows down.

## How this was found

By compiling small models with the public SDK and comparing the files, changing bits and running the result, and reading headers, symbol names and log messages. Claude Opus 5.6 did most of the hard unlocks, with me steering. Nothing in this repository was found by decompiling or disassembling MediaTek's software, and none of that software is included. [The notes](docs/notes.md) have the formats, the measurements and the mistakes.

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
