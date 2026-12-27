# Notes: programming the Dimensity 9500 NPU directly

This is the lab notebook behind the [README](../README.md): formats, methods, measurements, and the mistakes on the way. Dates are in December 2026.

These tools build, edit and run machine code for the MDLA 6.1 matrix unit in the MT6993. They use MediaTek's public Neuron API on an unmodified phone. The driver accepts edited programs through `NeuronModel_restoreFromCompiledNetwork` without a signature check.

The findings come from compiling small models with the host SDK, comparing its output files, running edited copies, and reading headers, symbol names, plain text and log messages. The vector instructions come from giving a MediaTek library on the phone words that we made up, which it prints as text. Nothing in this repository was found by decompiling or disassembling MediaTek's software.

## Run

```sh
export NDK=PATH_TO_ANDROID_NDK
bash npu/build.sh
.venv/bin/python -m unittest tests.test_npu
.venv/bin/python npu/trial.py edit      # change a constant in machine code
.venv/bin/python npu/trial.py experts   # original Qwen4 experts in INT4
.venv/bin/python npu/trial.py scaling   # 6, 12 and 24 experts per call
.venv/bin/python npu/selection.py lanes address graft gather   # our vector code, then three ways to choose
.venv/bin/python npu/chain.py 0 40        # 40 layers: the CPU choosing, then the NPU choosing in one submission
.venv/bin/python npu/layer.py fetch       # original weights of layer 20, 1.7 GB
.venv/bin/python npu/capture.py build --core TARKH_SOURCE      # the engine with a recorder, about 5 minutes
.venv/bin/python npu/capture.py states --weights WEIGHTS       # real layer inputs
.venv/bin/python npu/layer_trial.py constants
.venv/bin/python npu/layer_trial.py run step:6,1 step:12,3 whole:1,1
.venv/bin/python npu/layer_trial.py clean
bash npu/host/build.sh                    # layer.cpp for this machine, to compile networks
.venv/bin/python npu/compact.py constants # the same layer below 4 bits
.venv/bin/python npu/compact.py quality 5 20 33
.venv/bin/python npu/compact.py run step:12,3
.venv/bin/python npu/compact.py choose experts:12,3 step:12,3
.venv/bin/python npu/capture.py routes --weights WEIGHTS --chats train danish visit --tag a
.venv/bin/python npu/misses.py --json results/npu/misses.json build/npu/routes/routes-a.bin
.venv/bin/python npu/budget.py results/npu/misses.json
.venv/bin/python npu/full.py memory 40 152 20 700   # all layers at once, after compact.py choose step:12,3
.venv/bin/python npu/attention.py run turn:12,3,1021 # after its fetch and constants
```

A trial waits until no model server is running on the phone. Outputs are in [results/npu](../results/npu).

## Weights below 4 bits

The matrix unit has a hardware decoder for Huffman-coded weights. `huffman.py` writes its format, byte for byte as the compiler does, and `compact.py` runs a real layer with it. Numbers are in [compact.txt](../results/npu/compact.txt).

| One layer, new experts in every run | 1 token | 2 tokens | 3 tokens | 4 tokens |
|---|---:|---:|---:|---:|
| INT4, one matrix core | 1.7 ms | 2.1 ms | 2.5 ms | 2.8 ms |
| below 4 bits, four cores | 1.2 ms | 1.5 ms | 1.7 ms | 1.9 ms |

Experts take 2.22 bits a weight with all overhead, or 0.83 MiB each, and the other large matrices about 3. On three real layers the error is close to that of the 2-bit weights that the CPU engine uses, and in two of them below that of plain INT4. The hardware's own error stays at 0.0004.

* The compiler option is `--mdla3-wt-pruned`. Its name points at an older chip, and `--mdla5-wt-pruned`, which sounds right, does nothing here. It compresses constant weights of any network.
* A weight costs its code length plus 3 to 4%. Any 2-bit code comes to 2.08 bits, random ternary weights to 1.73. INT4 and INT8 cost the same, because only the values that occur matter.
* The code table is in the `LOAD` command, so a network can read weights that it was not compiled with. Give all experts of a layer one table. Then choosing an expert means writing 9 addresses per matrix: 8 streams and the end.
* `--num-mdla 4 --l1-size-kb 7168 --opt 3` spreads a layer over four matrix cores. Without it a program uses one. It helps little with uncompressed weights, because memory is then the limit.
* Keep experts to values from -5 to 5 in INT4. They have no large outliers.
* Use INT8 with escape codes for the other matrices. Some DeltaNet weights are 56 times their row's rms. Any INT4 grid clips them, and in layer 33 that alone put an error of 0.26 on the layer's change. Escapes cost INT8 nothing in size.
* Quality is measured on three layers and eight tokens each, not on whole answers.
* `--opt-aggressive --mdla-ewe-exp` compiles, but the network then fails with error 11.

### The format

A matrix is split over 8 streams. Stream s holds rows 2s and 2s+1 of every 16. A stream has 16 lanes, one for each column modulo 16. Each lane is a run of canonical Huffman codes, highest bit first, with its first 8 codes repeated at the end. Lanes are cut into 124-bit pieces, stored in 16 bytes behind the lane's number. A lane's next piece comes at the weight where the lane runs dry, and ties go to the lower lane.

The `LOAD` command grows from 43 to 65 words:

| Word | Content |
|---|---|
| 25 | `0xc5` for INT4, `0xd5` for INT8. Bits 16 to 18 and 19 upwards switch on the escape code and give its place in the table |
| 34 to 42 | addresses of the 8 streams and of the end, divided by 32 |
| 43, 44 | code lengths minus one, 4 bits each, shortest first |
| 45 to 48 | the values, one byte each |
| 56 | address of the input, divided by 32 |

INT8 differs in four ways. Its tiles have 32 columns where those of INT4 have 64, so the 16s of two rows come in another order. A lane repeats only its first 4 codes. One code can announce that a weight follows in 8 bits, lowest bit first. The place of that code in the list of values holds a value that has no code of its own. `huffman.pack` gives the compiler's bytes for both types, so new weights need no compiler.

The compiler never uses codes above 8 bits. Longer ones are untested.

## Choosing experts at run time

`npu/selection.py` picks 12 of 48 INT4 experts (1.5 MiB each) by run-time index and runs them on the matrix unit. All ways give correct results. Times are medians for selecting and running, from [vector_code.txt](../results/npu/vector_code.txt).

| Method | Who chooses | Copies | Time |
|---|---|---:|---:|
| `address` | CPU | nothing | 0.71 to 0.86 ms |
| `gather` | Neuron's GATHER on the vector unit | 18 MiB | 1.45 to 1.65 ms |
| `graft` | our code on the vector unit, started by Neuron | 18 MiB | 1.49 to 1.68 ms |
| `steer` | our code on the vector unit, started by OpenCL | nothing | 2.99 to 4.33 ms |
| `kernel` | our code on the vector unit, started by OpenCL | 18 MiB | 4.45 to 8.08 ms |
| `batch` | CPU, through a recorded OpenCL command list | 18 MiB | 5.64 ms |

Use `address`. The driver keeps the matrix unit's command list mapped read-write in our own process, as `dmabuf:APUCB0:...:APUSYS`. Word 25 of each `LOAD` is the weight's device address divided by 32. Bind the whole bank once at known offsets, find the words that match, and write new addresses before each run.

* The hardware runs the driver's own copy of the list. The driver takes a new copy when a setting changes, so alternate the boost hint between 99 and 100. Setting the same value again does nothing.
* That reload costs about 0.19 ms per run and grows little with the list, from 1 expert to 24. A launch costs about 0.15 ms and each expert about 0.035 ms. New experts add only 0.01 to 0.02 ms, so put more work in each run instead of making the choice itself faster.
* Rebinding any buffer restores the old addresses.
* Only write addresses inside the bound bank. Nothing checks them.
* The first binding maps the whole bank 36 times. That took 0.25 to 0.5 s for 72 MiB. Larger banks and several layers are untested.
* This relies on undocumented driver behaviour, so test it again after a system update.

## Many layers in one submission

`npu/chain.py` runs 40 expert layers with a single `compute()`. In each layer the matrix unit scores 48 experts, the vector unit picks six and copies them, and the matrix unit runs them and feeds the next layer. The CPU does nothing in between. Numbers are in [chain.txt](../results/npu/chain.txt).

| 40 layers, one token wide | Time | CPU waits |
|---|---:|---:|
| NPU chooses, one submission | 25.3 and 25.4 ms | 1 |
| CPU chooses, one submission a layer | 24.4 and 30.0 ms | 160 |

Every choice matched exact arithmetic or was a near tie, and the results were within 0.2%. The two take about the same time. The single submission is steadier and leaves the CPU free, and a further step on either unit joins it without a new launch. Going from one unit to the other and back costs about 0.04 ms. A launch from the CPU costs about 0.15 ms, plus 0.19 ms if addresses changed.

* Neuron puts a graph's matrix operations and vector operations in one submission by itself.
* `GATHER` refuses INT4. It copies packed INT4 as bytes into a buffer that is also bound as the INT4 weights. The compiler cannot see that link, so a slice of the copy, scaled to almost nothing, is added to the experts' input. Without a dependency like that, nothing makes the experts wait for the copy.
* All layers can share one 9 MiB buffer for the copies, because each layer waits for the one before.
* INT4 weights need `rebind.py` here too. The repair also nearly halves the experts' time.
* Keep a matrix operation between `TOPK_V2` and any other vector operation, or the compiler aborts.
* The copy is the largest part of a layer, about 0.4 of 0.63 ms. The NPU cannot use the `address` method in the middle of a submission, because the hardware runs the driver's own copy of the command list.
* Compiling 40 layers takes 48 s on the phone. Store the network and restore it.

This test has random weights, experts only, one token and one bank for all layers. The next section covers a complete real layer.

## A complete real layer

`npu/layer_trial.py` runs layer 20 with its original weights in INT4: hyper-connections, DeltaNet, router, chosen experts and shared expert. The inputs were recorded from a real reply. For 1 to 4 tokens the result is within 0.0004 of exact arithmetic. Numbers are in [layer.txt](../results/npu/layer.txt).

| One layer in one submission | 1 token, 6 experts | 2 tokens, 10 | 3 tokens, 12 | 4 tokens, 15 |
|---|---:|---:|---:|---:|
| CPU picks the experts | 1.5 ms | 1.9 ms | 2.3 ms | 2.6 ms |

These times are for INT4 on one core. Eight such layers also run in one submission with the NPU picking its own experts, at 1.86 ms a layer for one token. All picks were right. One long submission is not faster than one per layer, so launches are not what limits the speed.

* Everything except the choice runs on the matrix unit. The host compiler builds those networks in seconds.
* Fold constants into weights, and prefer one matrix product to several small steps.
* Read DeltaNet's state once for all tokens and let the CPU update it from the returned updates, keys and rates. The CPU needs about 5 ms a pass for 30 layers, can do it in full precision while the NPU works, and can leave out rejected drafts.
* Decays just below 1 do not survive in FP16. Compute what is lost, not what is kept.
* Give outputs a leading dimension of 1. Otherwise the API reports a size that is that many times too large.

### Experts that are not loaded

`npu/capture.py` records which experts real chats pick, with drafting on, and `npu/misses.py` replays them for a given number of loaded experts. Results are in [misses.txt](../results/npu/misses.txt).

| Loaded per layer | Memory, INT4 unless noted | Missing per pass | Layers with a miss | Reading them from flash |
|---:|---:|---:|---:|---:|
| 48 | 2.8 GiB | 85 | 27 of 40 | 61 ms |
| 80, about what fits | 4.7 GiB | 41 | 18 | 29 ms |
| 96 | 5.6 GiB | 29 | 15 | 21 ms |
| 152, about what fits below 4 bits | 5.0 GiB in that format | 10 | 7 | 4 ms |
| 192 | 11.3 GiB | 4 | 3 | 3 ms |

No replacement rule fixes this. With 80 loaded, one that knew the future would still miss 21 per pass. A pass without a single miss is rare, so the NPU cannot simply run all 40 layers alone. These counts use six experts per token, as this project's CPU engine does. Qwen's own setting is eight, which misses 65 with 80 loaded.

### Many layers in memory

`npu/full.py` loads many layers, each with its own bank, and runs them in turn. Results are in [full.txt](../results/npu/full.txt).

* All 40 layers with 152 experts each, 6,080 in all, are in the unit's reach at once. A pass over them with new experts in every layer took 74 ms, and all 80 checked results were right.
* Running 40 layers in turn is about 3% slower a layer than running one again and again.
* This needs about 5.5 GiB. The first try found 4.6 GiB available and stopped at layer 37. Android had freed more by the second.
* Neuron keeps a copy of each network on the heap. `release` in `session.h` puts a file with the same bytes in its place, so that Android can drop it. That saves 29 MiB a layer.

### Attention layers

`npu/attention.py` runs layer 19, one of the ten attention layers, with its original weights at about 3 bits. The results match exact arithmetic to 0.0025. A layer with 12 fixed experts takes 1.14 ms for 3 tokens with a cache of 1,024, against 1.51 ms for a DeltaNet layer. With a cache of 2,048 it takes 1.22 ms. New experts in every run and texts beyond 2,048 tokens are untested here.

The cache of keys and values stays in place, and only the scores of old and new tokens are joined. Keys are stored at unit length.

Make the number of old and new positions together a multiple of 8. With 1,024 + 3 the network compiled and ran, but its results were wrong by 0.22 and nothing reported an error.

Give every large matrix a bias. Most of the input of attention's last matrix is the same for every token, so its rounding error is mostly a constant. Taking that out cut the error of the attention block from 0.49 to 0.30, with a mean input from another text. DeltaNet layers do not use this yet.

### The whole model

`whole.py` runs all 40 layers on the PC, one layer at a time over whole texts. It is the reference for everything below. On the text of the Snapdragon project's own benchmark the phone wrote 53 tokens a second in one run and 38 in another, because each version writes another reply and some are easier to guess. Compare versions on recorded replies, which `chat.cpp` can follow. Numbers are in [decode.txt](../results/npu/decode.txt), in [speed.txt](../results/npu/speed.txt) for the version before, and in [whole.txt](../results/npu/whole.txt) for the first weights and the first version.

* With our weights the model predicts text about as well as with the original ones: a loss of 0.629 against 0.665 on four texts that were not used for calibration. Both prefer the same next word 82% of the time.
* Layer 1 has a part that the other layers lack. It looks up the last two and three tokens in a table of 160 million rows and adds the result to the residual. The original table is 41 GB. We read the engine's 2-bit version, 5.1 GiB, from flash.
* A pass has 41 steps. Step 0 is the front of layer 0. Step N runs the experts of layer N - 1 and the front of layer N. Step 40 runs the last experts, the final mix and the scores of all words. Each reads the buffers that the one before wrote.
* A pass takes the last word and up to seven guesses. A guess counts only if the result before it agrees. The guesses come from a small network of its own, DFlash2, which reads the mixed streams at the start of layers 20, 24, 28, 32 and 36. `draft.py` has its reference and converts it. The next section says how passes are made up.
* On the phone, 557 of 600 words in six replies, and 306 of 330 in a long one, were the first choice of exact arithmetic with the same weights. Exact arithmetic with noise of 0.35% in every layer, about what the NPU has, agreed on 88 to 90% of the long one's words in an earlier run. The model is this sensitive to rounding. For the same reason a reply with guesses and one without part ways after a while.
* `chat.cpp` is the program on the phone. It holds most of the 256 experts of each layer and reads the others from flash when they are wanted.
* Prompts have networks of their own, described in the next section. Texts beyond 1,016 tokens use other networks for the attention layers, see the next point.
* **Long texts.** Beyond 2,048 tokens Qwen4 looks at 512 groups of four earlier tokens that it chooses for each new one. Until 25 December the phone looked at all of them, up to 3,576. Now it chooses as the model does, for texts of up to 32,768 tokens. An attention layer has two networks for this: `asks` runs the experts of the layer before and mixes the streams, then the CPU chooses (`sights.h`), and `looks` does the rest with a mask for each token. The keys and values of the whole text lie in blocks of 2,048 tokens. `looks` sees 3,576 or 5,624 places, to which the CPU copies the groups that a pass wants. Prompts read the blocks one after another, and the CPU puts the results together. Checked so far: `sights.h` against `whole.py`, each `looks` network alone against exact arithmetic (0.0007), and the prompt path on 1,889 tokens. On the phone, chats now go on past 2,048 and 4,096 tokens and read well, at 265 to 350 tokens/s for the prompt and 16 to 20 tokens/s for the reply with 80 or 96 places a layer. They have not been compared with exact arithmetic beyond 1,889 tokens, Four facts hidden in real documents of 8,000, 12,000, 15,900, 24,000 and 32,400 tokens were all found. Reading slows down with length: 24,000 tokens take 157 s and 32,400 take 281 s.
* **A server for an app.** `chat GRAMS PLACES FLOOR serve PORT` stays and answers programs on the same phone, one line each way over TCP (`serve.h`). It continues a chat where it stopped. DeltaNet's states cannot go back, so copies of them, 31 MB each, are kept behind the instructions that all chats share and behind the last two questions. `host/serve.cpp` checks this logic on the PC with a machine that only pretends: 1,600 questions in chats that branch, get cut and take turns gave the same words as reading from the start. `app.py` starts it, and starts it again when it ends. Several programs may be connected, and take turns. An agent wrote a to-do program with seven tests through it, ran them and reported, in 59 s. 

Four faults showed only when an agent used the engine on 25 December. The benchmarks had none of them, because they give the program all of the phone's memory and stop after 20 to 110 s.

* **A program that hung the chip afterwards.** `looks.6.0.more` ran in the lists of `looks.4.0.more` and gave the right result, and then the next network, whichever it was, ended with error 5 after a second. It runs when six tokens at once want more than 3,576 places, which is rare in prose and common when code repeats. `probe` does not find this, because it looks at each program alone. All `looks` networks with 5,624 places now run by themselves.
* **Less memory made texts worse.** An expert that did not stay in memory always got the smallest form. With 80 places a layer that was all but 40 of them, and "crust" became "cr". Now the form depends on the expert's rank alone, and less memory only costs speed: 21 tokens/s with 80 places against 25 with 176 on the same 1,100 words.
* **The engine comes and goes.** With all of the phone's memory it is two to three times as fast, and Android closes other apps. So `KEEP=1` starts only a keeper (`keeper.h`), which holds the app's connections, starts the engine when somebody asks, and says how long it takes: 50 to 55 s. After `IDLE` seconds without a question the engine writes its states, caches and the drafter's memory to `chat.state` and leaves. That is 240 MB for 3,500 tokens, comes back in 0.4 s, and the chat goes on with the same words.
* **Copies as guesses.** The drafter sees the last 4,096 tokens. Behind a long file it no longer sees what a tool call looks like, and gave 1.4 words a pass. Now, when the last eight words or more stood in the text before, what followed them there is the guess (`copied` in `form.h`). A tool call after 7,000 tokens came at 22 and not 11 tokens a second, with the same words.
* **What an agent really gets.** 20 to 27 tokens a second on a phone that has worked for some minutes. Its text is harder to guess than benchmark code, 3.5 words a pass and not 7.5, and from 39 to 40 degrees on the outside Android slows everything down: a pass's networks then take 100 to 137 ms and not 67.
* **A long job.** An agent documented 18 Python modules, 8,659 lines, in two assignments in one thread, with the engine on the phone. It wrote four summaries on the way, got every page and the last line that the first message had asked for, and invented no function. It left out 26 of the 134 public names. That took 21 minutes: 103,000 tokens read at 143 a second and 11,200 written at 23.
* **It brought the phone to a halt.** On the evening of 25 December the engine ran for 20 minutes while the phone was in use. Android closed about 620 processes for lack of memory in that time, among them the home screen, 8 times. At those moments a median of 35 MB was free and 548 MB held files, 12 and 132 at worst. The engine had left 0.93 GB when it started, but other apps grew afterwards, and Android cannot take a buffer that the NPU reads. So now `give_way` looks at the free memory before every pass and between the layers of a prompt, and frees experts, 16 of a layer at a time, until `for_others` MiB are free again: 1,700 MiB in 0.38 s in the middle of a chat. The driver lets go of a buffer once another one was shown to every host (`let_go`), and Android counts it as free at once. The next question takes the places back if there is room (`spread_out`), 36 a layer in 2.1 s. `ROOM mib` sets how much others get, and `REST seconds` lets the engine leave early. The app says both when it goes out of sight. As a test, a program took 1.5 GB in three seconds, like a large app that opens, three times while the engine loaded, read, wrote and waited. With 1.0 GB for others Android closed 41 processes in the whole run, two of them in use, and once the program waited 4.9 s for its own memory. With 1.5 GB it closed 4, none in use, and the first reply came at 20 words a second in both. That is the default. Before the engine looked between the layers too, the same grab came while it read a prompt, and Android closed 82 processes.
* **A start took 55 s and takes 15.** Three things made it slow, and none of them was the flash. `release` looked for a page of each network in the whole heap, and most of a small network repeats itself, so that page seemed to be everywhere: 19 s. It now looks for the page whose bytes differ most, and leaves networks below 4 MiB alone. Then the driver cleans the CPU's cache of the whole buffer whenever an input or output gets one, up to 0.27 ms for each MB, and lets only one thread do so at a time. A network with 56 slots has 224 inputs for their scales and shares, all in the buffer of 40 MB that the networks share: 7 s for all of them. They are in a small buffer while a network loads now, because the program writes their addresses before every run anyway. For the same reason an attention layer's whole cache, 64 MB, has a buffer of its own, which only the network that reads it is shown. The rest is order: a second thread (`furnish`, `widen`) makes room for the experts and reads them while the first one loads the networks. Small reads of the words' embeddings, which took 2 s one after another, go to 16 threads. `press` stops after 3 s. Once it went on for 10, and 930 MB of what it had gained went back to other apps at once. Numbers are in [start.txt](../results/npu/start.txt).
* **A first word that was nonsense.** With that start the first reply began with "(language=zh)". A network runs once for each buffer that it is shown, on whatever lies there, and by now that was experts, so it left infinities in the buffers that all networks share. After a prompt the usual networks go on with its last token in the first of eight rows, and the other seven still had those infinities. Zero times infinity spoiled the first row too. `prepare` had always filled the rows without a token, but the end of a prompt had not. Now it does, and `settle_down` clears what those runs left. The words are the same as before the change for three prompts of 1,680 to 5,088 tokens, with banks of eight places like then. Compare the words of the first reply after a start, and not only of later ones.
* **Chats that take turns.** The engine holds one chat. Another one meant to read all of the first again when it came back, 86 s for 20,000 tokens. Now `change_to` in `serve.h` puts a chat into a file of its own before it makes room, and each question goes to the chat that knows most of its text. Putting 20,139 tokens away takes 0.64 s, 550 MB, and taking them out about 1.3 s. The words are the same after that, and after a new start. At most 12 files and 3 GB stay, for two weeks. `host/serve.cpp` checks this with 50 chats that take turns, with little room, and with broken files.
* **A wake that nobody heard.** An engine that is about to leave does not hear `WAKE`, so the next one started only with the question. The keeper now remembers for 4 s that one is wanted.
* **What memory buys.** Words a second for the same three questions, 220 words each, screen off, on battery, in the order code, sums, prose. Everything in memory in the short mode: 100, 58, 32. In the long mode of the app with 232 places: 67 to 70, 36 to 41, 25 to 27. With 96: 26 to 29, 16 to 25, 13 to 21. A pass on code then fetches 403 experts, 150 of its 250 to 280 ms. With 40 experts that stay and not 56 it fetched a quarter to a third fewer for each word, but that try also gave the others the smallest form.
* **Too few places.** With under 168 places a layer could get 32, and 32 - 40 wrapped around, so that all its places counted as permanent. A layer now has 64 or more, and a pass takes fewer tokens when they want more experts than there are places.
* **The smallest experts made formulas worse.** On 25 December the app was asked to implement an algorithm for pi. It thought aloud in code comments, wrote one wrong formula 18 times, was stopped, and began again, seven times. Replayed with three wordings, 3 of 5 replies went round in circles with 1.5 bits for the experts from rank 128 on, and none of 6 with 1.82 bits for all of them (`WARM=256`) at about the same speed, 31 to 33 tokens a second. That is the default now, and 48 experts have the finest form, not 40. Since 26 December `tiny.bits` on the phone is an empty file, which frees 6.5 GB. It has to exist: without it `forms` is 2, and then only 48 experts of a layer stay for good. The same question gave the same 159 tokens before and after. The sample is small, and formulas are still often wrong at first.
* **A loop ends sooner.** `serve.h` stops a reply after 200 words that repeat themselves, not 600, unless the repeated part has fewer than 12 words, and says `DONE loop`. The app's bridge marks such a call as cut off, its plugin does not run it, and the model reads the repeated part once.
* **The app starts the engine itself.** Until 26 December a computer had to start the keeper over adb after every restart of the phone. That is not needed: `/system/etc/public.libraries-mtk.txt` lists `libneuronusdk_adapter.9.mtk.so` among the libraries that any app may load, and the rest is ordinary memory (`AHardwareBuffer`) and files that apps may read. So the app carries this program as `libengine.so`, linked to the phone's own library and not to the copy from the SDK, and starts it like any program of its own. It reads the model from here, writes chats to the folder in `OWN`, and ends with the app, because it holds one end of a pipe (`LIFE`). On the same question of 1,680 tokens it loaded in 13.3 s, read at 189 and 227 tokens a second and wrote at 9.7 and 10.0. The one of the adb shell loaded in 13.2 s, read at 249 and wrote at 10.6. Both wrote slowly because 270 to 310 experts a pass came from flash. Android cuts an app off from the network, even within the phone, while it is neither in front nor at work.
* **Words are drawn, not only the best one.** A question may say `t=1 p=0.95 k=20` before its numbers: temperature, top-p and top-k as in vLLM (`taste.h`). The app sends what Qwen4's makers recommend, 1, 0.95 and 20 with thinking and 0.7, 0.8 and 20 without. The model draws its word at every place of a pass, and a guess of the drafter counts if it is that word, so the reply has exactly the model's chances. `ServeTest` checks that over 400,000 replies of three words. On 47 HumanEval problems 38 passed with the best word alone, 40 with the settings without thinking and 37 with the others, which is no difference. The former cost no speed, the latter about a tenth. Numbers are in [drawing.txt](../results/npu/drawing.txt).
* **Lists that changed places.** One start in ten ended with "word 1 of its map is not the address of r0", and the keeper then tried again, which took 5 s. A network's command lists were told apart by size and by the numbers of their files. Some have the same size, and since the faster start another thread opens and closes files meanwhile, which changes the numbers. `loaded` in `steps.h` now takes the list in which all addresses of our buffers agree. With `MIXED=1`, which shuffles the lists, the old way failed 5 times of 5 and the new one never in 12.
* **Tool calls without an end.** The model sometimes wrote `</path>` where `</function>` belongs, and then repeated the file until the text was full. `form.h` allows only what may follow at that point, and stops a reply that repeats itself four times over 600 words.

Four things were wrong until 25 December. All results before that have them.

* **Six experts a token.** The program copied that from the CPU engine. Qwen4 is made for eight, and the Snapdragon project uses eight. Against the original model with eight, our weights had a divergence of 0.320 with six and 0.269 with eight, and a loss of 0.661 and 0.627 on 816 words, where the original has 0.630. Eight cost about 9% in speed. `TOP=6` brings the old way back.
* **The form of Qwen3's prompts.** Qwen4 wants a system line, `Reasoning effort is set to off.`, and `<think></think>` without blank lines. With the old form two replies in ten to sums never ended, and one sum was wrong. `converse.tokens` now gives the same tokens as the model's own template.
* **DeltaNet forgot all but the last lot of a prompt.** The network that carries the state from one lot of 128 tokens to the next takes one number for each of 32 heads, how much of the state is left. An input of shape {32, 1, 1} has each number at a multiple of 16 bytes, and the program wrote them side by side. So 28 heads read a zero. From token 256 on a prompt was wrong by 15% in the first layer and by 99% in the last, and a reply to more than 128 tokens began with a poorer state. Attention, a quarter of the layers, still saw everything, so the text looked right. The checks of the time used prompts of up to 249 tokens and looked at the prompt, not at the state after it. Now the error is 0.002 in the first layer and 0.10 in the last for 1,889 tokens, as for 75.
* **No networks for long texts.** The shared networks came without them, so a chat could not grow beyond 1,016 tokens.

```sh
.venv/bin/python npu/model.py fetch          # the original weights, 65 GB
.venv/bin/python npu/whole.py original       # mean inputs for the biases, about 5 minutes
.venv/bin/python npu/convert.py              # all layers below 4 bits, about 8 minutes
.venv/bin/python npu/whole.py ours           # what that costs in quality
.venv/bin/python npu/join.py experts && .venv/bin/python npu/join.py words && .venv/bin/python npu/join.py nets
.venv/bin/python npu/draft.py record && .venv/bin/python npu/draft.py convert   # needs its weights and the replies in build/npu/model/draft
.venv/bin/python npu/join.py draft
.venv/bin/python npu/prompt.py nets && .venv/bin/python npu/prompt.py constants && .venv/bin/python npu/prompt.py loads   # after join.py nets
.venv/bin/python npu/converse.py wait        # 11 GiB to the phone, only over Wi-Fi
uv run --no-project --with 'tokenizers<1' --with numpy python npu/converse.py ask 168 100 "Why is the sky blue?"
uv run --no-project --with 'tokenizers<1' --with numpy python npu/converse.py bench 168 100     # six questions, once the phone is cool
uv run --no-project --with 'tokenizers<1' --with numpy python npu/converse.py theirs 168        # the Snapdragon project's texts
.venv/bin/python npu/converse.py check       # the reply against exact arithmetic
.venv/bin/python npu/converse.py update      # after a change, sends 0.2 MB for each network and not 30
```

Test with real text. The first run wrote good English and was wrong: the residual was up to 42% off, and 2 of 8 words differed. All tests with random inputs had passed. `converse.py layers` starts every layer from exact values, so it shows which layer is at fault. It found four faults:

* `L2_NORMALIZATION` adds nothing under the root, where the model adds 1e-6. Residual streams of early layers are so small that this counts. `unit` with a floor in `layer.cpp` puts its root in one more channel. The operation itself is safe where a sum of squares passes 65,504, and the obvious replacement with a product is not.
* The series for log(1 + e^z) was right only below z = 0. Real text reaches 33. Use max(z, 0) and the series of -|z|.
* A gate that follows a matrix must also apply to its bias. Folding the gate in before the matrix left the bias at full strength.
* INT8 with one scale a row is too coarse for words with one very large channel, which many common words have. The worst 19% have a second row with finer steps.

### Writing a reply

Speed is tokens a pass over the time of a pass. The first version checked four tokens in 69 to 88 ms. What changed since, with numbers in [decode.txt](../results/npu/decode.txt):

* **Several widths, chosen for every pass.** Launches and experts make up most of a pass, and one more token costs only 34 us a step. But a token brings experts of its own, and most guesses of a hard text are wrong. The drafter knows how sure it is: chains that it gives more than 90% are right 97% of the time. So `worthwhile` in `chat.cpp` works out how many tokens give the most words a second, and the pass runs in the smallest networks that take them.
* **Networks with several numbers of slots for each width.** Eight tokens want 30 different experts on average and up to 60, and an unused slot costs 10 us. The program takes the smallest network that is large enough. If none is, it gives up the last guesses. That happens as soon as one layer of 40 wants too many, so be generous with the largest network: with 42 slots 89% of the passes of eight tokens lost a guess, with 56 slots 2%.
* **A drafter with more words.** It may use 65,536 words and every word that the text has said. The CPU scores the latter, because there are only a few dozen outside the list. For Chinese that is worth 30% more tokens a pass.
* **Lanes for the residual's streams.** The compiler gives an operation to one core. Four streams as four chains of small operations take 0.2 ms less a step. For the sum after the experts it is the other way round, by 0.4 ms. Time every such change alone.
* **Weights whose errors cancel.** `spread.py` rounds the weights of a row one after the other and lets the later ones make up for the errors of the earlier ones, for the inputs that texts really give (GPTQ). The large matrices need 2.6 bits that way where they needed 3.0, with the same quality on new texts. Experts gain less, because each sees few of the tokens. Use texts like those that the model will write: 3,000 tokens of chat did as much as 19,000 of encyclopedia. Always test on texts that were left out. On the texts of the fit itself the gain looks twice as large.
* **Two buffers for each layer.** See below for what it costs to show a network a buffer.
* **Experts in three forms.** The more chats use an expert, the more bits it gets. The most used ones have 2.13 bits a weight, those up to rank 128 have 1.82, and the others about 1.5. The first two forms stay in memory, and only the third comes from flash. More experts fit that way. Since 25 December the third form is off, see the agent's faults below; `WARM=128` brings it back. `HOT` in the environment of `chat` says how many have the first form.
* **The next experts are chosen before the driver returns.** The scores are in memory 0.04 ms before `compute()` comes back. A second thread waits for them there, chooses, and writes the next command list meanwhile. It fills the scores with a value that no network gives before each run, so it can tell when all have arrived. That saves 1.2 ms a pass.
* **The next layer's experts are read while the NPU works.** Until 26 December a pass waited for the missing experts of a layer, then ran the NPU, and so on in turn. Now the CPU guesses from the residual in the middle of a layer which experts the next one will want (`forecast` in `chat.cpp`, fitted by `ahead.py`). Of a token's eight, 74% are among its first eight guesses. Threads of their own read those that are missing, only while nothing urgent waits. A guess never replaces an expert that the forecast also names. Guesses that turn out wrong before their read begins are dropped, and the expert they would have replaced stays. Six pairs of runs each, on the same text: a pass takes 11% less with 64 places a layer and 9% with 128. These threads must stay on cores 0 to 3. On cores 5 to 7 they slow the NPU's driver, and its runs took up to a fifth longer. Numbers are in [ahead.txt](../results/npu/ahead.txt).
* **Flash is asked early.** The n-grams and rare words of a guess are requested when the drafter makes it, not when the pass begins.

* **As many experts as the phone can spare, and no more.** The program looks at what is free, takes off what its networks will need, and starts with a careful number, 64 for every layer in the app. Then `widen` adds places, 16 at a time in a buffer of their own, until the phone has about 0.95 GB left. Nobody can tell before how much Android will free by moving other apps to swap. It does so only while something wants memory, so `press` uses some for a moment and gives it back, which freed 0.2 GB more. Use ordinary memory for that: what a buffer held counts as free only a minute later. With less than about 0.6 GB left Android swaps out this program too, and replies fall to 20 to 30 tokens a second. The Snapdragon project saw the same, and leaves 1.2 to 1.8 GB. `GIVES` and `SPARE` in the environment change both numbers. Buffers that the NPU can read are never swapped, so tables that every pass needs lie in one.
* **Its own memory stays warm.** What the program and the driver keep besides the experts, 60 MB or more, is what Android swaps out first, even in the middle of a reply. The shell may not lock it. So `warm.h` reads a byte of every page twice a second while a text is read or written.
* **Experts that stay lie close together.** A place for one that comes and goes must fit the largest of its layer. Those of the first 128 need only their own size, which saves 0.1 GB.
* **Leave freed memory alone.** `release` in `session.h` puts files behind the driver's copies of a network. Some of those copies are freed already, and the allocator uses their place for something else. Only the copy without the start of the network is in use.

More than a quarter of a step is now weights arriving from memory, so fewer bits still help. Which expert to drop hardly matters.

On the prompts of the Snapdragon project's own benchmark, with eight experts a token, on battery, the median of three rounds on 27 December is 66 tokens a second for HumanEval, 53 for sums and 33 for open questions, with 196 to 200 experts of each layer in memory. On 25 December it was 74, 51 and 38, with 236 to 246 experts, but only because the experts from rank 128 on had 1.5 bits. That form is off now, because replies went round in circles with it. The Snapdragon project's release notes of 24 December give 41.9 for HumanEval on the 8 Elite Gen 5, and 45.6 for the Chinese version, with 128 experts of each layer in memory. With the same number this engine writes 37 and 36. Their long summaries of 4,100 to 9,800 tokens do not fit here. Close idle apps with `am kill-all` first, which freed 2.1 GB.

```sh
.venv/bin/python npu/spread.py run                    # needs build/npu/model/calib/texts.json, about 1.5 hours with four cores
SPREAD=spread15 .venv/bin/python npu/spread.py experts          # the third form, 50 minutes
SPREAD=top8 .venv/bin/python npu/spread.py finest               # the first form of the 48 most used experts of a layer, 35 minutes
WEIGHTS=top8 .venv/bin/python npu/join.py experts               # a file with holes for the others
WEIGHTS=spread .venv/bin/python npu/join.py experts small && WEIGHTS=spread15 .venv/bin/python npu/join.py experts tiny
export WEIGHTS=spread                                 # for everything below. The default is the weights of convert.py.
.venv/bin/python npu/steps.py nets                    # the shared networks
.venv/bin/python npu/steps.py take layers             # once, with join.py's networks on the phone
.venv/bin/python npu/steps.py take && .venv/bin/python npu/steps.py maps
.venv/bin/python npu/draft.py convert && .venv/bin/python npu/join.py draft
.venv/bin/python npu/ahead.py record && .venv/bin/python npu/ahead.py fit   # which experts to read early. Without its file none are
.venv/bin/python npu/prompt.py nets grams taps known && .venv/bin/python npu/prompt.py constants
```

### Reading a prompt

`prompt.py` makes the networks for prompts and `prompt.h` is the program for them, part of `chat.cpp`. Numbers are in [prompt.txt](../results/npu/prompt.txt).

| Tokens in the prompt | Four at a time | Now |
|---:|---:|---:|
| 18 | 0.4 s | 0.3 s |
| 249, the Snapdragon project's passage | 50 tokens/s | 360 to 372 tokens/s |
| 723 | | 443 to 460 |
| 1,889 | | 352 to 364 on battery |
| 3,910, when the cache still held 4,088 | did not fit | 245 to 402 |

These are from 23 and 25 December. On 27 December the same passage, 260 tokens with Qwen4's own form of the prompt, took 242 to 292 tokens a second in one run and 65 to 256 in another. The first prompt after a start is slower, 160 to 290 tokens a second, because its experts come from flash. The Snapdragon project's table has 381 for 4,096 tokens. Results are as close to exact arithmetic as before.

The usual networks take four tokens and read every weight anew in each pass. At that width a pass is limited by how fast weights arrive, and the matrix unit itself is idle most of the time. A projection of 25 million weights takes 0.35 ms for 4 tokens and 0.55 for 128.

* **Lots of 128 tokens, one layer at a time.** All tokens of a prompt go through a layer before any goes on, up to 1,024 at once. A missing expert is then read once for the whole prompt.
* **The NPU multiplies matrices and the CPU does the rest.** The matrix unit manages about 8 trillion products a second, but only some 15 billion single operations. For 128 tokens the norms, gates and sums of one mix cost it 1.1 ms and the two matrices 0.18. The CPU's vector units do that work faster, even with the way through main memory.
* **DeltaNet is split.** Its state changes with every token, so tokens cannot simply go side by side. The NPU works out what the lot's tokens read in the state from before the lot, and the products of their keys. From those the CPU works out what the tokens change for each other. The NPU then writes all of it into the state before the next lot. On the CPU's matrix unit, SME2, that solver takes 21 us for each of the 32 heads, where the whole recurrence took 60 to 160.
* **Attention is one network** that sees 248 or 1,016 earlier tokens. For long texts it is `ask`, `look` for each block of 2,048 tokens, and `out`.
* **Experts have a slot for the tokens that want them.** Of 249 tokens a layer sends 1,494 rows to about 132 experts. Most experts get a few rows and some get hundreds. One network has 32 slots of 8 rows and 16 of 16, the other 16 slots of 64, and the program picks the cheapest mix. More rows than needed are not free: they are read and written for nothing.
* **The next layer's experts are read early.** The router of the next layer, applied to the input of this one, names 75 to 84% of the experts that will be missing there. That costs one more small matrix. It helps when many are missing, as in the first prompt after a start.
* **Two lots overlap.** While the CPU works on one, the NPU works on the next.

#### One set of networks for all layers

The wide networks would need 0.7 GB for weights of their own. Instead they read those of the usual networks, which are in memory already. The two for experts are not even loaded, see below.

* A network may only read memory that was bound to it once. Reading another network's weights by address fails with error 5. So take the file descriptor of the other network's weights, `dmabuf:APUBUF0` in `/proc/self/fd`, make a `NeuronMemory` of it, bind it to some input and run once. The address that then appears in the command list stays valid after the input gets its own buffer back.
* That takes 5 ms for each network and 40 for each bank of experts, 6 s in all at start-up.
* Both compilers' outputs have one `LOAD` for each large matrix, whatever the number of tokens. The sizes of its 8 streams identify it. `prompt.py loads` lists them.
* The networks are compiled with matrices that are 94% zeros. They take a third of the room, and small differences in the share of zeros tell their loads apart.
* All executions of one compilation share a command list. So one network cannot be prepared for several layers in advance, and the first launch after a change costs 0.1 to 0.15 ms more.

#### One set of networks for replies

`steps.py` and `steps.h` do the same for the networks that write replies. Two DeltaNet layers' command lists have the same commands in the same places. They differ only in addresses and in the code tables of their matrices: some 150 words for inputs and outputs, 34 for small constants, and 10 matrices. The driver sends a new copy of the list with every run that has other experts anyway, so writing another layer's addresses into it is almost free.

* One loaded network then serves 28 layers, where there used to be one for each layer and width.
* Everything that belongs to a step lies in two buffers: one with the layer's state or cache and its constants, one with the experts of the layer before and their scales. A network has to be shown each buffer once.
* Showing is not free. The kernel keeps about 10 KB for every MB, because the phone hands out memory in pages of 4 KB. With one buffer of 150 MB for each layer and 29 networks that came to 1 GB. Networks that need no experts are now shown only the small buffers, and most of the others are no longer loaded.
* `take.cpp` loads a network and writes out its command list, its constants and which words point where. The compiled file does not say so, because the driver fills in the addresses.
* A constant of a layer is recognised by content, against that layer's own network. Compare networks made from different layers first: what is equal in both is no layer's constant. Some of those depend on the number of tokens, and the other network's copy is too short.
* Constants keep their place within a page. The hardware wants most of them at multiples of 1,024 bytes.
* The compiler leaves gaps in constants and does not clear them. Equal constants are not equal byte for byte.
* Rows of a network that hold no token must hold something finite. What the last pass left there grows with every pass, and zero times infinity spoils the other rows.
* Even finite leftovers in unused rows change the others in their last digit, by 0.0001 to 0.001 of a layer's result. That does not make them worse. But two versions of the program then agree only if both clear those rows, which `BLANK=1` does for prompts.

#### One loaded network runs the programs of others


Networks for other numbers of tokens and slots differ in their commands, so writing addresses is not enough for them. But the matrix unit runs whatever the command lists say. So write the whole program of one network into the lists of another, let its addresses point at what the loaded network sees, and run that. The results are the same to the last bit, and a run takes as long as before. Writing a program of four cores takes 0.03 ms.

* `steps.py programs` makes a file of 50 to 350 KB for each network. Four networks for the 39 middle steps are loaded, two for each kind of layer. They run the other programs for replies and the two for a prompt's experts. When there were 7 for each kind, that left 13 networks out, with their dummy weights and the kernel's notes on all experts for each. With 120 experts a layer that freed 0.47 GB, and it frees more with more experts. Start-up takes half as long.
* The driver passes on how long the program of each core is, and the unit reads no further. So every core's program must be no longer than the one it replaces, sorted by length. Otherwise the cores wait for each other for ever, and the run fails with error 5 after a second or more. Zeros behind a shorter program do no harm.
* It does not matter which core gets which part, nor how much memory on the chip the loaded network had asked for.
* Three kinds of addresses need care: inputs, outputs and weights, which `steps.h` writes anyway, a few constants that are the network's own, and results that the compiler keeps in main memory for a while. The last are in a small buffer that nothing in the compiled file mentions. Loading a network twice shows them: only words that the driver fills in differ.
* So more widths and numbers of slots cost almost nothing. There are networks for 2, 3, 4, 6 and 8 tokens, 43 for each kind of layer and 43 more for attention in long texts. When it was 28 and not 7, with six experts a token, that gave 4% on five replies in one run, where the calculation said 3%.
* A table with rows of three values is padded twice: each row to 8 bytes, and the table to 16. Read it otherwise, and a state is wrong by 1%. Only a comparison with exact arithmetic showed that, because the text still looked right.
* A loaded network must have been shown all that a program reads. For experts that is the point: the networks for replies see them already.

#### Threads

* The threads that help must not take a core from the NPU's driver, or a launch of 0.3 ms takes 4. They have the lowest scheduling class, and cores 0, 6 and 7 stay free of them.
* Neuron moves the thread that calls `compute()` to cores 4 to 6 in every call. A thread of the lowest class that is tied to that core then never runs again. Move the caller back each time.
* All cores share one matrix unit. It lowers its clock when it is not in constant use, to a half at worst.
* With the display off, Android holds the cores at 1.5 to 2.0 GHz. With it on they reach 2.0 to 2.9. All results here are with the display off. On battery it also drops them to 300 MHz for some 100 ms at a time, whatever runs on them, and then everything takes 30 to 50% longer. Measure while the phone is charging, or compare within one run.
* Threads that keep cores awake need not count. With `wfe` a core counts as busy and keeps its clock, but does nothing, and replies are as fast.
* Heat decides how long all this lasts. A minute of writing takes the phone from 38 to 41 degrees, more on a charger, and then every network takes 10 to 20% longer. Alternate two versions, or the second one always looks slower.
* Hold a partial wake lock while something is timed, as `held` in `phone.py` does. A phone with its display off tries to suspend otherwise.

### Time per pass

`npu/budget.py` adds up the measurements for the average pass, which has 3 tokens and needs 12 experts a layer.

| | INT4, one core | below 4 bits, four cores |
|---|---:|---:|
| 40 layers with new experts | 98 ms | 64 to 69 ms |
| Vocabulary | 7 ms | 5 ms |
| Drafting | 4 to 14 ms | 4 to 14 ms |
| Experts that are not loaded | 0 to 29 ms | 0 to 4 ms |
| Total | 109 to 148 ms | 72 to 92 ms |
| Tokens/s at 2.25 a pass | 15 to 21 | 24 to 31 |

This was an estimate from single layers. The first joined model took 68 to 78 ms for four tokens, with everything included. The networks take 60 of them, missing experts 2 to 6, drafting 5, and all other work of the CPU 3.

What made the difference, with numbers in [speed.txt](../results/npu/speed.txt):

* Avoid products of many small matrices. `BATCH_MATMUL` runs one after another for each matrix in the batch, about 3 us each. DeltaNet's read lost 0.6 of its 0.76 ms to two such places. A sum of products of channels, or a built-in norm, does the same in a few microseconds.
* Keep some cores awake. The main thread sleeps during every launch, and a sleeping core takes up to 0.6 ms to wake. Threads of the lowest priority on three cores bring a launch from 0.4 to 0.14 ms.
* Keep the flash awake. A read of an expert takes 1.9 ms after a rest and 0.9 if a small read came just before.
* Keep buffers mapped and flush only the lines that changed. Leave an expert in its slot from one pass to the next.
* Wait for a cool phone before measuring. At 44 degrees everything takes a fifth longer.

A layer is now limited by how fast its weights arrive, about 30 MB at 50 GB/s, and by 0.27 ms for each launch with new experts. `profile.py` shows the time of a network operation by operation.

## Our own code on the vector unit

The unit has a scalar RISC-V core, a vector half with 24 registers of 128 bytes, 32 uniform registers for addresses, and a copy engine. They share local memory at `0x1924....`. We can program all of it. `kernel.c` holds the functions, `mvpu.h` the vector instructions and `kernel.py` the build with stock clang.

* `mix` (scalar) and `lanes` (64 lanes of 16 bits) matched the CPU on all 163,840 random words each.
* The scalar core accepts `rv32imafc` plus the standard `Zba` and `Zbb` instructions that were tried, `sh1add` and `max`. It rejects the standard vector extension and all control registers that were tried.
* A vector instruction is a 16-bit header and a 32-bit word. The core passes them on in order.
* In local memory it completes one 64-lane instruction a cycle at about 1.3 GHz, roughly 83 billion 16-bit additions a second. Floating point and packets with several instructions are untested.
* A wrong scalar instruction stops the kernel with an I/O error after about 100 ms, and the next one runs normally. A wrong vector instruction may do nothing at all, so test each new one with a visible result.
* Reads and writes to main memory take about 0.45 us per 128 bytes and are done one at a time. The copy engine moves 18 MiB in about 0.83 ms. Use it for bulk data and the vector registers for arithmetic in local memory.
* Queue several copies with one instruction. Handing over pointers one by one through the same word lost 3 of 12.
* Local memory is cleared between kernels. A kernel that stays loaded blocks the matrix unit until it ends.
* The built files contain MediaTek's start-up code. Do not share them.

### Starting it quickly

OpenCL adds 2.5 to 4.3 ms to each kernel, and recording the kernel in a batch does not help. Through Neuron, a small ARGMAX takes 0.15 to 0.4 ms in all. Neuron keeps the machine code of its vector kernels in buffers mapped read-write in our own process (`dmabuf:APUBUF0`). `graft` compiles an ARGMAX whose input and output are the size of the bank and of 12 experts, finds the ARGMAX code in memory and writes our function over it.

* Neuron calls the function once with main memory addresses for the int8 shape `{2304, 2048, 16}`. Most other large shapes were split into many calls on local memory.
* The code can run but cannot be read as data, so the CPU patches the 12 indices into instruction constants before each run.
* Nothing on the phone's storage changes. The edit is gone when the process ends.

### Where the encodings came from

The phone carries MediaTek's library for the older MVPU 2.0, which can print an instruction as text. We gave it words that we made up, which showed what each bit means. No MediaTek code goes through it. The 2.0 vector instructions in `mvpu.h` run unchanged on this 3.0 unit. The 2.0 scalar extensions do not: its `max` acts as `sh1add` here and its `clz` is rejected. So the OpenCL compiler on the phone, which only targets 2.0, would produce broken code.

The copy descriptor was read from local memory. Our code called an untouched copy of MediaTek's SLICE kernel with known sizes, then saved what it had left there. The meaning of the fields is also described in a header that the phone's OpenCL compiler carries as plain text.

## Reaching the vector unit

Neuron calls the vector unit `mtk-dsp` and the matrix unit `mtk-mdla`. Our process cannot open `/dev/apusys`. MediaTek's system service `neuronservice` opens NPU sessions for it over binder and allocates the NPU buffers.

OpenCL works by the same route if you load `/system_ext/lib64/libmvpu_runtime_30.mtk.so`. The `/vendor/lib64` copy fails because it opens the device directly. `clBuildProgram` cannot work here: the runtime never tries to load a compiler, and the one on the phone only targets MVPU 2.0, whose scalar code this unit cannot run.

No header for MediaTek's OpenCL extensions is public. These constants came from calling the runtime and reading its error messages:

| Constant | Value |
|---|---|
| `CL_MEM_BATCH_INPUT_OUTPUT_MTK` | `1 << 11` |
| `CL_IMPORT_DMA_BUF_MTK`, with a pointer to the fd | `1 << 16` |
| `CL_BATCH_BOOST_VALUE_MTK` | `0x2220` |
| `CL_BATCH_SUBCMD_TYPE_MTK` | `0x2228` |
| `CL_BATCH_PRIORITY_MTK` | `0x2240` |
| `CL_BATCH_POWERPOLICY_MTK` | `0x2245` |

Commands in a batch need unique names. Avoid `clBatchCopyBufferRectMTK`, which returned wrong data in 2 of 6 set-ups.

`NeuronCompilation_createForDevices` puts a Neuron graph on one unit. The vector unit accepted `ADD`, `MUL`, `DIV`, `TANH`, `EXP`, `SOFTMAX`, `DEQUANTIZE`, `CONCATENATION`, `RESHAPE`, `GATHER`, `TOPK_V2` and `SELECT` with the shapes in `probe_vector.cpp`. The matrix unit refused the last three. Outputs of `DEQUANTIZE`, `GATHER`, `TOPK_V2` and `SELECT` were checked and correct. `DEQUANTIZE` fails when one dimension reaches 65,536, but 1024 x 1024 runs, so the limit is on a dimension and not on total size.

## Files

* `neuron.py` drives the host compiler. `probe.py` extracts instruction streams and compares variants.
* `dla.py` parses the compiled container. Print one with `python npu/dla.py FILE`.
* `mdla.py` assembles dense layers from their shapes. `pack.py` writes INT4 weights in the hardware's tile order.
* `rebind.py` repairs programs whose INT4 weights are inputs, including networks with several programs. MediaTek's compiler accepts them and returns wrong results.
* `chain.py` and `chain.cpp` run many layers in one submission, with the NPU choosing the experts, and check every choice.
* `huffman.py` writes and reads weights below 4 bits. `compact.py` runs a real layer with them and measures their quality. `host/` builds `layer.cpp` for this machine.
* `layer.py` is the exact reference for a real layer. `layer.cpp` and `layer_trial.py` run it on the NPU and check it. `graph.h` holds helpers shared with `chain.cpp`.
* `full.py` and `full.cpp` hold many layers at once. `session.h` loads a network, binds its buffers and chooses its experts.
* `attention.py` is the reference, weights and trial of an attention layer.
* `model.py` downloads the original model. `whole.py` runs all of it here, `convert.py` brings it below 4 bits and `join.py` makes the phone's files. `native.py` builds the slow loops in `host/*.c`.
* `app.py` starts, stops and shows an engine of the adb shell, for tests. The app has its own.
* `converse.py` sends the model to the phone, asks it something and checks the reply. `chat.cpp` is the program there, and `patch.cpp` applies small updates.
* `draft.py` is the reference of the drafter, converts it and compares the phone's version with it.
* `steps.py` makes the networks that write a reply, one for all layers of a kind, with the constants of every layer and a map of which words change from layer to layer. `take.cpp` takes a loaded network apart for it, and `steps.h` runs them.
* `ahead.py` makes the forecast of which experts the next layer will want.
* `spread.py` rounds the weights so that their errors cancel.
* `prompt.py` makes the wide networks that read a prompt, with their constants and the list of where weights lie. `prompt.h` runs them, `matrix.h` holds the CPU's part of DeltaNet, and `solve.cpp` checks that on the phone.
* `profile.py` times a network cut off after every few operations. `choose.py` races versions of a network that share their weights. `race.cpp` is the program for both, `launch.cpp` splits the time of a launch and `fetch.cpp` that of bringing in an expert.
* `capture.py` records expert choices and layer inputs with the host engine. `misses.py` replays them. `budget.py` works out the time per pass.
* `flash.cpp` times reading experts from the phone's flash.
* `run.cpp` and `phone.py` run programs on the phone.
* `gather.cpp` compiles a run-time selection on the phone and times it on the vector unit.
* `probe_vector.cpp` lists which operations each unit accepts and runs some on the vector unit. It does not check their outputs.
* `kernel.c` holds our vector-unit code, `mvpu.h` its vector instructions, and `kernel.py` turns it into files the phone can load.
* `selection.py` and `selection.cpp` compare the ways to choose experts and check every result.

## Instruction format

A command is a header word and a body. The header is `0xA5 << 24 | position << 12 | opcode << 7 | body words`. A dense layer is `cfg`, `load`, `conv`, `store`. Bias, activation tables and elementwise work add `bias`, `load2` and `act`. A signal bit in one `store` pairs with a wait in a later `load` when scratch memory is reused, so keep both when editing.

Addresses are zero or stale in the file. The driver fills them from the container's relocation table.

INT4 weights are tiles of 8 rows by 64 columns, low nibble first, with even row groups before odd ones. Weights and inputs share 2,048 lines of 256 bytes on chip, and both are double-buffered when two copies of each fit.

## Rules for speed

* Compile with `--mdla3-wt-pruned --opt 3 --l1-size-kb 7168 --num-mdla 4`.
* Give each weight matrix its own `AHardwareBuffer`. The driver flushes the whole buffer once per binding.
* Set the cache flush hint to 3 and bind once at start-up. Rebinding costs roughly 0.6 to 1 ms per 1 MiB buffer, and grows with buffer size.
* Change inputs in place. The next call reads the new contents.
* Choose weights by writing their addresses, not by copying or rebinding them.
* Set the performance hint, as `hurry` in `selection.cpp` does. It cut `address` from about 0.88 to 0.68 and 0.81 ms.
* Avoid `IF`. Each one returns to the driver and costs 0.45 ms or more.
* Pass `native=True` so buffers use FP16 and packed INT4 without conversion.
