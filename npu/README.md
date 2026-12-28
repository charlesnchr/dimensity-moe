# Source files

The engine on the phone is C++. Python makes its files on a PC, checks its results against exact arithmetic, and holds the assembler and the weight encoder. Each file begins with a comment that says more.

## The engine

| File | What it does |
|---|---|
| [`chat.cpp`](chat.cpp) | The whole model on the phone: looks up words, chooses experts, runs all 40 layers and the drafter |
| [`steps.h`](steps.h) | Runs one loaded network for all layers of a kind, by changing its command list |
| [`prompt.h`](prompt.h) | Reads prompts in blocks of up to 128 tokens |
| [`matrix.h`](matrix.h) | The CPU's part of DeltaNet, on its matrix unit (SME2) |
| [`sights.h`](sights.h) | Which earlier tokens a token of a long text looks at |
| [`taste.h`](taste.h), [`form.h`](form.h) | Temperature, top-p and top-k, and what a reply may look like |
| [`serve.h`](serve.h), [`keeper.h`](keeper.h) | The engine as a server for other programs on the phone, started when it is needed |
| [`warm.h`](warm.h) | Keeps the engine's own memory out of swap |

## Machine code and weights

| File | What it does |
|---|---|
| [`mdla.py`](mdla.py) | The assembler: dense layers for MDLA 6.1 from their shapes alone |
| [`dla.py`](dla.py) | Parses MediaTek's compiled container. Print one with `python npu/dla.py FILE` |
| [`huffman.py`](huffman.py) | Weights below 4 bits in the format of the hardware decoder |
| [`pack.py`](pack.py) | INT4 weights in the hardware's tile order |
| [`rebind.py`](rebind.py) | Repairs programs whose INT4 weights are inputs. MediaTek's compiler accepts them and returns wrong results |
| [`kernel.c`](kernel.c), [`kernel.py`](kernel.py), [`mvpu.h`](mvpu.h) | Our own code for the vector unit, and its instructions as raw words |

## From the original model to the phone

| File | What it does |
|---|---|
| [`model.py`](model.py), [`original.py`](original.py) | Download the original weights and run them layer by layer |
| [`capture.py`](capture.py), [`misses.py`](misses.py) | Record which experts chats pick, and count how often one is not in memory |
| [`spread.py`](spread.py) | Rounds weights so that their errors cancel |
| [`convert.py`](convert.py), [`join.py`](join.py), [`grams.py`](grams.py) | Bring all layers below 4 bits and make the phone's files |
| [`steps.py`](steps.py), [`prompt.py`](prompt.py), [`ahead.py`](ahead.py) | Make the networks for replies and for prompts, and the forecast of experts |
| [`draft.py`](draft.py) | The drafter DFlash2: reference, conversion and comparison |
| [`converse.py`](converse.py), [`app.py`](app.py) | Send the model to the phone, ask it something, check the reply, or start it as a server |
| [`whole.py`](whole.py) | All 40 layers in exact arithmetic, the reference for the phone |
| [`neuron.py`](neuron.py), [`native.py`](native.py), [`phone.py`](phone.py) | Drive the compiler on the PC, the slow loops in C, and the phone |

## Experiments

These found out what the chip does. The engine does not need them, but the numbers in [the notes](../docs/notes.md) come from them.

| File | Question |
|---|---|
| [`probe.py`](probe.py), [`trial.py`](trial.py) | Which bits of a program mean what? Does an edited one do what we predict? |
| [`selection.py`](selection.py), [`selection.cpp`](selection.cpp), [`gather.cpp`](gather.cpp) | What is the fastest way to choose 12 of 48 experts? |
| [`chain.py`](chain.py), [`chain.cpp`](chain.cpp) | Can the NPU choose its own experts through 40 layers in one submission? |
| [`expert.py`](expert.py), [`layer.py`](layer.py), [`layer_trial.py`](layer_trial.py), [`layer.cpp`](layer.cpp), [`attention.py`](attention.py), [`compact.py`](compact.py) | Is one real expert or layer right, and how long does it take? |
| [`full.py`](full.py), [`full.cpp`](full.cpp), [`session.h`](session.h) | How many layers and experts fit in memory at once? |
| [`profile.py`](profile.py), [`choose.py`](choose.py), [`race.cpp`](race.cpp), [`launch.cpp`](launch.cpp), [`budget.py`](budget.py) | Where does the time go? |
| [`fetch.cpp`](fetch.cpp), [`flash.cpp`](flash.cpp) | What does it cost to bring an expert in from flash? |
| [`probe_vector.cpp`](probe_vector.cpp), [`run.cpp`](run.cpp), [`take.cpp`](take.cpp), [`solve.cpp`](solve.cpp), [`patch.cpp`](patch.cpp), [`graph.h`](graph.h), [`theirs.py`](theirs.py) | Smaller tools for the above |

[`build.sh`](build.sh) builds the programs for the phone. [`host/`](host) builds some of the phone's code for the PC, for tests and to compile networks. [`prompts/`](prompts) holds the questions used in measurements.
