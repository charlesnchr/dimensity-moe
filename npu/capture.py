# SPDX-License-Identifier: AGPL-3.0-only
# This tool changes and builds the CPU engine Tarkh, https://github.com/RubenTorney/tarkh, and quotes a few of its lines to find
# the places. So it is under Tarkh's licence, see LICENSES/AGPL-3.0.txt. The rest of this repository does not need it to run.
"""Record which experts Qwen4 picks, and real layer inputs, with the host CPU engine.

The engine is built from a copy with observation points added. `--core` is quanta_core in Tarkh's source (tested with
512960f), and `--weights` a folder with the files of RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2. Requests
go through its own server with DFlash2 drafting on, so rejected drafts are in the
record too. Nothing here touches the phone.
"""

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M_COMPACT, PLE = "Qwen4-35B-A3B-Tarkh-v2-M.tarkh", "qwen4_ple.tarkh"
DRAFT = "qwen4-35b-dflash2-tarkh-v2.5.pack"
CASES = json.loads((ROOT / "npu/prompts/cases.json").read_text())

WORK = ROOT / "build/npu/routes"
LAYERS = (5, 20, 33)
HOOKS = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
// One record per layer and call: position, layer, rows, then 1 while verifying drafts plus 256 times the
// experts per row, then the expert numbers of each row.
inline void observe_routes(int pos, int layer, int rows, bool drafts, const int *ids, int count) {
    static FILE *f = [] {
        const char *p = std::getenv("Q4_ROUTES");
        return p ? std::fopen(p, "ab") : nullptr;
    }();
    if (!f)
        return;
    const int32_t head[4] = {pos, layer, rows, drafts | count << 8};
    std::fwrite(head, 4, 4, f);
    for (int t = 0; t < rows; ++t)
        for (int k = 0; k < count; ++k)
            std::fputc(ids[t * count + k], f);
    if (layer == 39)
        std::fflush(f);
}
// Residual before and after chosen layers during single steps.
inline bool &observing() {
    static bool on = false;
    return on;
}
template <class S>
inline void observe_layer(int layer, bool after, const float *res, const S &state, const std::vector<float> &conv) {
    static FILE *f = [] {
        const char *p = std::getenv("Q4_STATES");
        return p ? std::fopen(p, "wb") : nullptr;
    }();
    static const int only = std::getenv("Q4_LAYER") ? std::atoi(std::getenv("Q4_LAYER")) : -1;
    if (!f || (only >= 0 ? layer != only : !observing() || !(layer == 5 || layer == 20 || layer == 33)))
        return;
    const int32_t head[4] = {layer, after, int32_t(state.size()), int32_t(conv.size())};
    static_assert(sizeof(state[0]) == 4);
    std::fwrite(head, 4, 4, f);
    std::fwrite(res, 4, 8192, f);
    std::fwrite(state.data(), 4, state.size(), f);
    std::fwrite(conv.data(), 4, conv.size(), f);
    std::fflush(f);
}
"""
PATCHES = (
    (
        "int ka = tarkh_route_topk(l, router_logits_.data(), E, K, top_e, top_w);",
        "\n        ::observe_routes(pos_, l, 1, false, top_e, K);",
    ),
    (
        "        // Root-Protected MoE-Spec Expert Budgeting (`--moe-spec-budget`) for TARKH",
        "",
    ),
    (
        "            // Attention Hyper-Connection pre-mix\n            auto t0 = Clock::now();",
        "\n            ::observe_layer(l, false, res_hc_.data(), ssm_state_[size_t(l)], ssm_conv_state_[size_t(l)]);",
    ),
    (
        "            hc_combine_inplace(res_hc_.data(), block_out_.data(), ffn_inj);\n",
        "            ::observe_layer(l, true, res_hc_.data(), ssm_state_[size_t(l)], ssm_conv_state_[size_t(l)]);\n",
    ),
)
BATCH = (
    "        ::observe_routes(pos_, l, B, spec_recording_, ba_.top_e_all.data(), K);\n"
)
STATES = r"""
#include "qwen4exp.hpp"
int main(int argc, char **argv) {
    if (argc != 5) return 2;
    qc::ThreadPool pool(4);
    qc::EngineOptions o;
    o.override_k = 6;
    o.moe_spec_budget = -1;
    o.moe_eq4 = o.kv_k8v4 = true;
    o.compute_mode = "cpu";
    o.vk_decode = false;
    o.max_ctx = 2048;
    o.ple_file = argv[2];
    qc::Qwen4ExpEngine e(argv[1], pool, o);
    auto &tok = e.tokenizer();
    auto p = tok.encode(std::string("<|im_start|>user\n") + argv[3] +
                        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    if (std::getenv("Q4_LAYER")) // An attention layer needs every token since the start, so take single steps.
        for (int id : p)
            e.step(id, true);
    else
        e.step_batch(p.data(), int(p.size()), int(p.size()) - 1);
    for (int i = 0, n = std::atoi(argv[4]); i < n; ++i) {
        auto &x = e.logits();
        const int id = int(std::max_element(x.begin(), x.end()) - x.begin());
        std::printf("%d ", id);
        observing() = i >= n - 8;
        e.step(id, true);
    }
    std::puts("");
}
"""


def build(core):
    """Copy the engine, add the observation points and compile both programs."""
    src = WORK / "core"
    src.mkdir(parents=True, exist_ok=True)
    for f in core.iterdir():
        if f.suffix in (".hpp", ".h") or f.name == "main.cpp":
            (src / f.name).write_bytes(f.read_bytes())
    text = (src / "qwen4exp.hpp").read_text()
    for mark, extra in PATCHES:
        if text.count(mark) != 1:
            raise ValueError(f"Expected one place for: {mark.strip()[:60]}")
        new = mark + extra if extra else BATCH + mark
        text = text.replace(mark, new)
    text = text.replace("#pragma once", "#pragma once\n#include <vector>" + HOOKS, 1)
    (src / "qwen4exp.hpp").write_text(text)
    (src / "states.cpp").write_text(STATES)
    flags = ["g++", "-std=c++20", "-O3", "-march=native", "-ffp-contract=off", "-w"]
    jobs = [
        subprocess.Popen(
            [*flags, "-I", src, src / f"{a}.cpp", "-ldl", "-pthread", "-o", WORK / b]
        )
        for a, b in (("main", "server"), ("states", "states"))
    ]
    codes = [j.wait() for j in jobs]
    if any(codes):
        raise RuntimeError("The engine did not compile")


def clean(**extra):
    keep = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("Q4_", "QUANTA_", "TARKH_"))
    }
    return keep | {"TARKH_NO_VK": "1"} | extra


def conversations():
    """Yield (name, request settings, user turns). Every entry starts a new chat."""
    for row in json.loads((ROOT / "npu/prompts/chat.json").read_text()):
        yield row["id"], row["request"], [row["request"]["messages"][0]["content"]]
    talk = json.loads((ROOT / "npu/prompts/conversation.json").read_text())
    yield "visit", talk["request"], [t["content"] for t in talk["turns"]]
    code = json.loads((ROOT / "npu/prompts/coding.json").read_text())
    rows = code if isinstance(code, list) else code.get("requests", [])
    for row in rows:
        yield row["id"], row["request"], [row["request"]["messages"][0]["content"]]
    base = talk["request"] | {"temperature": 0, "max_tokens": 320}
    for cases in CASES.values():
        for name, prompt in cases.items():
            yield name, base, [prompt]


def ask(port, request, messages):
    body = request | {
        "messages": messages,
        "stream": False,
        "cache_prompt": len(messages) > 1,
    }
    body.pop("stream_options", None)
    call = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(call, timeout=900) as r:
        reply = json.load(r)
    return reply["choices"][0]["message"]["content"], reply.get("usage", {})


def record(weights, names, tag, port, threads, count):
    """Run the chosen chats on one server and note where each starts in the record."""
    out = WORK / f"routes-{tag}.bin"
    out.unlink(missing_ok=True)
    args = [
        WORK / "server", "--model", weights / M_COMPACT, "--ple-file", weights / PLE,
        "--threads", threads, "--ctx", 4096, "--compute-mode", "cpu", "--no-vk-decode",
        "--kv-k8v4", "--moe-eq4", "--k", count, "--moe-spec-budget", -1, "--spec-k", 7,
        "--draft-conf", 0.35, "--dflash2", weights / DRAFT, "--profile-detail",
        "--port", port,
    ]  # fmt: skip
    log = WORK / f"server-{tag}.log"
    with log.open("w") as sink:
        server = subprocess.Popen(
            ["nice", "-n", "10", *map(str, args)],
            stdout=sink,
            stderr=subprocess.STDOUT,
            env=clean(Q4_ROUTES=str(out)),
        )
    chats = []
    try:
        for _ in range(240):
            if server.poll() is not None:
                raise RuntimeError(f"Server stopped. See {log}")
            if "server listening" in log.read_text():
                break
            time.sleep(0.5)
        else:
            raise TimeoutError(f"Server not ready. See {log}")
        for name, request, turns in conversations():
            if name not in names:
                continue
            messages = []
            for i, turn in enumerate(turns):
                messages.append({"role": "user", "content": turn})
                start = out.stat().st_size if out.exists() else 0
                text, usage = ask(port, request, messages)
                messages.append({"role": "assistant", "content": text})
                chats.append(
                    {"chat": name, "turn": i, "start": start, "end": out.stat().st_size}
                    | {"usage": usage, "reply": text}
                )
                print(name, i, usage.get("completion_tokens"), flush=True)
                (WORK / f"routes-{tag}.json").write_text(json.dumps(chats, indent=1))
    finally:
        server.terminate()
        server.wait(20)


def states(weights, threads=4):
    prompt = CASES["development"]["python"]
    done = subprocess.run(
        [WORK / "states", weights / M_COMPACT, weights / PLE, prompt, "40"],
        env=clean(Q4_STATES=str(WORK / "states.bin")),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    ids = re.findall(r"\d+", done.stdout.splitlines()[-1])
    print(len(ids), "tokens, states in", WORK / "states.bin")


def attention(weights, layer=19):
    """Record the residual before and after one attention layer for every token of two prompts of about 600 tokens.

    The first is for tests. The second, on other subjects, is for calibration.
    """
    chat = json.loads((ROOT / "npu/prompts/chat.json").read_text())
    other = "\n\n".join(row["request"]["messages"][0]["content"] for row in chat)
    texts = {
        "": "Summarise this in three sentences.\n\n"
        + (ROOT / "docs/notes.md").read_text()[:2100],
        "-other": (other + "\n\n" + CASES["development"]["python"])[:2600],
    }

    def one(item):
        name, prompt = item
        path = WORK / f"states-{layer}{name}.bin"
        subprocess.run(
            [WORK / "states", weights / M_COMPACT, weights / PLE, prompt, "8"],
            env=clean(Q4_STATES=str(path), Q4_LAYER=str(layer)),
            capture_output=True,
            check=True,
            timeout=600,
        )
        return f"{path.name}: {path.stat().st_size // (2 * (16 + 4 * 8192))} tokens"

    with ThreadPoolExecutor(2) as pool:
        print("\n".join(pool.map(one, texts.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("build", "routes", "states", "attention", "list"))
    p.add_argument("--weights", type=Path)
    p.add_argument("--core", type=Path)
    p.add_argument("--chats", nargs="*", default=[])
    p.add_argument("--tag", default="all")
    p.add_argument("--port", type=int, default=18431)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--experts",
        type=int,
        default=6,
        help="experts per token. Qwen's own setting is 8",
    )
    a = p.parse_args()
    if a.step == "build":
        build(a.core)
    elif a.step == "states":
        states(a.weights)
    elif a.step == "attention":
        attention(a.weights)
    elif a.step == "list":
        for name, request, turns in conversations():
            print(name, request["max_tokens"], len(turns), turns[0][:70])
    else:
        record(a.weights, a.chats, a.tag, a.port, a.threads, a.experts)
