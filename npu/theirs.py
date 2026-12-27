"""The two public prompts of the MobiInfer project that converse.py measures, from a pinned version."""

import argparse
import hashlib
import json
import re
import subprocess
import textwrap
from pathlib import Path

REV = "5a84d8b05bcd2630003925e96ad16e1e8656ce90"
RUNNER = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/BenchmarkRunner.kt"
RAIN = "bench/prompts/rain.txt"
HASHES = {
    RUNNER: "c74327e1ad03924c673d44839c6677474a2c83482a64262899170be669e72282",
    RAIN: "49d17e2ecabeaf070097f003431a606bb1eabc58077b4708e8f3b6e86ff6760b",
}
# The exact UTF-8 JSON emitted by this file with the two pinned inputs.
PROMPT_IDS = ("mobi_app", "mobi_rain", "local_zh_code")
PROMPT_DIGEST = "5d207b8fea7f2615b4d7ae6f74bca4eb7010339490af677933777c881e1f208c"


def check_prompts(path):
    if (
        not path.is_file()
        or hashlib.sha256(path.read_bytes()).hexdigest() != PROMPT_DIGEST
    ):
        raise ValueError(
            "Recreate the three prompts with theirs.py from the pinned checkout"
        )
    return path


# A local prompt in the same broad category as the reported Chinese coding row.
# The published table does not identify its request.
CODE = """用 Python 实现一个函数 merge_ranges(ranges)，合并重叠的闭区间。
输入是无序的整数二元组列表，包含的区间可能重复或互相嵌套。
返回按起点排序的新列表，不要改动输入。请给出函数、三个简短的断言和一句话的复杂度分析。"""


def source(repo, path):
    raw = subprocess.check_output(["git", "-C", repo, "show", f"{REV}:{path}"])
    if hashlib.sha256(raw).hexdigest() != HASHES[path]:
        raise ValueError(f"Unexpected benchmark source {path}")
    return raw.decode()


def workload(runner, rain):
    match = re.search(
        r'val BENCHMARK_PROMPT: String = """(.*?)""".trimIndent\(\)', runner, re.DOTALL
    )
    if not match or "const val TARGET_DECODE_TOKENS = 64" not in runner:
        raise ValueError("Unexpected Android benchmark format")
    prompt = textwrap.dedent(match[1]).strip()
    return [
        {
            "id": name,
            "request": {
                "messages": [{"role": "user", "content": content}],
                "max_tokens": length,
                "cache_prompt": False,
                "temperature": 0,
                "seed": 42,
                "stream": True,
                "stream_options": {"include_usage": True},
                "reasoning_effort": "none",
                "chat_template_kwargs": {
                    "enable_thinking": False,
                    "think": False,
                    "effort": "none",
                    "reasoning_effort": "none",
                },
            },
        }
        for name, content, length in (
            ("mobi_app", prompt, 64),
            ("mobi_rain", rain.strip(), 128),
            ("local_zh_code", CODE, 256),
        )
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = workload(source(args.repo, RUNNER), source(args.repo, RAIN))
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
