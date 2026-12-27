"""The table of n-gram embeddings as the phone reads it, so that one read of flash brings a whole record.

usage: python npu/grams.py

Layer 1 looks up the last two and three tokens in a table of 160 million rows. The original takes 41 GB. This takes the 2-bit
version of RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2, 5.1 GiB, from TABLE in whole.py. Four rows share one record of 136 bytes: 128 of
codes and four FP16 scales. A page of 4,096 bytes holds 30 records, and none crosses into the next page.
"""

import numpy as np
import whole

RECORD, EACH = 136, 30


def main():
    raw, shards, *_ = whole.table()
    out = whole.FOLDER / "phone/grams.records"
    out.parent.mkdir(parents=True, exist_ok=True)
    left = np.empty((0, RECORD), np.uint8)  # Records that do not fill a page yet.
    with out.open("wb") as f:
        for number, shard in enumerate(shards):
            codes, scales = (raw[shard[k]["offset"] :][: shard[k]["nbytes"]] for k in ("packed", "s_row"))
            left = np.concatenate([left, np.concatenate([codes.reshape(-1, 128), scales.reshape(-1, 8)], 1)])
            last = number == len(shards) - 1
            pages = -(-len(left) // EACH) if last else len(left) // EACH
            now = left[: pages * EACH]
            page = np.zeros((pages, 4096), np.uint8)
            page[:, : EACH * RECORD] = np.pad(now, ((0, pages * EACH - len(now)), (0, 0))).reshape(pages, -1)
            page.tofile(f)
            left = left[pages * EACH :]
    print(f"{out}: {out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
