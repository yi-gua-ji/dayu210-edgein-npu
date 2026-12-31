"""E11.5 preparation: build official token sequences for the five promo timestamps."""
import json, os
from transformers import AutoTokenizer

ROOT = "/home/ycg/edgein"
VTOK = 64
ITEMS = [
    {"t": 3.0,   "question": "画面里是什么？"},
    {"t": 8.0,   "question": "手机是什么状态？"},
    {"t": 14.0,  "question": "展示了什么功能？"},
    {"t": 85.0,  "question": "铰链是什么材质？"},
    {"t": 100.0, "question": "这是什么设计？"},
]


def main():
    tok = AutoTokenizer.from_pretrained(ROOT + "/bf16", local_files_only=True, trust_remote_code=True)
    pre = tok.encode("<|im_start|>user\n<|vision_start|>", add_special_tokens=False)
    vis = [-1 - k for k in range(VTOK)]
    vis_end = tok.encode("<|vision_end|>", add_special_tokens=False)
    pre_ids = pre + vis + vis_end
    with open(ROOT + "/out/e115_pre.ids", "w") as f:
        f.write(" ".join(map(str, pre_ids)) + "\n")
    for i, it in enumerate(ITEMS):
        ask_ids = tok.encode(it["question"] + "<|im_end|>\n<|im_start|>assistant\n",
                             add_special_tokens=False)
        with open(ROOT + "/out/e115_ask_%d.ids" % i, "w") as f:
            f.write(" ".join(map(str, ask_ids)) + "\n")
        it["pre_ids"] = pre_ids
        it["ask_ids"] = ask_ids
        it["idx"] = i
        it["pixels"] = ROOT + "/out/e115_px_%ds.bin" % int(it["t"])
        print("ITEM", i, "t=", it["t"], "ask=", len(ask_ids), it["question"], flush=True)
    json.dump(ITEMS, open(ROOT + "/out/e115_plan.json", "w"), ensure_ascii=False, indent=1)
    print("PREPARE_OK pre=", len(pre_ids), flush=True)


if __name__ == "__main__":
    main()
