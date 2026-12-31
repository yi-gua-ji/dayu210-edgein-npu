"""E11.5 collect: assemble board capture stats/tokens/PCM into e115_results.json,
then drive e115_continuous_demo.py to render the continuous promo playback demo."""
import json, os, sys, re, subprocess
from transformers import AutoTokenizer

ROOT = "/home/ycg/edgein"
CAP = ROOT + "/out/e115_cap"
TS = [3, 8, 14, 85, 100]


def clean_answer(s):
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    s = s.replace("**", "").replace("###", "").replace("##", "").replace("`", "")
    s = re.sub(r"^\s*[-*]\s*", "", s, flags=re.M)
    s = re.sub(r"\s+", " ", s).strip()
    m = re.search(r"[。！？]", s)
    if m and 8 <= m.end() <= 70:
        s = s[:m.end()]
    return s[:80]


def main():
    plan = json.load(open(ROOT + "/out/e115_plan.json", encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(ROOT + "/bf16", local_files_only=True, trust_remote_code=True)
    items = []
    for i, p in enumerate(plan):
        sp = f"{CAP}/e115_stat_{i}.txt"
        tp = f"{CAP}/e115_tok_{i}.txt"
        pp = f"{CAP}/e115_pcm_{i}.wav"
        if not os.path.exists(sp) or not os.path.exists(tp):
            print("MISSING capture", i, sp, tp, flush=True)
            return 1
        kv = {}
        for ln in open(sp, encoding="utf-8"):
            if "=" in ln:
                k, v = ln.strip().split("=", 1)
                kv[k] = v
        ids = [int(x) for x in open(tp, encoding="utf-8").read().split() if x.strip().lstrip("-").isdigit()]
        answer = clean_answer(tok.decode(ids, skip_special_tokens=True))
        ptime = kv.get("ptime", "").split()[0] if kv.get("ptime") else "0"
        vtime = kv.get("vtime", "").split()[0] if kv.get("vtime") else "0"
        items.append({
            "t": p["t"],
            "question": p["question"],
            "answer": answer,
            "first_audio_ms": float(kv.get("first_audio_ms", 5000)),
            "vision_ms": float(vtime or 0),
            "prefill_ms": float(ptime or 0),
            "pcm": pp if os.path.exists(pp) else None,
        })
        print("ITEM", i, "t=", p["t"], "fa=", items[-1]["first_audio_ms"],
              "ans=", answer[:80], flush=True)
    res = ROOT + "/out/e115_results.json"
    json.dump(items, open(res, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    subprocess.run([sys.executable, ROOT + "/src/e115_continuous_demo.py", "--results", res], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
