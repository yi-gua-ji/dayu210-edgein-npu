"""E5.3: inspect Qwen3_5GatedDeltaNet.forward signature and decode generated token IDs."""
import inspect
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
from tokenizers import Tokenizer

print("GDN.forward", inspect.signature(Qwen3_5GatedDeltaNet.forward))
tok = Tokenizer.from_file("/home/ycg/edgein/bf16/tokenizer.json")
for name, ids in [("single_core", [100, 279, 12, 17, 15, 22, 17, 220, 16]),
                  ("triple_core", [100, 264, 8, 15, 15, 15, 15, 16, 16])]:
    s = tok.decode(ids, skip_special_tokens=False)
    print(name, "ids=", ids, "text=", repr(s))
