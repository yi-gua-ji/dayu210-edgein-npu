"""E7.6-B: export StateHead weights as raw float32 binaries for C inference."""
import os
from safetensors.torch import load_file
OUT = "/home/ycg/edgein/e76_state_weights"
os.makedirs(OUT, exist_ok=True)
sd = load_file("/home/ycg/edgein/bf16/model-duplex.safetensors")
RENAME = {
    "inp_0_weight": "inp0_w", "inp_0_bias": "inp0_b",
    "inp_1_weight": "inp1_w", "inp_1_bias": "inp1_b",
    "flag_weight": "flag", "since_weight": "since", "since_bc_weight": "since_bc",
    "out_0_weight": "out0_w", "out_0_bias": "out0_b",
    "out_1_weight": "out1_w", "out_1_bias": "out1_b",
}
n = 0
for k, v in sd.items():
    if k.startswith("state_head."):
        name = k[len("state_head."):].replace(".", "_")
        name = RENAME.get(name, name)
        v.float().numpy().tofile(f"{OUT}/{name}.bin")
        n += 1
print("E76 STATE HEAD EXPORTED", n, "tensors")
