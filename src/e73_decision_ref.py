"""E7.3: DecisionHead offline reference and weight export for C verification."""
import os, sys, json, numpy as np, torch
from safetensors.torch import load_file
sys.path.insert(0, "/home/ycg/edgein")
from edgeinstant.runtime.decision import DecisionHead, DecisionArchitecture, position_features, choose_action, ACTIONS

OUT = "/home/ycg/edgein/e73_data"
os.makedirs(OUT, exist_ok=True)
cfg = json.load(open("/home/ycg/edgein/bf16/config.json"))["duplex_config"]["decision"]
arch = DecisionArchitecture(**cfg["architecture"])
sd = load_file("/home/ycg/edgein/bf16/decision.safetensors")
acoustic_width = sd["mixer.0.weight"].shape[1] - 2 * len(arch.layers) * arch.projection - 2
print("E73 ARCH", arch, "acoustic_width", acoustic_width)
head = DecisionHead(2 * 2048, arch, acoustic_width)
head.load_state_dict(sd, strict=True)
head.eval()

# Use the real E6 hidden states captured on the board (step 0, layers [8,10,12]).
e6_layers = [0, 8, 10, 12, 16, 23]
idx = [e6_layers.index(l) for l in arch.layers]
feat = np.fromfile("/home/ycg/edgein/e6_feat.bin", np.float32).reshape(-1, 6, 2048)
# Three captures (suffix / last_audio / first_audio) from three consecutive steps,
# padded by repeating the last available step when fewer than 3 steps exist.
steps = [feat[min(t, len(feat)-1), idx] for t in range(3)]  # each [3, 2048]
hidden = torch.tensor(np.stack(steps, axis=0).reshape(1, 3, 3, 2048), dtype=torch.float32)
pf = position_features(hidden)  # [1, 3, 3, 4096]
state = torch.tensor([[0.15, 0.25, 0.10, 0.05, 0.20, 0.15, 0.10, 0.05, 4.0, 3.0]], dtype=torch.float32)
playback = torch.tensor([0], dtype=torch.long)

with torch.inference_mode():
    logits = head(pf, state, playback)
    probs = head.probabilities(pf, state, playback)
    logits1 = head(pf, state, torch.tensor([1], dtype=torch.long))
    probs1 = head.probabilities(pf, state, torch.tensor([1], dtype=torch.long))
    print("LOGITS playback=0:", logits.numpy().round(6))
    print("PROBS  playback=0:", probs.numpy().round(6))
    print("LOGITS playback=1:", logits1.numpy().round(6))
    print("PROBS  playback=1:", probs1.numpy().round(6))
    print("ACTION ", choose_action(probs[0].numpy(), playing=False),
          choose_action(probs1[0].numpy(), playing=True))

np.array(hidden.reshape(-1), np.float32).tofile(f"{OUT}/hidden.bin")
np.array(pf.reshape(-1), np.float32).tofile(f"{OUT}/pf.bin")
np.array(state.reshape(-1), np.float32).tofile(f"{OUT}/state.bin")
np.array(logits.reshape(-1), np.float32).tofile(f"{OUT}/logits0.bin")
np.array(probs.reshape(-1), np.float32).tofile(f"{OUT}/probs0.bin")
np.array(logits1.reshape(-1), np.float32).tofile(f"{OUT}/logits1.bin")
np.array(probs1.reshape(-1), np.float32).tofile(f"{OUT}/probs1.bin")
# export raw weights in row-major float32 for C
for k, v in sd.items():
    np.array(v.float().numpy(), np.float32).tofile(f"{OUT}/{k.replace('.', '_')}.bin")
print("E73-REF-OK")
