"""E1: generate MatMul(M,K)x(K,N) ONNX and convert to RKNN FP16 / W8A8."""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from rknn.api import RKNN

OUT = "/home/ycg/edgein/e1-bench"
os.makedirs(OUT, exist_ok=True)
K, N = 2048, 6144
rng = np.random.default_rng(42)
W = rng.standard_normal((K, N)).astype(np.float32) * 0.02

for M in [64, 128, 256, 512]:
    A = helper.make_tensor_value_info("A", TensorProto.FLOAT, [M, K])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [M, N])
    w_init = numpy_helper.from_array(W, name="W")
    node = helper.make_node("MatMul", ["A", "W"], ["Y"])
    graph = helper.make_graph([node], "matmul_bench", [A], [Y], [w_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx_path = f"{OUT}/matmul_{M}.onnx"
    onnx.save(model, onnx_path)

    cal = f"{OUT}/cal_{M}"
    os.makedirs(cal, exist_ok=True)
    lines = []
    for i in range(4):
        x = rng.standard_normal((M, K)).astype(np.float32) * 0.02
        p = f"{cal}/c{i}.npy"
        np.save(p, x)
        lines.append(p)
    cal_txt = f"{cal}/dataset.txt"
    open(cal_txt, "w").write("\n".join(lines) + "\n")

    for dtype in ["fp16", "w8a8"]:
        rknn = RKNN(verbose=False)
        if dtype == "fp16":
            rknn.config(target_platform="rk3588", float_dtype="float16")
            ret = rknn.load_onnx(onnx_path)
            ret = rknn.build(do_quantization=False)
        else:
            rknn.config(target_platform="rk3588", quantized_dtype="w8a8",
                        quantized_algorithm="normal")
            ret = rknn.load_onnx(onnx_path)
            ret = rknn.build(do_quantization=True, dataset=cal_txt)
        out = f"{OUT}/matmul_{M}_{dtype}.rknn"
        rknn.export_rknn(out)
        print(f"M={M} {dtype}: build={ret} size={os.path.getsize(out)/1e6:.1f}MB", flush=True)
        rknn.release()
print("E1-RKNN-DONE", flush=True)
