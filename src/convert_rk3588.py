import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

from rkllm.api import RKLLM

modelpath = '/opt/models/qwen35-text'
llm = RKLLM()

ret = llm.load_huggingface(model=modelpath, model_lora=None, device='cuda', dtype='bfloat16',
                           custom_config=None, load_weight=True)
print('load_huggingface ->', ret)
if ret != 0:
    raise SystemExit(ret)

dataset = '/opt/rkllm/data_quant.json'
ret = llm.build(do_quantization=True, optimization_level=1, quantized_dtype='W8A8',
                quantized_algorithm='normal', target_platform='RK3588',
                num_npu_core=3, extra_qparams=None, dataset=dataset,
                hybrid_rate=0, max_context=4096)
print('build ->', ret)
if ret != 0:
    raise SystemExit(ret)

out = './EdgeIn-Omni-2B-thinker_W8A8_RK3588.rkllm'
ret = llm.export_rkllm(out)
print('export ->', ret, out)
if ret != 0:
    raise SystemExit(ret)
print('CONVERT_OK')

