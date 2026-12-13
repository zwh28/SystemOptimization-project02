"""Independent setup-cost probe, not mixed with stable formal measurements."""
import os
import time
from pathlib import Path

from qwenbench.common import read_json, write_json
from qwenbench.experiment import checked_data
from qwenbench.runtime import Runtime

cache=Path(os.environ['TRITON_CACHE_DIR'])
if cache.exists() and any(cache.iterdir()):
    raise RuntimeError('Need a fresh dedicated Triton cache; preserve the measurement cache')
cache.mkdir(parents=True,exist_ok=True)
config=read_json('configs/experiment.json')
config={**config,'performance_tokens':16}
spec={'name':'cold-kernel-probe','batch_size':1,'bucket':False,'delta':'fla','attention':'auto'}
runtime=Runtime(config,spec)
try:
    row=max(checked_data(config,'calibration'),key=lambda r:len(r['controlled_ids']))
    inputs=runtime.inputs([row],'performance')
    timings=[]
    import torch
    with torch.inference_mode():
        for _ in range(2):
            torch.cuda.synchronize()
            begin=time.perf_counter()
            output=runtime.generate(inputs,'performance',config)
            torch.cuda.synchronize()
            timings.append(time.perf_counter()-begin)
    import sys
    write_json(sys.argv[1],{'model_load_s':runtime.load_s,'first_call_s':timings[0],
               'same_shape_second_call_s':timings[1], 'input_tokens':inputs['input_ids'].shape[1],
               'output_tokens':16,'cache_dir':str(cache),'runtime':runtime.metadata(),
               'interpretation':'Fresh Triton-cache first call includes JIT and other initialization. Difference is not pure compiler time; neither call is used as a formal stable result.'})
finally:
    runtime.close()
