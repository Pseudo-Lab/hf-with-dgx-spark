"""Single-process GB10 measurement. Run via run.sh, outside the source tree."""
import sys, json, time, hashlib, re, importlib.metadata as md, statistics
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.integrations.hub_kernels import get_kernel_mapping_transformers

name="Qwen/Qwen3.6-27B"
revision="1cda14dd71a3f47115850eb790f416f165da1cb5"
order=int(sys.argv[1])
arm=('fla','atlas','atlas','fla')[order-1]
atlas="7f064fcd95d78738918f1f52894699e6566249c3"
assert torch.cuda.get_device_capability(0)==(12,1)
mapping=get_kernel_mapping_transformers()['Qwen3_5GatedDeltaNet']
entries=[d for d in mapping if getattr(d,'type',None)=='cuda']
assert len(entries)==1
if arm=='fla':
    del mapping[entries[0]]
model=AutoModelForCausalLM.from_pretrained(name,revision=revision,device_map='cuda:0',dtype=torch.bfloat16,use_kernels=True).eval()
conf=model.config.get_text_config()
indices=[i for i,typ in enumerate(conf.layer_types) if typ=='linear_attention']
assert len(indices)==48
counts=Counter()
def trace(frame,event,arg):
    if event!='call': return
    code=frame.f_code
    if code.co_name not in ('forward','chunk_gated_delta_rule','_gdn_run'):return
    path=code.co_filename
    if 'layers.py' not in path and 'chunk.py' not in path:return
    sha=re.search(r'[a-f0-9]{40}',path)
    if sha: counts[(sha.group(),code.co_name)]+=1
def check(cache,length):
    for idx in indices:
        layer=cache.layers[idx]
        for attr in ('conv_states','recurrent_states'):
            value=getattr(layer,attr)
            if isinstance(value,(dict,tuple,list)):value=value[0]
            if value is None: raise ValueError((attr,idx,length))
        assert cache.get_seq_length(idx)==length,(idx,length,cache.get_seq_length(idx))
def ids(n):
    return torch.randint(10,min(conf.vocab_size,30000),(1,n),generator=torch.Generator().manual_seed(1+n)).to(model.device)
def step(x,cache=None,enable=False):
    return model(input_ids=x,use_cache=enable,past_key_values=cache,logits_to_keep=1)
@torch.inference_mode()
def measure():
    x=ids(520)
    out=step(x[:,:512],enable=True)
    check(out.past_key_values,512)
    for i in range(512,520):
        out=step(x[:,i:i+1],out.past_key_values,True)
        check(out.past_key_values,i+1)
    a=out.logits.float()
    b=step(x).logits.float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    cache_result=dict(layers=48,decode_steps=8,seq_len=520,max_abs=(a-b).abs().max().item(),top1_same=bool(a.argmax()==b.argmax()),kl=torch.nn.functional.kl_div(b.log_softmax(-1),a.softmax(-1),reduction='sum').item())
    print(arm,cache_result,flush=True)
    del out
    for n in (512,2048,8192):
        x=ids(n)
        for _ in range(2):step(x)
        counts.clear()
        sys.setprofile(trace)
        try: ref=step(x).logits
        finally:sys.setprofile(None)
        actual=[sha for (sha,fn),v in counts.items() if v==48 and ((arm=='atlas' and sha==atlas and fn=='_gdn_run') or (arm=='fla' and fn=='chunk_gated_delta_rule'))]
        if len(actual)!=1:raise RuntimeError('Unverified kernel calls: '+str(counts))
        elapsed=[]
        for _ in range(5):
            torch.cuda.synchronize(model.device)
            t=time.perf_counter_ns()
            y=step(x)
            torch.cuda.synchronize(model.device)
            elapsed.append((time.perf_counter_ns()-t)/1e6)
            if not torch.equal(y.logits,ref):raise RuntimeError('Logits differ from traced forward')
        torch.save(ref.float().cpu(),f'{order}-{n}.pt')
        row=dict(model=name,revision=revision,mode=arm,run_order=order,input_tokens=n,seed=1+n,times_ms=elapsed,kernel_revision=actual[0],calls=48,cache_check=cache_result,versions={k:md.version(k) for k in ['torch','transformers','kernels','triton']},gpu=torch.cuda.get_device_name(),input_hash=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest())
        with open('results.jsonl','a') as f:print(json.dumps(row,allow_nan=False),file=f)
        print(order,arm,n,statistics.median(elapsed),flush=True)
measure()
