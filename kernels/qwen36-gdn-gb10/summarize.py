import json,statistics as st,torch
rows=list(map(json.loads,open('results.jsonl')))
assert len(rows)==12
summary=[]
for n in (512,2048,8192):
    rr=[r for r in rows if r['input_tokens']==n]
    assert [r['run_order'] for r in rr]==[1,2,3,4]
    assert len({r['input_hash'] for r in rr})==1
    assert rr[0]['kernel_revision']==rr[3]['kernel_revision'] and rr[1]['kernel_revision']==rr[2]['kernel_revision']
    f,a,b,h=[st.median(r['times_ms']) for r in rr]
    results=[]
    for i,j in [(2,1),(3,4)]:
        x,y=[torch.load(f'{k}-{n}.pt',weights_only=True) for k in (i,j)]
        results.append(dict(top1_same=bool(x.argmax()==y.argmax()),max_abs=(x-y).abs().max().item(),kl=torch.nn.functional.kl_div(y.log_softmax(-1),x.softmax(-1),reduction='sum').item()))
    summary.append(dict(input_tokens=n,atlas_ms=(a+b)/2,fla_ms=(f+h)/2,reduction_pct=100*(1-(f+h)/(a+b)),pairs=[100*(1-f/a),100*(1-h/b)],checks=results))
print(json.dumps(summary,indent=2,allow_nan=False))
