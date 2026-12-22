"""Generate candidate layouts for W3/P4 direct and 8-slot jobs."""

import json
import shutil
import sys
from pathlib import Path

base = Path(sys.argv[1])
out = Path("rust")
src = out / "src"
src.mkdir(parents=True, exist_ok=True)
for n in ("Cargo.toml", "Cargo.lock"):
    shutil.copyfile(base / n, out / n)
for f in (base / "src").glob("*.rs"):
    d = (
        f.read_text()
        .replace("#[no_mangle]", "")
        .replace('pub unsafe extern "ptx-kernel" fn', "unsafe fn")
    )
    if f.stem == "device":
        d = d.replace("mod mixed;", "mod probe;")
    (src / f.name).write_text(d)

mixed = (base / "src/mixed.rs").read_text()
head = mixed[: mixed.index("// The sorted prefill")]
body = mixed[mixed.index("macro_rules! mixed") : mixed.index("mixed!(mixed_up")]
body = body.replace("macro_rules! mixed {", "macro_rules! route {")
body = body.replace(
    "$w:literal)", "$w:literal,$pl:literal,$s:literal,$a:literal,$b:literal)"
)
body = body.replace("Packed::<false, false>", "Packed::<false, false, $pl>")
line = "compute::<$k, $m, $w>(x, data, id, offs, keys, y, mode);"
assert body.count(line) == 2
for p in ("$a", "$b"):
    body = body.replace(line, "run::<$k,$m," + p + ">(x,data,id,keys,y,mode);", 1)
body = body.replace("offs: *const u32,", "_offs: *const u32,")
calls = []
entries = {}
for layout in (False, True):
    for split in (0, 1, 2):
        for w3, p4 in ((1, 1), (1, 2), (2, 2), (1, 4)):
            if (split == 1 and p4 > 1) or (split == 2 and (w3 > 1 or layout)):
                continue
            key = f"h{int(layout)}{split}{w3}{p4}"
            entries[key] = [layout, split, w3, p4]
            for part, k, m in (("up", 2048, 1024), ("down", 512, 2048)):
                calls.append(
                    f"route!({key}_{part},{k},{m},1,{str(layout).lower()},{split},{w3},{p4});"
                )
# If split, call W3 then P4 with disjoint destinations on the same stream.
body = body.replace("if id >= count {", "if $s==2 || id >= count {").replace(
    "if id >= 256 - count {", "if $s==1 || id >= 256 - count {"
)
run = r"""
#[inline(always)]
unsafe fn run<const K:u32,const M:u32,const U:u32>(
    x:*const u32, data:impl Reader,e:u32,keys:*const i32,y:*mut u16,mode:u32
) {
    let t=_block_idx_x()*_block_dim_x()+_thread_idx_x();
    let lane=t%32;
    let l=lane%4;
    let row=lane/4;
    let r=t/32;
    let slot=_block_idx_y();
    let shared=data.prepare();
    let index=if mode==1 {ld(keys,1+row).max(0) as u32} else {slot};
    let first = (if K==2048 {index/8}else{index})*(K/2);
    let mut acc=[0.0f32;4];
    for block in 0..K/(128*U) {
        macro_rules! part {
            ($n:literal) => {{
                let i=U*block+$n;
                let g=(e*(M/16)+r)*(K/128)+i;
                data.visit::<K,M,1,false>(shared,g,lane,|j,w|{
                    let at=first+i*64+j*8+l;
                    acc=mma(w,ld(x,at),ld(x,at+4),acc);
                });
            }};
        }
        part!(0);
        if U>1 { part!(1); }
        if U>2 { part!(2);part!(3); }
    }
    if mode==1 {
        for k in 0..2 {
            let target=ld(keys,1+l*2+k);
            if target>=0 {
                let at=(target as u32*M+r*16+row) as usize;
                *y.add(at)=bf(acc[k as usize]);
                *y.add(at+8)=bf(acc[k as usize+2]);
            }
        }
    } else if l==0 {
        let at=(slot*M+r*16+row) as usize;
        *y.add(at)=bf(acc[0]);
        *y.add(at+8)=bf(acc[2]);
    }
}
"""
(src / "probe.rs").write_text(head + run + body + "\n".join(calls) + "\n")
Path("keys.json").write_text(json.dumps(entries, sort_keys=True) + "\n")
print(len(calls))
