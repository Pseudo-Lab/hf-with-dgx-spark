"""Generate the 24 P4 implementations in a scratch Cargo package."""

import hashlib
import json
import shutil
from pathlib import Path

base = Path(__file__).resolve().parents[2]
out = Path("rust")
src = out / "src"
src.mkdir(parents=True, exist_ok=False)
for name in ("Cargo.toml", "Cargo.lock"):
    shutil.copyfile(base / name, out / name)


def get(n):
    return (base / "src" / (n + ".rs")).read_text()


d = get("device")
d = (
    d[: d.index("mod byteproj;")]
    + d[
        d.index("#[inline(always)]\nunsafe fn vector") : d.index(
            "#[inline(always)]\nunsafe fn save"
        )
    ]
)
ex = get("experts")
d += ex[
    ex.index("#[inline(always)]") : ex.index(
        "#[inline(always)]\npub(super) unsafe fn pair"
    )
].replace("pub(super) ", "")
s = get("microscale")
s = s[
    s.index("#[inline(always)]") : s.index(
        '#[no_mangle]\npub unsafe extern "ptx-kernel" fn p4_restore'
    )
]
s = (
    s[: s.index("#[inline(always)]\nunsafe fn lane_read")]
    + s[s.index("#[inline(always)]\npub(super) unsafe fn load_book") :]
)
planes = """    if _thread_idx_x()<16 {
        let i=_thread_idx_x();
        let [a,b,c,d]=vector(book,4*i);
        asm!("st.shared.u32 [{p}],{a}; st.shared.u32 [{p}+64],{b}; st.shared.u32 [{p}+128],{c}; st.shared.u32 [{p}+192],{d};",p=in(reg32)shared+i*4,a=in(reg32)a,b=in(reg32)b,c=in(reg32)c,d=in(reg32)d,options(nostack));
    }"""
pair = planes.replace(
    "st.shared.u32 [{p}],{a}; st.shared.u32 [{p}+64],{b}; st.shared.u32 [{p}+128],{c}; st.shared.u32 [{p}+192],{d};",
    "st.shared.v2.u32 [{p}],{{{a},{b}}}; st.shared.v2.u32 [{p}+128],{{{c},{d}}};",
).replace("shared+i*4", "shared+i*8")
shfl = """    let [p,q,r,s]={
        let a:u32; let b:u32; let c:u32; let d:u32;
        asm!("shfl.sync.idx.b32 {a},{x},{i},31,0xffffffff; shfl.sync.idx.b32 {b},{y},{i},31,0xffffffff; shfl.sync.idx.b32 {c},{x},{j},31,0xffffffff; shfl.sync.idx.b32 {d},{y},{j},31,0xffffffff;",a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,x=in(reg32)smem as u32,y=in(reg32)(smem>>32)as u32,i=in(reg32)i,j=in(reg32)(i+16),options(nomem,nostack));
        [a,b,c,d]
    };"""


def shader(tag, method, unroll, early):
    v = s.replace("p4_up", tag + "_up").replace("p4_down", tag + "_down")
    v = v.replace("let step = 4;", f"let step = {unroll};")
    v = (
        v[: v.index("        panel!(0);")]
        + "".join(f"        panel!({i});\n" for i in range(unroll))
        + v[v.index("\n    }\n\n    if mapped") :]
    )
    if method in ("planes", "pairs"):
        v = (
            v[: v.index("    if _thread_idx_x() < 32")]
            + (planes if method == "planes" else pair)
            + v[v.index('\n    asm!("bar.sync') :]
        )
        v = v.replace(
            "ld.shared.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",
            {
                "planes": "ld.shared.u32 {a},[{p}]; ld.shared.u32 {b},[{p}+64]; ld.shared.u32 {c},[{p}+128]; ld.shared.u32 {d},[{p}+192];",
                "pairs": "ld.shared.v2.u32 {{{a},{b}}},[{p}]; ld.shared.v2.u32 {{{c},{d}}},[{p}+128];",
            }[method],
        ).replace("smem+i*16", "smem+i*" + ("4" if method == "planes" else "8"))
    if method in ("global", "shuffle"):
        precode = (
            "book as u64"
            if method == "global"
            else "let t=_thread_idx_x() % 32;ld(book.cast::<u64>(),(t%16)*2+t/16)"
        )
        v = (
            v[: v.index("book: *const u32) -> u32 {")]
            + "book: *const u32) -> u64 {"
            + precode
            + "}\n"
            + v[v.index("#[inline(always)]\npub(super) unsafe fn values") :]
        )
        v = v.replace("smem: u32", "smem: u64")
        v = (
            v[: v.index("    let [p, q, r, s]")]
            + (
                "    let [p,q,r,s]=vector(smem as *const u32,i*4);"
                if method == "global"
                else shfl
            )
            + v[v.index("\n    let ctr =") :]
        )
    if early:
        v = v.replace("    let shared = load_book(book);\n", "")
        v = v.replace(
            "    let id = if mapped",
            "    let shared = load_book(book);\n    let id = if mapped",
        )
    return "mod " + tag + " {\nuse super::*;\n" + v + "\n}\n"


choices = []
for method in ("shared", "planes", "pairs", "shuffle", "global"):
    for unroll in (1, 2, 4, 8):
        choices.append((method, unroll, False))
for unroll in (1, 2, 4, 8):
    choices.append(("shared", unroll, True))
names = {}
for i, p in enumerate(choices):
    key = f"z{i:02}"
    names[key] = p
    d += shader(key, *p)
if (
    hashlib.sha256(d.encode()).hexdigest()
    != "24f64ab82b757ccef0a29778341f3f197820dcb6ea5676f839a955d573153af2"
):
    raise ValueError(
        "Unexpected CUDA Rust probe source. Use the revision from the report."
    )
(src / "device.rs").write_text(d)
Path("keys.json").write_text(json.dumps(names))
