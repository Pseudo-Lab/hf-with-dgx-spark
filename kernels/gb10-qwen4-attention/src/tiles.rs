//! Internal 16-byte loads, stores and FP32 operations for prompt kernels.
//! Shared addresses are in bytes. Global offsets count 32-bit words.
use core::arch::asm;

#[inline(always)]
pub(super) unsafe fn barrier() {
    asm!("bar.sync 0;", options(nostack));
}
#[inline(always)]
pub(super) unsafe fn st(base: u32, v: u32) {
    asm!("st.shared.u32 [{addr}],{x};",addr=in(reg32)base,x=in(reg32)v,options(nostack));
}
#[inline(always)]
pub(super) unsafe fn ld(base: u32) -> u32 {
    let x: u32;
    asm!("ld.shared.u32 {x},[{addr}];",addr=in(reg32)base,x=out(reg32)x,options(nostack));
    x
}
#[inline(always)]
pub(super) unsafe fn lv(base: u32) -> [u32; 4] {
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    asm!("ld.shared.v4.u32 {{{a},{b},{c},{d}}},[{addr}];",
        addr=in(reg32)base,a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,options(nostack));
    [a, b, c, d]
}
#[inline(always)]
pub(super) unsafe fn global(p: *const u32, off: u32) -> [u32; 4] {
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    asm!("ld.global.v4.u32 {{{a},{b},{c},{d}}},[{addr}];",
        addr=in(reg64)p.add(off as usize),a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,options(nostack,readonly,pure));
    [a, b, c, d]
}
#[inline(always)]
pub(super) unsafe fn save(p: *mut u32, i: u32, y: [f32; 4]) {
    asm!("st.global.v4.f32 [{addr}],{{{a},{b},{c},{d}}};",addr=in(reg64)p.add(i as usize),a=in(reg32)y[0],b=in(reg32)y[1],c=in(reg32)y[2],d=in(reg32)y[3],options(nostack));
}
#[inline(always)]
pub(super) unsafe fn fma(a: f32, b: f32, c: f32) -> f32 {
    let v: f32;
    asm!("fma.rn.f32 {v},{a},{b},{c};",a=in(reg32)a,b=in(reg32)b,c=in(reg32)c,v=out(reg32)v,options(nomem,nostack,pure));
    v
}
#[inline(always)]
pub(super) unsafe fn get4(p: *const u32, i: u32) -> [f32; 4] {
    global(p, i).map(f32::from_bits)
}
#[inline(always)]
pub(super) unsafe fn recv(addr: u32) -> [f32; 4] {
    lv(addr).map(f32::from_bits)
}
#[inline(always)]
pub(super) unsafe fn store4(addr: u32, x: [u32; 4]) {
    asm!("st.shared.v4.u32 [{p}], {{{a},{b},{c},{d}}};",p=in(reg32)addr,a=in(reg32)x[0],b=in(reg32)x[1],c=in(reg32)x[2],d=in(reg32)x[3],options(nostack));
}
