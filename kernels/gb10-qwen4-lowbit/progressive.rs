//! Weight-only 2/3/4-bit codes for Qwen4. A single two-bit plane holds
//! sign, coarse magnitude and the four check bits for a group of 32.
//! Two optional one-bit refinement planes never change those checks.
//! All arithmetic, candidate and group orders are fixed for CPU replay.
use std::{env, fs};
type Levels = [[[f32; 8]; 16]; 3];
const PASSES: usize = 16;
const VALUES: usize = 6_553_600;
const PRIOR: f64 = 64.0;
const WEIGHT: [[u32; 3]; 7] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [0, 1, 4],
    [1, 0, 16],
    [1, 4, 16],
    [1, 4, 64],
];
fn bf(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000)
}
fn initial() -> Levels {
    let scales = [
        12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 80, 112, 160,
    ];
    let books = [
        [13, 43, 0, 0, 0, 0, 0, 0],
        [7, 34, 20, 62, 0, 0, 0, 0],
        [4, 40, 20, 68, 12, 52, 29, 90],
    ];
    books.map(|b| scales.map(|s| b.map(|v| bf((s * v) as f32 / 65536.))))
}
fn real(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}
#[derive(Clone, Copy)]
struct Choice {
    lo: u8,
    swap: u8,
    loss: f32,
    penalty: f32,
}
fn magnitude(q: u8, k: usize) -> usize {
    q as usize & ((2 << k) - 1)
}
fn loss(x: f32, l: &Levels, w: [u32; 3], s: usize, q: u8) -> f32 {
    let mut cost = 0.0;
    for k in 0..3 {
        let y = l[k][s][magnitude(q, k)];
        let d = x - if q & 8 == 0 { y } else { -y };
        cost += (d * d) * w[k] as f32;
    }
    cost
}
fn choose(x: f32, l: &Levels, w: [u32; 3], s: usize) -> Choice {
    let mut best = [(f32::INFINITY, 0); 2];
    for q in 0..16u8 {
        let side = ((q ^ (q >> 3)) & 1) as usize;
        let c = loss(x, l, w, s, q);
        if c < best[side].0 {
            best[side] = (c, q);
        }
    }
    let a = usize::from(best[1].0 < best[0].0);
    Choice {
        lo: best[a].1,
        swap: best[a].1 ^ best[a ^ 1].1,
        loss: best[a].0,
        penalty: best[a ^ 1].0 - best[a].0,
    }
}
fn dictionary(l: &Levels, w: [u32; 3]) -> Vec<[Choice; 16]> {
    (0..=0x4100)
        .map(|x| std::array::from_fn(|s| choose(real(x), l, w, s)))
        .collect()
}
fn col(j: usize, i: usize) -> usize {
    j * 2 + (i / 2) * 8 + i % 2
}
fn encode(t: &[[Choice; 16]], x: &[u16; 32]) -> (usize, [u8; 32]) {
    let mut best = (f32::INFINITY, 0, [0; 32]);
    for s in 0..16 {
        let mut cost = 0f32;
        let mut codes = [0u8; 32];
        for j in 0..4 {
            let mut parity = (s >> j) as u8;
            let mut delta = (f32::INFINITY, 0, 0);
            let mut sum = 0f32;
            for i in 0..8 {
                let pos = col(j, i);
                let v = x[pos];
                let a = t[(v & 32767) as usize][s];
                let q = a.lo ^ if v > 32768 { 8 } else { 0 };
                codes[pos] = q;
                sum += a.loss;
                parity ^= q ^ (q >> 3);
                if a.penalty < delta.0 {
                    delta = (a.penalty, pos, a.swap);
                }
            }
            if parity & 1 != 0 {
                codes[delta.1] ^= delta.2;
                sum += delta.0;
            }
            cost += sum;
        }
        if cost < best.0 {
            best = (cost, s, codes);
        }
    }
    (best.1, best.2)
}
// The byte stream is [64-bit sign/coarse plane][32-bit refinements ...].
// Pack little-endian so taking the first 8, 12 or 16 bytes is sufficient.
fn pack(q: &[u8; 32]) -> u128 {
    let mut u = 0;
    for (i, &a) in q.iter().enumerate() {
        u |= ((a & 1 | (a >> 2) & 2) as u128) << (2 * i);
        u |= (((a >> 1) & 1) as u128) << (64 + i);
        u |= (((a >> 2) & 1) as u128) << (96 + i);
    }
    u
}
fn unpack(u: u128, k: usize) -> (usize, [u8; 32]) {
    let mut s = 0;
    let mut q = [0; 32];
    for j in 0..4 {
        for i in 0..8 {
            let p = col(j, i);
            let a = ((u >> (2 * p)) & 3) as u8;
            s ^= (((a ^ (a >> 1)) & 1) as usize) << j;
            let bit = |n| ((u >> n) & 1u128) as u8;
            q[p] = (a & 1)
                | ((a & 2) << 2)
                | if k > 0 { bit(64 + p) << 1 } else { 0 }
                | if k > 1 { bit(96 + p) << 2 } else { 0 };
        }
    }
    (s, q)
}

#[derive(Default)]
struct Stats {
    stream: Vec<u8>,
    n: usize,
    power: f64,
    err: [f64; 3],
    energy: [f64; 3],
    sums: [[[f64; 8]; 16]; 3],
    counts: [[[u32; 8]; 16]; 3],
}
impl Stats {
    fn refine(&self, original: &Levels, w: [u32; 3]) -> Levels {
        let mut levels = *original;
        for k in 0..3 {
            if w[k] == 0 {
                continue;
            }
            for s in 0..16 {
                for j in 0..(2 << k) {
                    let n = self.counts[k][s][j] as f64;
                    let a = self.sums[k][s][j] + PRIOR * original[k][s][j] as f64;
                    let v = bf((a / (n + PRIOR)) as f32);
                    if v > 0.0 {
                        levels[k][s][j] = v;
                    }
                }
            }
        }
        levels
    }
}
fn measure(data: &[[u16; 32]], t: &[[Choice; 16]], l: &Levels, w: [u32; 3], replay: bool) -> Stats {
    let mut r = Stats::default();
    for x in data {
        let (s, q) = encode(t, x);
        if replay {
            let packed = pack(&q).to_le_bytes();
            let bytes = if w[2] > 0 {
                16
            } else if w[1] > 0 {
                12
            } else {
                8
            };
            r.stream.extend_from_slice(&packed[..bytes]);
            for (k, &active) in w.iter().enumerate() {
                if active == 0 {
                    continue;
                }
                let end = 8 + 4 * k;
                let mut raw = [0; 16];
                raw[..end].copy_from_slice(&packed[..end]);
                let (restored, v) = unpack(u128::from_le_bytes(raw), k);
                assert_eq!(restored, s);
                assert_eq!(v, q.map(|a| a & (8 | ((2 << k) - 1))));
            }
        }
        for (v, a) in x.iter().zip(q) {
            let x = real(*v) as f64;
            let x = if a & 8 == 0 { x } else { -x };
            r.power += x * x;
            r.n += 1;
            for (k, &active) in w.iter().enumerate() {
                if active == 0 {
                    continue;
                }
                let m = magnitude(a, k);
                r.sums[k][s][m] += x;
                r.counts[k][s][m] += 1;
                let y = l[k][s][m] as f64;
                r.err[k] += (y - x) * (y - x);
                r.energy[k] += y * y;
            }
        }
    }
    r
}
fn load(path: &str) -> Vec<[u16; 32]> {
    let raw = fs::read(path).unwrap();
    assert_eq!(raw.len(), VALUES * 2);
    raw.chunks_exact(64)
        .map(|b| {
            std::array::from_fn(|i| {
                let x = u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
                assert!(x & 32767 <= 0x4100);
                x
            })
        })
        .collect()
}
fn main() {
    let args: Vec<_> = env::args().collect();
    assert_eq!(args.len(), 5);
    let mut buf = Vec::new();
    let train = load(&args[1]);
    let held = load(&args[2]);
    let w = WEIGHT[args[3].parse::<usize>().unwrap()];
    let original = initial();
    let mut levels = original;
    for step in 0..=PASSES {
        let t = dictionary(&levels, w);
        let stat = measure(&train, &t, &levels, w, false);
        println!("train {} {} {} {:?}", step, stat.n, stat.power, stat.err);
        if step < PASSES {
            levels = stat.refine(&original, w);
            continue;
        }
        for k in 0..3 {
            if w[k] > 0 {
                for s in 0..16 {
                    let codes = levels[k][s].map(|x| x.to_bits() >> 16);
                    println!("book {} {} {:?}", k + 2, s, &codes[..(2 << k)]);
                }
            }
        }
        for (i, layer) in held.chunks_exact(5120).enumerate() {
            for (j, x) in [&layer[..4096], &layer[4096..]].into_iter().enumerate() {
                let a = measure(x, &t, &levels, w, true);
                buf.extend_from_slice(&a.stream);
                println!(
                    "held {} {} {} {:?} {:?}",
                    i * 2 + j,
                    a.n,
                    a.power,
                    a.err,
                    a.energy
                );
            }
        }
    }
    fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&args[4])
        .and_then(|mut f| std::io::Write::write_all(&mut f, &buf))
        .unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bitplanes_are_nested() {
        for i in 0..32 {
            for b in 0..16u8 {
                let mut q = [0; 32];
                q[i] = b;
                let raw = pack(&q);
                let j = (i % 8) / 2;
                for k in 0..3 {
                    let mut buf = raw.to_le_bytes();
                    buf[8 + 4 * k..].fill(0);
                    let (s, word) = unpack(u128::from_le_bytes(buf), k);
                    assert_eq!(s, (((b ^ (b >> 3)) & 1) as usize) << j);
                    assert_eq!(word, q.map(|x| x & (8 | ((2 << k) - 1))));
                }
            }
        }
    }
    #[test]
    fn every_group_matches_independent_dynamic_program() {
        let l = initial();
        let cases = [
            [0u16; 32],
            [0x8000; 32],
            std::array::from_fn(|i| 0x3b00 + (i * 23) as u16 + if i % 3 == 1 { 32768 } else { 0 }),
        ];
        for w in WEIGHT {
            let t = dictionary(&l, w);
            for x in cases {
                let (s, q) = encode(&t, &x);
                assert_eq!(unpack(pack(&q), 2), (s, q));
                let calc = |i: usize, code| loss(real(x[i]), &l, w, s, code) as f64;
                let actual = (0..32).map(|i| calc(i, q[i])).sum::<f64>();
                let mut best = f64::INFINITY;
                for b in 0..16 {
                    let mut total = 0.;
                    for j in 0..4 {
                        let mut dp = [0., f64::INFINITY];
                        for i in 0..8 {
                            let mut dest = [f64::INFINITY; 2];
                            for c in 0..16u8 {
                                let cost = loss(real(x[col(j, i)]), &l, w, b, c) as f64;
                                let side = ((c & 1) ^ (c >> 3)) as usize;
                                for z in 0..2 {
                                    dest[z] = dest[z].min(dp[z ^ side] + cost);
                                }
                            }
                            dp = dest;
                        }
                        total += dp[(b >> j) & 1];
                    }
                    best = best.min(total);
                }
                assert!((actual - best).abs() < best * 1e-5 + 1e-12);
            }
        }
    }
}
