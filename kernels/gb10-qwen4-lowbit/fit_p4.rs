//! Learn a fixed P4 table on a small panel of original BF16 weights only.
//! The 128 reconstruction values are the sole learned state. Codes keep
//! exactly four sign/magnitude bits. No text or activations enter this fit.
use std::env;
use std::fs;
const VALUES: usize = 6_553_600;
const PASSES: usize = 16;
const GROUPS: usize = 4096 + 1024;
const PRIOR: f64 = 64.0;

pub(crate) type Grid = [[f32; 8]; 16];

pub(crate) fn initial() -> Grid {
    [
        12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 80, 112, 160,
    ]
    .map(|s| [4, 12, 20, 29, 40, 52, 68, 90].map(|g| bf((s * g) as f32 / 65536.0)))
}
pub(crate) fn bf(x: f32) -> f32 {
    let raw = x.to_bits();
    f32::from_bits((raw + 0x7fff + ((raw >> 16) & 1)) & 0xffff0000)
}
pub(crate) fn float(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

#[derive(Clone, Copy)]
pub(crate) struct Entry {
    cost: f32,
    extra: f32,
    code: u8,
    flip: u8,
}
fn make_entry(x: f32, grid: &[f32; 8]) -> Entry {
    let mut best = [(f32::INFINITY, 0u8); 2];
    for (bit, keys) in [[0u8, 2, 4, 6, 9, 11, 13, 15], [1u8, 3, 5, 7, 8, 10, 12, 14]]
        .into_iter()
        .enumerate()
    {
        for q in keys {
            let y = grid[(q & 7) as usize];
            let d = x - if q & 8 == 0 { y } else { -y };
            let cost = d * d;
            if cost < best[bit].0 {
                best[bit] = (cost, q);
            }
        }
    }
    let i = usize::from(best[1].0 < best[0].0);
    Entry {
        cost: best[i].0,
        extra: best[1 - i].0 - best[i].0,
        code: best[i].1,
        flip: best[0].1 ^ best[1].1,
    }
}
pub(crate) fn lookup(table: &Grid) -> Vec<[Entry; 16]> {
    (0..=0x4100)
        .map(|bits| std::array::from_fn(|i| make_entry(float(bits), &table[i])))
        .collect()
}

#[inline(always)]
fn encode(t: &[[Entry; 16]], x: &[u16; 32]) -> (usize, [u8; 32]) {
    let mut best = (f32::INFINITY, 0usize, [0u8; 32]);
    for s in 0..16 {
        let mut cost = 0f32;
        let mut codes = [0u8; 32];
        for j in 0..4 {
            let mut err = 0f32;
            let mut adjust = f32::INFINITY;
            let mut fix = 0;
            let mut mask = 0;
            let mut parity = (s >> j) as u8;
            for i in 0..8 {
                let col = j * 2 + (i / 2) * 8 + i % 2;
                let v = x[col];
                let e = t[(v & 32767) as usize][s];
                let q = e.code ^ if v > 32768 { 8 } else { 0 };
                err += e.cost;
                codes[col] = q;
                parity ^= q ^ (q >> 3);
                if e.extra < adjust {
                    adjust = e.extra;
                    fix = col;
                    mask = e.flip;
                }
            }
            if parity & 1 != 0 {
                codes[fix] ^= mask;
                err += adjust;
            }
            cost += err;
        }
        if cost < best.0 {
            best = (cost, s, codes);
        }
    }
    (best.1, best.2)
}

pub(crate) struct Stats {
    pub(crate) weight: f64,
    pub(crate) error: f64,
    pub(crate) reconstruction: f64,
    total: [[f64; 8]; 16],
    freq: [[usize; 8]; 16],
}
impl Stats {
    pub(crate) fn refine(&self, table: &Grid) -> Grid {
        let prior = initial();
        std::array::from_fn(|s| {
            let next = std::array::from_fn(|k| {
                let sum = self.total[s][k] + PRIOR * prior[s][k] as f64;
                bf((sum / (self.freq[s][k] as f64 + PRIOR)) as f32)
            });
            if next[0] > 0.0 && next.windows(2).all(|ab| ab[1] > ab[0]) {
                next
            } else {
                table[s]
            }
        })
    }
}
pub(crate) fn measure(data: &[[u16; 32]], t: &[[Entry; 16]], table: &Grid) -> Stats {
    let mut a = Stats {
        weight: 0.,
        error: 0.,
        reconstruction: 0.,
        total: [[0.; 8]; 16],
        freq: [[0; 8]; 16],
    };
    for x in data {
        let (s, codes) = encode(t, x);
        for (u, c) in x.iter().zip(codes) {
            let k = (c & 7) as usize;
            let v = float(*u) as f64;
            let v = if c & 8 != 0 { -v } else { v };
            let w = table[s][k] as f64;
            a.total[s][k] += v;
            a.freq[s][k] += 1;
            a.weight += v * v;
            a.error += (v - w) * (v - w);
            a.reconstruction += w * w;
        }
    }
    a
}
pub(crate) fn load(path: &str) -> Vec<[u16; 32]> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len(), 2 * VALUES);
    bytes
        .chunks_exact(64)
        .map(|row| {
            std::array::from_fn(|i| {
                let w = u16::from_le_bytes([row[2 * i], row[2 * i + 1]]);
                assert!(w & 32767 <= 0x4100);
                w
            })
        })
        .collect()
}
fn main() {
    let args: Vec<String> = env::args().collect();
    assert_eq!(args.len(), 4);
    let training = load(&args[1]);
    let validation = load(&args[2]);
    let mode: usize = args[3].parse().unwrap();
    assert!(mode < 3);
    let accept = |i: usize| match mode {
        0 => true,
        1 => i % GROUPS < 4096,
        _ => i % GROUPS >= 4096,
    };
    let rows: Vec<_> = training
        .iter()
        .enumerate()
        .filter(|(i, _)| accept(*i))
        .map(|(_, t)| *t)
        .collect();
    let mut grid = initial();
    for pass in 0..=PASSES {
        let dict = lookup(&grid);
        let result = measure(&rows, &dict, &grid);
        println!(
            "train {} {} {} {} {:.15}",
            mode,
            pass,
            rows.len(),
            result.weight,
            result.error / result.weight
        );
        if pass == 0 || pass == PASSES {
            let mut ew = 0.;
            let mut err = 0.;
            let mut energy = 0.;
            for (i, data) in validation.chunks_exact(GROUPS).enumerate() {
                for (j, part) in [&data[..4096], &data[4096..]].into_iter().enumerate() {
                    if mode != 0 && mode != j + 1 {
                        continue;
                    }
                    let row = measure(part, &dict, &grid);
                    println!(
                        "held {} {} {} {} {} {}",
                        mode,
                        pass,
                        2 * i + j,
                        row.weight,
                        row.error,
                        row.reconstruction
                    );
                    ew += row.weight;
                    err += row.error;
                    energy += row.reconstruction;
                }
            }
            println!(
                "total {} {} {} {:.15} {:.15}",
                mode,
                pass,
                ew,
                err / ew,
                energy / ew
            );
            for (j, row) in grid.iter().enumerate() {
                println!(
                    "levels {} {} {} {:?}",
                    mode,
                    pass,
                    j,
                    row.map(|v| v.to_bits() >> 16)
                );
            }
        }
        grid = result.refine(&grid);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_grid_is_even_at_halfway() {
        assert_eq!(bf(10080. / 65536.), 10112. / 65536.);
        assert_eq!(bf(10016. / 65536.), 9984. / 65536.);
        assert_eq!(bf(f32::from_bits(0x3f80_8000)), 1.);
        assert_eq!(bf(f32::from_bits(0x3f81_8000)), float(0x3f82));
    }

    #[test]
    fn encoded_scale_survives_sign_bits() {
        let grid = initial();
        let t = lookup(&grid);
        for base in 0..=0x4100u16 {
            let x =
                std::array::from_fn(|j| ((base + j as u16 * 9) % 0x4101) | ((j as u16 & 1) << 15));
            let (s, q) = encode(&t, &x);
            for j in 0..4 {
                let mut parity = 0;
                for i in 0..8 {
                    let c = q[j * 2 + i / 2 * 8 + i % 2];
                    assert!(c < 16);
                    parity ^= c ^ (c >> 3);
                }
                assert_eq!((parity & 1) as usize, (s >> j) & 1);
            }
        }
    }
}
