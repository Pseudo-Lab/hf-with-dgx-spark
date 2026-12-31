//! CPU-only post-quantization experiment. No activations or text.
//! The caller checks every decoded BF16 word in a second implementation.
#[allow(dead_code)]
#[path = "fit_p4.rs"]
mod p4;
use p4::{bf, float};
use std::io::{self, Write};

fn sign(x: f32) -> f32 {
    if x < 0.0 {
        -1.0
    } else {
        1.0
    }
}

fn project(residual: &[f32], u: &mut [f32], v: &mut [f32]) {
    let mut col = vec![0f32; v.len()];
    for _ in 0..6 {
        col.fill(0.0);
        for (x, s) in residual.chunks_exact(v.len()).zip(&mut *u) {
            // Fixed order per column and per 16-stream dot product.
            let mut dots = [0f32; 16];
            for (a, b) in x.chunks_exact(16).zip(v.chunks_exact(16)) {
                for j in 0..16 {
                    dots[j] += a[j] * b[j];
                }
            }
            *s = sign(dots.iter().sum());
            for (c, a) in col.iter_mut().zip(x) {
                *c += *s * a;
            }
        }
        for (t, &y) in v.iter_mut().zip(&col) {
            *t = sign(y);
        }
    }
}

fn pack(signs: &[f32], out: &mut Vec<u8>) {
    assert_eq!(signs.len() % 8, 0);
    for part in signs.chunks_exact(8) {
        let mut w = 0u8;
        for (j, &x) in part.iter().enumerate() {
            w |= ((x > 0.) as u8) << j;
        }
        out.push(w);
    }
}

fn word(x: f32) -> u16 {
    (bf(x).to_bits() >> 16) as u16
}

fn step(
    residual: &mut [f32],
    decoded: &mut [f32],
    m: usize,
    k: usize,
    seed: &mut u32,
    factors: &mut Vec<u8>,
) {
    let mut u = vec![0f32; m];
    let mut v = vec![0f32; k];
    for a in &mut v {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *a = if *seed & 1 == 0 { -1. } else { 1. };
    }
    project(residual, &mut u, &mut v);
    let mut total = 0f64;
    for (x, &s) in residual.chunks_exact(k).zip(&u) {
        let mut partial = [0f64; 8];
        for (a, b) in x.chunks_exact(8).zip(v.chunks_exact(8)) {
            for j in 0..8 {
                partial[j] += (a[j] * b[j]) as f64;
            }
        }
        total += partial.iter().sum::<f64>() * f64::from(s);
    }
    let coeff = word((total / (m * k) as f64) as f32);
    pack(&u, factors);
    pack(&v, factors);
    factors.extend_from_slice(&coeff.to_le_bytes());
    let a = float(coeff);
    for ((x, y), &s) in residual
        .chunks_exact_mut(k)
        .zip(decoded.chunks_exact_mut(k))
        .zip(&u)
    {
        for j in 0..k {
            let delta = (a * s) * v[j];
            x[j] -= delta;
            y[j] += delta;
        }
    }
}

// Each bucket spends four bytes on a relative index and the original
// BF16 value. Use the longest buckets first. Break ties at the first index.
fn sparse(src: &[u16], base: &[u16], size: usize) -> (Vec<u8>, Vec<u16>) {
    let mut dst = base.to_vec();
    let mut pairs = Vec::with_capacity(size);
    let n = size / 4;
    assert!(n > 0 && n <= src.len() && src.len().div_ceil(n) <= 65536);
    let mut start = 0;
    for i in 0..n {
        let len = src.len() / n + usize::from(i < src.len() % n);
        let mut best = 0;
        let mut peak = -1f32;
        for j in 0..len {
            let p = start + j;
            let error = (float(src[p]) - float(base[p])).abs();
            if error > peak {
                peak = error;
                best = j;
            }
        }
        let index = start + best;
        pairs.extend_from_slice(&(best as u16).to_le_bytes());
        pairs.extend_from_slice(&src[index].to_le_bytes());
        dst[index] = src[index];
        start += len;
    }
    assert_eq!(start, src.len());
    pairs.resize(size, 0);
    (pairs, dst)
}

// Exact BF16 exceptions selected across the matrix. The header contains
// one count per 65536 weights. All page numbers are therefore implicit.
fn pages(src: &[u16], base: &[u16], size: usize) -> (Vec<u8>, Vec<u16>) {
    let mut dst = base.to_vec();
    assert_eq!(src.len() % 65536, 0);
    let mut counts = vec![0u16; src.len() / 65536];
    let capacity = (size - counts.len() * 2) / 4;
    assert!(capacity > 0 && capacity <= 65535);
    let mut order: Vec<u64> = src
        .iter()
        .zip(base)
        .enumerate()
        .map(|(i, (&a, &b))| {
            let e = (float(a) - float(b)).abs().to_bits();
            // Ascending unsigned keys give largest finite errors first, then
            // smallest linear index. No unstable tie breaking.
            (u64::from(!e) << 32) | i as u64
        })
        .collect();
    order.select_nth_unstable(capacity);
    let mut selected: Vec<_> = order[..capacity]
        .iter()
        .map(|&v| v as u32 as usize)
        .collect();
    selected.sort_unstable();
    for &index in &selected {
        counts[index >> 16] += 1;
    }
    let mut payload = Vec::with_capacity(size);
    for c in counts {
        payload.extend_from_slice(&c.to_le_bytes());
    }
    for index in selected {
        payload.extend_from_slice(&(index as u16).to_le_bytes());
        payload.extend_from_slice(&src[index].to_le_bytes());
        dst[index] = src[index];
    }
    payload.resize(size, 0);
    (payload, dst)
}

fn read(path: &str, count: usize) -> Vec<u16> {
    let raw = std::fs::read(path).unwrap();
    assert_eq!(raw.len(), 2 * count);
    raw.chunks_exact(2)
        .map(|c| {
            let w = u16::from_le_bytes([c[0], c[1]]);
            assert!(float(w).abs() <= 8.);
            w
        })
        .collect()
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    assert!(args.len() >= 6);
    let m = args[1].parse::<usize>().unwrap();
    let k = args[2].parse::<usize>().unwrap();
    assert!(matches!((m, k), (1024, 2048) | (2048, 512)));
    let src = read(&args[3], m * k);
    let base = read(&args[4], m * k);
    let mut x: Vec<f32> = src
        .iter()
        .zip(&base)
        .map(|(&a, &b)| float(a) - float(b))
        .collect();
    let mut y: Vec<_> = base.iter().copied().map(float).collect();
    let mut seed = 0x894dc00d;
    let mut factors = Vec::new();
    let mut rank = 0;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for arg in &args[5..] {
        let goal = arg.parse::<usize>().unwrap();
        assert!(goal > rank && goal <= 64);
        while rank < goal {
            step(&mut x, &mut y, m, k, &mut seed, &mut factors);
            rank += 1;
        }
        assert_eq!(factors.len(), rank * ((m + k) / 8 + 2));
        out.write_all(&factors)?;
        for &a in &y {
            out.write_all(&word(a).to_le_bytes())?;
        }
        for f in [sparse, pages] {
            let (pairs, dst) = f(&src, &base, factors.len());
            out.write_all(&pairs)?;
            for w in dst {
                out.write_all(&w.to_le_bytes())?;
            }
        }
    }
    out.flush()
}
