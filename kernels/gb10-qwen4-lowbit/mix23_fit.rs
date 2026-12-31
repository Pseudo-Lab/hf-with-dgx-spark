//! Full, weight-only CPU audit of fixed CUDA tables. Each invocation
//! consumes one projection in expert order. Keep only errors and digests.
use std::io::{self, Read, Write};
use std::process::{Command, Stdio};

// The optional radix study evaluates the 64, 76, 84 and 90 active
// candidates in one streaming pass. Each bank starts at a multiple of
// sixteen, so the original per-position Walsh signs stay unchanged.
#[cfg(radix)]
const BANKS: [(usize, usize); 4] = [(0, 64), (64, 76), (144, 84), (240, 90)];
#[cfg(radix)]
const N: usize = 336;
#[cfg(not(radix))]
const BANKS: [(usize, usize); 3] = [(0, 16), (16, 16), (32, 128)];
#[cfg(not(radix))]
const N: usize = 160;
const B: usize = BANKS.len();
const BLOCK: usize = 1024 * 1024;

struct Dict {
    levels: [[f32; 4]; N],
    picks: Vec<[u8; N]>,
    error: Vec<[f32; N]>,
}

fn row(t: usize, j: usize) -> usize {
    if !cfg!(radix) && t < 16 {
        t
    } else {
        t ^ ((((t >> 1) & j).count_ones() as usize) & 1)
    }
}

fn as_float(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

impl Dict {
    fn read(path: &str) -> Self {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(bytes.len(), N * 8);
        let levels = std::array::from_fn(|t| {
            std::array::from_fn(|s| {
                let offset = 8 * t + 2 * s;
                let x = as_float(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]));
                assert!(x.abs() <= 8.);
                x
            })
        });
        // Tables for each of the eight within-lane positions keep the
        // candidate loop contiguous. No reduction across candidates.
        let mut picks = vec![[0u8; N]; 65536];
        let mut error = vec![[0f32; N]; 8 * 65536];
        for q in 0..65536 {
            let x = as_float(q as u16);
            if x.abs() <= 8. {
                let mut best = [f32::INFINITY; N];
                for t in 0..N {
                    for s in 0..4 {
                        let delta = x - levels[t][s];
                        if delta * delta < best[t] {
                            picks[q][t] = s as u8;
                            best[t] = delta * delta;
                        }
                    }
                }
                for j in 0..8 {
                    let dst = &mut error[(j << 16) + q];
                    for t in 0..N {
                        dst[t] = best[row(t, j)];
                    }
                }
            }
        }
        Self {
            levels,
            picks,
            error,
        }
    }

    #[inline(always)]
    fn encoding(&self, values: [usize; 8], stats: &mut Stats) -> [u32; B] {
        let rows: [&[f32; N]; 8] = std::array::from_fn(|j| &self.error[(j << 16) + values[j]]);
        let mut bits = [0u32; N];
        for (k, dst) in bits.iter_mut().enumerate() {
            let c = rows[0][k]
                + rows[1][k]
                + rows[2][k]
                + rows[3][k]
                + rows[4][k]
                + rows[5][k]
                + rows[6][k]
                + rows[7][k];
            *dst = c.to_bits();
        }
        // Nonnegative squared error sums have the same floating and unsigned
        // ordering. Select the first table and symbol on every tie.
        let mut words = [0; B];
        for (j, q) in values.into_iter().enumerate() {
            let x = f64::from(as_float(q as u16));
            stats.energy[j] += x * x;
        }
        for (b, (start, width)) in BANKS.into_iter().enumerate() {
            let end = start + width;
            let scores = &bits[start..end];
            let low = *scores.iter().min().unwrap();
            let table = scores.iter().position(|&v| v == low).unwrap();
            let mut code = 0;
            for (j, q) in values.into_iter().enumerate() {
                let t = row(table + start, j);
                let s = self.picks[q][t] as usize;
                code |= ((s | (((table >> j) & 1) << 3)) as u32) << (4 * j);
                let d = f64::from(as_float(q as u16)) - f64::from(self.levels[t][s]);
                stats.loss[b][j] += d * d;
            }
            words[b] = code;
        }
        words
    }

    fn run(&self, raw: &[u8]) -> Record {
        let mut stats = Stats::default();
        let mut streams = std::array::from_fn(|_| Vec::with_capacity(raw.len() / 4));
        for part in raw.chunks_exact(64) {
            for lane in 0..4 {
                let group = std::array::from_fn(|j| {
                    let p = 2 * (lane * 2 + (j / 2) * 8 + j % 2);
                    let w = u16::from_le_bytes([part[p], part[p + 1]]);
                    assert!(w & 32767 <= 0x4100);
                    w as usize
                });
                let words = self.encoding(group, &mut stats);
                for (s, w) in streams.iter_mut().zip(words) {
                    s.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        Record { stats, streams }
    }
}

#[derive(Default)]
struct Stats {
    energy: [f64; 8],
    loss: [[f64; 8]; B],
}
struct Record {
    stats: Stats,
    streams: [Vec<u8>; B],
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 4);
    let blocks = args[2].parse::<usize>().unwrap();
    let threads = args[3].parse::<usize>().unwrap();
    assert!((1..=1024).contains(&blocks) && (1..=16).contains(&threads));
    let dict = Dict::read(&args[1]);
    let mut hashes: Vec<_> = (0..=B)
        .map(|_| {
            Command::new("sha256sum")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    let mut raw = vec![0u8; threads * 8 * BLOCK];
    let mut energy = 0f64;
    let mut loss = [0f64; B];
    let mut input = io::stdin().lock();
    for first in (0..blocks).step_by(8 * threads) {
        let n = (blocks - first).min(threads * 8) * BLOCK;
        input.read_exact(&mut raw[..n])?;
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = raw[..n]
                .chunks(8 * BLOCK)
                .map(|x| scope.spawn(|| dict.run(x)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        hashes[0].stdin.as_mut().unwrap().write_all(&raw[..n])?;
        for entry in results {
            energy += entry.stats.energy.into_iter().sum::<f64>();
            for (j, stream) in entry.streams.iter().enumerate() {
                loss[j] += entry.stats.loss[j].into_iter().sum::<f64>();
                hashes[1 + j].stdin.as_mut().unwrap().write_all(stream)?;
            }
        }
    }
    print!("{energy}");
    for score in loss {
        print!(" {score}");
    }
    println!();
    for mut hash in hashes {
        drop(hash.stdin.take());
        let value = hash.wait_with_output()?;
        assert!(value.status.success());
        let s = std::str::from_utf8(&value.stdout).unwrap();
        println!("{}", &s[..64]);
    }
    Ok(())
}
