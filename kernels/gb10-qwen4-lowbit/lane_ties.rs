//! Independent CPU encoding of all Qwen4 expert weights.
//! Stream through one matrix at a time. Return aggregate counts and digests only.
use std::io::{self, Read, Write};
use std::process::{Command, Stdio};
const N: usize = 32;
const MB: usize = 1024 * 1024;
const CHUNK: usize = 4 * MB;
struct Book {
    loss: Vec<[f32; N]>,
    // Two 4-bit fields hold the lowest and highest symbol on a tie.
    symbols: Vec<[u8; N]>,
    levels: [[u16; 8]; N],
}
fn value(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

impl Book {
    fn load(path: &str) -> Self {
        let raw = std::fs::read(path).unwrap();
        assert_eq!(raw.len(), 16 * 12 * 2);
        let mut loss = vec![[0f32; N]; 65536];
        let mut symbols = vec![[0u8; N]; 65536];
        let mut levels = [[0u16; 8]; N];
        let mut bytes = raw.chunks_exact(2);
        for (t, arr) in levels.iter_mut().enumerate() {
            let n = if t < 16 { 4 } else { 8 };
            for y in arr.iter_mut().take(n) {
                let p = bytes.next().unwrap();
                *y = u16::from_le_bytes([p[0], p[1]]);
                assert!(value(*y).abs() <= 8.);
            }
        }
        for v in 0..65536 {
            if v & 0x7fff > 0x4100 {
                continue;
            }
            let x = value(v as u16);
            for t in 0..N {
                let n = if t < 16 { 4 } else { 8 };
                let mut low = f32::INFINITY;
                let mut first = 0u8;
                let mut last = 0u8;
                for (j, &level) in levels[t][..n].iter().enumerate() {
                    let d = x - value(level);
                    let err = d * d;
                    if err < low {
                        first = j as u8;
                        low = err;
                    }
                    if err == low {
                        last = j as u8
                    }
                }
                loss[v][t] = low;
                symbols[v][t] = first | (last << 4);
            }
        }
        Self {
            levels,
            loss,
            symbols,
        }
    }
    #[inline(always)]
    fn group(&self, x: [usize; 8], stats: &mut [[u64; 12]; 2]) -> [u32; 6] {
        let rows: [&[f32; N]; 8] = std::array::from_fn(|j| &self.loss[x[j]]);
        let mut left = [0u32; N];
        let mut pairs = [0u32; N];
        for t in 0..N {
            let a = rows[0][t] + rows[1][t];
            let (b, c, d, e, f, g) = (
                rows[2][t], rows[3][t], rows[4][t], rows[5][t], rows[6][t], rows[7][t],
            );
            left[t] = (a + b + c + d + e + f + g).to_bits();
            pairs[t] = ((a + (b + c)) + ((d + e) + (f + g))).to_bits();
        }
        // Scores are nonnegative and finite. Compare unsigned FP32 bits.
        let mut codes = [0; 6];
        for width in 0..2 {
            let start = 16 * width;
            let seq = &left[start..start + 16];
            let tree = &pairs[start..start + 16];
            let min = *seq.iter().min().unwrap();
            let other = *tree.iter().min().unwrap();
            let tag = seq.iter().position(|&v| v == min).unwrap();
            let high = seq.iter().rposition(|&v| v == min).unwrap();
            let pair = tree.iter().position(|&v| v == other).unwrap();
            let mut first = 0u32;
            let mut last = 0u32;
            let mut changes = [0usize; 4];
            let mut digits = 0usize;
            let mut balanced = 0u32;
            for j in 0..8 {
                let lookup = &self.symbols[x[j]];
                let a = lookup[start + tag];
                let b = lookup[start + high];
                let s = a & 15;
                let tree_symbol = lookup[start + pair] & 15;
                balanced |= u32::from(tree_symbol | ((((pair >> j) & 1) as u8) << 3)) << (4 * j);
                let u = b >> 4;
                first |= u32::from(s | ((((tag >> j) & 1) as u8) << 3)) << (4 * j);
                last |= u32::from(u | ((((high >> j) & 1) as u8) << 3)) << (4 * j);
                let v = self.levels[start + tag][s as usize];
                let unequal = |row: usize, index: u8| {
                    (v != self.levels[start + row][index as usize]) as usize
                };
                digits += (s != u) as usize;
                changes[0] += unequal(tag, a >> 4);
                changes[1] += unequal(high, b & 15);
                changes[2] += unequal(high, u);
                changes[3] += unequal(pair, lookup[start + pair] & 15);
            }
            codes[3 * width] = first;
            codes[3 * width + 1] = last;
            codes[3 * width + 2] = balanced;
            let row = &mut stats[width];
            row[0] += (tag != high) as u64;
            row[1] += (pair != tag) as u64;
            row[2] += (first != last) as u64;
            row[3] += (digits != 0) as u64;
            for (p, n) in changes.into_iter().enumerate() {
                row[4 + 2 * p] += (n != 0) as u64;
                row[5 + 2 * p] += n as u64;
            }
        }
        codes
    }
    fn block(&self, buf: &[u8], offset: usize) -> ([[u64; 12]; 2], [Vec<u8>; 6], [Vec<usize>; 2]) {
        let mut stats = [[0u64; 12]; 2];
        let mut locations = [Vec::new(), Vec::new()];
        let mut words: [Vec<u8>; 6] = std::array::from_fn(|_| Vec::with_capacity(buf.len() / 4));
        assert_eq!(buf.len() % 64, 0);
        for (i, v) in buf.chunks_exact(64).enumerate() {
            for lane in 0..4 {
                let x = std::array::from_fn(|j| {
                    let i = 2 * (2 * lane + 8 * (j / 2) + j % 2);
                    let q = u16::from_le_bytes([v[i], v[i + 1]]);
                    assert!(q & 0x7fff <= 0x4100);
                    q as usize
                });
                let results = self.group(x, &mut stats);
                for b in 0..2 {
                    if results[3 * b] != results[3 * b + 2] {
                        locations[b].push(offset / 16 + i * 4 + lane);
                    }
                }
                for (stream, w) in words.iter_mut().zip(results) {
                    stream.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        (stats, words, locations)
    }
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 4);
    let book = Book::load(&args[1]);
    let bytes: usize = args[2].parse().unwrap();
    let jobs: usize = args[3].parse().unwrap();
    assert!(bytes % 64 == 0 && bytes > 0 && bytes <= 1024 * MB && (1..=12).contains(&jobs));
    let mut raw = vec![0u8; CHUNK * jobs];
    let mut hashes: Vec<_> = (0..7)
        .map(|_| {
            Command::new("sha256sum")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    let mut inputs = io::stdin().lock();
    let mut changed: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    let mut sums = [[0u64; 12]; 2];
    for offset in (0..bytes).step_by(raw.len()) {
        let n = raw.len().min(bytes - offset);
        inputs.read_exact(&mut raw[..n])?;
        let results = std::thread::scope(|scope| {
            let tasks: Vec<_> = raw[..n]
                .chunks(CHUNK)
                .enumerate()
                .map(|(idx, part)| {
                    let start = offset + idx * CHUNK;
                    let table = &book;
                    scope.spawn(move || table.block(part, start))
                })
                .collect();
            tasks
                .into_iter()
                .map(|t| t.join().unwrap())
                .collect::<Vec<_>>()
        });
        hashes[0].stdin.as_mut().unwrap().write_all(&raw[..n])?;
        for (stats, streams, sites) in results {
            for (all, more) in changed.iter_mut().zip(sites) {
                all.extend(more);
            }
            for (row, chunk) in sums.iter_mut().zip(stats) {
                for (value, x) in row.iter_mut().zip(chunk) {
                    *value += x;
                }
            }
            for (worker, stream) in hashes[1..].iter_mut().zip(streams) {
                worker.stdin.as_mut().unwrap().write_all(&stream)?;
            }
        }
    }
    println!("{sums:?}");
    println!("{changed:?}");
    for mut worker in hashes {
        drop(worker.stdin.take());
        let output = worker.wait_with_output()?;
        assert!(output.status.success());
        println!("{}", &std::str::from_utf8(&output.stdout).unwrap()[..64]);
    }
    Ok(())
}
