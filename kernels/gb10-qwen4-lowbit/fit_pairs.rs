//! Fit 16 mirrored codebooks for adjacent BF16 pairs with no calibration data.
//! Inside each 32-column span a lane owns the pairs at 2*l + 8*j.
//! One 4-bit book index and four 4- or 6-bit selectors cover eight values.
//! The CPU reference word uses one nibble per pair at 0..15, two more
//! selector bits per pair at 16..23, and the book index at 24..27.
//! High bits remain clear, including all of 16..23 at 2.5 bits.
#[allow(dead_code)]
#[path = "fit_p4.rs"]
mod p4;
use p4::{bf, float};
use std::env;

type Book<const K: usize> = [[[f32; 2]; K]; 16];
fn stream(file: &str) -> Vec<[[f32; 2]; 4]> {
    let blocks = p4::load(file);
    let mut out = vec![];
    for b in blocks {
        for l in 0..4 {
            out.push(std::array::from_fn(|j| {
                [float(b[2 * l + 8 * j]), float(b[2 * l + 8 * j + 1])]
            }));
        }
    }
    out
}
fn prior<const K: usize>(path: &str, mode: usize) -> Book<K> {
    let d = if K == 16 { 4 } else { 8 };
    assert_eq!(d * d, K);
    let b = std::fs::read(path).unwrap();
    assert_eq!(b.len(), 16 * d * 2);
    let read = |t: usize, k: usize| {
        let j = 2 * (t * d + k);
        float(u16::from_le_bytes([b[j], b[j + 1]]))
    };
    std::array::from_fn(|t| {
        std::array::from_fn(|k| {
            let (mut u, mut v) = (read(t, k % d), read(t, k / d));
            let i = t / 2;
            // Integer constants keep the seed independent of the host trigonometry library.
            const SC: [[i32; 2]; 8] = [
                [16148, 2772],
                [14128, 8297],
                [10287, 12752],
                [5120, 15564],
                [16368, 721],
                [15059, 6456],
                [11808, 11358],
                [7035, 14797],
            ];
            let [c, s] = if mode == 1 || mode == 3 {
                SC[i].map(|x| x as f32 / 16384.)
            } else {
                [1., 0.]
            };
            if mode == 2 || mode == 3 {
                let s = (i * 7451 + k * 7919 + 5477) % 113;
                u *= 1. + (s as f32 / 56. - 1.) * 0.25;
                v *= 1. + (((s * 171) % 113) as f32 / 56. - 1.) * 0.25;
            }
            if mode == 4 {
                v = -v;
            }
            [bf(u * c - v * s), bf(v * c + u * s)]
        })
    })
}
#[inline(always)]
fn closest<const K: usize>(x: &[f32; 2], book: &[[f32; 2]; K]) -> (usize, f32) {
    let mut dist = [0.; K];
    for i in 0..K {
        let dx = x[0] - book[i][0];
        let dy = x[1] - book[i][1];
        dist[i] = dx * dx + dy * dy;
    }
    let mut v = [f32::MAX; 8];
    let mut ids = [0; 8];
    for t in (0..K).step_by(8) {
        for i in 0..8 {
            if dist[t + i] < v[i] {
                v[i] = dist[t + i];
                ids[i] = t + i;
            }
        }
    }
    let mut at = 0;
    for i in 1..8 {
        if v[i] < v[at] || (v[i] == v[at] && ids[i] < ids[at]) {
            at = i
        }
    }
    (ids[at], v[at])
}
// Each squared pair distance is rounded to f32 before the four-term sum.
// Keep the lower index for both kinds of tie.
#[inline(always)]
fn encode<const K: usize>(x: &[[f32; 2]; 4], book: &Book<K>) -> (usize, [usize; 4]) {
    let mut best = (f32::MAX, 0, [0usize; 4]);
    for t in 0..16 {
        let mut cost = 0.;
        let mut ids = [0usize; 4];
        for p in 0..4 {
            let (q, e) = closest(&x[p], &book[t]);
            ids[p] = q;
            cost += e;
        }
        if cost < best.0 {
            best = (cost, t, ids)
        }
    }
    (best.1, best.2)
}

fn pass<const K: usize>(
    a: &[[[f32; 2]; 4]],
    book: &Book<K>,
    prior: &Book<K>,
    penalty: f64,
    mut dst: Option<&mut Vec<u8>>,
) -> (Book<K>, [f64; 3]) {
    let mut sums = [[[0.; 2]; K]; 8];
    let mut counts = [[0usize; K]; 8];
    let mut stats = [0.; 3];
    for x in a {
        let (t, ids) = encode(x, book);
        if let Some(out) = dst.as_mut() {
            let mut word = (t as u32) << 24;
            for (j, &id) in ids.iter().enumerate() {
                word |= ((id & 15) as u32) << (4 * j);
                word |= ((id >> 4) as u32) << (16 + 2 * j);
            }
            out.extend_from_slice(&word.to_le_bytes());
        }
        for (p, &code) in ids.iter().enumerate() {
            counts[t >> 1][code] += 1;
            for j in 0..2 {
                let w = x[p][j] as f64;
                let y = book[t][code][j] as f64;
                stats[0] += w * w;
                stats[1] += (w - y) * (w - y);
                stats[2] += y * y;
                sums[t >> 1][code][j] += if t & 1 == 0 { w } else { -w };
            }
        }
    }
    let next = std::array::from_fn(|t| {
        std::array::from_fn(|c| {
            std::array::from_fn(|i| {
                let mean = (sums[t >> 1][c][i] + penalty * prior[t & !1][c][i] as f64)
                    / (counts[t >> 1][c] as f64 + penalty);
                if t & 1 == 0 {
                    bf(mean as f32)
                } else {
                    -bf(mean as f32)
                }
            })
        })
    });
    (next, stats)
}
fn bytes<const K: usize>(g: &Book<K>) -> Vec<u8> {
    g.iter()
        .flatten()
        .flatten()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}
fn train<const K: usize>(a: &[String]) {
    assert_eq!(a.len(), 7);
    let mode: usize = a[3].parse().unwrap();
    assert!(mode < 5);
    let data = stream(&a[4]);
    let test = stream(&a[5]);
    let start = prior::<K>(&a[2], mode);
    let mut book = start;
    let mut winner = (f64::INFINITY, 0, start);
    for i in 0..=96 {
        let (next, st) = pass(&data, &book, &start, 2., None);
        if [0, 1, 4, 12, 24, 48, 72, 96].contains(&i) {
            let (_, z) = pass(&test, &book, &start, 2., None);
            let loss = z[1] / z[0];
            println!("loss {i} {} {}", st[1] / st[0], loss);
            if loss < winner.0 {
                winner = (loss, i, book);
            }
        }
        book = next;
    }
    let (_, step, g) = winner;
    println!("selected {step}");
    std::fs::write(&a[6], bytes(&g)).unwrap();
}

fn score<const K: usize>(a: &[String]) {
    assert_eq!(a.len(), 5);
    let b = std::fs::read(&a[2]).unwrap();
    assert_eq!(b.len(), 16 * K * 4);
    let book: Book<K> = std::array::from_fn(|t| {
        std::array::from_fn(|c| {
            std::array::from_fn(|j| {
                let i = (t * K + c) * 4 + j * 2;
                let w = u16::from_le_bytes([b[i], b[i + 1]]);
                assert!(w & 0x7fff <= 0x4100);
                float(w)
            })
        })
    });
    let values = stream(&a[3]);
    let mut words = Vec::with_capacity(values.len() * 4);
    for (l, layer) in values.chunks_exact(20480).enumerate() {
        for (op, matrix) in [&layer[..16384], &layer[16384..]].into_iter().enumerate() {
            let (_, s) = pass(matrix, &book, &book, 2., Some(&mut words));
            println!("matrix {} {} {} {}", l * 2 + op, s[0], s[1], s[2]);
        }
    }
    assert_eq!(words.len(), values.len() * 4);
    std::fs::write(&a[4], words).unwrap();
}

fn main() {
    let a: Vec<String> = env::args().skip(1).collect();
    match (a[0].as_str(), a[1].as_str()) {
        ("fit", "2") => train::<16>(&a),
        ("fit", "3") => train::<64>(&a),
        ("score", "2") => score::<16>(&a),
        ("score", "3") => score::<64>(&a),
        _ => panic!("Use fit or score with two or three selector bits"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ties() {
        let zero = [[[0f32; 2]; 16]; 16];
        assert_eq!(encode(&[[0.; 2]; 4], &zero), (0, [0; 4]));
        let mut row = [[4.; 2]; 64];
        row[12] = [0.; 2];
        row[17] = [0.; 2];
        assert_eq!(closest(&[1., 1.], &row), (12, 2.));
    }
    #[test]
    fn split_planes() {
        let mut grid = [[[1f32; 2]; 64]; 16];
        let x = [[2., 3.], [4., 5.], [6., 7.], [8., 9.]];
        for (i, c) in [1, 18, 35, 52].into_iter().enumerate() {
            grid[11][c] = x[i];
        }
        let mut out = vec![];
        let (_, s) = pass(&[x], &grid, &grid, 2., Some(&mut out));
        assert_eq!(s, [284., 0., 284.]);
        assert_eq!(out, vec![0x21, 0x43, 0xe4, 11]);
    }
}
