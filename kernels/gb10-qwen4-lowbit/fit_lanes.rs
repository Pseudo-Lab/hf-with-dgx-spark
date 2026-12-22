//! Fit BF16 tables on raw expert weights. No prompts or activations.
#[allow(dead_code)]
#[path = "fit_p4.rs"]
mod p4;
use p4::{bf, float};
use std::env;

fn signed_grid<const D: usize, const K: usize>(mode: usize) -> [[f32; D]; K] {
    std::array::from_fn(|t| {
        // Peaks rounded once to BF16. The initial curve is deliberately
        // fixed across all 40 layers and both projections.
        let peak = if mode == 0 {
            [
                0.013000000,
                0.014933079,
                0.017153603,
                0.019704315,
                0.022634315,
                0.026000000,
                0.029866157,
                0.034307206,
                0.039408631,
                0.045268629,
                0.052000000,
                0.059732314,
                0.068614411,
                0.078817261,
                0.090537259,
                0.104000000,
            ][t]
        } else {
            [
                0.013000000,
                0.017496703,
                0.023548815,
                0.031694355,
                0.042657439,
                0.057412655,
                0.077271703,
                0.104000000,
            ][t / 2]
        };
        let peak = bf(peak);
        let gap = if mode == 0 || mode == 4 {
            0.
        } else if mode == 1 {
            0.42
        } else {
            0.65
        };
        let a = if mode == 0 {
            0.65
        } else if mode == 4 || mode == 3 {
            if t % 2 == 1 {
                0.25
            } else {
                1.0
            }
        } else {
            0.75
        };
        std::array::from_fn(|i| {
            let x = (2. * i as f32 - D as f32 + 1. + gap) / (D - 1) as f32;
            let x = (1. - a) * x + a * (0.65 * x + 0.35 * x * x * x);
            bf(peak
                * if mode != 0 && mode != 4 && t % 2 == 1 {
                    -x
                } else {
                    x
                })
        })
    })
}
// Tags t and t^1 form a mirror pair. Walsh mode uses the parity of
// (t/2) & j at coordinate j to choose which row supplies the value.
// Never change the order of the eight FP32 scores or first-minimum ties.
// The eight columns may use the same row (0), the Walsh pattern
// above (1) or all 128 even-parity sign patterns (2). In the last
// case set the first sign from bit zero, XOR the other six tag bits
// into positions 1..6, and choose the last sign by parity.
#[inline(always)]
fn row<const PATTERN: u8>(t: usize, j: usize) -> usize {
    let x = t >> 1;
    t ^ match PATTERN {
        0 => 0,
        1 => (x & j).count_ones() as usize & 1,
        2 => match j {
            0 => 0,
            1..=6 => (x >> (j - 1)) & 1,
            7 => x.count_ones() as usize & 1,
            _ => unreachable!(),
        },
        _ => unreachable!(),
    }
}

fn measure<const D: usize, const K: usize>(
    data: &[u16],
    w: usize,
    g: &[[f32; D]; K],
    prior: &[[f32; D]; K],
    mode: usize,
) -> (f64, [[f32; D]; K]) {
    update::<D, K, 0>(data, w, g, prior, mode)
}

// Each sign rule either preserves or swaps the two columns of each
// mirror pair. Select four scores in parallel and keep the eight FP32
// additions in their original order. The input comes from finite BF16
// weights and levels bounded by 8, so every error is finite.
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(scalar_scores)))]
#[inline(always)]
fn parallel<const K: usize>(cost: &[[f32; K]], group: &[u16], flips: &[[u32; K]; 8]) -> usize {
    use std::arch::aarch64::*;
    assert_eq!(K, 128);
    let src: [&[f32; K]; 8] = std::array::from_fn(|j| &cost[group[j] as usize]);
    let mut values = [0f32; K];
    // SAFETY: 32 blocks of four f32/u32 values. Each row has exactly
    // 128 elements. Loads and stores have no alignment requirement.
    let best = unsafe {
        let mut low = vdupq_n_f32(f32::INFINITY);
        for block in 0..32 {
            let i = block * 4;
            let mut score = vdupq_n_f32(0.);
            for j in 0..8 {
                let x = vld1q_f32(src[j].as_ptr().add(i));
                let m = vld1q_u32(flips[j].as_ptr().add(i));
                score = vaddq_f32(score, vbslq_f32(m, vrev64q_f32(x), x));
            }
            vst1q_f32(values.as_mut_ptr().add(i), score);
            low = vminq_f32(low, score);
        }
        vminvq_f32(low)
    };
    // First-minimum ties must match the encoder, including both zeros.
    values
        .iter()
        .position(|&v| v == best)
        .expect("expected a finite winner")
}

#[inline(always)]
fn sequential<const K: usize>(
    cost: &[[f32; K]],
    group: &[u16],
    indices: &[[usize; K]; 8],
) -> usize {
    let mut e = [0f32; K];
    for (j, x) in group.iter().enumerate() {
        let t = &cost[*x as usize];
        for i in 0..K {
            e[i] += t[indices[j][i]];
        }
    }
    let mut best = 0;
    for i in 1..K {
        if e[i] < e[best] {
            best = i;
        }
    }
    best
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(scalar_scores)))]
fn masks<const K: usize>(indices: &[[usize; K]; 8]) -> [[u32; K]; 8] {
    std::array::from_fn(|j| {
        std::array::from_fn(|i| match i ^ indices[j][i] {
            0 => 0,
            1 => u32::MAX,
            _ => panic!("expected pairs"),
        })
    })
}

fn update<const D: usize, const K: usize, const PATTERN: u8>(
    data: &[u16],
    w: usize,
    g: &[[f32; D]; K],
    prior: &[[f32; D]; K],
    mode: usize,
) -> (f64, [[f32; D]; K]) {
    let mut cost = vec![[0f32; K]; 65536];
    let mut digit = vec![[0u8; K]; 65536];
    let mut valid = vec![false; 65536];
    for &r in data {
        let i = r as usize;
        if valid[i] {
            continue;
        }
        valid[i] = true;
        let x = float(r);
        for (j, row) in g.iter().enumerate() {
            let mut best = (f32::INFINITY, 0u8);
            for k in 0..D {
                let v = x - row[k];
                let e = v * v;
                if e < best.0 {
                    best = (e, k as u8);
                }
            }
            cost[i][j] = best.0;
            digit[i][j] = best.1;
        }
    }
    let mut power = 0f64;
    let mut err = 0f64;
    let mut sums = [[0f64; D]; K];
    let mut counts = [[0usize; D]; K];
    let mirrored = mode != 0 && mode != 4 && mode != 3;
    let indices: [[usize; K]; 8] =
        std::array::from_fn(|j| std::array::from_fn(|i| row::<PATTERN>(i, j)));
    assert!(w == 8 && matches!(K, 16 | 128) && (PATTERN == 0 || mirrored));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(scalar_scores)))]
    let flips = masks(&indices);
    for group in data.chunks_exact(w) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(scalar_scores)))]
        let best = if K == 128 {
            parallel(&cost, group, &flips)
        } else {
            sequential(&cost, group, &indices)
        };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(scalar_scores))))]
        let best = sequential(&cost, group, &indices);
        for (j, &r) in group.iter().enumerate() {
            let best = indices[j][best];
            let x = float(r) as f64;
            let k = digit[r as usize][best] as usize;
            let delta = x - g[best][k] as f64;
            power += x * x;
            err += delta * delta;
            let (index, q, y) = if mirrored {
                (best & !1, k, if best & 1 == 1 { -x } else { x })
            } else if mode == 3 {
                (best, k, x)
            } else if k < D / 2 {
                (best, D - 1 - k, -x)
            } else {
                (best, k, x)
            };
            counts[index][q] += 1;
            sums[index][q] += y;
        }
    }
    let grid = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let (z, w, neg) = if mirrored {
                (i & !1, j, i & 1 == 1)
            } else if mode == 3 {
                (i, j, false)
            } else if j < D / 2 {
                (i, D - 1 - j, true)
            } else {
                (i, j, false)
            };
            let penalty = if K == 128 { 8. } else { 32. };
            let b = bf(((sums[z][w] + penalty * prior[z][w] as f64)
                / (counts[z][w] as f64 + penalty)) as f32);
            if neg {
                -b
            } else {
                b
            }
        })
    });
    (err / power, grid)
}

fn reorder(data: &[[u16; 32]], strided: bool) -> Vec<u16> {
    let mut out = Vec::with_capacity(data.len() * 32);
    for row in data {
        for lane in 0..4 {
            for repeat in 0..4 {
                let j = if strided {
                    2 * lane + 8 * repeat
                } else {
                    8 * lane + 2 * repeat
                };
                out.extend_from_slice(&row[j..j + 2]);
            }
        }
    }
    out
}

// Reference stream before MMA tiling. One little-endian word per lane,
// low 3 bits of each nibble select a signed value. The high bit of
// the first 4 or 7 nibbles encodes the tag. Other high bits stay clear.
fn evaluate<const D: usize, const K: usize, const PATTERN: u8>(
    file: &str,
    path: &str,
    grid: &[[f32; D]; K],
) {
    use std::io::{BufWriter, Write};
    let mut out = BufWriter::new(std::fs::File::create_new(path).unwrap());
    let data = p4::load(file);
    let mut lookup = vec![None; 65536];
    for (i, block) in data.chunks_exact(5120).enumerate() {
        for (op, raw) in [&block[..4096], &block[4096..]].into_iter().enumerate() {
            let x = reorder(raw, true);
            let (mut energy, mut error, mut restored, mut odd) = (0., 0., 0., 0);
            for values in x.chunks_exact(8) {
                let mut costs = [0f32; K];
                let mut selectors = [0u32; K];
                for (j, &v) in values.iter().enumerate() {
                    let (e, code) = lookup[v as usize].get_or_insert_with(|| {
                        let mut loss = [f32::INFINITY; K];
                        let mut index = [0u32; K];
                        for (k, table) in grid.iter().enumerate() {
                            for (s, &y) in table.iter().enumerate() {
                                let d = float(v) - y;
                                if d * d < loss[k] {
                                    loss[k] = d * d;
                                    index[k] = s as u32;
                                }
                            }
                        }
                        (loss, index)
                    });
                    for k in 0..K {
                        let t = row::<PATTERN>(k, j);
                        costs[k] += e[t];
                        selectors[k] |= code[t] << (j * 4);
                    }
                }
                let mut best = 0usize;
                for k in 1..K {
                    if costs[k] < costs[best] {
                        best = k;
                    }
                }
                odd += best & 1;
                let mut word = selectors[best];
                for b in 0..K.ilog2() {
                    word |= (((best >> b) & 1) as u32) << (3 + b * 4);
                }
                for (j, &v) in values.iter().enumerate() {
                    let a = float(v) as f64;
                    let y = grid[row::<PATTERN>(best, j)][((word >> (4 * j)) & 7) as usize] as f64;
                    energy += a * a;
                    error += (a - y) * (a - y);
                    restored += y * y;
                }
                out.write_all(&word.to_le_bytes()).unwrap();
            }
            println!("row {} {energy} {error} {restored} {odd}", 2 * i + op);
        }
    }
    out.flush().unwrap();
}

fn p4_reference(file: &str) {
    let data = p4::load(file);
    let grid = p4::initial();
    let lut = p4::lookup(&grid);
    for (i, block) in data.chunks_exact(5120).enumerate() {
        for (op, raw) in [&block[..4096], &block[4096..]].into_iter().enumerate() {
            let s = p4::measure(raw, &lut, &grid);
            println!(
                "p4 {} {} {} {}",
                2 * i + op,
                s.weight,
                s.error,
                s.reconstruction
            );
        }
    }
}

fn fit<const D: usize>(mode: usize, strided: bool, a: &[String]) {
    let train = reorder(&p4::load(&a[1]), strided);
    let screen = reorder(&p4::load(&a[2]), strided);
    let prior = signed_grid::<D, 16>(mode);
    let mut grid = prior;
    let limit = if a.len() == 8 { 256 } else { 96 };
    for epoch in 0..=limit {
        let (learned, updated) = measure(&train, 8, &grid, &prior, mode);
        if [0, 4, 12, 24, 48, 72, 96, 144, 192, 256].contains(&epoch) {
            let (test, _) = measure(&screen, 8, &grid, &prior, mode);
            println!("loss {epoch} {learned} {test}");
        }
        if epoch != limit {
            grid = updated;
        }
    }
    if a.len() == 8 {
        assert!(mode == 2 && strided);
        evaluate::<D, 16, 0>(&a[6], &a[7], &grid);
        if D == 8 {
            p4_reference(&a[6]);
        }
    }
    for row in grid {
        println!("book {:?}", row.map(|v| v.to_bits() >> 16));
    }
}
fn refine<const D: usize, const K: usize, const PATTERN: u8>(args: &[String]) {
    // An existing table is the common prior across sign policies.
    // Only the second split chooses when to stop. Never fit the final panel.
    let raw = std::fs::read(&args[4]).unwrap();
    assert_eq!(raw.len(), 16 * D * 2);
    let base: [[f32; D]; 16] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let p = (i * D + j) * 2;
            float(u16::from_le_bytes([raw[p], raw[p + 1]]))
        })
    });
    for pair in base.chunks_exact(2) {
        assert!(pair[0].iter().all(|v| v.abs() <= 8.));
        assert_eq!(pair[0].map(|v| (-v).to_bits()), pair[1].map(f32::to_bits));
    }
    let sweep = args[1] == "sweep";
    let scale = if sweep { jitter(&args[3]) } else { 1. };
    // Keep the original tie break for the other modes.
    let prior: [[f32; D]; K] = std::array::from_fn(|t| {
        std::array::from_fn(|j| {
            if K == 16 {
                return base[t][j];
            }
            let ix = (t / 2 + j * 64 + 13) as u32;
            let h = ix
                .wrapping_mul(0x9e3779b9)
                .rotate_right(15)
                .wrapping_mul(0x85ebca6b);
            let f = (h >> 8) as f32 / 16777216.0 - 0.5;
            let i = if sweep { (t >> 3) & 14 } else { t & 14 };
            let a = base[i][j];
            let v = a + scale * f * (0.003 + 0.10 * a.abs());
            bf(if t & 1 == 1 { -v } else { v })
        })
    });
    let train = reorder(&p4::load(&args[5]), true);
    let screen = reorder(&p4::load(&args[6]), true);
    let mut grid = prior;
    let mut best = (f64::INFINITY, prior);
    // Extension uses the identical initialization and first 96 updates.
    // The third and last weight panels cannot influence early stopping.
    let extended = args[1] == "extend";
    let mut done = false;
    let limit = if extended { 512 } else { 96 };
    let mut short = None;
    for i in 0..=limit {
        let (loss, next) = update::<D, K, PATTERN>(&train, 8, &grid, &prior, 2);
        let converged = extended
            && grid
                .iter()
                .flatten()
                .zip(next.iter().flatten())
                .all(|(x, y)| x.to_bits() == y.to_bits());
        if [0, 1, 2, 4, 8, 16, 32, 48, 64, 96].contains(&i)
            || (extended && i > 96 && (i % 32 == 0 || converged))
        {
            let (val, _) = update::<D, K, PATTERN>(&screen, 8, &grid, &prior, 2);
            println!("loss {i} {loss} {val}");
            if val < best.0 {
                best = (val, grid);
            }
        }
        if extended && i == 96 {
            short = Some(best.1);
        }
        if converged && i >= 96 {
            println!("fixed {i}");
            done = true;
            break;
        }
        grid = next;
    }
    if extended {
        if !done {
            println!("limit {limit}");
        }
        // Evaluate the old selection and extended selection on the same
        // third panel. The tagged sections use the standard output format.
        println!("prior");
        let old = short.unwrap();
        for entry in old {
            println!("book {:?}", entry.map(|v| v.to_bits() >> 16));
        }
        evaluate::<D, K, PATTERN>(&args[9], &args[10], &old);
        println!("third");
        evaluate::<D, K, PATTERN>(&args[9], &args[11], &best.1);
        println!("last");
    }
    if !sweep {
        evaluate::<D, K, PATTERN>(&args[7], &args[8], &best.1);
    }
    for row in best.1 {
        println!("book {:?}", row.map(|v| v.to_bits() >> 16));
    }
}

// Keep the same inference representation. Walsh signs use bits 1..3,
// while bits 4..6 choose one of the eight initial mirror pairs.
// No evaluation files are accepted in the training-only command.
fn jitter(s: &str) -> f32 {
    match s {
        "none" => 0.,
        "quarter" => 0.25,
        "full" => 1.,
        _ => panic!("unknown perturbation"),
    }
}

fn replay<const D: usize>(args: &[String]) {
    let raw = std::fs::read(&args[3]).unwrap();
    assert_eq!(raw.len(), 128 * D * 2);
    let book: [[f32; D]; 128] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let p = (i * D + j) * 2;
            float(u16::from_le_bytes([raw[p], raw[p + 1]]))
        })
    });
    for pair in book.chunks_exact(2) {
        assert!(pair[0].iter().all(|v| v.abs() <= 8.));
        assert_eq!(pair[0].map(|v| (-v).to_bits()), pair[1].map(f32::to_bits));
    }
    evaluate::<D, 128, 1>(&args[4], &args[5], &book);
}

// Train exactly the rows addressable by a smaller tag. Duplicate the
// first sixteen levels in unused slots at every step. Walsh signs are
// periodic in 16 and the lower row wins on ties, so no unused slot can
// ever influence centroids, errors or the canonical output stream.
fn bounded(args: &[String]) {
    const K: usize = 128;
    const D: usize = 4;
    let active = args[2].parse::<usize>().unwrap();
    assert!(matches!(active, 64 | 76 | 84 | 90));
    let raw = std::fs::read(&args[3]).unwrap();
    assert_eq!(raw.len(), active * D * 2);
    let prior: [[f32; D]; K] = std::array::from_fn(|i| {
        let index = if i < active { i } else { i % 16 };
        std::array::from_fn(|j| {
            let p = 2 * (index * D + j);
            float(u16::from_le_bytes([raw[p], raw[p + 1]]))
        })
    });
    for pair in prior.chunks_exact(2) {
        assert!(pair[0].iter().all(|v| v.abs() <= 8.));
        assert_eq!(pair[0].map(|v| (-v).to_bits()), pair[1].map(f32::to_bits));
    }
    let train = reorder(&p4::load(&args[4]), true);
    let screen = reorder(&p4::load(&args[5]), true);
    let mut grid = prior;
    let mut best = (f64::INFINITY, prior);
    for i in 0..=96 {
        let (loss, mut next) = update::<D, K, 1>(&train, 8, &grid, &prior, 2);
        if [0, 1, 2, 4, 8, 16, 32, 48, 64, 96].contains(&i) {
            let (val, _) = update::<D, K, 1>(&screen, 8, &grid, &prior, 2);
            println!("loss {i} {loss} {val}");
            if val < best.0 {
                best = (val, grid);
            }
        }
        for slot in active..K {
            next[slot] = next[slot % 16];
        }
        grid = next;
    }
    for row in best.1 {
        println!("book {:?}", row.map(|v| v.to_bits() >> 16));
    }
}

fn main() {
    let args: Vec<_> = env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("bounded") => {
            assert_eq!(args.len(), 6);
            bounded(&args);
            return;
        }
        Some("sweep") => {
            assert_eq!(args.len(), 7);
            match args[2].as_str() {
                "2" => refine::<4, 128, 1>(&args),
                "3" => refine::<8, 128, 1>(&args),
                _ => panic!("expected 2 or 3"),
            }
            return;
        }
        Some("replay") => {
            assert_eq!(args.len(), 6);
            match args[2].as_str() {
                "2" => replay::<4>(&args),
                "3" => replay::<8>(&args),
                _ => panic!("expected 2 or 3"),
            }
            return;
        }
        _ => (),
    }
    if args.get(1).is_some_and(|s| s == "refine" || s == "extend") {
        assert_eq!(args.len(), if args[1] == "extend" { 12 } else { 9 });
        match (args[2].as_str(), args[3].as_str()) {
            ("2", "same") => refine::<4, 16, 0>(&args),
            ("2", "walsh") => refine::<4, 16, 1>(&args),
            ("3", "same") => refine::<8, 16, 0>(&args),
            ("3", "walsh") => refine::<8, 16, 1>(&args),
            ("2", "same128") => refine::<4, 128, 0>(&args),
            ("2", "walsh128") => refine::<4, 128, 1>(&args),
            ("2", "sign128") => refine::<4, 128, 2>(&args),
            ("3", "same128") => refine::<8, 128, 0>(&args),
            ("3", "walsh128") => refine::<8, 128, 1>(&args),
            ("3", "sign128") => refine::<8, 128, 2>(&args),
            _ => panic!(
                "Use refine 2|3 same|walsh|same128|walsh128|sign128 PRIOR TRAIN SCREEN TEST OUT"
            ),
        }
        return;
    }
    assert!(matches!(args.len(), 6 | 8));
    let m: usize = args[4].parse().unwrap();
    assert!(m < 5);
    let strided = match args[5].as_str() {
        "lane" => true,
        "row" => false,
        _ => panic!(),
    };
    match args[3].as_str() {
        "3" => fit::<8>(m, strided, &args),
        "2" => fit::<4>(m, strided, &args),
        _ => panic!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(scalar_scores)))]
    #[test]
    fn same_winner_on_neon() {
        fn compare<const PATTERN: u8>() {
            let index: [[usize; 128]; 8] =
                std::array::from_fn(|j| std::array::from_fn(|i| row::<PATTERN>(i, j)));
            let flip = masks(&index);
            let mut cost = vec![[0f32; 128]; 16];
            let mut group = [0u16; 8];
            let mut seed = 437u32;
            let mut next = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed
            };
            for n in 0..384 {
                for v in cost.iter_mut().flatten() {
                    let sample = next();
                    *v = match n % 5 {
                        0 => 0.,
                        1 => (sample % 8) as f32,
                        2 => f32::from_bits(sample % 0x0080_0000),
                        _ => ((sample >> 8) as f32) * (256. / 16777216.),
                    };
                }
                for x in &mut group {
                    *x = (next() >> 28) as u16;
                }
                assert_eq!(
                    parallel(&cost, &group, &flip),
                    sequential(&cost, &group, &index)
                );
            }
            for column in 0..128 {
                cost[0] = [1.; 128];
                cost[0][column] = 0.;
                cost[1] = [0.; 128];
                assert_eq!(parallel(&cost, &[0, 1, 1, 1, 1, 1, 1, 1], &flip), column);
            }
        }
        compare::<0>();
        compare::<1>();
        compare::<2>();
    }
    #[test]
    fn column_order() {
        let x: [u16; 32] = std::array::from_fn(|i| i as u16);
        let z = reorder(&[x], true);
        assert_eq!(z[0..8], [0, 1, 8, 9, 16, 17, 24, 25]);
        assert_eq!(z[24..], [6, 7, 14, 15, 22, 23, 30, 31]);
        assert_eq!(reorder(&[x], false), x);
        let mut y = z;
        y.sort_unstable();
        assert_eq!(y, x);
    }
    #[test]
    fn even_patterns() {
        let mut seen = [false; 256];
        for t in 0..128 {
            let mut mask = 0u8;
            for i in 0..8 {
                let r = row::<2>(t, i);
                assert_eq!(row::<2>(r, i), t);
                assert_eq!(row::<2>(t ^ 1, i), r ^ 1);
                assert_eq!(r >> 1, t >> 1);
                mask |= ((r & 1) as u8) << i;
            }
            assert_eq!(mask.count_ones() % 2, 0);
            assert!(!std::mem::replace(&mut seen[mask as usize], true));
        }
        assert_eq!(seen.iter().filter(|&&v| v).count(), 128);
    }
    #[test]
    fn walsh_rows() {
        for t in 0..16 {
            for i in 0..8 {
                assert_eq!(row::<0>(t, i), t);
                assert_eq!(row::<1>(row::<1>(t, i), i), t);
                assert_eq!(row::<1>(t ^ 1, i), row::<1>(t, i) ^ 1);
            }
            for u in 0..16 {
                let diff = (0..8)
                    .filter(|&i| ((row::<1>(t, i) ^ row::<1>(u, i)) & 1) > 0)
                    .count();
                assert_eq!(
                    diff,
                    if t == u {
                        0
                    } else if t == u ^ 1 {
                        8
                    } else {
                        4
                    }
                );
            }
        }
    }
    #[test]
    fn mirrored() {
        let g = signed_grid::<8, 16>(2);
        for i in (0..16).step_by(2) {
            assert_eq!(g[i].map(|x| -x), g[i + 1]);
            assert!(g[i].windows(2).all(|a| a[0] < a[1]));
        }
        let x = g[2].map(|x| (x.to_bits() >> 16) as u16);
        assert_eq!(measure(&x, 8, &g, &g, 2).0, 0.);
    }
}
