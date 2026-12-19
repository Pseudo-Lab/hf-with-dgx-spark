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
fn measure<const D: usize, const K: usize>(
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
    for group in data.chunks_exact(w) {
        let mut e = [0f32; K];
        for x in group {
            let t = &cost[*x as usize];
            for i in 0..K {
                e[i] += t[i];
            }
        }
        let mut best = 0;
        for i in 1..K {
            if e[i] < e[best] {
                best = i;
            }
        }
        for &r in group {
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
            let penalty = 32.;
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
// nibbles 0..3 encodes one of 16 tables. Other high bits stay clear.
fn evaluate<const D: usize>(file: &str, path: &str, grid: &[[f32; D]; 16]) {
    use std::io::{BufWriter, Write};
    let mut out = BufWriter::new(std::fs::File::create_new(path).unwrap());
    let data = p4::load(file);
    let mut lookup = vec![None; 65536];
    for (i, block) in data.chunks_exact(5120).enumerate() {
        for (op, raw) in [&block[..4096], &block[4096..]].into_iter().enumerate() {
            let x = reorder(raw, true);
            let (mut energy, mut error, mut restored, mut odd) = (0., 0., 0., 0);
            for values in x.chunks_exact(8) {
                let mut costs = [0f32; 16];
                let mut selectors = [0u32; 16];
                for (j, &v) in values.iter().enumerate() {
                    let (e, code) = lookup[v as usize].get_or_insert_with(|| {
                        let mut loss = [f32::INFINITY; 16];
                        let mut index = [0u32; 16];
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
                    for k in 0..16 {
                        costs[k] += e[k];
                        selectors[k] |= code[k] << (j * 4);
                    }
                }
                let mut best = 0usize;
                for k in 1..16 {
                    if costs[k] < costs[best] {
                        best = k;
                    }
                }
                odd += best & 1;
                let mut word = selectors[best];
                for b in 0..4 {
                    word |= (((best >> b) & 1) as u32) << (3 + b * 4);
                }
                for (j, &v) in values.iter().enumerate() {
                    let a = float(v) as f64;
                    let y = grid[best][((word >> (4 * j)) & 7) as usize] as f64;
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
        evaluate(&a[6], &a[7], &grid);
        if D == 8 {
            p4_reference(&a[6]);
        }
    }
    for row in grid {
        println!("book {:?}", row.map(|v| v.to_bits() >> 16));
    }
}
fn main() {
    let args: Vec<_> = env::args().collect();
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
