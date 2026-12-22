//! Compare one four-value reconstruction bank with two per signed table pair.
//! Fixed positional patterns never change the per-weight bit count.
#[allow(dead_code)]
#[path = "matrix_grid.rs"]
mod m;
#[allow(dead_code)]
#[path = "fit_p4.rs"]
mod p4;
#[path = "mask_search.rs"]
mod search;
#[allow(dead_code)]
#[path = "stripe_grid.rs"]
mod stripes;
use p4::{bf, float};
use std::{array::from_fn, fs, io::Write, path::Path};
const P: usize = 42;
const K: usize = 84;
type Masks = [u8; P];
type Center = [[f64; 8]; P];
pub(crate) type Grid = [[f32; 8]; P];
type Ids = [u16; 8];
const ZERO: Center = [[0.; 8]; P];
#[derive(Clone, Copy)]
pub(crate) struct Scheme {
    sign: Masks,
    bank: Masks,
}
fn walsh() -> Masks {
    from_fn(|i| {
        (0..8)
            .map(|j| (((i & j).count_ones() & 1) as u8) << j)
            .sum()
    })
}
fn patterns(case: &str) -> Masks {
    let cand: Vec<_> = (0u8..=254)
        .step_by(2)
        .filter(|b| b.count_ones() == 4)
        .collect();
    match case {
        "control" => [0; P],
        "pair" => [170; P],
        "half" => [240; P],
        "rotate" => from_fn(|i| walsh()[(i * 5 + i / 8 + 1) % 7 + 1]),
        "balanced" => from_fn(|i| cand[(i * 23 + 1) % cand.len()]),
        _ => panic!("Invalid bank layout"),
    }
}
impl Scheme {
    #[inline(always)]
    fn addr(&self, t: usize, j: usize) -> usize {
        let p = t >> 1;
        (p << 2)
            | ((((self.bank[p] >> j) & 1) as usize) << 1)
            | ((t & 1) ^ (((self.sign[p] >> j) & 1) as usize))
    }
}
struct Matrix {
    ids: Vec<Ids>,
    values: Vec<f32>,
    energy: f64,
}
fn read(path: &str) -> Vec<Matrix> {
    let data = p4::load(path);
    data.chunks_exact(5120)
        .flat_map(|chunk| [&chunk[..4096], &chunk[4096..]])
        .map(matrix)
        .collect()
}
fn matrix(slice: &[[u16; 32]]) -> Matrix {
    let mut lookup = vec![u16::MAX; 65536];
    let mut ids = Vec::with_capacity(slice.len() * 4);
    let mut values = vec![];
    let mut energy = 0.;
    for block in slice {
        for lane in 0..4 {
            ids.push(from_fn(|j| {
                let b = block[lane * 2 + j % 2 + 8 * (j / 2)];
                let x = float(b);
                energy += (x as f64) * (x as f64);
                let i = &mut lookup[b as usize];
                if *i == u16::MAX {
                    *i = values.len().try_into().unwrap();
                    values.push(x);
                }
                *i
            }));
        }
    }
    Matrix {
        ids,
        values,
        energy,
    }
}
struct Fit {
    sum: Center,
    count: Center,
    loss: f64,
    norm: f64,
    odd: usize,
}
fn materialize(centers: &Center, s: f64) -> Grid {
    centers.map(|row| row.map(|v| bf((v * s) as f32)))
}
struct Lookup {
    cost: Vec<[[f32; K]; 8]>,
    code: Vec<[u8; P * 4]>,
}
impl Lookup {
    fn make(v: &[f32], g: &Grid, scheme: &Scheme) -> Self {
        let mut cost = Vec::with_capacity(v.len());
        let mut code = Vec::with_capacity(v.len());
        let index: [[usize; K]; 8] = from_fn(|j| from_fn(|t| scheme.addr(t, j)));
        for &x in v {
            let mut closest = [f32::INFINITY; P * 4];
            let mut selector = [0u8; P * 4];
            for (t, best) in closest.iter_mut().enumerate() {
                let sign = if t & 1 == 0 { 1.0 } else { -1.0 };
                for d in 0..4 {
                    let c = g[t >> 2][2 * (t & 2) + d] * sign;
                    let v = x - c;
                    if v * v < *best {
                        *best = v * v;
                        selector[t] = d as u8;
                    }
                }
            }
            cost.push(from_fn(|j| from_fn(|t| closest[index[j][t]])));
            code.push(selector);
        }
        Self { cost, code }
    }
    #[inline(always)]
    fn choose(&self, row: &Ids) -> usize {
        let v: [&[f32; K]; 8] = from_fn(|j| &self.cost[row[j] as usize][j]);
        let mut keys = [0u32; K];
        for (i, k) in keys.iter_mut().enumerate() {
            *k = (v[0][i] + v[1][i] + v[2][i] + v[3][i] + v[4][i] + v[5][i] + v[6][i] + v[7][i])
                .to_bits()
        }
        let best = *keys.iter().min().unwrap();
        keys.iter().position(|&k| k == best).unwrap()
    }
}
fn encode<const UPDATE: bool>(
    m: &Matrix,
    g: &Grid,
    scheme: &Scheme,
    mut stream: Option<&mut Vec<u8>>,
) -> Fit {
    let lookup = Lookup::make(&m.values, g, scheme);
    let mut stats = Fit {
        sum: ZERO,
        count: ZERO,
        loss: 0.,
        norm: 0.,
        odd: 0,
    };
    for row in &m.ids {
        let t = lookup.choose(row);
        let p = t >> 1;
        let mut word = 0;
        stats.odd += t & 1;
        for (j, &i) in row.iter().enumerate() {
            let a = scheme.addr(t, j);
            let d = lookup.code[i as usize][a] as usize;
            let k = d + 2 * (a & 2);
            let value = f64::from(m.values[i as usize]);
            let v = if a & 1 == 0 { value } else { -value };
            let y = f64::from(g[p][k]);
            stats.loss += (v - y) * (v - y);
            stats.norm += y * y;
            if UPDATE {
                stats.sum[p][k] += v;
                stats.count[p][k] += 1.;
            } else {
                word |= ((d | (((t >> j) & 1) << 3)) as u32) << (4 * j);
            }
        }
        if let Some(out) = stream.as_deref_mut() {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    stats
}
fn pass<const UPDATE: bool>(m: &[Matrix], g: &[Grid], scheme: &Scheme, n: usize) -> Vec<Fit> {
    let width = m.len().div_ceil(n);
    std::thread::scope(|scope| {
        m.chunks(width)
            .zip(g.chunks(width))
            .map(|(ms, gs)| {
                scope.spawn(move || {
                    ms.iter()
                        .zip(gs)
                        .map(|(x, t)| encode::<UPDATE>(x, t, scheme, None))
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    })
}
fn losses(xs: &[Matrix], stats: &[Fit]) -> (f64, f64) {
    let mut avg = 0.;
    let mut num = 0.;
    let mut den = 0.;
    for (i, (x, r)) in xs.iter().zip(stats).enumerate() {
        avg += r.loss / x.energy * (2 - i % 2) as f64;
        num += r.loss;
        den += x.energy;
    }
    (avg / 120., num / den)
}
fn save(dir: &Path, name: &str, g: &[Grid], scheme: &Scheme) {
    let mut out = fs::File::create_new(dir.join(format!("{name}.bin"))).unwrap();
    out.write_all(&scheme.sign).unwrap();
    out.write_all(&scheme.bank).unwrap();
    for grid in g {
        for row in grid {
            for &y in row {
                out.write_all(&((y.to_bits() >> 16) as u16).to_le_bytes())
                    .unwrap();
            }
        }
    }
}
fn train<const EXTEND: bool>(
    a: &[Matrix],
    b: &[Matrix],
    start: &[m::Grid],
    masks: Masks,
    name: &str,
    threads: usize,
    dir: &Path,
) {
    let target = (a.iter().map(|x| x.energy).sum::<f64>() / 6553600.).sqrt();
    let scales: Vec<_> = a
        .iter()
        .map(|x| (x.energy / (8 * x.ids.len()) as f64).sqrt() / target)
        .collect();
    let (prefix, pattern) = name.split_once('-').unwrap();
    let scheme = Scheme {
        sign: match prefix {
            "walsh" => walsh(),
            "search" => masks,
            _ => panic!("Unknown signs"),
        },
        bank: patterns(pattern),
    };
    let prior: Center = from_fn(|p| {
        from_fn(|d| {
            start
                .iter()
                .zip(&scales)
                .map(|(g, &s)| g[p * 2][d % 4] as f64 / s)
                .sum::<f64>()
                / 80.
        })
    });
    let mut centers = prior;
    let mut best = (f64::INFINITY, 0, Vec::new());
    let limit = if EXTEND { 8192 } else { 512 };
    for step in 0..=limit {
        let grids: Vec<_> = scales.iter().map(|&s| materialize(&centers, s)).collect();
        let fit = pass::<true>(a, &grids, &scheme, threads);
        if [
            0, 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512,
        ]
        .contains(&step)
            || step > 512 && step % 128 == 0
        {
            let (train, raw) = losses(a, &fit);
            let (screen, other) = losses(b, &pass::<false>(b, &grids, &scheme, threads));
            println!("loss {name} {step} {train} {raw} {screen} {other}");
            if screen < best.0 {
                best = (screen, step, grids.clone());
            }
        }
        let mut sum = ZERO;
        let mut num = ZERO;
        for (x, &s) in fit.iter().zip(&scales) {
            for p in 0..P {
                for d in 0..8 {
                    sum[p][d] += x.sum[p][d] / s;
                    num[p][d] += x.count[p][d];
                }
            }
        }
        centers = from_fn(|p| from_fn(|d| (sum[p][d] + 8. * prior[p][d]) / (num[p][d] + 8.)));
        if EXTEND && step >= 512 {
            if step == 512 {
                save(dir, "prefix", &grids, &scheme);
            }
            // Assignment and the center update depend only on the
            // materialized grids. If the next grids have identical
            // bits (including signed zeros), all subsequent passes
            // are identical on the same data and reduction order.
            let next: Vec<_> = scales.iter().map(|&s| materialize(&centers, s)).collect();
            let fixed = next.iter().zip(&grids).all(|(x, y)| {
                x.iter()
                    .flatten()
                    .zip(y.iter().flatten())
                    .all(|(u, v)| u.to_bits() == v.to_bits())
            });
            if fixed || step == limit {
                if step % 128 != 0 {
                    let (train, raw) = losses(a, &fit);
                    let (screen, other) = losses(b, &pass::<false>(b, &grids, &scheme, threads));
                    println!("loss {name} {step} {train} {raw} {screen} {other}");
                    if screen < best.0 {
                        best = (screen, step, grids.clone());
                    }
                }
                println!("stop {step} {fixed}");
                save(dir, "end", &grids, &scheme);
                save(dir, "next", &next, &scheme);
                break;
            }
        }
    }
    println!("winner {name} {} {}", best.1, best.0);
    save(dir, name, &best.2, &scheme);
}
pub(crate) fn load(data: &[u8], n: usize) -> (Scheme, Vec<Grid>) {
    assert_eq!(data.len(), P * (2 + 16 * n));
    let scheme = Scheme {
        sign: data[..P].try_into().unwrap(),
        bank: data[P..2 * P].try_into().unwrap(),
    };
    assert!(scheme.sign.iter().all(|v| v & 1 == 0));
    assert!(scheme
        .bank
        .iter()
        .all(|v| *v == 0 || (v & 1 == 0 && v.count_ones() == 4)));
    let grids = data[2 * P..]
        .chunks_exact(P * 16)
        .map(|x| {
            let g: Grid = from_fn(|p| {
                from_fn(|d| {
                    let i = p * 16 + 2 * d;
                    float(u16::from_le_bytes([x[i], x[i + 1]]))
                })
            });
            for row in g {
                assert!(row.iter().all(|v| v.abs() <= 8.));
                assert!(row
                    .chunks_exact(4)
                    .all(|r| r.windows(2).all(|p| p[0] < p[1])));
            }
            g
        })
        .collect();
    (scheme, grids)
}

pub(crate) fn scaled_words(
    raw: &[u8],
    levels: &Grid,
    scheme: &Scheme,
    factor: f32,
) -> (Vec<u8>, f64) {
    assert!(!raw.is_empty() && raw.len() % 64 == 0 && (0.5..2.).contains(&factor));
    let weights: Vec<[u16; 32]> = raw
        .chunks_exact(64)
        .map(|b| from_fn(|j| u16::from_le_bytes([b[2 * j], b[2 * j + 1]])))
        .collect();
    let m = matrix(&weights);
    let g = levels.map(|r| r.map(|v| bf(v * factor)));
    let mut buf = Vec::with_capacity(raw.len() / 4);
    let result = encode::<false>(&m, &g, scheme, Some(&mut buf));
    (buf, result.loss)
}

fn main() {
    let a: Vec<_> = std::env::args().collect();
    match a[1].as_str() {
        "train" | "extend" => {
            let g = m::load(&a[2], 80);
            let fit = read(&a[3]);
            let screen = read(&a[4]);
            let n: usize = a[5].parse().unwrap();
            assert!((1..=16).contains(&n));
            let dir = Path::new(&a[6]);
            if a[1] == "extend" {
                train::<true>(&fit, &screen, &g, walsh(), "walsh-half", n, dir);
                return;
            }
            let masks = search::train(&g, &fit, &screen, n);
            for prefix in ["walsh", "search"] {
                for pattern in ["control", "pair", "half", "balanced", "rotate"] {
                    let name = format!("{prefix}-{pattern}");
                    train::<false>(&fit, &screen, &g, masks, &name, n, dir);
                }
            }
        }
        "replay" => {
            let (scheme, grids) = load(&fs::read(&a[2]).unwrap(), 80);
            let mut words = Vec::with_capacity(4 * 819200);
            for (i, (x, g)) in read(&a[3]).iter().zip(grids).enumerate() {
                let r = encode::<false>(x, &g, &scheme, Some(&mut words));
                println!("row {i} {} {} {} {}", x.energy, r.loss, r.norm, r.odd);
            }
            assert_eq!(words.len(), 4 * 819200);
            fs::File::create_new(&a[4])
                .unwrap()
                .write_all(&words)
                .unwrap();
        }
        _ if a.len() == 4 => {
            let (scheme, grids) = load(&fs::read(&a[1]).unwrap(), 1);
            stripes::convert(&a, |raw, scale| {
                scaled_words(raw, &grids[0], &scheme, scale)
            });
        }
        _ => panic!("Use train, replay or a single-matrix table"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_bits() {
        for name in ["control", "balanced", "rotate", "pair", "half"] {
            let scheme = Scheme {
                sign: walsh(),
                bank: patterns(name),
            };
            for t in 0..K {
                let mut b = 0;
                for j in 0..8 {
                    let a = scheme.addr(t, j);
                    assert_eq!(a >> 2, t / 2);
                    assert_eq!(a & 1, t % 2 ^ (((t / 2) & j).count_ones() as usize & 1));
                    b += (a >> 1) & 1;
                }
                assert_eq!(b, if name == "control" { 0 } else { 4 });
            }
        }
    }

    #[test]
    fn scalar_equivalence() {
        // Holding the second bank unused recovers the one-bank code stream.
        let g: Grid =
            from_fn(|p| from_fn(|i| bf(((i % 4) as f32 - 1.625) * (1.0 + p as f32 / 64.0))));
        let plain: m::Grid = from_fn(|t| {
            from_fn(|d| {
                if t & 1 == 0 {
                    g[t / 2][d]
                } else {
                    -g[t / 2][d]
                }
            })
        });
        let raw: Vec<u8> = (0..4096)
            .flat_map(|j| {
                ((bf(((j * 73 % 313) as f32 - 166.) / 51.).to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        for factor in [0.5, 0.921875, 1., 1.890625] {
            let scheme = Scheme {
                sign: walsh(),
                bank: [0; P],
            };
            let old = m::scaled_words(&raw, &plain, factor);
            let new = scaled_words(&raw, &g, &scheme, factor);
            assert_eq!(old, new);
        }
    }
}
