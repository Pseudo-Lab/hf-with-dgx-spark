//! Fit 84 signed rows per existing table allocation. No text or activations.
//! The selected rows are always materialized in BF16 before assignment.
#[allow(dead_code)]
#[path = "fit_p4.rs"]
mod p4;
use p4::{bf, float};
use std::array::from_fn;
use std::fs;
use std::io::Write;
use std::path::Path;

const K: usize = 84;
const STEPS: [usize; 7] = [0, 1, 2, 4, 8, 16, 32];
pub(crate) type Grid = [[f32; 4]; K];
type Row = [u16; 8];
type Levels = [[f64; 4]; K / 2];
const ZERO: Levels = [[0.; 4]; K / 2];

#[derive(Clone, Copy, PartialEq)]
enum Fit {
    Fixed,
    Normalized,
    Weighted,
    Local,
}
impl Fit {
    fn label(self) -> &'static str {
        match self {
            Fit::Fixed => "fixed",
            Fit::Normalized => "normalized",
            Fit::Weighted => "weighted",
            Fit::Local => "local",
        }
    }
    fn scale(self, s: f64) -> f64 {
        if matches!(self, Fit::Normalized | Fit::Weighted) {
            s
        } else {
            1.
        }
    }
}

fn position(t: usize, j: usize) -> usize {
    t ^ ((((t >> 1) & j).count_ones() & 1) as usize)
}
fn validate(grid: &Grid) {
    for pair in grid.chunks_exact(2) {
        assert!(pair[0].iter().all(|v| v.abs() <= 8.));
        assert!(pair[0].windows(2).all(|p| p[0] < p[1]));
        assert_eq!(pair[0].map(|v| (-v).to_bits()), pair[1].map(f32::to_bits));
    }
}
pub(crate) fn load(file: &str, num: usize) -> Vec<Grid> {
    let bytes = fs::read(file).unwrap();
    assert_eq!(bytes.len(), num * K * 8);
    bytes
        .chunks_exact(K * 8)
        .map(|x| {
            let grid = from_fn(|t| {
                from_fn(|j| {
                    let p = 8 * t + 2 * j;
                    float(u16::from_le_bytes([x[p], x[p + 1]]))
                })
            });
            validate(&grid);
            grid
        })
        .collect()
}
fn save(path: &Path, grids: &[Grid]) {
    let mut out = fs::File::create_new(path).unwrap();
    for g in grids {
        validate(g);
        for &x in g.iter().flatten() {
            out.write_all(&((x.to_bits() >> 16) as u16).to_le_bytes())
                .unwrap();
        }
    }
}

struct Matrix {
    rows: Vec<Row>,
    values: Vec<f32>,
    energy: f64,
}
impl Matrix {
    fn from(raw: &[[u16; 32]]) -> Self {
        // Dense indices into just the BF16 values occurring in this slice.
        let mut ids = vec![u16::MAX; 65536];
        let mut values = Vec::new();
        let mut rows = Vec::with_capacity(raw.len() * 4);
        let mut energy = 0.;
        for block in raw {
            for lane in 0..4 {
                rows.push(from_fn(|j| {
                    let bits = block[2 * lane + (j % 2) + 8 * (j / 2)];
                    let x = float(bits);
                    assert!(x.abs() <= 8.);
                    energy += (x as f64) * (x as f64);
                    let id = &mut ids[bits as usize];
                    if *id == u16::MAX {
                        assert!(values.len() < 65535);
                        *id = values.len() as u16;
                        values.push(x);
                    }
                    *id
                }));
            }
        }
        assert!(energy > 0.);
        Self {
            rows,
            values,
            energy,
        }
    }
    fn read(f: &str) -> Vec<Self> {
        let raw = p4::load(f);
        assert_eq!(raw.len(), 40 * 5120);
        raw.chunks_exact(5120)
            .flat_map(|b| [Self::from(&b[..4096]), Self::from(&b[4096..])])
            .collect()
    }
}

// Precompute all position-dependent costs. Each inner loop is over
// candidates, never across coordinates. The ordered sum is required.
struct Lookup {
    choices: Vec<[u8; K]>,
    cost: Vec<[[f32; K]; 8]>,
}
impl Lookup {
    fn new(x: &Matrix, g: &Grid) -> Self {
        let mut choices = Vec::with_capacity(x.values.len());
        let mut cost = Vec::with_capacity(x.values.len());
        for &v in &x.values {
            let mut scores = [f32::INFINITY; K];
            let mut code = [0u8; K];
            for t in 0..K {
                for (s, &y) in g[t].iter().enumerate() {
                    let d = v - y;
                    if d * d < scores[t] {
                        scores[t] = d * d;
                        code[t] = s as u8;
                    }
                }
            }
            choices.push(code);
            cost.push(from_fn(|j| from_fn(|t| scores[position(t, j)])));
        }
        Self { choices, cost }
    }
    #[inline(always)]
    fn select(&self, ids: &Row) -> usize {
        let rows: [&[f32; K]; 8] = from_fn(|j| &self.cost[ids[j] as usize][j]);
        let mut sums = [0u32; K];
        for (t, key) in sums.iter_mut().enumerate() {
            *key = (rows[0][t]
                + rows[1][t]
                + rows[2][t]
                + rows[3][t]
                + rows[4][t]
                + rows[5][t]
                + rows[6][t]
                + rows[7][t])
                .to_bits();
        }
        // Nonnegative finite squared errors. First equal value wins.
        let min = *sums.iter().min().unwrap();
        sums.iter().position(|&x| x == min).unwrap()
    }
}

#[derive(Clone, Copy)]
struct Stats {
    sum: Levels,
    count: Levels,
}
impl Stats {
    fn empty() -> Self {
        Self {
            sum: ZERO,
            count: ZERO,
        }
    }
    fn add(&mut self, x: &Self, s: f64, weighted: bool) {
        let weight = if weighted { s * s } else { 1. };
        for t in 0..K / 2 {
            for d in 0..4 {
                self.sum[t][d] += x.sum[t][d] * (weight / s);
                self.count[t][d] += x.count[t][d] * weight;
            }
        }
    }
    fn centers(&self, prior: &Levels) -> Levels {
        from_fn(|t| from_fn(|d| (self.sum[t][d] + 8. * prior[t][d]) / (self.count[t][d] + 8.)))
    }
}
fn expand(centers: &Levels, s: f64) -> Grid {
    from_fn(|t| {
        centers[t / 2].map(|x| {
            let y = bf((s * x) as f32);
            if t % 2 == 0 {
                y
            } else {
                -y
            }
        })
    })
}
struct RowResult {
    loss: f64,
    norm: f64,
    odd: usize,
    stats: Stats,
}
fn encode<const LEARN: bool>(x: &Matrix, g: &Grid, mut stream: Option<&mut Vec<u8>>) -> RowResult {
    let map = Lookup::new(x, g);
    let mut loss = 0.;
    let mut norm = 0.;
    let mut odd = 0;
    let mut stats = Stats::empty();
    for ids in &x.rows {
        let tag = map.select(ids);
        let mut code = 0u32;
        odd += tag & 1;
        for (j, &idx) in ids.iter().enumerate() {
            let r = position(tag, j);
            let a = x.values[idx as usize] as f64;
            let d = map.choices[idx as usize][r] as usize;
            let y = g[r][d] as f64;
            loss += (a - y) * (a - y);
            norm += y * y;
            if LEARN {
                stats.count[r / 2][d] += 1.;
                stats.sum[r / 2][d] += if r % 2 == 0 { a } else { -a };
            } else {
                code |= ((d | ((tag >> j) & 1) << 3) as u32) << (4 * j);
            }
        }
        if let Some(out) = stream.as_deref_mut() {
            out.extend_from_slice(&code.to_le_bytes());
        }
    }
    RowResult {
        loss,
        norm,
        odd,
        stats,
    }
}

fn pass<const LEARN: bool>(matrices: &[Matrix], books: &[Grid], workers: usize) -> Vec<RowResult> {
    assert_eq!(matrices.len(), books.len());
    // Partition work, then reduce in matrix order for identical FP64 sums.
    let width = matrices.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let jobs: Vec<_> = matrices
            .chunks(width)
            .zip(books.chunks(width))
            .map(|(xs, gs)| {
                scope.spawn(move || {
                    xs.iter()
                        .zip(gs)
                        .map(|(x, g)| encode::<LEARN>(x, g, None))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        jobs.into_iter()
            .flat_map(|job| job.join().unwrap())
            .collect()
    })
}
fn losses(xs: &[Matrix], result: &[RowResult]) -> (f64, f64) {
    let mut per = 0.;
    let mut err = 0.;
    let mut en = 0.;
    for (i, (x, r)) in xs.iter().zip(result).enumerate() {
        per += r.loss / x.energy * (2 - i % 2) as f64;
        err += r.loss;
        en += x.energy;
    }
    (per / 120., err / en)
}

fn train(start: &Grid, a: &[Matrix], b: &[Matrix], out: &Path, workers: usize) {
    let n = a.len();
    assert_eq!(n, 80);
    let target = (a.iter().map(|x| x.energy).sum::<f64>()
        / (8 * a.iter().map(|x| x.rows.len()).sum::<usize>()) as f64)
        .sqrt();
    let scales: Vec<_> = a
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let s = (x.energy / (x.rows.len() * 8) as f64).sqrt() / target;
            println!("scale {i} {} {s}", x.energy);
            s
        })
        .collect();
    let prior: Levels = from_fn(|i| start[2 * i].map(f64::from));
    for mode in [Fit::Fixed, Fit::Normalized, Fit::Weighted, Fit::Local] {
        let name = mode.label();
        let mut centers = vec![prior; n];
        let mut best = (f64::INFINITY, 0, Vec::new());
        for step in 0..=*STEPS.last().unwrap() {
            let books: Vec<_> = centers
                .iter()
                .zip(&scales)
                .map(|(grid, &s)| expand(grid, mode.scale(s)))
                .collect();
            let results = pass::<true>(a, &books, workers);
            if STEPS.contains(&step) {
                let (fit, raw) = losses(a, &results);
                let (screen, other) = losses(b, &pass::<false>(b, &books, workers));
                println!("loss {name} {step} {fit} {raw} {screen} {other}");
                if screen < best.0 {
                    best = (screen, step, books);
                }
            }
            if mode == Fit::Fixed {
                break;
            }
            if mode == Fit::Local {
                for (grid, r) in centers.iter_mut().zip(results) {
                    *grid = r.stats.centers(&prior);
                }
            } else {
                let mut joint = Stats::empty();
                for (row, &s) in results.iter().zip(&scales) {
                    joint.add(&row.stats, s, mode == Fit::Weighted);
                }
                centers.fill(joint.centers(&prior));
            }
        }
        println!("choice {name} {}", best.1);
        save(&out.join(format!("{name}.bin")), &best.2);
    }
}

fn replay(path: &str, input: &str, output: &str) {
    let grids = load(path, 80);
    let mut buf = Vec::with_capacity(819200 * 4);
    for (i, (x, g)) in Matrix::read(input).iter().zip(grids).enumerate() {
        let r = encode::<false>(x, &g, Some(&mut buf));
        println!("row {i} {} {} {} {}", x.energy, r.loss, r.norm, r.odd);
    }
    assert_eq!(buf.len(), 819200 * 4);
    fs::File::create_new(output)
        .unwrap()
        .write_all(&buf)
        .unwrap();
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    match args[1].as_str() {
        "train" => {
            assert_eq!(args.len(), 7);
            let jobs = args[6].parse().unwrap();
            assert!((1..=16).contains(&jobs));
            train(
                &load(&args[2], 1)[0],
                &Matrix::read(&args[3]),
                &Matrix::read(&args[4]),
                Path::new(&args[5]),
                jobs,
            );
        }
        "replay" => {
            assert_eq!(args.len(), 5);
            replay(&args[2], &args[3], &args[4]);
        }
        _ => panic!("use train or replay"),
    }
}

/// Encode one grouped sequence using the same signed, ordered assignment
/// as the per-matrix control. Rounding the product here fixes the level
/// used for both assignment and recovery.
pub(crate) fn scaled_words(raw: &[u8], levels: &Grid, factor: f32) -> (Vec<u8>, f64) {
    assert!(!raw.is_empty() && raw.len() % 64 == 0);
    let weights: Vec<[u16; 32]> = raw
        .chunks_exact(64)
        .map(|b| from_fn(|j| u16::from_le_bytes([b[j * 2], b[j * 2 + 1]])))
        .collect();
    let mat = Matrix::from(&weights);
    let grid = levels.map(|r| r.map(|x| bf(x * factor)));
    validate(&grid);
    let mut words = Vec::with_capacity(raw.len() / 4);
    let result = encode::<false>(&mat, &grid, Some(&mut words));
    (words, result.loss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_scales() {
        // Physical values 2 and 8, normalized values 2 and 4.
        let mut row = Stats::empty();
        let mut unit = Stats::empty();
        let mut weighted = Stats::empty();
        for (s, x) in [(1., 2.), (2., 8.)] {
            row.sum[1][1] = x;
            row.count[1][1] = 1.;
            unit.add(&row, s, false);
            weighted.add(&row, s, true);
        }
        assert_eq!(unit.sum[1][1] / unit.count[1][1], 3.);
        assert_eq!(weighted.sum[1][1] / weighted.count[1][1], 18. / 5.);
        assert_eq!(Stats::empty().centers(&[[3.; 4]; K / 2]), [[3.; 4]; K / 2]);
    }

    #[test]
    fn ties_and_signed_zero() {
        let mut table = [[-1., -0., 2., 3.]; K / 2];
        table[1] = [-1., 0., 2., 3.];
        let g = expand(&table, 1.);
        validate(&g);
        let mut raw = [0u16; 32];
        for (j, x) in raw.iter_mut().enumerate() {
            *x = if j % 2 == 0 { 0x8000 } else { 0 };
        }
        raw[0] = 0x3f80; // +1 has a tie except in the reversed row.
        let x = Matrix::from(&[raw]);
        let mut codes = Vec::new();
        let result = encode::<false>(&x, &g, Some(&mut codes));
        assert_eq!(result.loss, 0.);
        assert_eq!(result.odd, 1);
        assert_eq!(&codes[4..], &[0x11; 12]);
        assert_eq!(codes[0], 0x18);
    }

    #[test]
    fn position_signs_and_pair_count() {
        for t in 0..K {
            for j in 0..8 {
                assert_eq!(position(t, j) >> 1, t >> 1);
                assert_eq!(position(t, j) ^ position(t ^ 1, j), 1);
                assert_eq!(
                    position(t, j) % 2,
                    t % 2 ^ (((t >> 1) & j).count_ones() as usize % 2)
                );
            }
        }
    }
}
