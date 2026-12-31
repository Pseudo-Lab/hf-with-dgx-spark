//! Weight-only comparison on BF16 Qwen4 expert rows. No external crates.
//!
//! E4M3 code 127 is not finite. The high bit of each scale byte selects
//! the second reconstruction table. We round both tables to BF16 before
//! assigning symbols. This is a weight-only ablation, not native FP4 GEMM.
#[allow(dead_code)]
#[path = "fit_p4.rs"]
mod p4;
use p4::{bf, float};
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

const N: usize = 127;
const HALF: usize = 128;
const MAX_BITS: usize = 0x4100;
const FP3: [f32; 4] = [0., 1., 2., 4.];
const INT3: [f32; 4] = [0., 4. / 3., 8. / 3., 4.];
const CENTER: [f32; 4] = [4. / 7., 12. / 7., 20. / 7., 4.];
const TAIL: [f32; 4] = [0.3125, 1., 2., 4.];
const FP4: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
const INT4: [f32; 8] = [
    0.,
    6. / 7.,
    12. / 7.,
    18. / 7.,
    24. / 7.,
    30. / 7.,
    36. / 7.,
    6.,
];

fn e4m3(t: usize) -> f32 {
    assert!(t < N);
    let (exp, mant) = (t >> 3, t & 7);
    if exp == 0 {
        mant as f32 * (1. / 512.)
    } else {
        f32::from_bits(((exp as u32 + 120) << 23) | ((mant as u32) << 20))
    }
}
fn scale_index(x: f32) -> usize {
    assert!(x >= 0. && x.is_finite());
    let mut lo = 0;
    let mut hi = N - 1;
    while lo + 1 < hi {
        let mid = (hi + lo) / 2;
        if e4m3(mid) > x {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let a = x - e4m3(lo);
    let b = e4m3(hi) - x;
    if b < a || (a == b && hi & 1 == 0) {
        hi
    } else {
        lo
    }
}
#[derive(Default)]
struct Score {
    power: f64,
    error: f64,
    restored: f64,
    blocks: usize,
    alternate: usize,
    moved: usize,
}
impl Score {
    fn add(&mut self, raw: f32, out: f32) {
        let (x, y) = (raw as f64, out as f64);
        self.power += x * x;
        self.error += (x - y) * (x - y);
        self.restored += y * y;
    }
    fn print(&self, tag: &str, i: usize) {
        println!(
            "row {tag} {i} {} {} {} {} {} {}",
            self.power, self.error, self.restored, self.blocks, self.alternate, self.moved
        );
    }
}
fn choice<const D: usize>(x: f32, levels: &[f32; D]) -> (u8, f32) {
    let mut best = f32::INFINITY;
    let mut index = 0;
    for (k, y) in levels.iter().enumerate() {
        let r = x - y;
        let e = r * r;
        if e < best || (e == best && k & 1 == 0 && index & 1 == 1) {
            best = e;
            index = k;
        }
    }
    (index as u8, best)
}
struct Panel<const D: usize> {
    alpha: f32,
    levels: [[f32; D]; 256],
    costs: Vec<[f32; 256]>,
    indices: Vec<[u8; 256]>,
}
impl<const D: usize> Panel<D> {
    fn fit(data: &[u16], modes: [[f32; D]; 2]) -> Self {
        assert!(D == 4 || D == 8);
        let top = modes[0][D - 1];
        assert_eq!(top, modes[1][D - 1]);
        let maximum = data.iter().map(|v| v & 32767).max().unwrap();
        assert!(maximum as usize <= MAX_BITS);
        let alpha = if maximum == 0 {
            1.
        } else {
            float(maximum) / (448. * top)
        };
        assert!(alpha > 0.);
        let levels = std::array::from_fn(|s| {
            let factor = alpha * e4m3((s & 127).min(126));
            modes[s / 128].map(|x| bf(x * factor))
        });
        let n = maximum as usize + 1;
        let mut costs = vec![[0.; 256]; n];
        let mut indices = vec![[0; 256]; n];
        let mut filled = vec![false; n];
        for &bits in data {
            let k = (bits & 32767) as usize;
            if filled[k] {
                continue;
            }
            for s in 0..256 {
                let (q, c) = choice(float(k as u16), &levels[s]);
                costs[k][s] = if (s & 127) == 127 { f32::INFINITY } else { c };
                indices[k][s] = q;
            }
            filled[k] = true;
        }
        Self {
            alpha,
            levels,
            costs,
            indices,
        }
    }
    fn conventional(&self, raw: &[u16]) -> usize {
        let max = float(raw.iter().map(|v| v & 32767).max().unwrap());
        scale_index(max / (self.alpha * if D == 4 { 4. } else { 6. }))
    }
    fn losses(&self, raw: &[u16]) -> [f32; 256] {
        let mut sum = [0.; 256];
        // Fixed left fold. The GPU fitter uses the same order for candidate
        // ranking. FP64 reporting below is independent of this selector.
        for x in raw {
            let cost = &self.costs[(x & 32767) as usize];
            for (u, c) in sum.iter_mut().zip(cost) {
                *u += *c;
            }
        }
        sum
    }
    fn selected(cost: &[f32; 256]) -> usize {
        let mut best = 0;
        for s in 1..256 {
            if cost[s] < cost[best] {
                best = s;
            }
        }
        best
    }
    fn encode(&self, raw: &[u16], score: &mut Score, s: usize) -> u64 {
        let bits = if D == 4 { 3 } else { 4 };
        assert!(raw.len() * bits <= 64 && (s & 127) < 127);
        let mut payload = 0;
        for (i, &x) in raw.iter().enumerate() {
            let k = (x & 32767) as usize;
            let q = self.indices[k][s] as usize;
            let y = self.levels[s][q];
            let sign = (x >> 15) as usize;
            score.add(float(x & 32767), y);
            payload |= ((q | sign * D) as u64) << (i * bits);
        }
        score.blocks += 1;
        score.alternate += s / 128;
        score.moved += usize::from(s & 127 != self.conventional(raw));
        payload
    }
}
fn compare<const D: usize>(
    folder: &Path,
    id: usize,
    x: &[u16],
    w: usize,
    modes: [[f32; D]; 2],
    extra: bool,
) {
    let panel = Panel::fit(x, modes);
    let bits = if D == 4 { 3 } else { 4 };
    let mut fp = Score::default();
    let mut dual = Score::default();
    let mut best = Score::default();
    let label = if extra { "mid" } else { "search" };
    let mut stream = if D == 4 {
        let p = folder.join(format!("{label}{bits}x{w}-{id}.raw"));
        let mut f = BufWriter::new(File::create_new(p).unwrap());
        f.write_all(&panel.alpha.to_le_bytes()).unwrap();
        Some(f)
    } else {
        None
    };
    for raw in x.chunks_exact(w) {
        let first = panel.conventional(raw);
        let losses = panel.losses(raw);
        let candidate = if losses[first + HALF] < losses[first] {
            first + HALF
        } else {
            first
        };
        let selected = Panel::<D>::selected(&losses);
        if !extra {
            panel.encode(raw, &mut fp, first);
            panel.encode(raw, &mut dual, candidate);
        }
        let pack = panel.encode(raw, &mut best, selected);
        if let Some(f) = stream.as_mut() {
            f.write_all(&[selected as u8]).unwrap();
            f.write_all(&pack.to_le_bytes()[..(w * bits) / 8]).unwrap();
        }
    }
    if let Some(f) = stream.as_mut() {
        f.flush().unwrap();
    }
    if !extra {
        fp.print(&format!("fp{bits}x{w}"), id);
        dual.print(&format!("if{bits}x{w}"), id);
    }
    best.print(&format!("{label}{bits}x{w}"), id);
}

fn init(mode: usize) -> p4::Grid {
    let mut grid = p4::initial();
    if mode == 0 {
        return grid;
    }
    for i in 0..16 {
        let d = if i & 1 == 0 { 0 } else { 1 };
        let base = p4::initial()[i][7];
        let f = if mode % 2 == 1 { d } else { 1 - d };
        let u = match mode {
            1 | 2 => {
                if f == 0 {
                    [6., 18., 30., 42., 54., 66., 78., 90.]
                } else {
                    [2., 7., 13., 22., 32., 45., 67., 90.]
                }
            }
            3 | 4 => {
                if f == 0 {
                    [5., 15., 25., 36., 47., 59., 74., 90.]
                } else {
                    [3., 9., 15., 23., 32., 45., 63., 90.]
                }
            }
            5 | 6 => {
                if f == 0 {
                    [4., 12., 20., 29., 40., 52., 68., 90.]
                } else {
                    [2., 7., 12., 18., 26., 36., 50., 90.]
                }
            }
            7 | 8 => {
                if f == 0 {
                    [6., 18., 30., 42., 54., 66., 78., 90.]
                } else {
                    [4., 12., 20., 29., 40., 52., 68., 90.]
                }
            }
            _ => panic!(),
        };
        for j in 0..8 {
            grid[i][j] = bf(base * u[j] / 90.);
        }
    }
    grid
}

fn report(tag: &str, data: &[[u16; 32]], grid: &p4::Grid) {
    let lut = p4::lookup(grid);
    for (i, row) in grid.iter().enumerate() {
        println!("grid {tag} {i} {:?}", row.map(|v| v.to_bits() >> 16));
    }
    for (i, both) in data.chunks_exact(5120).enumerate() {
        for (j, x) in [&both[..4096], &both[4096..]].into_iter().enumerate() {
            let s = p4::measure(x, &lut, grid);
            let q = Score {
                power: s.weight,
                error: s.error,
                restored: s.reconstruction,
                ..Score::default()
            };
            q.print(tag, 2 * i + j);
        }
    }
}

fn train(mode: usize, fit: &[[u16; 32]], screen: &[[u16; 32]], test: &[[u16; 32]]) {
    let mut grid = init(mode);
    for step in 0..=32 {
        let lut = p4::lookup(&grid);
        let s = p4::measure(fit, &lut, &grid);
        if [0, 4, 8, 16, 24, 32].contains(&step) {
            let h = p4::measure(screen, &lut, &grid);
            println!(
                "screen {mode} {step} {} {} {} {}",
                s.weight, s.error, h.weight, h.error
            );
        }
        if mode == 0 && step == 16 {
            report("fit16", test, &grid);
        }
        if step == 32 {
            if mode == 0 {
                report("fit32", test, &grid);
            }
            if mode == 8 {
                report("pair32", test, &grid);
            }
            break;
        }
        grid = s.refine(&grid);
    }
}

fn main() {
    let a: Vec<String> = env::args().collect();
    assert_eq!(a.len(), 6);
    let test = p4::load(&a[3]);
    let folder = Path::new(&a[4]);
    if a[5] == "blocks" {
        report("p4", &test, &p4::initial());
        for (i, both) in test.chunks_exact(5120).enumerate() {
            for (j, data) in [&both[..4096], &both[4096..]].into_iter().enumerate() {
                let x = data.as_flattened();
                let id = 2 * i + j;
                for w in [8, 16] {
                    compare(folder, id, x, w, [FP3, INT3], false);
                    compare(folder, id, x, w, [CENTER, TAIL], true);
                }
                compare(folder, id, x, 16, [FP4, INT4], false);
            }
        }
    } else {
        let mode: usize = a[5].parse().unwrap();
        assert!(mode <= 8);
        train(mode, &p4::load(&a[1]), &p4::load(&a[2]), &test);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn positive_e4m3() {
        assert_eq!(e4m3(0), 0.);
        assert_eq!(e4m3(1), 1. / 512.);
        assert_eq!(e4m3(8), 1. / 64.);
        assert_eq!(e4m3(126), 448.);
        for i in 0..126 {
            let (a, b) = (e4m3(i), e4m3(i + 1));
            assert!(a < b);
            assert_eq!(scale_index(a), i);
            assert_eq!(scale_index((a + b) * 0.5), i + (i & 1));
        }
        assert_eq!(scale_index(499.), 126);
        assert_eq!(choice(0.5, &FP3).0, 0);
        assert_eq!(choice(1.5, &FP3).0, 2);
        assert_eq!(choice(3., &FP3).0, 2);
    }
    #[test]
    fn fp4_and_int4() {
        // A power of two keeps the example inside the Qwen weight domain.
        let unit = 1.0f32 / 512.;
        let raw = [6f32, 18., 36., 42., 2688.].map(|v| ((v * unit).to_bits() >> 16) as u16);
        let a = Panel::fit(&raw, [FP4, INT4]);
        assert_eq!(a.alpha, unit);
        let s = a.conventional(&raw[..4]);
        let costs = a.losses(&raw[..4]);
        assert_eq!(e4m3(s), 7.);
        assert_eq!(costs[s], 46. * unit * unit);
        assert_eq!(costs[s + 128], 0.);
        assert_eq!(costs[127], f32::INFINITY);
        assert_eq!(costs[255], f32::INFINITY);
    }
    #[test]
    fn sign_and_byte_order() {
        let raw = [0, 32768, 0, 32768, 0, 32768, 0, 32768];
        let mut st = Score::default();
        let a = Panel::fit(&raw, [CENTER, TAIL]);
        let s = Panel::<4>::selected(&a.losses(&raw));
        assert_eq!(s, 0);
        assert_eq!(a.encode(&raw, &mut st, s), 0x820820);
        assert_eq!(st.error, 0.);
        assert_eq!(st.alternate + st.moved, 0);
    }
}
