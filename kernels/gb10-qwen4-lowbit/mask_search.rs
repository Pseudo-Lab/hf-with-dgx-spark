//! Coordinate search over positional signs for a fixed 84-tag dictionary.
//! Each tag pair has mirrored levels, so complementing its whole mask
//! exchanges the pair. Fix the first bit to zero and search 128 choices.
use super::{m::Grid, walsh, Ids as Group, Masks, Matrix as Sample, K, P as PAIRS};
use std::array::from_fn;

struct Matrix {
    rows: Vec<Group>,
    error: Vec<[f32; K]>,
    score: Vec<[f32; PAIRS]>,
    power: f64,
}
fn costs(terms: &[[f32; 2]; 8], mask: u8) -> [f32; 2] {
    let mut s = [0.0; 2];
    for (j, x) in terms.iter().enumerate() {
        let d = (mask >> j & 1) as usize;
        s[0] += x[d];
        s[1] += x[d ^ 1];
    }
    s
}

// Index bit j chooses the sign at position j. Build the tree in the
// same FP32 addition order as the serial encoder. No reassociation.
fn alternatives(terms: &[[f32; 2]; 8]) -> [f32; 256] {
    let mut y = [0f32; 256];
    for (j, t) in terms.iter().enumerate() {
        let n = 1 << j;
        for i in 0..n {
            y[i + n] = y[i] + t[1];
            y[i] += t[0];
        }
    }
    y
}

impl Matrix {
    fn read(examples: &[Sample], books: &[Grid]) -> Vec<Self> {
        assert_eq!(examples.len(), books.len());
        examples
            .iter()
            .zip(books)
            .map(|(m, g)| {
                let error = m
                    .values
                    .iter()
                    .map(|&x| {
                        from_fn(|t| {
                            g[t].iter()
                                .fold(f32::INFINITY, |best, &y| best.min((x - y) * (x - y)))
                        })
                    })
                    .collect();
                Matrix {
                    rows: m.ids.clone(),
                    error,
                    score: vec![[0.; PAIRS]; m.ids.len()],
                    power: m.energy,
                }
            })
            .collect()
    }
    fn init(&mut self, masks: &Masks) {
        for (row, s) in self.rows.iter().zip(self.score.iter_mut()) {
            for p in 0..PAIRS {
                let t = 2 * p;
                let terms = from_fn(|j| {
                    let e = &self.error[row[j] as usize];
                    [e[t], e[t + 1]]
                });
                let [a, b] = costs(&terms, masks[p]);
                s[p] = a.min(b);
            }
        }
    }
    fn terms(&self, row: &Group, p: usize) -> [[f32; 2]; 8] {
        from_fn(|j| {
            let e = &self.error[row[j] as usize];
            [e[p * 2], e[p * 2 + 1]]
        })
    }
    fn gain(&self, p: usize) -> [f64; 128] {
        let mut benefit = [0f64; 128];
        for (row, s) in self.rows.iter().zip(&self.score) {
            // Against the best OTHER pair: all 128 choices face
            // exactly the same outside option, including the incumbent.
            let mut bound = f32::INFINITY;
            for (j, &v) in s.iter().enumerate() {
                if j != p {
                    bound = bound.min(v);
                }
            }
            let terms = self.terms(row, p);
            let lower = terms.iter().fold(0., |x, t| x + t[0].min(t[1]));
            if lower >= bound {
                continue;
            }
            let scores = alternatives(&terms);
            for (a, g) in benefit.iter_mut().enumerate() {
                let i = 2 * a;
                let y = scores[i].min(scores[255 - i]).min(bound);
                *g += f64::from(bound) - f64::from(y);
            }
        }
        benefit
    }
    fn install(&mut self, p: usize, mask: u8) {
        for (row, s) in self.rows.iter().zip(self.score.iter_mut()) {
            let terms = from_fn(|j| {
                let e = &self.error[row[j] as usize];
                [e[p * 2], e[p * 2 + 1]]
            });
            let [a, b] = costs(&terms, mask);
            s[p] = a.min(b);
        }
    }
    fn loss(&self) -> f64 {
        self.score
            .iter()
            .map(|r| r.iter().copied().fold(f32::INFINITY, f32::min) as f64)
            .sum()
    }
}
fn parallel<T: Send>(
    xs: &mut [Matrix],
    threads: usize,
    f: impl Fn(&mut Matrix) -> T + Sync,
) -> Vec<T> {
    let width = xs.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let f = &f;
        xs.chunks_mut(width)
            .map(|slice| scope.spawn(move || slice.iter_mut().map(f).collect::<Vec<_>>()))
            .collect::<Vec<_>>()
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    })
}
fn loss(xs: &[Matrix]) -> f64 {
    xs.iter().map(Matrix::loss).sum::<f64>() / xs.iter().map(|m| m.power).sum::<f64>()
}
pub(super) fn train(books: &[Grid], fit: &[Sample], screen: &[Sample], threads: usize) -> Masks {
    let mut a = Matrix::read(fit, books);
    let mut b = Matrix::read(screen, books);
    let mut masks = walsh();
    parallel(&mut a, threads, |x| x.init(&masks));
    let mut best = (f64::INFINITY, 0, masks);
    for sweep in 0..=4 {
        let mut updates = 0;
        if sweep > 0 {
            for i in 0..PAIRS {
                let gains = parallel(&mut a, threads, |x| x.gain(i));
                let totals: [f64; 128] = from_fn(|j| gains.iter().map(|g| g[j]).sum());
                let old = masks[i] as usize / 2;
                let mut chosen = old;
                for (j, &g) in totals.iter().enumerate() {
                    if g > totals[chosen] {
                        chosen = j;
                    }
                }
                if chosen != old {
                    masks[i] = (2 * chosen) as u8;
                    parallel(&mut a, threads, |x| x.install(i, masks[i]));
                    updates += 1;
                    println!(
                        "move {sweep} {i} {} {} {} {}",
                        2 * old,
                        2 * chosen,
                        totals[old],
                        totals[chosen]
                    );
                }
            }
        }
        parallel(&mut b, threads, |x| x.init(&masks));
        let eval = loss(&b);
        println!("step {sweep} {updates} {} {eval} {:?}", loss(&a), masks);
        if eval < best.0 {
            best = (eval, sweep, masks);
        }
        if sweep > 0 && updates == 0 {
            break;
        }
    }
    println!("winner {} {}", best.1, best.0);
    best.2
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_prefix_order() {
        let terms = from_fn(|j| [1f32 / (j + 1) as f32, 2f32.powi(-3 * (j as i32))]);
        let sums = alternatives(&terms);
        for i in 0..=255u8 {
            assert_eq!(costs(&terms, i), [sums[i as usize], sums[(!i) as usize]]);
        }
    }
    #[test]
    fn skip_when_another_pair_wins() {
        let mut data = Matrix {
            rows: vec![[0; 8]],
            error: vec![[1.; K]],
            score: vec![[0.; PAIRS]],
            power: 1.,
        };
        data.init(&walsh());
        assert_eq!(data.gain(0), [0.; 128]);
        data.error[0][0] = 0.;
        data.error[0][1] = 0.;
        assert_eq!(data.gain(0), [8.; 128]);
    }
}
