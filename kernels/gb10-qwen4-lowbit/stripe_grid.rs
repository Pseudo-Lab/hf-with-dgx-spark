//! One scaling byte per 128 expert rows, applied to reconstruction values.
//! Do not change the signed assignment or combine partial sums differently.
#[allow(dead_code)]
#[path = "matrix_grid.rs"]
mod grid;
use std::array::from_fn;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

const ROWS: usize = 128;
const MIB: usize = 1 << 20;
const MAX_GROUP: usize = 4 * MIB;

fn word(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}
fn scale(code: u8) -> f32 {
    word(0x3f00 + u16::from(code))
}
fn code(power: f64, train: f64) -> u8 {
    assert!(power > 0. && train > 0.);
    let bits = ((power / train).sqrt() as f32).to_bits();
    assert!(bits < 0x7f800000);
    let rounded = (bits + 32767 + ((bits >> 16) & 1)) >> 16;
    // Do not clip a foreign checkpoint to this Qwen4-specific range.
    assert!((0x3f00..=0x3fff).contains(&rounded));
    (rounded - 0x3f00) as u8
}

fn energy(bytes: &[u8]) -> f64 {
    bytes
        .chunks_exact(2)
        .map(|x| {
            let v = word(u16::from_le_bytes([x[0], x[1]])) as f64;
            assert!(v.abs() <= 8.);
            v * v
        })
        .sum()
}

struct Job {
    factor: u8,
    stripes: Vec<usize>,
}
fn tasks(factors: &[u8], stripe: usize) -> Vec<Job> {
    let mut ids: [Vec<usize>; 256] = from_fn(|_| Vec::new());
    for (j, &v) in factors.iter().enumerate() {
        ids[usize::from(v)].push(j);
    }
    let mut items = Vec::new();
    for (v, indices) in ids.iter().enumerate() {
        for chunk in indices.chunks(MAX_GROUP / stripe) {
            items.push(Job {
                factor: v as u8,
                stripes: chunk.to_vec(),
            });
        }
    }
    items
}

fn encode(
    raw: &[u8],
    k: usize,
    reconstruct: impl Fn(&[u8], f32) -> (Vec<u8>, f64) + Sync,
    train: f64,
    threads: usize,
) -> (f64, f64, Vec<u8>, Vec<u8>) {
    assert!(k == 512 || k == 2048);
    let stripe = k * ROWS * 2;
    assert!(raw.len() % stripe == 0 && !raw.is_empty() && (1..=16).contains(&threads));
    let powers: Vec<_> = raw.chunks_exact(stripe).map(energy).collect();
    let factors: Vec<_> = powers
        .iter()
        .map(|e| code(e / (stripe / 2) as f64, train))
        .collect();
    let runs = tasks(&factors, stripe);
    let next = AtomicUsize::new(0);
    let mut parts = std::thread::scope(|scope| {
        let worker = || {
            let mut results = Vec::new();
            while let Some(job) = runs.get(next.fetch_add(1, Ordering::Relaxed)) {
                let mut packed = Vec::with_capacity(stripe * job.stripes.len());
                for &index in &job.stripes {
                    packed.extend_from_slice(&raw[stripe * index..stripe * (index + 1)]);
                }
                let (bytes, loss) = reconstruct(&packed, scale(job.factor));
                results.push((job, bytes, loss));
            }
            results
        };
        let handles: Vec<_> = (0..threads).map(|_| scope.spawn(worker)).collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    // Restore canonical matrix order. Merge the FP64 losses in one
    // reproducible order, independent of which worker finished first.
    parts.sort_unstable_by_key(|(job, _, _)| job.stripes[0]);
    let mut stream = vec![0; raw.len() / 4];
    let mut seen = vec![false; factors.len()];
    let mut total = 0.;
    for (job, bytes, loss) in parts {
        total += loss;
        let size = stripe / 4;
        assert_eq!(bytes.len(), size * job.stripes.len());
        for (block, &index) in bytes.chunks_exact(size).zip(&job.stripes) {
            assert!(!seen[index]);
            seen[index] = true;
            stream[size * index..size * (index + 1)].copy_from_slice(block);
        }
    }
    assert!(seen.iter().all(|&x| x));
    (powers.iter().sum(), total, factors, stream)
}

fn digest(data: &[u8]) -> String {
    let mut hash = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    hash.stdin.take().unwrap().write_all(data).unwrap();
    let r = hash.wait_with_output().unwrap();
    assert!(r.status.success());
    String::from_utf8(r.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned()
}

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let books = grid::load(&args[1], 1);
    convert(&args, |raw, factor| {
        grid::scaled_words(raw, &books[0], factor)
    });
}

// Both one-bank and two-bank encoders group the very same 128-row
// stripes and use the same BF16 scales and scatter order.
pub(crate) fn convert(args: &[String], reconstruct: impl Fn(&[u8], f32) -> (Vec<u8>, f64) + Sync) {
    assert_eq!(args.len(), 4);
    let path = Path::new(&args[1]);
    let mib = args[2].parse::<usize>().unwrap();
    let k = match mib {
        1024 => 2048,
        512 => 512,
        _ => panic!("unexpected geometry"),
    };
    let threads = args[3].parse::<usize>().unwrap();
    let train = f64::from_le_bytes(
        fs::read(path.with_extension("power"))
            .unwrap()
            .try_into()
            .unwrap(),
    );
    let mut data = vec![0; mib * MIB];
    std::io::stdin().read_exact(&mut data).unwrap();
    let (energy, loss, scales, words) = encode(&data, k, reconstruct, train, threads);
    fs::write(path.with_extension("scales"), scales).unwrap();
    println!("{energy} {loss}");
    println!("{}", digest(&data));
    println!("{}", digest(&words));
    // The driver uses a private scratch directory. Only the explicit
    // .export input mode emits a word stream for a later GPU check.
    if path.extension().and_then(|x| x.to_str()) == Some("export") {
        fs::write(path.with_extension("words"), words).unwrap();
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_bytes() {
        for i in 0..=255u8 {
            let s = scale(i) as f64;
            assert_eq!(code(s * s, 1.), i);
        }
        for i in [0, 1, 126, 127, 128, 129, 253, 254] {
            let x = (scale(i) as f64 + scale(i + 1) as f64) * 0.5;
            assert_eq!(code(x * x, 1.), i + (i & 1));
        }
    }

    #[test]
    #[should_panic]
    fn too_large() {
        code(4., 1.);
    }

    #[test]
    fn grouped_assignments_are_scattered_back() {
        let book = from_fn(|t| [0.25, 0.5, 1., 2.].map(|v| if t % 2 == 0 { v } else { -v }));
        let bytes = [1f32, -1.5, 0.5, 1.5, 1.]
            .iter()
            .flat_map(|x| {
                let b = ((x.to_bits() >> 16) as u16).to_le_bytes();
                b.repeat(128 * 512)
            })
            .collect::<Vec<_>>();
        let build = |raw: &[u8], scale| grid::scaled_words(raw, &book, scale);
        let one = encode(&bytes, 512, build, 1., 1);
        assert_eq!(one, encode(&bytes, 512, build, 1., 4));
        assert_eq!(one.1, 0.);
        assert_eq!(one.2, [128, 192, 0, 192, 128]);
        for (j, block) in one.3.chunks_exact(128 * 512 / 2).enumerate() {
            let control = if j == 1 { 0x2222222au32 } else { 0x22222222 };
            assert!(block.chunks_exact(4).all(|v| v == control.to_le_bytes()));
        }
    }
}
