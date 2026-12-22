//! Count W3 codes after 0 to 9 history bits. No raw symbol is written.
//! The caller checks the two byte regions against a pinned safetensors file.
use std::{
    env,
    fs::File,
    io::{self, Write},
    os::unix::fs::FileExt,
    thread,
};

const SYMBOLS: usize = 4096;
const PART: usize = 10_000_224;

fn count(lo: &[u8], hi: &[u8], hist: &mut [u64; SYMBOLS]) {
    assert_eq!(lo.len(), 2 * hi.len());
    assert_eq!(hi.len() % 16, 0);
    for (a, b) in lo.chunks_exact(32).zip(hi.chunks_exact(16)) {
        let mut context = 0;
        for (word, &top) in a.chunks_exact(2).zip(b) {
            let raw = u16::from_le_bytes([word[0], word[1]]);
            for j in 0..8 {
                let code = ((raw >> (2 * j)) & 3) as usize | (((top >> j) & 1) as usize) << 2;
                let key = context << 3 | code;
                hist[key] += 1;
                context = key & 511;
            }
        }
    }
}

fn scan(f: &File, first: usize, lo: u64, hi: u64) -> io::Result<[u64; SYMBOLS]> {
    const CHUNK: usize = 32_768;
    let mut low = vec![0; CHUNK * 32];
    let mut high = vec![0; CHUNK * 16];
    let mut hist = [0; SYMBOLS];
    for j in (0..PART).step_by(CHUNK) {
        let n = CHUNK.min(PART - j);
        let i = (first + j) as u64;
        f.read_exact_at(&mut low[..n * 32], lo + 32 * i)?;
        f.read_exact_at(&mut high[..n * 16], hi + 16 * i)?;
        count(&low[..n * 32], &high[..n * 16], &mut hist);
    }
    assert_eq!(hist.iter().sum::<u64>(), (PART * 128) as u64);
    Ok(hist)
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().collect();
    assert_eq!(args.len(), 4);
    let f = File::open(&args[1])?;
    let base = |i: usize| args[i].to_str().unwrap().parse::<u64>().unwrap();
    let (lo, hi) = (base(2), base(3));
    let mut out = io::BufWriter::new(io::stdout().lock());
    for start in (0..16).step_by(4) {
        let rows = thread::scope(|scope| {
            let jobs: Vec<_> = (start..start + 4)
                .map(|part| {
                    let file = &f;
                    scope.spawn(move || scan(file, part * PART, lo, hi))
                })
                .collect();
            jobs.into_iter()
                .map(|t| t.join().unwrap())
                .collect::<io::Result<Vec<_>>>()
        })?;
        for hist in rows {
            for n in hist {
                out.write_all(&n.to_le_bytes())?;
            }
        }
    }
    out.flush()
}

#[test]
fn lane_order_and_row_reset() {
    // Every possible code repeatedly, row 2 starts with zeros.
    let mut low = [0; 64];
    let mut high = [0; 32];
    low[..32].fill(0xe4);
    high[..16].fill(0xf0);
    let mut actual = [0; SYMBOLS];
    count(&low, &high, &mut actual);
    let mut expect = [0; SYMBOLS];
    for j in 0usize..128 {
        let c = |prev: usize| if j >= prev { (j - prev) % 8 } else { 0 };
        expect[c(0) + 8 * c(1) + 64 * c(2) + 512 * c(3)] += 1;
    }
    expect[0] += 128;
    assert_eq!(actual, expect);
}
