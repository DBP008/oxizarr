//! Pure-Rust decoders for the codecs OME-Zarr actually ships with.
//! No C deps, so wasm32-unknown-unknown builds with zero toolchain fuss.
use std::io::Read;

fn drain(mut r: impl Read) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    r.read_to_end(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

pub fn zstd(src: &[u8]) -> Result<Vec<u8>, String> {
    drain(ruzstd::decoding::StreamingDecoder::new(src).map_err(|e| e.to_string())?)
}

thread_local! {
    static DEC: std::cell::RefCell<ruzstd::decoding::FrameDecoder> =
        std::cell::RefCell::new(ruzstd::decoding::FrameDecoder::new());
}

/// Appends one decompressed zstd frame of known size to `out`.
///
/// ruzstd allocates its window and scratch buffers on first use and reuses them on
/// `reset`, so one decoder per thread is far cheaper than the `StreamingDecoder` per
/// block that `zstd` creates — a single shard here holds thousands of blocks, and
/// that allocation was most of the decode time.
#[cfg_attr(feature = "libzstd", allow(dead_code))]
pub fn zstd_into(src: &[u8], want: usize, out: &mut Vec<u8>) -> Result<(), String> {
    out.reserve(want);
    if DEC
        .with(|d| d.borrow_mut().decode_all_to_vec(src, out))
        .is_ok()
    {
        return Ok(());
    }
    // the block header lied about the size: fall back to growing the output
    out.extend_from_slice(&zstd(src)?);
    Ok(())
}

pub fn gzip(src: &[u8]) -> Result<Vec<u8>, String> {
    drain(flate2::read::MultiGzDecoder::new(src))
}

pub fn zlib(src: &[u8]) -> Result<Vec<u8>, String> {
    drain(flate2::read::ZlibDecoder::new(src))
}

/// Undo blosc's byte shuffle: input is grouped by byte-position, output by element.
fn unshuffle(src: &[u8], elem: usize) -> Vec<u8> {
    let n = src.len() / elem;
    let mut out = vec![0u8; src.len()];
    // The `elem == 2` pair is what carries this: one `chunks_exact_mut(2)` over two
    // halves vectorises and runs ~24x the generic loop below, which is stuck on a
    // strided read per byte. typesize 2 is also what the IDR stores actually ship.
    //
    // The generic arm walks the output in order and gathers. That was once justified
    // here as vectorising where the scatter (the obvious transcription of blosc's
    // forward pass) does not; re-measured on rustc 1.97 that is not true — a scatter
    // is ~1.4x *faster* at every block size. It is kept because it is the arm the
    // roundtrip test covers and it is off the hot path, not because it is quicker.
    if elem == 2 {
        let (lo, hi) = src.split_at(n);
        for ((o, a), b) in out.chunks_exact_mut(2).zip(lo).zip(hi) {
            (o[0], o[1]) = (*a, *b);
        }
    } else {
        for (i, o) in out[..n * elem].chunks_exact_mut(elem).enumerate() {
            for (b, d) in o.iter_mut().enumerate() {
                *d = src[b * n + i];
            }
        }
    }
    out[n * elem..].copy_from_slice(&src[n * elem..]);
    out
}

/// Undo blosc's bit shuffle: the forward pass is a full bit transpose of the block,
/// writing bit `B` of every element consecutively (`out_bit = B * n + i`), LSB first.
/// Callers must check `n % 8 == 0`; blosc leaves such blocks untouched.
// Eight elements at a time: byte column `j` of eight consecutive elements is the
// 8x8 bit matrix whose rows are bit-planes `8j..8j+8` at that group, so one u64
// transpose replaces 64 single-bit moves (~10x the old per-bit loop).
fn bitunshuffle(src: &[u8], elem: usize) -> Vec<u8> {
    let n = src.len() / elem;
    let g = n / 8; // callers guarantee n % 8 == 0; bytes per bit-plane
    let mut out = vec![0u8; src.len()];
    for j in 0..elem {
        let planes: [&[u8]; 8] = std::array::from_fn(|k| &src[(8 * j + k) * g..][..g]);
        for gi in 0..g {
            let x = u64::from_le_bytes(std::array::from_fn(|k| planes[k][gi]));
            let r = transpose8(x).to_le_bytes();
            for (m, &v) in r.iter().enumerate() {
                out[(gi * 8 + m) * elem + j] = v;
            }
        }
    }
    out
}

/// Transpose of an 8x8 bit matrix (byte = row, LSB = column 0).
fn transpose8(mut x: u64) -> u64 {
    let mut t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

/// blosc1 container (the format numcodecs/blosc writes, and zarr v3's `blosc` codec).
pub fn blosc(src: &[u8]) -> Result<Vec<u8>, String> {
    if src.len() < 16 {
        return Err("blosc: short header".into());
    }
    let flags = src[2];
    let elem = (src[3] as usize).max(1);
    // `src` is bytes off the network: every length in the header is corruption's
    // to choose, so nothing derived from one may index without a bound.
    let rd = |o: usize| -> Result<usize, String> {
        let b = src.get(o..o + 4).ok_or("blosc: truncated header")?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()) as usize)
    };
    let (nbytes, blocksize) = (rd(4)?, rd(8)?);
    if flags & 2 != 0 {
        // memcpyed, no compression
        return Ok(src
            .get(16..16 + nbytes)
            .ok_or("blosc: truncated memcpy body")?
            .to_vec());
    }
    if blocksize == 0 {
        return Err("blosc: zero blocksize".into());
    }
    let nblocks = nbytes.div_ceil(blocksize);
    let split = flags & 0x10 == 0; // blocks may be cut into `typesize` streams
    let mut out = Vec::with_capacity(nbytes);
    for i in 0..nblocks {
        let start = rd(16 + i * 4)?;
        let want = blocksize.min(nbytes - i * blocksize);
        // How many length-prefixed streams this block holds (the rule in blosc_d).
        // Block offsets are NOT in increasing order, so the end of a block can only
        // be found by walking its streams.
        let nsplits = if split && elem <= 16 && want / elem >= 128 && want == blocksize {
            elem
        } else {
            1
        };
        let neblock = want / nsplits;
        let mut block = Vec::with_capacity(want);
        let mut p = start;
        for _ in 0..nsplits {
            let n = u32::from_le_bytes(
                src.get(p..p + 4)
                    .ok_or("blosc: bad block offset")?
                    .try_into()
                    .unwrap(),
            ) as usize;
            let raw = src.get(p + 4..p + 4 + n).ok_or("blosc: truncated stream")?;
            p += 4 + n;
            if n == neblock {
                block.extend_from_slice(raw); // stored uncompressed
                continue;
            }
            match flags >> 5 {
                0 => return Err("blosc: blosclz not supported (use zstd/lz4/zlib)".into()),
                1 => block.extend_from_slice(
                    &lz4_flex::block::decompress(raw, neblock).map_err(|e| e.to_string())?,
                ),
                3 => block.extend_from_slice(&zlib(raw)?),
                #[cfg(feature = "libzstd")]
                4 => block.extend_from_slice(
                    &zstd::bulk::decompress(raw, neblock).map_err(|e| e.to_string())?,
                ),
                #[cfg(not(feature = "libzstd"))]
                4 => zstd_into(raw, neblock, &mut block)?,
                c => return Err(format!("blosc: compressor format {c} not supported")),
            }
        }
        // byte shuffle is a no-op at typesize 1, but bit shuffle is not; and blosc
        // leaves a block alone unless it holds a whole number of 8-element groups
        // (see blosc_c / blosc_internal_bitshuffle in c-blosc)
        if flags & 4 != 0 {
            if (block.len() / elem).is_multiple_of(8) {
                block = bitunshuffle(&block, elem);
            }
        } else if flags & 1 != 0 && elem > 1 {
            block = unshuffle(&block, elem);
        }
        out.extend_from_slice(&block);
    }
    out.truncate(nbytes);
    Ok(out)
}

#[cfg(test)]
mod tests {
    /// A real int8 label chunk: lz4, byte shuffle, five blocks — and block offsets
    /// that are *not* in increasing order, so a block's end can only be found by
    /// walking its length-prefixed streams.
    /// The byte shuffle is its own inverse only if you get the layout right, and the
    /// real-data tests all happen to be typesize 1 (where it is a no-op) or bitshuffle.
    #[test]
    fn unshuffle_inverts_the_shuffle() {
        for elem in [2usize, 3, 4, 8] {
            let src: Vec<u8> = (0..1000u32).map(|i| (i * 37 % 251) as u8).collect();
            let n = src.len() / elem;
            // what blosc writes: byte b of every element, consecutively
            let mut shuf = vec![0u8; src.len()];
            for b in 0..elem {
                for i in 0..n {
                    shuf[b * n + i] = src[i * elem + b];
                }
            }
            shuf[n * elem..].copy_from_slice(&src[n * elem..]); // the ragged tail
            assert_eq!(super::unshuffle(&shuf, elem), src, "typesize {elem}");
        }
    }

    /// The bit-at-a-time definition of the transpose, kept as the oracle for the
    /// word-at-a-time `bitunshuffle`.
    fn bitunshuffle_ref(src: &[u8], elem: usize) -> Vec<u8> {
        let n = src.len() / elem;
        let mut out = vec![0u8; src.len()];
        for b in 0..elem * 8 {
            for i in 0..n {
                let s = b * n + i;
                out[i * elem + (b >> 3)] |= ((src[s >> 3] >> (s & 7)) & 1) << (b & 7);
            }
        }
        out
    }

    #[test]
    fn bitunshuffle_matches_the_bit_definition() {
        for elem in [1usize, 2, 3, 4, 8] {
            for n in [8usize, 16, 24, 1000, 4096] {
                let src: Vec<u8> = (0..n * elem)
                    .map(|i| (i as u32).wrapping_mul(2654435761) as u8 ^ (i >> 3) as u8)
                    .collect();
                assert_eq!(super::bitunshuffle(&src, elem), bitunshuffle_ref(&src, elem), "elem {elem} n {n}");
            }
        }
    }

    /// Stopwatch, not an assertion: `BENCH_SHARD=<shard file> cargo test --release
    /// chunk_stopwatch -- --ignored --nocapture` times one real inner chunk.
    #[test]
    #[ignore = "needs BENCH_SHARD"]
    fn chunk_stopwatch() {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(std::env::var("BENCH_SHARD").unwrap()).unwrap();
        let len = f.seek(SeekFrom::End(0)).unwrap();
        let n: u64 = std::env::var("BENCH_INNER").map_or(128, |v| v.parse().unwrap());
        let mut idx = vec![0u8; (n * 16 + 4) as usize];
        f.seek(SeekFrom::Start(len - idx.len() as u64)).unwrap();
        f.read_exact(&mut idx).unwrap();
        let (mut off, mut sz) = (0, 0);
        for k in 0..n as usize {
            let o = u64::from_le_bytes(idx[k * 16..k * 16 + 8].try_into().unwrap());
            let l = u64::from_le_bytes(idx[k * 16 + 8..k * 16 + 16].try_into().unwrap());
            if l > sz {
                (off, sz) = (o, l);
            }
        }
        let mut raw = vec![0u8; sz as usize];
        f.seek(SeekFrom::Start(off)).unwrap();
        f.read_exact(&mut raw).unwrap();
        println!("chunk {} B compressed, flags {:#x}, typesize {}", raw.len(), raw[2], raw[3]);
        let t = std::time::Instant::now();
        let mut out = vec![];
        for _ in 0..10 {
            out = super::blosc(&raw).unwrap();
        }
        println!("blosc  {:?} per chunk ({} B out)", t.elapsed() / 10, out.len());
        let t = std::time::Instant::now();
        for _ in 0..10 {
            std::hint::black_box(super::bitunshuffle(&out, 2));
        }
        println!("bitunshuffle alone {:?} per chunk", t.elapsed() / 10);
    }
}
