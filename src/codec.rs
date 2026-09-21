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
// ponytail: naive bit loop, ~2 ms per 256 KB chunk. Vectorise if profiling says so.
fn bitunshuffle(src: &[u8], elem: usize) -> Vec<u8> {
    let n = src.len() / elem;
    let mut out = vec![0u8; src.len()];
    for b in 0..elem * 8 {
        let base = b * n;
        for i in 0..n {
            let s = base + i;
            out[i * elem + (b >> 3)] |= ((src[s >> 3] >> (s & 7)) & 1) << (b & 7);
        }
    }
    out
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
}
