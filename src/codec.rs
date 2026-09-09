//! Pure-Rust decoders for the codecs OME-Zarr actually ships with.
//! No C deps, so wasm32-unknown-unknown builds with zero toolchain fuss.
use std::io::Read;

pub fn zstd(src: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    ruzstd::decoding::StreamingDecoder::new(src)
        .map_err(|e| e.to_string())?
        .read_to_end(&mut out)
        .map_err(|e| e.to_string())?;
    Ok(out)
}

pub fn gzip(src: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    flate2::read::MultiGzDecoder::new(src)
        .read_to_end(&mut out)
        .map_err(|e| e.to_string())?;
    Ok(out)
}

pub fn zlib(src: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    flate2::read::ZlibDecoder::new(src)
        .read_to_end(&mut out)
        .map_err(|e| e.to_string())?;
    Ok(out)
}

/// Undo blosc's byte shuffle: input is grouped by byte-position, output by element.
fn unshuffle(src: &[u8], elem: usize) -> Vec<u8> {
    let n = src.len() / elem;
    let mut out = vec![0u8; src.len()];
    for b in 0..elem {
        for i in 0..n {
            out[i * elem + b] = src[b * n + i];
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
    let elem = src[3] as usize;
    let rd = |o: usize| u32::from_le_bytes(src[o..o + 4].try_into().unwrap()) as usize;
    let (nbytes, blocksize) = (rd(4), rd(8));
    if flags & 2 != 0 {
        return Ok(src[16..16 + nbytes].to_vec()); // memcpyed, no compression
    }
    if blocksize == 0 {
        return Err("blosc: zero blocksize".into());
    }
    let nblocks = nbytes.div_ceil(blocksize);
    let mut out = Vec::with_capacity(nbytes);
    for i in 0..nblocks {
        let start = rd(16 + i * 4);
        let end = if i + 1 < nblocks {
            rd(16 + (i + 1) * 4)
        } else {
            src.len()
        };
        let blk = src.get(start..end).ok_or("blosc: bad block offset")?;
        let want = blocksize.min(nbytes - i * blocksize);
        // A block holds one or more length-prefixed streams (blosc "splits" a block
        // into `typesize` streams for some compressors); walk them to count.
        let mut spans = Vec::new();
        let mut p = 0;
        while p + 4 <= blk.len() {
            let n = u32::from_le_bytes(blk[p..p + 4].try_into().unwrap()) as usize;
            let s = blk.get(p + 4..p + 4 + n).ok_or("blosc: truncated stream")?;
            spans.push(s);
            p += 4 + n;
        }
        if spans.is_empty() {
            return Err("blosc: empty block".into());
        }
        let per = want / spans.len();
        let mut block = Vec::with_capacity(want);
        for (j, raw) in spans.iter().enumerate() {
            let n = if j + 1 == spans.len() {
                want - per * j
            } else {
                per
            };
            if raw.len() == n {
                block.extend_from_slice(raw); // stored uncompressed
                continue;
            }
            block.extend_from_slice(&match flags >> 5 {
                0 => return Err("blosc: blosclz not supported (use zstd/lz4/zlib)".into()),
                1 => lz4_flex::block::decompress(raw, n).map_err(|e| e.to_string())?,
                3 => zlib(raw)?,
                4 => zstd(raw)?,
                c => return Err(format!("blosc: compressor format {c} not supported")),
            });
        }
        if elem > 1 {
            block = if flags & 4 != 0 {
                // blosc skips bitshuffle entirely unless the block holds a whole
                // number of 8-element groups (see blosc_internal_bitshuffle)
                if (block.len() / elem) % 8 == 0 {
                    bitunshuffle(&block, elem)
                } else {
                    block
                }
            } else if flags & 1 != 0 {
                unshuffle(&block, elem)
            } else {
                block
            };
        }
        out.extend_from_slice(&block);
    }
    out.truncate(nbytes);
    Ok(out)
}
