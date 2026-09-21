//! Just enough Zarr v2/v3 to read an OME-NGFF image: array metadata, chunk keys,
//! codec chain including sharding, and a decode to f32. No v2 filters, no writing.
use crate::codec;
use serde_json::Value;

/// C-order strides for a shape: the last axis is contiguous.
fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum DType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}

impl DType {
    fn parse(s: &str) -> Option<(DType, bool)> {
        // v2 dtypes look like "<f4" / "|u1"; v3 ones like "float32".
        let (big, name) = match s.as_bytes().first() {
            Some(b'<') | Some(b'|') | Some(b'=') => (false, &s[1..]),
            Some(b'>') => (true, &s[1..]),
            _ => (false, s),
        };
        let d = match name {
            "u1" | "uint8" | "b1" | "bool" => DType::U8,
            "i1" | "int8" => DType::I8,
            "u2" | "uint16" => DType::U16,
            "i2" | "int16" => DType::I16,
            "u4" | "uint32" => DType::U32,
            "i4" | "int32" => DType::I32,
            "u8" | "uint64" => DType::U64,
            "i8" | "int64" => DType::I64,
            "f4" | "float32" => DType::F32,
            "f8" | "float64" => DType::F64,
            _ => return None,
        };
        Some((d, big))
    }

    pub fn size(self) -> usize {
        match self {
            DType::U8 | DType::I8 => 1,
            DType::U16 | DType::I16 => 2,
            DType::U32 | DType::I32 | DType::F32 => 4,
            _ => 8,
        }
    }

    fn read(self, b: &[u8], big: bool) -> f32 {
        macro_rules! n {
            ($t:ty) => {{
                let a = b[..std::mem::size_of::<$t>()].try_into().unwrap();
                (if big {
                    <$t>::from_be_bytes(a)
                } else {
                    <$t>::from_le_bytes(a)
                }) as f32
            }};
        }
        match self {
            DType::U8 => b[0] as f32,
            DType::I8 => b[0] as i8 as f32,
            DType::U16 => n!(u16),
            DType::I16 => n!(i16),
            DType::U32 => n!(u32),
            DType::I32 => n!(i32),
            DType::U64 => n!(u64),
            DType::I64 => n!(i64),
            DType::F32 => n!(f32),
            DType::F64 => n!(f64),
        }
    }
}

/// A decompressor, by the name Zarr knows it by. `None` for stored-as-is.
fn compressor(name: &str) -> Option<Decomp> {
    match name {
        "blosc" => Some(codec::blosc),
        "gzip" => Some(codec::gzip),
        "zstd" => Some(codec::zstd),
        "zlib" => Some(codec::zlib),
        _ => None,
    }
}

type Decomp = fn(&[u8]) -> Result<Vec<u8>, String>;

/// A bytes -> bytes codec chain: at most one compressor, plus endianness and an
/// optional trailing checksum. That is every chain OME-Zarr actually writes.
#[derive(Clone, Copy, Default)]
struct Chain {
    big: bool,
    comp: Option<Decomp>,
    crc: bool,
}

impl Chain {
    fn parse(list: &[Value]) -> Result<Chain, String> {
        let mut c = Chain::default();
        for e in list {
            let n = e["name"].as_str().unwrap_or("");
            match n {
                "bytes" => c.big = e["configuration"]["endian"] == "big",
                "crc32c" => c.crc = true,
                _ => c.comp = Some(compressor(n).ok_or(format!("unsupported codec `{n}`"))?),
            }
        }
        Ok(c)
    }

    fn decode(self, raw: &[u8]) -> Result<Vec<u8>, String> {
        let raw = if self.crc && raw.len() >= 4 {
            &raw[..raw.len() - 4]
        } else {
            raw
        };
        self.comp.map_or_else(|| Ok(raw.to_vec()), |f| f(raw))
    }
}

/// `sharding_indexed`: one stored object holds a grid of inner chunks plus an index
/// of (offset, length) pairs. Common in OME-Zarr v0.5.
#[derive(Clone)]
struct Shard {
    inner: Vec<usize>,
    codecs: Chain,
    index_at_end: bool,
    index_crc: bool,
}

#[derive(Clone)]
pub struct Array {
    pub shape: Vec<usize>,
    pub chunks: Vec<usize>,
    pub dtype: DType,
    chain: Chain,
    shard: Option<Shard>,
    prefix: &'static str,
    sep: String,
    pub fill: f32,
}

fn usizes(v: &Value) -> Option<Vec<usize>> {
    Some(
        v.as_array()?
            .iter()
            .map(|x| x.as_u64().unwrap_or(0) as usize)
            .collect(),
    )
}

/// The voxel range one axis of a load actually needs: `lo..hi`, sampling every
/// `step`-th index from `lo`.
///
/// A step > 1 is how the orthoslicer copes with a pyramid that does not downsample z
/// (see `Doc::desired`): the box stays the same physical box, it is just sampled
/// coarsely along that axis. Everything downstream — which chunks to fetch, which
/// inner chunks of a shard to inflate, which rows land in the volume — is the same
/// question asked of `hits`, so the step only has to be understood here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Want {
    pub lo: usize,
    pub hi: usize,
    pub step: usize,
}

impl Want {
    pub fn new(lo: usize, hi: usize) -> Self {
        Self { lo, hi, step: 1 }
    }

    /// The first sampled index at or after `g`.
    pub fn from(&self, g: usize) -> usize {
        if g <= self.lo {
            self.lo
        } else {
            self.lo + (g - self.lo).div_ceil(self.step) * self.step
        }
    }

    /// Does any sampled index land in `[base, base + len)`? This is the whole reason
    /// a step is cheap: a chunk holding no sample is never fetched or decoded.
    pub fn hits(&self, base: usize, len: usize) -> bool {
        let a = self.from(base);
        a < self.hi && a < base + len
    }

    /// How many samples fall in `[base, base + len)`.
    pub fn count(&self, base: usize, len: usize) -> usize {
        let (a, b) = (self.from(base), self.hi.min(base + len));
        if a >= b {
            0
        } else {
            (b - a).div_ceil(self.step)
        }
    }
}

impl Array {
    /// `json` is a v3 `zarr.json` (node_type=array) or a v2 `.zarray`.
    pub fn parse(json: &Value) -> Result<Array, String> {
        let v3 = json.get("zarr_format").and_then(|v| v.as_u64()) != Some(2);
        let shape = usizes(&json["shape"]).ok_or("no shape")?;
        let dtype_str = json[if v3 { "data_type" } else { "dtype" }]
            .as_str()
            .ok_or("no dtype")?;
        let (dtype, big) = DType::parse(dtype_str).ok_or(format!("dtype {dtype_str}"))?;
        let mut a = Array {
            shape,
            chunks: vec![],
            dtype,
            chain: Chain {
                big,
                ..Default::default()
            },
            shard: None,
            prefix: "",
            sep: ".".into(),
            fill: json
                .get("fill_value")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32,
        };
        if v3 {
            a.chunks = usizes(&json["chunk_grid"]["configuration"]["chunk_shape"])
                .ok_or("no chunk_shape")?;
            a.prefix = "c";
            a.sep = "/".into();
            let ke = &json["chunk_key_encoding"];
            if ke["name"] == "v2" {
                a.prefix = "";
                a.sep = ".".into();
            }
            if let Some(s) = ke["configuration"]["separator"].as_str() {
                a.sep = s.into();
            }
            let codecs = json["codecs"].as_array().map(|v| &v[..]).unwrap_or(&[]);
            match codecs.iter().find(|c| c["name"] == "sharding_indexed") {
                None => a.chain = Chain::parse(codecs)?,
                Some(sh) => {
                    let cfg = &sh["configuration"];
                    let inner = usizes(&cfg["chunk_shape"]).ok_or("shard without chunk_shape")?;
                    let ic = cfg["index_codecs"]
                        .as_array()
                        .map(|v| &v[..])
                        .unwrap_or(&[]);
                    a.shard = Some(Shard {
                        inner,
                        codecs: Chain::parse(
                            cfg["codecs"].as_array().map(|v| &v[..]).unwrap_or(&[]),
                        )?,
                        index_at_end: cfg["index_location"] != "start",
                        index_crc: ic.iter().any(|c| c["name"] == "crc32c"),
                    });
                }
            }
        } else {
            a.chunks = usizes(&json["chunks"]).ok_or("no chunks")?;
            if let Some(s) = json["dimension_separator"].as_str() {
                a.sep = s.into();
            }
            if json
                .get("filters")
                .is_some_and(|f| f.as_array().is_some_and(|a| !a.is_empty()))
            {
                return Err("zarr v2 filters not supported".into());
            }
            if let Some(n) = json["compressor"]["id"].as_str() {
                a.chain.comp = Some(compressor(n).ok_or(format!("unsupported compressor `{n}`"))?);
            }
        }
        if a.chunks.len() != a.shape.len() {
            return Err("chunk/shape rank mismatch".into());
        }
        Ok(a)
    }

    pub fn key(&self, idx: &[usize]) -> String {
        let ids: Vec<String> = idx.iter().map(|i| i.to_string()).collect();
        if self.prefix.is_empty() {
            ids.join(&self.sep)
        } else {
            format!("{}{}{}", self.prefix, self.sep, ids.join(&self.sep))
        }
    }

    /// The granularity a reader should align a region to: the inner chunk when the
    /// array is sharded, the chunk otherwise. Snapping to the *shard* instead would
    /// round a zoomed view up to 2048 voxels an axis on the IDR v0.5 stores, which is
    /// the whole plane.
    pub fn grain(&self) -> &[usize] {
        match &self.shard {
            Some(sh) => &sh.inner,
            None => &self.chunks,
        }
    }

    /// Effective size of chunk `ci`: the nominal chunk shape clipped to the array.
    /// Writers may declare chunks far larger than the array itself, so never
    /// materialise the nominal shape.
    pub fn clipped(&self, ci: &[usize]) -> Vec<usize> {
        (0..self.chunks.len())
            .map(|i| self.chunks[i].min(self.shape[i].saturating_sub(ci[i] * self.chunks[i])))
            .collect()
    }

    /// Decodes chunk `ci`, returning only the part that lies inside the array,
    /// in C order over `self.clipped(ci)`.
    /// `want` is the voxel range the caller actually needs, per array axis. It only
    /// matters for shards: skipping the inner chunks a ROI never touches is the
    /// difference between inflating a whole 512² shard and inflating one 256² corner
    /// of it, and inflation is most of what a load costs.
    pub fn decode(&self, ci: &[usize], raw: &[u8], want: &[Want]) -> Result<Vec<f32>, String> {
        let eff = self.clipped(ci);
        if eff.is_empty() || eff.contains(&0) {
            return Ok(vec![]);
        }
        let Some((off, len)) = self.index_span() else {
            let mut out = vec![0.0f32; eff.iter().product()];
            let zero = vec![0; eff.len()];
            let bytes = self.chain.decode(raw)?;
            self.place(&self.chunks, self.chain.big, &zero, &bytes, &eff, &mut out)?;
            return Ok(out);
        };
        // a whole shard is the partial read with every span already in hand
        if raw.len() < len {
            return Err("shard shorter than its index".into());
        }
        let index = if off < 0 {
            &raw[raw.len() - len..]
        } else {
            &raw[..len]
        };
        let parts = self
            .wanted_inner(index, ci, want)
            .into_iter()
            .map(|(s, o, l)| {
                let b = raw.get(o as usize..(o + l) as usize);
                Ok((s, b.ok_or("shard index out of range")?))
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.decode_parts(ci, &parts)
    }

    /// Grid of inner chunks inside one shard.
    fn grid(&self, sh: &Shard) -> Vec<usize> {
        self.chunks
            .iter()
            .zip(&sh.inner)
            .map(|(c, i)| c.div_ceil(*i))
            .collect()
    }

    /// Origin of inner chunk `s` inside the shard, C order over `grid`.
    fn sub_base(&self, sh: &Shard, grid: &[usize], s: usize) -> Vec<usize> {
        let rank = self.chunks.len();
        let mut base = vec![0usize; rank];
        let mut rem = s;
        for i in (0..rank).rev() {
            base[i] = rem % grid[i] * sh.inner[i];
            rem /= grid[i];
        }
        base
    }

    /// Where the shard index lives: `(off, len)`, `off` negative when it sits at the
    /// end (a suffix range). `None` when the array is not sharded.
    pub fn index_span(&self) -> Option<(i64, usize)> {
        let sh = self.shard.as_ref()?;
        let n: usize = self.grid(sh).iter().product();
        let len = n * 16 + if sh.index_crc { 4 } else { 0 };
        Some((if sh.index_at_end { -(len as i64) } else { 0 }, len))
    }

    /// Whether reading `want` out of chunk `ci` by range is worth the extra requests.
    ///
    /// Counting inner chunk *slots* would mislead: `idr0066` declares a
    /// `[10,2048,2048]` chunk at every level, so at 64x64 it has 640 slots holding 10
    /// real inner chunks, and its index alone is bigger than its data. Compare the
    /// voxels instead, and leave small objects alone — one request beats two.
    pub fn worth_ranging(&self, ci: &[usize], want: &[Want]) -> bool {
        if self.shard.is_none() {
            return false;
        }
        let eff = self.clipped(ci);
        let local = self.local_want(ci, want, &eff);
        let total: usize = eff.iter().product();
        let wanted: usize = local.iter().map(|w| w.count(0, usize::MAX)).product();
        total * self.dtype.size() > 1 << 20 && wanted * 4 < total
    }

    /// The inner chunks of shard `ci` that `want` actually touches, as
    /// `(inner index, byte offset, length)` into the stored object.
    ///
    /// This is what makes a 5D store browsable: a shard is often a whole z stack
    /// (or ten planes) while the view wants one plane of it, and the plane is a few
    /// tens of KB of a many-MB object.
    pub fn wanted_inner(
        &self,
        index: &[u8],
        ci: &[usize],
        want: &[Want],
    ) -> Vec<(usize, u64, u64)> {
        let Some(sh) = &self.shard else { return vec![] };
        let (rank, eff) = (self.chunks.len(), self.clipped(ci));
        let grid = self.grid(sh);
        let local = self.local_want(ci, want, &eff);
        let mut out = vec![];
        for s in 0..grid.iter().product::<usize>() {
            let Some(e) = index.get(s * 16..s * 16 + 16) else {
                break;
            };
            let off = u64::from_le_bytes(e[..8].try_into().unwrap());
            let len = u64::from_le_bytes(e[8..].try_into().unwrap());
            if off == u64::MAX || len == 0 {
                continue; // empty inner chunk: the fill value covers it
            }
            let base = self.sub_base(sh, &grid, s);
            if (0..rank).any(|i| base[i] >= eff[i] || !local[i].hits(base[i], sh.inner[i])) {
                continue;
            }
            out.push((s, off, len));
        }
        out
    }

    /// `want`, in the chunk's own coordinates.
    fn local_want(&self, ci: &[usize], want: &[Want], eff: &[usize]) -> Vec<Want> {
        (0..eff.len())
            .map(|i| {
                // the first *sampled* index in this chunk, not just the first one the
                // ROI covers: subtracting the chunk origin from `lo` would lose the
                // step's phase, and every chunk after the first would sample the
                // wrong planes
                let g = ci[i] * self.chunks[i];
                Want {
                    lo: (want[i].from(g) - g).min(eff[i]),
                    hi: want[i].hi.saturating_sub(g).min(eff[i]),
                    step: want[i].step,
                }
            })
            .collect()
    }

    /// Builds the chunk's in-bounds box out of individually fetched inner chunks,
    /// as `wanted_inner` listed them. Everything else keeps the fill value.
    pub fn decode_parts(&self, ci: &[usize], parts: &[(usize, &[u8])]) -> Result<Vec<f32>, String> {
        let sh = self.shard.as_ref().ok_or("not a sharded array")?;
        let eff = self.clipped(ci);
        if eff.is_empty() || eff.contains(&0) {
            return Ok(vec![]);
        }
        let grid = self.grid(sh);
        let mut out = vec![self.fill; eff.iter().product()];
        for (s, raw) in parts {
            let base = self.sub_base(sh, &grid, *s);
            let bytes = sh.codecs.decode(raw)?;
            self.place(&sh.inner, sh.codecs.big, &base, &bytes, &eff, &mut out)?;
        }
        Ok(out)
    }

    /// Copies one decoded block — C order over `inner`, sitting at `base` inside the
    /// chunk — into the chunk's in-bounds buffer, a row of the last axis at a time.
    fn place(
        &self,
        inner: &[usize],
        big: bool,
        base: &[usize],
        bytes: &[u8],
        eff: &[usize],
        out: &mut [f32],
    ) -> Result<(), String> {
        let rank = self.chunks.len();
        if (0..rank).any(|i| base[i] >= eff[i]) {
            return Ok(()); // wholly outside the array
        }
        // walk only the part of the block that lands inside the array:
        // shards are mostly padding here, so touching all of it is wasteful
        let lim: Vec<usize> = (0..rank).map(|i| inner[i].min(eff[i] - base[i])).collect();
        let (si, di) = (strides(inner), strides(eff));
        let dst0: usize = (0..rank).map(|i| base[i] * di[i]).sum();
        let sz = self.dtype.size();
        let run = lim[rank - 1];
        let mut sub = vec![0usize; rank];
        'e: loop {
            let src: usize = (0..rank).map(|i| sub[i] * si[i]).sum();
            let dst: usize = dst0 + (0..rank).map(|i| sub[i] * di[i]).sum::<usize>();
            let row = bytes
                .get(src * sz..(src + run) * sz)
                .ok_or("chunk shorter than its shape")?;
            for (o, b) in out[dst..dst + run].iter_mut().zip(row.chunks_exact(sz)) {
                *o = self.dtype.read(b, big);
            }
            // the last axis was the run, so the odometer skips it
            for i in (0..rank - 1).rev() {
                sub[i] += 1;
                if sub[i] < lim[i] {
                    continue 'e;
                }
                sub[i] = 0;
            }
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "everything", for the tests that read a chunk whole.
    fn whole(a: &Array) -> Vec<Want> {
        a.shape.iter().map(|&n| Want::new(0, n)).collect()
    }

    /// A hand-built 4x4 shard of 2x2 inner chunks, one of them empty.
    #[test]
    fn sharding_indexed() {
        let meta: Value = serde_json::from_str(
            r#"{"zarr_format":3,"node_type":"array","shape":[4,4],"data_type":"uint8",
                "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4]}},
                "chunk_key_encoding":{"name":"default"},"fill_value":9,
                "codecs":[{"name":"sharding_indexed","configuration":{
                    "chunk_shape":[2,2],
                    "codecs":[{"name":"bytes","configuration":{"endian":"little"}}],
                    "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}}]}"#,
        )
        .unwrap();
        let a = Array::parse(&meta).unwrap();
        // a reader must align to the inner chunk, not the 4x4 shard
        assert_eq!(a.grain(), [2, 2]);

        // inner chunks in C order: (0,0) (0,1) (1,0) (1,1); leave (1,0) empty
        let bodies: [Option<[u8; 4]>; 4] = [
            Some([1, 2, 3, 4]),
            Some([5, 6, 7, 8]),
            None,
            Some([13, 14, 15, 16]),
        ];
        let mut data = Vec::new();
        let mut index = Vec::new();
        for b in bodies {
            match b {
                Some(v) => {
                    index.extend_from_slice(&(data.len() as u64).to_le_bytes());
                    index.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    data.extend_from_slice(&v);
                }
                None => index.extend_from_slice(&[u64::MAX.to_le_bytes(); 2].concat()),
            }
        }
        data.extend_from_slice(&index); // index_location defaults to "end"

        let v = a.decode(&[0, 0], &data, &whole(&a)).unwrap();
        #[rustfmt::skip]
        let want = [
            1.0, 2.0, 5.0, 6.0,
            3.0, 4.0, 7.0, 8.0,
            9.0, 9.0, 13.0, 14.0,
            9.0, 9.0, 15.0, 16.0,
        ];
        assert_eq!(v, want);

        // and the partial path: only the inner chunks a ROI touches, read by their
        // index entries, must give the same voxels as decoding the whole shard.
        let (off, len) = a.index_span().unwrap();
        assert_eq!((off, len), (-64, 64));
        let idx = &data[data.len() - len..];
        let roi = [Want::new(2, 4), Want::new(0, 2)]; // bottom-left inner chunk only: the empty one
        assert!(a.wanted_inner(idx, &[0, 0], &roi).is_empty());
        let roi = [Want::new(0, 2), Want::new(2, 4)]; // top-right inner chunk
        let parts = a.wanted_inner(idx, &[0, 0], &roi);
        assert_eq!(parts.len(), 1);
        let got: Vec<(usize, &[u8])> = parts
            .iter()
            .map(|(s, o, l)| (*s, &data[*o as usize..(o + l) as usize]))
            .collect();
        let part = a.decode_parts(&[0, 0], &got).unwrap();
        let full = a.decode(&[0, 0], &data, &roi).unwrap();
        assert_eq!(part, full);
        // a strided want reaches only the inner chunks holding a sampled index: a step
        // of 4 asks for row 0 alone, so the bottom half of the shard is never inflated
        let strided = [
            Want {
                lo: 0,
                hi: 4,
                step: 4,
            },
            Want::new(0, 4),
        ];
        assert_eq!(a.wanted_inner(idx, &[0, 0], &strided).len(), 2); // the top row's two
        let v = a.decode(&[0, 0], &data, &strided).unwrap();
        assert_eq!(&v[..4], &[1.0, 2.0, 5.0, 6.0]); // the sampled row is real
        assert!(v[8..].iter().all(|x| *x == 9.0), "unsampled rows stay fill");
        assert_eq!(part[2], 5.0); // the wanted chunk landed
        assert_eq!(part[0], 9.0); // everything else is the fill value
    }

    /// Writers declare chunks bigger than the array; decode must clip, not allocate
    /// the nominal shape (some IDR v0.5 arrays are 64x64 with a 2048x2048 chunk).
    #[test]
    fn chunk_larger_than_array() {
        let meta: Value = serde_json::from_str(
            r#"{"zarr_format":3,"node_type":"array","shape":[3,2],"data_type":"uint8",
                "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4]}},
                "chunk_key_encoding":{"name":"default"},"fill_value":0,
                "codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}"#,
        )
        .unwrap();
        let a = Array::parse(&meta).unwrap();
        assert_eq!(a.clipped(&[0, 0]), vec![3, 2]);
        let raw: Vec<u8> = (0..16).collect(); // full 4x4 chunk, row-major
        assert_eq!(
            a.decode(&[0, 0], &raw, &whole(&a)).unwrap(),
            [0.0, 1.0, 4.0, 5.0, 8.0, 9.0]
        );
    }

    /// Blosc + zstd + **bitshuffle**, the landmine written up under "Codec landmines":
    /// a plain LSB-first full bit transpose, derived empirically rather than from any
    /// spec, and skipped entirely on a block that is not a whole number of 8-element
    /// groups. The chunk below was encoded by **c-blosc**, not by us, so this pins the
    /// decoder against an independent implementation:
    ///
    /// ```text
    /// uv run --with numcodecs --with numpy python -c "
    /// import numcodecs, numpy as np
    /// b = numcodecs.Blosc(cname='zstd', clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE)
    /// a = ((np.arange(64*64, dtype='<u2') * 7) % 1000).reshape(64, 64)
    /// print(','.join(str(x) for x in b.encode(a.tobytes())))"
    /// ```
    ///
    /// It is inline and 361 bytes because the suite is offline and fixture-free: a
    /// store on disk is one machine's, and a store over the network is IDR's uptime.
    #[test]
    fn blosc_zstd_bitshuffle_roundtrip() {
        #[rustfmt::skip]
        const CHUNK: &[u8] = &[
            2, 1, 148, 1, 0, 32, 0, 0, 0, 32, 0, 0, 105, 1, 0, 0, 20, 0, 0, 0, 81, 1, 0,
            0, 40, 181, 47, 253, 96, 0, 31, 61, 10, 0, 18, 8, 25, 28, 192, 37, 29, 154,
            254, 167, 183, 198, 223, 248, 7, 253, 117, 5, 169, 9, 109, 113, 201, 111,
            52, 172, 229, 162, 161, 243, 181, 83, 232, 244, 234, 71, 95, 145, 253, 163,
            171, 252, 246, 93, 237, 163, 29, 22, 183, 221, 135, 165, 229, 62, 158, 22,
            242, 177, 150, 81, 133, 231, 138, 170, 234, 185, 42, 3, 141, 97, 30, 101,
            44, 237, 48, 134, 101, 145, 135, 177, 130, 16, 9, 144, 12, 39, 144, 142, 32,
            29, 78, 110, 178, 200, 14, 22, 217, 205, 66, 66, 216, 68, 102, 128, 182,
            168, 209, 226, 81, 105, 216, 13, 160, 131, 164, 57, 18, 160, 16, 84, 40, 42,
            69, 128, 112, 60, 2, 65, 8, 66, 128, 64, 5, 4, 81, 75, 34, 9, 176, 242, 73,
            121, 186, 111, 173, 52, 247, 178, 190, 247, 178, 190, 55, 217, 151, 250,
            221, 151, 250, 221, 204, 222, 212, 239, 222, 212, 239, 6, 229, 82, 140, 202,
            13, 42, 49, 161, 76, 60, 173, 100, 181, 137, 153, 22, 204, 214, 12, 109,
            145, 219, 230, 56, 74, 108, 67, 74, 108, 135, 63, 219, 246, 63, 219, 246,
            159, 95, 182, 79, 90, 182, 79, 22, 231, 198, 45, 85, 158, 47, 114, 222, 42,
            49, 148, 253, 79, 139, 129, 235, 207, 122, 179, 36, 167, 67, 150, 12, 128,
            157, 68, 56, 190, 105, 179, 3, 251, 167, 212, 132, 170, 85, 153, 30, 237,
            18, 225, 240, 179, 247, 7, 246, 73, 60, 231, 42, 62, 39, 172, 23, 194, 121,
            254, 138, 251, 251, 13, 166, 126, 107, 113, 199, 10, 152, 146, 132, 65, 65,
            93, 130, 6, 209, 60, 188, 141, 104, 15, 95, 215, 215, 63, 166, 136, 188,
            170, 37, 183, 183, 228, 106, 232, 41, 78, 28, 205, 11, 222, 142, 114, 253,
            79, 49, 252, 183, 162, 254, 250, 12, 62
        ];
        let meta: Value = serde_json::from_str(
            r#"{"zarr_format":3,"node_type":"array","shape":[64,64],"data_type":"uint16",
                "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[64,64]}},
                "chunk_key_encoding":{"name":"default"},"fill_value":0,
                "codecs":[{"name":"bytes","configuration":{"endian":"little"}},
                          {"name":"blosc","configuration":{"cname":"zstd","clevel":5,
                           "shuffle":"bitshuffle","typesize":2,"blocksize":0}}]}"#,
        )
        .unwrap();
        let a = Array::parse(&meta).unwrap();
        let v = a.decode(&[0, 0], CHUNK, &whole(&a)).unwrap();
        assert_eq!(v.len(), 64 * 64);
        // every voxel, not a checksum: a bit transpose that is off by one bit plane
        // still sums the same if it only moves values between elements
        for (i, got) in v.iter().enumerate() {
            assert_eq!(*got, ((i as u32 * 7) % 1000) as f32, "voxel {i}");
        }
    }
}
