//! Just enough Zarr v2/v3 to read an OME-NGFF image: array metadata, chunk keys,
//! codec chain, and a decode to f32. No sharding, no filters, no writing.
use crate::codec;
use serde_json::Value;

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

#[derive(Clone, Copy, PartialEq)]
enum Comp {
    None,
    Blosc,
    Gzip,
    Zstd,
    Zlib,
}

#[derive(Clone)]
pub struct Array {
    pub shape: Vec<usize>,
    pub chunks: Vec<usize>,
    pub dtype: DType,
    big: bool,
    comp: Comp,
    crc: bool,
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

impl Array {
    /// `json` is a v3 `zarr.json` (node_type=array) or a v2 `.zarray`.
    pub fn parse(json: &Value) -> Result<Array, String> {
        let v3 = json.get("zarr_format").and_then(|v| v.as_u64()) != Some(2);
        let shape = usizes(&json["shape"]).ok_or("no shape")?;
        let (dt_key, chunk_key) = if v3 {
            ("data_type", "")
        } else {
            ("dtype", "chunks")
        };
        let dtype_str = json[dt_key].as_str().ok_or("no dtype")?;
        let (dtype, big) = DType::parse(dtype_str).ok_or(format!("dtype {dtype_str}"))?;
        let mut a = Array {
            shape,
            chunks: vec![],
            dtype,
            big,
            comp: Comp::None,
            crc: false,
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
            for c in json["codecs"].as_array().map(|v| &v[..]).unwrap_or(&[]) {
                match c["name"].as_str().unwrap_or("") {
                    "bytes" => a.big = c["configuration"]["endian"] == "big",
                    "blosc" => a.comp = Comp::Blosc,
                    "gzip" => a.comp = Comp::Gzip,
                    "zstd" => a.comp = Comp::Zstd,
                    "zlib" => a.comp = Comp::Zlib,
                    "crc32c" => a.crc = true,
                    n => return Err(format!("unsupported codec `{n}`")),
                }
            }
        } else {
            a.chunks = usizes(&json[chunk_key]).ok_or("no chunks")?;
            if let Some(s) = json["dimension_separator"].as_str() {
                a.sep = s.into();
            }
            if json
                .get("filters")
                .is_some_and(|f| f.as_array().is_some_and(|a| !a.is_empty()))
            {
                return Err("zarr v2 filters not supported".into());
            }
            a.comp = match json["compressor"]["id"].as_str() {
                None => Comp::None,
                Some("blosc") => Comp::Blosc,
                Some("gzip") => Comp::Gzip,
                Some("zstd") => Comp::Zstd,
                Some("zlib") => Comp::Zlib,
                Some(n) => return Err(format!("unsupported compressor `{n}`")),
            };
        }
        if a.chunks.len() != a.shape.len() {
            return Err("chunk/shape rank mismatch".into());
        }
        Ok(a)
    }

    pub fn grid(&self) -> Vec<usize> {
        self.shape
            .iter()
            .zip(&self.chunks)
            .map(|(s, c)| s.div_ceil(*c))
            .collect()
    }

    pub fn key(&self, idx: &[usize]) -> String {
        let ids: Vec<String> = idx.iter().map(|i| i.to_string()).collect();
        if self.prefix.is_empty() {
            ids.join(&self.sep)
        } else {
            format!("{}{}{}", self.prefix, self.sep, ids.join(&self.sep))
        }
    }

    /// Decoded chunk, always full chunk_shape sized (edge chunks include padding).
    pub fn decode(&self, raw: &[u8]) -> Result<Vec<f32>, String> {
        let mut raw = raw;
        let stripped;
        if self.crc && raw.len() >= 4 {
            stripped = &raw[..raw.len() - 4];
            raw = stripped;
        }
        let bytes = match self.comp {
            Comp::None => raw.to_vec(),
            Comp::Blosc => codec::blosc(raw)?,
            Comp::Gzip => codec::gzip(raw)?,
            Comp::Zstd => codec::zstd(raw)?,
            Comp::Zlib => codec::zlib(raw)?,
        };
        let n: usize = self.chunks.iter().product();
        let sz = self.dtype.size();
        if bytes.len() < n * sz {
            return Err(format!("chunk short: {} < {}", bytes.len(), n * sz));
        }
        Ok((0..n)
            .map(|i| self.dtype.read(&bytes[i * sz..], self.big))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const DS: &str = "/home/davide.panzeri/Documents/ome-ngff-holoviews/QEHF1_CC307-1_H9c2_Hoechst_DHAP_A43-5_1-3um_358x163.imzml_deconvolved.ome.zarr/0";

    /// Ground truth from `zarr`+`numpy` on chunk (0,0,0,0) of the sample dataset.
    #[test]
    fn blosc_zstd_bitshuffle_roundtrip() {
        let j: Value =
            serde_json::from_slice(&std::fs::read(format!("{DS}/zarr.json")).unwrap()).unwrap();
        let a = Array::parse(&j).unwrap();
        assert_eq!(a.shape, vec![26, 3, 163, 358]);
        assert_eq!(a.key(&[0, 1, 0, 0]), "c/0/1/0/0");
        let raw = std::fs::read(format!("{DS}/{}", a.key(&[0, 0, 0, 0]))).unwrap();
        let v = a.decode(&raw).unwrap();
        assert_eq!(v.len(), 163 * 358);
        let (mn, mx) = v
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(*x), b.max(*x)));
        let sum: f64 = v.iter().map(|x| *x as f64).sum();
        assert_eq!(mn, 0.0);
        assert!((mx - 1478.2550048828125).abs() < 1e-3, "max {mx}");
        assert!((sum - 230740.5).abs() < 1.0, "sum {sum}");
    }
}
