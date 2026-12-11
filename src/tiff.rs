//! A front-to-back TIFF writer: every page is the same size, so every offset is
//! known before the first byte goes out, and the file can be streamed straight to
//! disk (or a browser `FileSystemWritableFileStream`) one plane at a time, never
//! seeking. Uncompressed, one strip per page. BigTIFF past 4 GB.
//!
//! Layout: header + description, then per page its pixels followed by its IFD
//! (and the IFD's out-of-line values). Write `head()`, then for each page the
//! plane's bytes and `page(k)`.

use crate::zarr::DType;

/// A TIFF sample type. The store's own dtype where TIFF readers take it, f32
/// otherwise (`Px::of`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Px {
    U8,
    U16,
    I16,
    U32,
    I32,
    F32,
}

impl Px {
    // ponytail: i8 / 64-bit stores go out as f32 — and every value came through f32
    // anyway (`Array::decode`), so ids past 2^24 in a u32/u64 label image are
    // already rounded. A raw path that never leaves the stored bytes would fix both.
    pub fn of(d: DType) -> Px {
        match d {
            DType::U8 => Px::U8,
            DType::U16 => Px::U16,
            DType::I16 => Px::I16,
            DType::U32 => Px::U32,
            DType::I32 => Px::I32,
            _ => Px::F32,
        }
    }
    pub fn size(self) -> usize {
        match self {
            Px::U8 => 1,
            Px::U16 | Px::I16 => 2,
            _ => 4,
        }
    }
    /// SampleFormat: 1 unsigned, 2 signed, 3 float.
    fn format(self) -> u16 {
        match self {
            Px::U8 | Px::U16 | Px::U32 => 1,
            Px::I16 | Px::I32 => 2,
            Px::F32 => 3,
        }
    }
    /// The OME-XML `Type`.
    pub fn ome(self) -> &'static str {
        match self {
            Px::U8 => "uint8",
            Px::U16 => "uint16",
            Px::I16 => "int16",
            Px::U32 => "uint32",
            Px::I32 => "int32",
            Px::F32 => "float",
        }
    }
    /// Little-endian bytes of `v`, rounded and clamped into this type.
    pub fn encode(self, v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * self.size());
        for &x in v {
            let r = x.round();
            match self {
                Px::U8 => out.push(r.clamp(0.0, 255.0) as u8),
                Px::U16 => out.extend((r.clamp(0.0, 65535.0) as u16).to_le_bytes()),
                Px::I16 => out.extend((r.clamp(-32768.0, 32767.0) as i16).to_le_bytes()),
                Px::U32 => out.extend((r.max(0.0) as u32).to_le_bytes()),
                Px::I32 => out.extend((r as i32).to_le_bytes()),
                Px::F32 => out.extend(x.to_le_bytes()),
            }
        }
        out
    }
}

pub struct Tiff {
    pub w: usize,
    pub h: usize,
    /// Samples per pixel: 1 for raw data, 3 for rendered RGB (`Px::U8`).
    spp: usize,
    px: Px,
    pages: usize,
    desc: Vec<u8>,
    /// Pixels per resolution unit, and the unit (1 none, 3 centimetre).
    res: (f64, u16),
    big: bool,
    /// ImageJ's private `IJMetadata` blob on page 0, with its byte counts: the
    /// channel LUTs, so Fiji opens a composite in the viewer's colours.
    ij: Option<(Vec<u32>, Vec<u8>)>,
}

/// One channel's colour table, as ImageJ stores it: 256 reds, 256 greens, 256 blues.
pub type Lut = [u8; 768];

/// `IJMetadata` holding only LUTs. ImageJ's own layout (`TiffEncoder`): a header of
/// the magic `IJIJ` and one (type, count) pair, then the tables; the counts tag says
/// how long each piece is. Integers are in the file's byte order, which is ours.
fn ij_luts(luts: &[Lut]) -> Option<(Vec<u32>, Vec<u8>)> {
    if luts.is_empty() {
        return None;
    }
    let mut b = vec![];
    for v in [0x494a_494a_u32, 0x6c75_7473, luts.len() as u32] {
        b.extend(v.to_le_bytes());
    }
    let mut counts = vec![b.len() as u32];
    for l in luts {
        b.extend(l);
        counts.push(l.len() as u32);
    }
    Some((counts, b))
}

const PAD: usize = 8;
fn pad(n: usize) -> usize {
    n.div_ceil(PAD) * PAD
}

impl Tiff {
    /// `classic_only` is for ImageJ, which reads its hyperstack layout from a classic
    /// TIFF only: past 4 GB that is refused rather than silently turned into BigTIFF.
    /// `luts` is for ImageJ too, one per channel, and empty for anyone else.
    pub fn new(
        (w, h, spp): (usize, usize, usize),
        px: Px,
        pages: usize,
        desc: &str,
        res: (f64, u16),
        classic_only: bool,
        luts: &[Lut],
    ) -> Result<Tiff, String> {
        let mut d = desc.as_bytes().to_vec();
        d.push(0);
        let mut t = Tiff {
            w,
            h,
            spp,
            px,
            pages,
            desc: d,
            res,
            big: false,
            ij: ij_luts(luts),
        };
        if t.total() > u32::MAX as u64 - 4096 {
            if classic_only {
                return Err(format!(
                    "{:.1} GB is past what an ImageJ TIFF can hold (4 GB) — use OME-TIFF",
                    t.total() as f64 / 1e9
                ));
            }
            t.big = true;
        }
        Ok(t)
    }

    pub fn plane_bytes(&self) -> usize {
        self.w * self.h * self.spp * self.px.size()
    }

    pub fn total(&self) -> u64 {
        let k = self.pages as u64;
        (self.head_len() + pad(self.plane_bytes()) * self.pages) as u64
            + self.ifd_len(0) as u64
            + k.saturating_sub(1) * self.ifd_len(1) as u64
    }

    fn head_len(&self) -> usize {
        pad(if self.big { 16 } else { 8 } + self.desc.len())
    }
    fn ifd_len(&self, k: usize) -> usize {
        self.ifd(k, 0, 0, 0).len()
    }
    /// Where page `k`'s pixels start.
    fn data_at(&self, k: usize) -> usize {
        self.head_len()
            + k * pad(self.plane_bytes())
            + if k > 0 {
                self.ifd_len(0) + (k - 1) * self.ifd_len(1)
            } else {
                0
            }
    }
    fn ifd_at(&self, k: usize) -> usize {
        self.data_at(k) + pad(self.plane_bytes())
    }

    /// The header, with the description right behind it.
    pub fn head(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(self.head_len());
        b.extend(b"II");
        if self.big {
            b.extend(43u16.to_le_bytes());
            b.extend(8u16.to_le_bytes());
            b.extend(0u16.to_le_bytes());
            b.extend((self.ifd_at(0) as u64).to_le_bytes());
        } else {
            b.extend(42u16.to_le_bytes());
            b.extend((self.ifd_at(0) as u32).to_le_bytes());
        }
        b.extend(&self.desc);
        b.resize(self.head_len(), 0);
        b
    }

    /// What follows page `k`'s pixels: the padding to the IFD, and the IFD.
    pub fn page(&self, k: usize) -> Vec<u8> {
        let mut b = vec![0u8; pad(self.plane_bytes()) - self.plane_bytes()];
        let next = if k + 1 < self.pages {
            self.ifd_at(k + 1)
        } else {
            0
        };
        b.extend(self.ifd(k, self.ifd_at(k), next, self.data_at(k)));
        b
    }

    /// One IFD placed at `at`, its out-of-line values right after it, describing
    /// pixels at `data`. Its length depends on none of the three.
    fn ifd(&self, k: usize, at: usize, next: usize, data: usize) -> Vec<u8> {
        const SHORT: u16 = 3;
        const LONG: u16 = 4;
        const RATIONAL: u16 = 5;
        const ASCII: u16 = 2;
        const BYTE: u16 = 1;
        const LONG8: u16 = 16;
        let short = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let rational = |v: f64| {
            // the largest denominator that keeps the numerator in a u32
            let den = [1_000_000u32, 1000, 1]
                .into_iter()
                .find(|d| v * *d as f64 <= u32::MAX as f64)
                .unwrap_or(1);
            let num = (v * den as f64).round().clamp(1.0, u32::MAX as f64) as u32;
            [num.to_le_bytes(), den.to_le_bytes()].concat()
        };
        let off = |v: usize| -> (u16, Vec<u8>) {
            if self.big {
                (LONG8, (v as u64).to_le_bytes().to_vec())
            } else {
                (LONG, (v as u32).to_le_bytes().to_vec())
            }
        };
        let fmt = self.px.format();
        let bits = (self.px.size() * 8) as u16;
        let mut e: Vec<(u16, u16, usize, Vec<u8>)> = vec![
            (256, LONG, 1, (self.w as u32).to_le_bytes().to_vec()),
            (257, LONG, 1, (self.h as u32).to_le_bytes().to_vec()),
            (258, SHORT, self.spp, short(&vec![bits; self.spp])),
            (259, SHORT, 1, short(&[1])),
            (262, SHORT, 1, short(&[if self.spp == 3 { 2 } else { 1 }])),
        ];
        if k == 0 {
            // ImageDescription points back into the header, where it is written once —
            // unless it fits in the value field, where a reader will look for it instead
            let v = if self.desc.len() <= if self.big { 8 } else { 4 } {
                self.desc.clone()
            } else {
                off(if self.big { 16 } else { 8 }).1
            };
            e.push((270, ASCII, self.desc.len(), v));
        }
        let (t, v) = off(data);
        e.push((273, t, 1, v));
        e.push((277, SHORT, 1, short(&[self.spp as u16])));
        e.push((278, LONG, 1, (self.h as u32).to_le_bytes().to_vec()));
        let (t, v) = off(self.plane_bytes());
        e.push((279, t, 1, v));
        if self.res.0 > 0.0 {
            e.push((282, RATIONAL, 1, rational(self.res.0)));
            e.push((283, RATIONAL, 1, rational(self.res.0)));
        }
        e.push((284, SHORT, 1, short(&[1])));
        if self.res.0 > 0.0 {
            e.push((296, SHORT, 1, short(&[self.res.1])));
        }
        e.push((339, SHORT, self.spp, short(&vec![fmt; self.spp])));
        if let (0, Some((counts, blob))) = (k, &self.ij) {
            let c: Vec<u8> = counts.iter().flat_map(|x| x.to_le_bytes()).collect();
            e.push((50838, LONG, counts.len(), c));
            e.push((50839, BYTE, blob.len(), blob.clone()));
        }

        let (cnt, ent, nxt, inline) = if self.big {
            (8, 20, 8, 8)
        } else {
            (2, 12, 4, 4)
        };
        let mut extra_at = at + cnt + e.len() * ent + nxt;
        let mut head = Vec::new();
        let mut extra: Vec<u8> = Vec::new();
        if self.big {
            head.extend((e.len() as u64).to_le_bytes());
        } else {
            head.extend((e.len() as u16).to_le_bytes());
        }
        for (tag, typ, count, mut val) in e {
            head.extend(tag.to_le_bytes());
            head.extend(typ.to_le_bytes());
            if self.big {
                head.extend((count as u64).to_le_bytes());
            } else {
                head.extend((count as u32).to_le_bytes());
            }
            if val.len() > inline {
                let o = extra_at;
                extra_at += val.len();
                extra.extend(&val);
                val = off(o).1;
            }
            val.resize(inline, 0);
            head.extend(val);
        }
        if self.big {
            head.extend((next as u64).to_le_bytes());
        } else {
            head.extend((next as u32).to_le_bytes());
        }
        head.extend(extra);
        let n = pad(head.len());
        head.resize(n, 0);
        head
    }
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// What a file's description says about it.
pub struct Meta {
    pub name: String,
    pub w: usize,
    pub h: usize,
    /// Channels, z planes and timepoints, in that order: the pages are XYCZT.
    pub czt: [usize; 3],
    pub px: Px,
    /// Physical size of a pixel along the file's x, y and z, in `unit`.
    pub phys: [f64; 3],
    /// An OME unit symbol (`µm`, `nm`, …), or `px` when the store declared none.
    pub unit: String,
    /// Per channel: name, colour, and the display window in stored units.
    pub channels: Vec<(String, [f32; 3], (f32, f32))>,
    /// The pages are RGB: one interleaved channel of three samples.
    pub rgb: bool,
    /// Viewing settings, written as key/value pairs.
    pub notes: Vec<(String, String)>,
    /// Per channel, the colours it is drawn in. Only ImageJ files carry them.
    pub luts: Vec<Lut>,
}

impl Meta {
    pub fn ome_xml(&self) -> String {
        let [c, z, t] = self.czt;
        let phys = if self.unit == "px" {
            String::new()
        } else {
            let u = esc(&self.unit);
            format!(
                r#" PhysicalSizeX="{}" PhysicalSizeXUnit="{u}" PhysicalSizeY="{}" PhysicalSizeYUnit="{u}" PhysicalSizeZ="{}" PhysicalSizeZUnit="{u}""#,
                self.phys[0], self.phys[1], self.phys[2]
            )
        };
        let chans = if self.rgb {
            r#"<Channel ID="Channel:0:0" SamplesPerPixel="3"/>"#.to_string()
        } else {
            self.channels
                .iter()
                .enumerate()
                .map(|(i, (n, col, _))| {
                    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
                    let rgba = (b(col[0]) << 24 | b(col[1]) << 16 | b(col[2]) << 8 | 255) as i32;
                    format!(
                        r#"<Channel ID="Channel:0:{i}" Name="{}" Color="{rgba}" SamplesPerPixel="1"/>"#,
                        esc(n)
                    )
                })
                .collect()
        };
        let notes: String = self
            .notes
            .iter()
            .map(|(k, v)| format!(r#"<M K="{}">{}</M>"#, esc(k), esc(v)))
            .collect();
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" Creator="oxizarr"><Image ID="Image:0" Name="{name}"><Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="{ty}" SizeX="{w}" SizeY="{h}" SizeC="{sc}" SizeZ="{z}" SizeT="{t}"{interleaved}{phys}>{chans}<TiffData IFD="0" PlaneCount="{planes}"/></Pixels><AnnotationRef ID="Annotation:0"/></Image><StructuredAnnotations><MapAnnotation ID="Annotation:0" Namespace="oxizarr/view"><Value>{notes}</Value></MapAnnotation></StructuredAnnotations></OME>"#,
            name = esc(&self.name),
            ty = self.px.ome(),
            w = self.w,
            h = self.h,
            sc = if self.rgb { 3 } else { c },
            interleaved = if self.rgb {
                r#" Interleaved="true""#
            } else {
                ""
            },
            planes = if self.rgb { z * t } else { c * z * t },
        )
    }

    /// ImageJ's own description: what makes Fiji open the file as a hyperstack. Its
    /// unit has to be ASCII, so µm is spelt `micron` as ImageJ itself does.
    pub fn imagej(&self) -> String {
        let [c, z, t] = self.czt;
        let c = if self.rgb { 1 } else { c };
        let mut s = format!("ImageJ=1.11a\nimages={}\n", c * z * t);
        if c > 1 {
            s += &format!("channels={c}\n");
        }
        if z > 1 {
            s += &format!("slices={z}\n");
        }
        if t > 1 {
            s += &format!("frames={t}\n");
        }
        if c > 1 || (z > 1 && t > 1) {
            s += "hyperstack=true\n";
        }
        if c > 1 {
            s += "mode=composite\n";
        }
        if self.unit != "px" {
            let u = if self.unit == "µm" {
                "micron"
            } else {
                &self.unit
            };
            s += &format!("unit={u}\n");
            if z > 1 {
                s += &format!("spacing={}\n", self.phys[2]);
            }
        }
        if !self.rgb && !self.channels.is_empty() {
            let r: Vec<String> = self
                .channels
                .iter()
                .flat_map(|(_, _, (lo, hi))| [lo.to_string(), hi.to_string()])
                .collect();
            s += &format!("ranges={}\n", r.join(","));
        }
        s += "loop=false\n";
        for (k, v) in &self.notes {
            // ImageJ keeps unknown keys in the description; keep them on one line
            s += &format!("{}={}\n", k.replace(['=', '\n'], "_"), v.replace('\n', " "));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads every page back through the `tiff` crate — an independent reader, so a
    /// mistake in the offsets here cannot also be made over there: (w, h, spp,
    /// pixel bytes) per page, and page 0's description.
    type Page = (u32, u32, u16, Vec<u8>);

    fn read(b: &[u8]) -> (Vec<Page>, String) {
        use ::tiff::decoder::{Decoder, DecodingResult};
        use ::tiff::tags::Tag;
        let mut d = Decoder::new(std::io::Cursor::new(b)).unwrap();
        let desc = d
            .get_tag_ascii_string(Tag::ImageDescription)
            .unwrap_or_default();
        let mut pages = vec![];
        loop {
            let (w, h) = d.dimensions().unwrap();
            let spp = d.get_tag_u32(Tag::SamplesPerPixel).unwrap() as u16;
            let px = match d.read_image().unwrap() {
                DecodingResult::U8(v) => v,
                DecodingResult::U16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                _ => panic!("unexpected sample type"),
            };
            pages.push((w, h, spp, px));
            if !d.more_images() {
                break;
            }
            d.next_image().unwrap();
        }
        (pages, desc)
    }

    fn write(t: &Tiff, planes: &[Vec<u8>]) -> Vec<u8> {
        let mut out = t.head();
        for (k, p) in planes.iter().enumerate() {
            out.extend(p);
            out.extend(t.page(k));
        }
        assert_eq!(
            out.len() as u64,
            t.total(),
            "offsets were planned for this size"
        );
        out
    }

    #[test]
    fn pages_read_back() {
        // odd sizes, so every plane needs padding before its IFD
        let (w, h) = (5, 3);
        let planes: Vec<Vec<u8>> = (0..3)
            .map(|k| Px::U16.encode(&(0..w * h).map(|i| (i * 100 + k) as f32).collect::<Vec<_>>()))
            .collect();
        for big in [false, true] {
            let mut t = Tiff::new((w, h, 1), Px::U16, 3, "hello", (2.5, 3), false, &[]).unwrap();
            t.big = big;
            let (pages, desc) = read(&write(&t, &planes));
            assert_eq!(desc, "hello");
            assert_eq!(pages.len(), 3);
            for (p, want) in pages.iter().zip(&planes) {
                assert_eq!((p.0, p.1, p.2), (w as u32, h as u32, 1));
                assert_eq!(&p.3, want);
            }
        }
        // an RGB page: three samples, and BitsPerSample out of line in a classic file
        let rgb: Vec<u8> = (0..7 * 2 * 3).map(|i| i as u8).collect();
        let t = Tiff::new((7, 2, 3), Px::U8, 1, "", (0.0, 1), true, &[]).unwrap();
        let (pages, _) = read(&write(&t, std::slice::from_ref(&rgb)));
        assert_eq!(pages[0], (7, 2, 3, rgb));
    }

    #[test]
    fn imagej_refuses_what_it_cannot_hold() {
        // 70k × 70k u8 is ~4.9 GB
        assert!(Tiff::new((70_000, 70_000, 1), Px::U8, 1, "", (0.0, 1), true, &[]).is_err());
        let t = Tiff::new((70_000, 70_000, 1), Px::U8, 1, "", (0.0, 1), false, &[]).unwrap();
        assert!(t.big);
    }

    /// The LUTs land in page 0's `IJMetadata`, in ImageJ's layout, and the pages
    /// around them still read back.
    #[test]
    fn imagej_luts_ride_on_page_zero() {
        use ::tiff::decoder::{ifd::Value, Decoder};
        use ::tiff::tags::Tag;
        let mut red = [0u8; 768];
        (0..256).for_each(|i| red[i] = i as u8);
        let green: Lut = std::array::from_fn(|i| if (256..512).contains(&i) { (i - 256) as u8 } else { 0 });
        let t = Tiff::new((4, 3, 1), Px::U16, 2, "ImageJ=1.11a", (0.0, 1), true, &[red, green]).unwrap();
        let planes = vec![vec![0u8; 24]; 2];
        let b = write(&t, &planes);
        assert_eq!(read(&b).0.len(), 2);
        let mut d = Decoder::new(std::io::Cursor::new(&b)).unwrap();
        let counts = match d.get_tag(Tag::Unknown(50838)).unwrap() {
            Value::List(v) => v.into_iter().map(|x| x.into_u32().unwrap()).collect::<Vec<_>>(),
            v => vec![v.into_u32().unwrap()],
        };
        assert_eq!(counts, [12, 768, 768]);
        let blob: Vec<u8> = match d.get_tag(Tag::Unknown(50839)).unwrap() {
            Value::List(v) => v.into_iter().map(|x| x.into_u8().unwrap()).collect(),
            _ => panic!("IJMetadata is a byte list"),
        };
        assert_eq!(&blob[..8], b"JIJIstul", "magic and type, little-endian");
        assert_eq!(&blob[12..12 + 768], &red[..]);
        assert_eq!(&blob[12 + 768..], &green[..]);
    }

    #[test]
    fn encode_clamps_into_the_type() {
        assert_eq!(Px::U8.encode(&[-3.0, 2.6, 300.0]), vec![0, 3, 255]);
        assert_eq!(Px::I16.encode(&[-40000.0]), (-32768i16).to_le_bytes());
    }
}
