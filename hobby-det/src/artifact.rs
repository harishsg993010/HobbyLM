//! The integer artifact: a single self-describing file holding every tensor the
//! runtime needs, all of them integer.
//!
//! There is no float anywhere in it, and the loader asserts as much — the
//! runtime cannot accidentally acquire a float tensor, because there is nowhere
//! for one to come from. The offline stage ([`crate::prepare`]) is the only
//! producer.
//!
//! Layout: a fixed header, a metadata table of `name -> i64`, a tensor
//! directory, then 64-byte-aligned little-endian tensor data. i8 tensors (the
//! bulk: every weight matrix) are handed out as zero-copy views into the mmap;
//! the small i16/i64 side tables are decoded into owned vectors.

use anyhow::{anyhow, bail, Result};
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

const MAGIC: u32 = 0x5445_4448; // "HDET"
const VERSION: u32 = 1;
const ALIGN: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    I8 = 0,
    I16 = 1,
    I32 = 2,
    I64 = 3,
}

impl DType {
    fn from_u8(v: u8) -> Result<DType> {
        Ok(match v {
            0 => DType::I8,
            1 => DType::I16,
            2 => DType::I32,
            3 => DType::I64,
            // there is deliberately no float variant to decode into
            other => bail!("artifact: unknown dtype id {other} (float tensors are impossible here)"),
        })
    }
    fn size(self) -> usize {
        match self {
            DType::I8 => 1,
            DType::I16 => 2,
            DType::I32 => 4,
            DType::I64 => 8,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub dtype: DType,
    pub dims: Vec<u64>,
    pub off: u64,
    pub len: u64, // element count
}

impl Entry {
    pub fn n_elems(&self) -> u64 {
        self.len
    }
}

pub struct Artifact {
    map: Mmap,
    pub meta: BTreeMap<String, i64>,
    pub dir: BTreeMap<String, Entry>,
    pub path: String,
}

fn rd_u32(b: &[u8], p: &mut usize) -> Result<u32> {
    if *p + 4 > b.len() {
        bail!("artifact: truncated");
    }
    let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
    *p += 4;
    Ok(v)
}

fn rd_u64(b: &[u8], p: &mut usize) -> Result<u64> {
    if *p + 8 > b.len() {
        bail!("artifact: truncated");
    }
    let v = u64::from_le_bytes(b[*p..*p + 8].try_into().unwrap());
    *p += 8;
    Ok(v)
}

fn rd_str(b: &[u8], p: &mut usize) -> Result<String> {
    let n = rd_u32(b, p)? as usize;
    if *p + n > b.len() {
        bail!("artifact: truncated string");
    }
    let s = String::from_utf8_lossy(&b[*p..*p + n]).into_owned();
    *p += n;
    Ok(s)
}

impl Artifact {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).map_err(|e| anyhow!("open {}: {e}", path.display()))?;
        let map = unsafe { Mmap::map(&f)? };
        let b: &[u8] = &map;
        let mut p = 0usize;
        if rd_u32(b, &mut p)? != MAGIC {
            bail!("{}: not a hobby-det artifact", path.display());
        }
        let ver = rd_u32(b, &mut p)?;
        if ver != VERSION {
            bail!("artifact version {ver}, expected {VERSION}");
        }
        let n_meta = rd_u32(b, &mut p)?;
        let mut meta = BTreeMap::new();
        for _ in 0..n_meta {
            let k = rd_str(b, &mut p)?;
            let v = rd_u64(b, &mut p)? as i64;
            meta.insert(k, v);
        }
        let n_tensors = rd_u32(b, &mut p)?;
        let mut dir = BTreeMap::new();
        for _ in 0..n_tensors {
            let name = rd_str(b, &mut p)?;
            let dtype = DType::from_u8(b[p])?;
            p += 1;
            let nd = b[p] as usize;
            p += 1;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(rd_u64(b, &mut p)?);
            }
            let off = rd_u64(b, &mut p)?;
            let len = rd_u64(b, &mut p)?;
            dir.insert(name, Entry { dtype, dims, off, len });
        }
        Ok(Artifact {
            map,
            meta,
            dir,
            path: path.display().to_string(),
        })
    }

    pub fn meta_i64(&self, key: &str) -> Result<i64> {
        self.meta
            .get(key)
            .copied()
            .ok_or_else(|| anyhow!("artifact: missing metadata `{key}`"))
    }

    pub fn meta_usize(&self, key: &str) -> Result<usize> {
        Ok(self.meta_i64(key)? as usize)
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.dir
            .get(name)
            .ok_or_else(|| anyhow!("artifact: missing tensor `{name}`"))
    }

    fn bytes(&self, name: &str, want: DType) -> Result<&[u8]> {
        let e = self.entry(name)?;
        if e.dtype != want {
            bail!("tensor `{name}`: dtype {:?}, expected {want:?}", e.dtype);
        }
        let start = e.off as usize;
        let n = e.len as usize * want.size();
        if start + n > self.map.len() {
            bail!("tensor `{name}`: data out of bounds");
        }
        Ok(&self.map[start..start + n])
    }

    /// Zero-copy i8 view (weights). i8 has alignment 1, so this is always sound.
    pub fn i8(&self, name: &str) -> Result<&[i8]> {
        let b = self.bytes(name, DType::I8)?;
        Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const i8, b.len()) })
    }

    pub fn i16v(&self, name: &str) -> Result<Vec<i16>> {
        let b = self.bytes(name, DType::I16)?;
        Ok(b.chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    pub fn i64v(&self, name: &str) -> Result<Vec<i64>> {
        let b = self.bytes(name, DType::I64)?;
        Ok(b.chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// A single i64 (stored as a length-1 tensor).
    pub fn i64_at(&self, name: &str, idx: usize) -> Result<i64> {
        let v = self.i64v(name)?;
        v.get(idx)
            .copied()
            .ok_or_else(|| anyhow!("tensor `{name}`: no index {idx}"))
    }

    pub fn dims(&self, name: &str) -> Result<&[u64]> {
        Ok(&self.entry(name)?.dims)
    }

    pub fn has(&self, name: &str) -> bool {
        self.dir.contains_key(name)
    }

    pub fn total_bytes(&self) -> usize {
        self.map.len()
    }

    /// sha256 of the whole file. Two machines' results are only comparable when
    /// this matches, so the demo prints it.
    pub fn sha256_hex(&self) -> String {
        crate::sha256::hex(&crate::sha256::sha256(&self.map))
    }
}

// ---------------------------------------------------------------------------
// Writer (offline side)
// ---------------------------------------------------------------------------

enum Payload {
    I8(Vec<i8>),
    I16(Vec<i16>),
    I64(Vec<i64>),
}

impl Payload {
    fn dtype(&self) -> DType {
        match self {
            Payload::I8(_) => DType::I8,
            Payload::I16(_) => DType::I16,
            Payload::I64(_) => DType::I64,
        }
    }
    fn len(&self) -> usize {
        match self {
            Payload::I8(v) => v.len(),
            Payload::I16(v) => v.len(),
            Payload::I64(v) => v.len(),
        }
    }
    fn to_bytes(&self) -> Vec<u8> {
        match self {
            Payload::I8(v) => v.iter().map(|&x| x as u8).collect(),
            Payload::I16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Payload::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }
}

#[derive(Default)]
pub struct Writer {
    meta: BTreeMap<String, i64>,
    tensors: Vec<(String, Vec<u64>, Payload)>,
}

impl Writer {
    pub fn new() -> Self {
        Writer::default()
    }

    pub fn meta(&mut self, k: &str, v: i64) {
        self.meta.insert(k.to_string(), v);
    }

    pub fn add_i8(&mut self, name: &str, dims: Vec<u64>, v: Vec<i8>) {
        self.check(name, &dims, v.len());
        self.tensors.push((name.to_string(), dims, Payload::I8(v)));
    }

    pub fn add_i16(&mut self, name: &str, dims: Vec<u64>, v: Vec<i16>) {
        self.check(name, &dims, v.len());
        self.tensors.push((name.to_string(), dims, Payload::I16(v)));
    }

    pub fn add_i64(&mut self, name: &str, dims: Vec<u64>, v: Vec<i64>) {
        self.check(name, &dims, v.len());
        self.tensors.push((name.to_string(), dims, Payload::I64(v)));
    }

    fn check(&self, name: &str, dims: &[u64], len: usize) {
        let want: u64 = dims.iter().product();
        assert_eq!(
            want as usize, len,
            "tensor `{name}`: dims {dims:?} imply {want} elements, got {len}"
        );
    }

    pub fn write(self, path: &Path) -> Result<()> {
        let mut head: Vec<u8> = Vec::new();
        head.extend_from_slice(&MAGIC.to_le_bytes());
        head.extend_from_slice(&VERSION.to_le_bytes());
        head.extend_from_slice(&(self.meta.len() as u32).to_le_bytes());
        for (k, v) in &self.meta {
            head.extend_from_slice(&(k.len() as u32).to_le_bytes());
            head.extend_from_slice(k.as_bytes());
            head.extend_from_slice(&(*v as u64).to_le_bytes());
        }
        head.extend_from_slice(&(self.tensors.len() as u32).to_le_bytes());

        // two passes: the directory records absolute offsets, so size it first
        let mut dir_size = 0usize;
        for (name, dims, _) in &self.tensors {
            dir_size += 4 + name.len() + 1 + 1 + 8 * dims.len() + 8 + 8;
        }
        let data_start = (head.len() + dir_size).div_ceil(ALIGN) * ALIGN;
        let mut off = data_start;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (_, _, p) in &self.tensors {
            offsets.push(off);
            off += p.len() * p.dtype().size();
            off = off.div_ceil(ALIGN) * ALIGN;
        }
        for ((name, dims, p), &o) in self.tensors.iter().zip(offsets.iter()) {
            head.extend_from_slice(&(name.len() as u32).to_le_bytes());
            head.extend_from_slice(name.as_bytes());
            head.push(p.dtype() as u8);
            head.push(dims.len() as u8);
            for d in dims {
                head.extend_from_slice(&d.to_le_bytes());
            }
            head.extend_from_slice(&(o as u64).to_le_bytes());
            head.extend_from_slice(&(p.len() as u64).to_le_bytes());
        }
        head.resize(data_start, 0);

        let mut f = std::io::BufWriter::new(File::create(path)?);
        f.write_all(&head)?;
        let mut pos = data_start;
        for ((_, _, p), &o) in self.tensors.iter().zip(offsets.iter()) {
            debug_assert_eq!(pos, o);
            let b = p.to_bytes();
            f.write_all(&b)?;
            pos += b.len();
            let pad = pos.div_ceil(ALIGN) * ALIGN - pos;
            if pad > 0 {
                f.write_all(&vec![0u8; pad])?;
                pos += pad;
            }
        }
        f.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let dir = std::env::temp_dir().join("hobby_det_artifact_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.det");
        let mut w = Writer::new();
        w.meta("d_model", 768);
        w.meta("n_layers", 16);
        w.add_i8("a.q", vec![3, 4], (0..12).map(|i| i as i8 - 6).collect());
        w.add_i16("r.cos", vec![8], (0..8).map(|i| (i * 1000 - 4000) as i16).collect());
        w.add_i64("a.m", vec![3], vec![-5, 1 << 40, 7]);
        w.write(&path).unwrap();

        let a = Artifact::open(&path).unwrap();
        assert_eq!(a.meta_usize("d_model").unwrap(), 768);
        assert_eq!(a.meta_i64("n_layers").unwrap(), 16);
        assert_eq!(a.i8("a.q").unwrap(), &(0..12).map(|i| i as i8 - 6).collect::<Vec<_>>()[..]);
        assert_eq!(a.i64v("a.m").unwrap(), vec![-5, 1 << 40, 7]);
        assert_eq!(a.i16v("r.cos").unwrap()[3], -1000);
        assert_eq!(a.dims("a.q").unwrap(), &[3, 4]);
        assert!(a.has("a.q") && !a.has("nope"));
        assert!(a.i8("r.cos").is_err(), "dtype mismatch must be rejected");
        assert!(a.meta_i64("nope").is_err());
        assert_eq!(a.sha256_hex().len(), 64);
        std::fs::remove_file(&path).ok();
    }
}
