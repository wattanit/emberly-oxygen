//! GGUF reader: header, metadata and tensor directory (FR-11, FR-12, Spec §3.1).
//!
//! It reads the directory of a file the caller has in memory (normally mapped, see [`MappedFile`]) and never
//! copies tensor data. It describes every tensor type it knows the size of, including those the engine does not
//! compute with: rejecting a type is the loader's decision under FR-12, not the reader's.

mod mmap;

pub use mmap::MappedFile;

use std::collections::HashMap;

/// A way a GGUF file is wrong. Messages name the key, tensor or offset.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum GgufError {
    #[error("not a GGUF file (bad magic)")]
    BadMagic,
    #[error("GGUF version {0} is not supported (3 is)")]
    UnsupportedVersion(u32),
    #[error("the file ends inside {what} at byte {at}")]
    Truncated { what: &'static str, at: usize },
    #[error("metadata key `{key}` has unknown value type {code}")]
    UnknownValueType { key: String, code: u32 },
    #[error("tensor `{name}` has unknown type {code}")]
    UnknownTensorType { name: String, code: u32 },
    #[error("a string in the file is not valid UTF-8 (near byte {at})")]
    BadString { at: usize },
    #[error("tensor `{name}` lies outside the file (offset {offset}, {size} bytes, file {file} bytes)")]
    TensorOutOfRange { name: String, offset: u64, size: u64, file: usize },
    #[error("tensor `{name}`: a row of {row} values is not a whole number of {block}-value blocks")]
    RaggedRow { name: String, row: u64, block: u64 },
    #[error("the file declares {what} {count}, more than its size allows")]
    AbsurdCount { what: &'static str, count: u64 },
}

/// The tensor types the reader knows the size of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Bf16,
}

impl GgmlType {
    fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            30 => Self::Bf16,
            _ => return None,
        })
    }

    /// Values per block and bytes per block.
    pub fn block(self) -> (u64, u64) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Bf16 => "BF16",
        }
    }
}

/// One metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Array),
}

/// An array, stored compactly by element kind (the tokenizer arrays hold about a million items).
#[derive(Debug, Clone, PartialEq)]
pub enum Array {
    Strings(Vec<String>),
    Signed(Vec<i64>),
    Unsigned(Vec<u64>),
    Floats(Vec<f64>),
    Bools(Vec<bool>),
    Nested(Vec<Value>),
}

impl Value {
    /// An integer array as `i64`s (signed or unsigned within range).
    pub fn as_i64_vec(&self) -> Option<Vec<i64>> {
        match self {
            Value::Array(Array::Signed(v)) => Some(v.clone()),
            Value::Array(Array::Unsigned(v)) => v.iter().map(|&x| i64::try_from(x).ok()).collect(),
            _ => None,
        }
    }

    /// Any integer value as `i64`.
    pub fn as_i64(&self) -> Option<i64> {
        Some(match *self {
            Value::U8(v) => v as i64,
            Value::I8(v) => v as i64,
            Value::U16(v) => v as i64,
            Value::I16(v) => v as i64,
            Value::U32(v) => v as i64,
            Value::I32(v) => v as i64,
            Value::U64(v) => i64::try_from(v).ok()?,
            Value::I64(v) => v,
            _ => return None,
        })
    }

    /// Any float value as `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => None,
        }
    }
}

/// One entry of the tensor directory. `dims` are in the file's order: the first is the fastest-varying (the
/// row length).
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub kind: GgmlType,
    /// Offset from the start of the data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn byte_size(&self) -> u64 {
        let (values, bytes) = self.kind.block();
        self.elements() / values * bytes
    }
}

/// A parsed file directory. Holds no tensor data.
#[derive(Debug)]
pub struct Gguf {
    version: u32,
    metadata: HashMap<String, Value>,
    tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
    alignment: u64,
    data_start: usize,
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or(GgufError::Truncated { what, at: self.pos })?;
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self, what: &'static str) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().unwrap()))
    }
    fn u64(&mut self, what: &'static str) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.take(8, what)?.try_into().unwrap()))
    }
    fn string(&mut self, what: &'static str) -> Result<String, GgufError> {
        let len = self.u64(what)?;
        let len = usize::try_from(len).map_err(|_| GgufError::Truncated { what, at: self.pos })?;
        let at = self.pos;
        let b = self.take(len, what)?;
        std::str::from_utf8(b).map(str::to_owned).map_err(|_| GgufError::BadString { at })
    }
    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn scalar(&mut self, code: u32, key: &str) -> Result<Value, GgufError> {
        Ok(match code {
            0 => Value::U8(self.take(1, "a value")?[0]),
            1 => Value::I8(self.take(1, "a value")?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2, "a value")?.try_into().unwrap())),
            3 => Value::I16(i16::from_le_bytes(self.take(2, "a value")?.try_into().unwrap())),
            4 => Value::U32(self.u32("a value")?),
            5 => Value::I32(self.u32("a value")? as i32),
            6 => Value::F32(f32::from_bits(self.u32("a value")?)),
            7 => Value::Bool(self.take(1, "a value")?[0] != 0),
            8 => Value::String(self.string("a string value")?),
            10 => Value::U64(self.u64("a value")?),
            11 => Value::I64(self.u64("a value")? as i64),
            12 => Value::F64(f64::from_bits(self.u64("a value")?)),
            _ => return Err(GgufError::UnknownValueType { key: key.to_owned(), code }),
        })
    }

    fn value(&mut self, code: u32, key: &str) -> Result<Value, GgufError> {
        if code != 9 {
            return self.scalar(code, key);
        }
        let element = self.u32("an array header")?;
        let count = self.u64("an array header")?;
        // every element takes at least one byte, so a count above the bytes left is a lie
        if count > self.remaining() as u64 {
            return Err(GgufError::AbsurdCount { what: "an array of", count });
        }
        let count = count as usize;
        Ok(Value::Array(match element {
            8 => Array::Strings((0..count).map(|_| self.string("an array string")).collect::<Result<_, _>>()?),
            0 | 2 | 4 | 10 => Array::Unsigned(
                (0..count).map(|_| self.scalar(element, key).map(|v| v.as_i64().map(|x| x as u64).unwrap_or_else(|| match v { Value::U64(x) => x, _ => 0 }))).collect::<Result<_, _>>()?,
            ),
            1 | 3 | 5 | 11 => Array::Signed(
                (0..count).map(|_| self.scalar(element, key).map(|v| v.as_i64().unwrap_or(0))).collect::<Result<_, _>>()?,
            ),
            6 | 12 => Array::Floats(
                (0..count).map(|_| self.scalar(element, key).map(|v| v.as_f64().unwrap_or(0.0))).collect::<Result<_, _>>()?,
            ),
            7 => Array::Bools(
                (0..count).map(|_| self.scalar(7, key).map(|v| v == Value::Bool(true))).collect::<Result<_, _>>()?,
            ),
            9 => Array::Nested((0..count).map(|_| self.value(9, key)).collect::<Result<_, _>>()?),
            _ => return Err(GgufError::UnknownValueType { key: key.to_owned(), code: element }),
        }))
    }
}

impl Gguf {
    /// Parse the directory of `bytes`, which is the whole file.
    pub fn parse(bytes: &[u8]) -> Result<Self, GgufError> {
        let mut r = Reader { bytes, pos: 0 };
        if r.take(4, "the magic").map_err(|_| GgufError::BadMagic)? != b"GGUF" {
            return Err(GgufError::BadMagic);
        }
        let version = r.u32("the version")?;
        if version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = r.u64("the tensor count")?;
        let kv_count = r.u64("the metadata count")?;
        // each entry takes at least 8 bytes (a string length), so larger counts cannot be true
        for (what, count) in [("tensors", tensor_count), ("metadata entries", kv_count)] {
            if count > r.remaining() as u64 / 8 {
                return Err(GgufError::AbsurdCount { what, count });
            }
        }
        let mut metadata = HashMap::new();
        for _ in 0..kv_count {
            let key = r.string("a metadata key")?;
            let code = r.u32("a metadata type")?;
            let value = r.value(code, &key)?;
            metadata.insert(key, value);
        }
        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = r.string("a tensor name")?;
            let n_dims = r.u32("a tensor's dimensions")?;
            if n_dims == 0 || n_dims > 8 {
                return Err(GgufError::AbsurdCount { what: "dimensions of a tensor", count: n_dims as u64 });
            }
            let dims = (0..n_dims).map(|_| r.u64("a tensor's dimensions")).collect::<Result<Vec<_>, _>>()?;
            let code = r.u32("a tensor's type")?;
            let kind = GgmlType::from_code(code).ok_or_else(|| GgufError::UnknownTensorType { name: name.clone(), code })?;
            let offset = r.u64("a tensor's offset")?;
            let (block, _) = kind.block();
            if dims[0] % block != 0 {
                return Err(GgufError::RaggedRow { name, row: dims[0], block });
            }
            tensors.push(TensorInfo { name, dims, kind, offset });
        }
        let alignment = match metadata.get("general.alignment").and_then(Value::as_i64) {
            Some(a) if a > 0 => a as u64,
            _ => 32,
        };
        let data_start = (r.pos as u64).div_ceil(alignment) * alignment;
        let data_start = usize::try_from(data_start).map_err(|_| GgufError::Truncated { what: "the data section", at: r.pos })?;
        let mut by_name = HashMap::new();
        for (i, t) in tensors.iter().enumerate() {
            let size = t.dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).map(|e| e / t.kind.block().0 * t.kind.block().1);
            let end = size.and_then(|s| (data_start as u64).checked_add(t.offset)?.checked_add(s));
            if end.is_none_or(|e| e > bytes.len() as u64) {
                return Err(GgufError::TensorOutOfRange { name: t.name.clone(), offset: t.offset, size: size.unwrap_or(u64::MAX), file: bytes.len() });
            }
            by_name.insert(t.name.clone(), i);
        }
        Ok(Self { version, metadata, tensors, by_name, alignment, data_start })
    }

    pub fn version(&self) -> u32 {
        self.version
    }
    pub fn alignment(&self) -> u64 {
        self.alignment
    }
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn get_strings(&self, key: &str) -> Option<&[String]> {
        match self.get(key)? {
            Value::Array(Array::Strings(v)) => Some(v),
            _ => None,
        }
    }
    pub fn metadata(&self) -> &HashMap<String, Value> {
        &self.metadata
    }
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }
    /// Byte offset of the data section in the file.
    pub fn data_start(&self) -> usize {
        self.data_start
    }
    /// The bytes of one tensor inside the file's bytes (the same slice that was parsed).
    pub fn tensor_bytes<'a>(&self, file: &'a [u8], t: &TensorInfo) -> &'a [u8] {
        let start = self.data_start + t.offset as usize;
        &file[start..start + t.byte_size() as usize]
    }
}
