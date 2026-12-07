//! The stored references (FR-4, FR-101): `reference.json` (the prompts, their categories and token IDs, the greedy
//! continuations) and `reference.safetensors` (32-bit logits, and for some prompts every layer's output). The oracle
//! writes them and the harness only reads them. Tensor names, for prompt `k`:
//!
//! - `p{k}.seq_logits`: `[rows, vocab]`, the logits that predict each token after the first of prompt followed by
//!   continuation. Row `i` is position `positions[i]`; without a `logit_positions` list in the prompt's entry the
//!   rows are the positions `0..rows` (the tiny models). The long prompt of the real set stores a subset.
//! - `p{k}.embed` and `p{k}.layer{i}`: `[positions, hidden]`, the scaled embedding and every layer's output, for the
//!   prompts the Specification names (FR-6).

use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::safetensors::SafeTensors;

#[derive(Debug, thiserror::Error)]
pub enum QualityError {
    #[error("{path}: {reason}")]
    File { path: PathBuf, reason: String },
    #[error("malformed reference {path}: {reason}")]
    Malformed { path: PathBuf, reason: String },
    #[error("{0}")]
    Engine(String),
}

/// One prompt of the stored set.
#[derive(Debug, Clone)]
pub struct Entry {
    pub id: String,
    pub category: String,
    /// The token IDs the reference ran, `<bos>` first.
    pub prompt: Vec<u32>,
    /// The reference's greedy continuation.
    pub continuation: Vec<u32>,
    /// The text the prompt was made from, when the set keeps it (FR-13).
    pub text: Option<String>,
    positions: Option<Vec<usize>>,
}

impl std::fmt::Debug for ReferenceSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ReferenceSet({}, {} prompts)", self.dir.display(), self.entries.len())
    }
}

pub struct ReferenceSet {
    dir: PathBuf,
    tensors: SafeTensors,
    entries: Vec<Entry>,
}

/// A file's size and a 64-bit FNV-1a hash of its bytes: enough to see that a stored file changed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileRecord {
    pub name: String,
    pub bytes: u64,
    pub fnv64: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub files: Vec<FileRecord>,
}

impl Manifest {
    pub fn write(&self, path: &Path) -> Result<(), QualityError> {
        let text = serde_json::to_string_pretty(self).map_err(|e| QualityError::File { path: path.into(), reason: e.to_string() })?;
        std::fs::write(path, text).map_err(|e| QualityError::File { path: path.into(), reason: e.to_string() })
    }

    pub fn read(path: &Path) -> Result<Manifest, QualityError> {
        let text = std::fs::read_to_string(path).map_err(|e| QualityError::File { path: path.into(), reason: e.to_string() })?;
        serde_json::from_str(&text).map_err(|e| QualityError::Malformed { path: path.into(), reason: e.to_string() })
    }
}

/// What checking the stored files found: their records, and every problem (the harness reports them first).
#[derive(Debug, Clone)]
pub struct Verification {
    pub files: Vec<FileRecord>,
    pub problems: Vec<String>,
}

impl Verification {
    pub fn manifest(&self) -> Manifest {
        Manifest { files: self.files.clone() }
    }
}

pub(crate) const FILES: [&str; 2] = ["reference.json", "reference.safetensors"];

fn fnv64_of_file(path: &Path) -> Result<(u64, String), QualityError> {
    let io = |e: std::io::Error| QualityError::File { path: path.into(), reason: e.to_string() };
    let mut file = std::fs::File::open(path).map_err(io)?;
    let (mut hash, mut bytes) = (0xcbf2_9ce4_8422_2325u64, 0u64);
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buffer).map_err(io)?;
        if n == 0 {
            return Ok((bytes, format!("{hash:016x}")));
        }
        for &b in &buffer[..n] {
            hash = (hash ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        bytes += n as u64;
    }
}

impl ReferenceSet {
    pub fn open(dir: &Path) -> Result<ReferenceSet, QualityError> {
        let json_path = dir.join(FILES[0]);
        let text = std::fs::read_to_string(&json_path).map_err(|e| QualityError::File { path: json_path.clone(), reason: format!("{e} (a reference set holds reference.json and reference.safetensors)") })?;
        let meta: serde_json::Value = serde_json::from_str(&text).map_err(|e| QualityError::Malformed { path: json_path.clone(), reason: e.to_string() })?;
        let bad = |reason: String| QualityError::Malformed { path: json_path.clone(), reason };
        let ids = |v: &serde_json::Value, what: &str| -> Result<Vec<u32>, QualityError> {
            v.as_array().ok_or_else(|| bad(format!("{what} is not a list")))?.iter().map(|x| x.as_u64().map(|x| x as u32).ok_or_else(|| bad(format!("{what} holds a value that is not a token ID")))).collect()
        };
        let prompts = meta["prompts"].as_array().ok_or_else(|| bad("no list of prompts".into()))?;
        let mut entries = Vec::new();
        for (k, p) in prompts.iter().enumerate() {
            let positions = match p.get("logit_positions") {
                Some(v) => Some(ids(v, "logit_positions")?.into_iter().map(|x| x as usize).collect()),
                None => None,
            };
            entries.push(Entry {
                id: p["id"].as_str().map_or_else(|| format!("p{k}"), str::to_owned),
                category: p["category"].as_str().unwrap_or("uncategorised").to_owned(),
                prompt: ids(&p["prompt"], "prompt")?,
                continuation: ids(&p["continuation"], "continuation")?,
                text: p["text"].as_str().map(str::to_owned),
                positions,
            });
        }
        let tensors = SafeTensors::open(&dir.join(FILES[1])).map_err(|e| QualityError::File { path: dir.join(FILES[1]), reason: e.to_string() })?;
        Ok(ReferenceSet { dir: dir.into(), tensors, entries })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    fn rows_of(&self, k: usize) -> Result<usize, QualityError> {
        let name = format!("p{k}.seq_logits");
        self.tensors.shape(&name).and_then(|s| s.first().copied()).ok_or_else(|| QualityError::Malformed { path: self.dir.join(FILES[1]), reason: format!("tensor {name} is missing") })
    }

    /// The positions that prompt `k`'s stored rows belong to.
    pub fn positions(&self, k: usize) -> Vec<usize> {
        match &self.entries[k].positions {
            Some(p) => p.clone(),
            None => (0..self.rows_of(k).unwrap_or(0)).collect(),
        }
    }

    /// The stored logits of prompt `k`, one vector per stored position.
    pub fn rows(&self, k: usize) -> Result<Vec<Vec<f32>>, QualityError> {
        let name = format!("p{k}.seq_logits");
        let n = self.rows_of(k)?;
        let shape = self.tensors.shape(&name).map(<[usize]>::to_vec).unwrap_or_default();
        let malformed = |reason: String| QualityError::Malformed { path: self.dir.join(FILES[1]), reason };
        if shape.len() != 2 {
            return Err(malformed(format!("tensor {name} has shape {shape:?}, not [rows, vocab]")));
        }
        if let Some(p) = &self.entries[k].positions {
            if p.len() != n {
                return Err(malformed(format!("tensor {name} has {n} rows for {} listed positions", p.len())));
            }
        }
        let tensor = self.tensors.tensor(&name).map_err(|e| malformed(e.to_string()))?;
        Ok(tensor.data().chunks(shape[1]).map(<[f32]>::to_vec).collect())
    }

    /// `[positions, hidden]` values of `p{k}.{what}` (`embed` or `layer{i}`), when the set keeps them.
    pub fn layer_rows(&self, k: usize, what: &str) -> Option<(usize, Vec<f32>)> {
        let name = format!("p{k}.{what}");
        let n = *self.tensors.shape(&name)?.first()?;
        Some((n, self.tensors.tensor(&name).ok()?.data().to_vec()))
    }

    /// Checks the stored files (task 11.1): their sizes and hashes, against `manifest` when one was recorded; every
    /// tensor finite; every prompt's logits present and as long as its sequence. Problems are listed, not raised.
    pub fn verify(&self, manifest: Option<&Manifest>) -> Result<Verification, QualityError> {
        let mut files = Vec::new();
        for name in FILES {
            let (bytes, fnv64) = fnv64_of_file(&self.dir.join(name))?;
            files.push(FileRecord { name: name.into(), bytes, fnv64 });
        }
        let mut problems = Vec::new();
        if let Some(m) = manifest {
            for recorded in &m.files {
                match files.iter().find(|f| f.name == recorded.name) {
                    None => problems.push(format!("{} is in the recorded manifest and not among the stored files", recorded.name)),
                    Some(f) if f != recorded => problems.push(format!("{} differs from the recorded manifest: {} bytes and hash {} now, {} bytes and hash {} recorded", f.name, f.bytes, f.fnv64, recorded.bytes, recorded.fnv64)),
                    Some(_) => {}
                }
            }
        }
        let mut names: Vec<&str> = self.tensors.names().collect();
        names.sort_unstable();
        for name in names {
            match self.tensors.tensor(name) {
                Ok(t) => {
                    let bad = t.data().iter().filter(|x| !x.is_finite()).count();
                    if bad > 0 {
                        problems.push(format!("tensor {name} has {bad} values that are not finite"));
                    }
                }
                Err(e) => problems.push(format!("tensor {name} cannot be read: {e}")),
            }
        }
        for (k, e) in self.entries.iter().enumerate() {
            let want = e.prompt.len() + e.continuation.len().saturating_sub(1);
            match self.rows_of(k) {
                Err(e) => problems.push(e.to_string()),
                Ok(rows) if self.entries[k].positions.is_none() && rows != want => problems.push(format!("tensor p{k}.seq_logits has {rows} rows, the prompt and its continuation need {want}")),
                Ok(_) => {}
            }
        }
        Ok(Verification { files, problems })
    }
}
