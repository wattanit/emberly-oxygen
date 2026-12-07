//! The explicit model download (Requirements FR-106, FR-89, HC-5; Spec §4, §15): the only code of the engine that
//! connects to the network, and the only user of `ureq`. It never runs implicitly. The pin (`model-pin.toml`) is
//! built into the binary; each file of the model's directory is fetched anonymously to `<file>.part`, resumed with a
//! range request when a `.part` exists, checked against its pinned size and SHA-256, and renamed only when it matches.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

/// The pin as shipped in the binary.
pub const EMBEDDED_PIN: &str = include_str!("../../../model-pin.toml");

/// Where the files come from unless `--host` says otherwise.
pub const DEFAULT_HOST: &str = "https://huggingface.co";

#[derive(Debug, Deserialize)]
pub struct Pin {
    pub model: PinModel,
    pub files: Vec<PinFile>,
}

#[derive(Debug, Deserialize)]
pub struct PinModel {
    pub name: String,
    /// The directory under the models directory that holds the model's files.
    pub directory: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PinFile {
    pub repo: String,
    pub revision: String,
    /// Another directory than the model's, for files the engine never opens (the unquantized weights).
    pub directory: Option<String>,
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    /// What the file is for: `drafter` marks the optional files of speculative decoding.
    pub role: Option<String>,
}

impl Pin {
    pub fn embedded() -> Pin {
        toml::from_str(EMBEDDED_PIN).expect("the pin built into the binary parses (checked by a test)")
    }

    pub fn read(path: &Path) -> Result<Pin, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("pin file {}: {e}", path.display()))?;
        toml::from_str(&text).map_err(|e| format!("pin file {}: {}", path.display(), e.to_string().trim_end()))
    }

    /// The files of the model's own directory: what the engine opens, and no more (the unquantized weights of the
    /// second reference have a directory of their own and are not downloaded).
    pub fn model_files(&self) -> impl Iterator<Item = &PinFile> {
        self.files.iter().filter(|f| f.directory.is_none())
    }

    /// The optional files of the drafter (plan task 29.1), each in a directory of its own beside the model's.
    pub fn drafter_files(&self) -> impl Iterator<Item = &PinFile> {
        self.files.iter().filter(|f| f.role.as_deref() == Some("drafter"))
    }
}

/// The directory a drafter file lives in: its own, beside the model's.
pub fn drafter_dir(model_dir: &Path, f: &PinFile) -> PathBuf {
    model_dir.parent().unwrap_or(Path::new(".")).join(f.directory.as_deref().unwrap_or("drafter"))
}

/// What a file on disk is, compared with the pin.
#[derive(Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    Missing,
    /// Present with another size, or the same size and another hash.
    Differs { size: u64, sha256: String },
}

/// The SHA-256 of a file, read in pieces.
pub fn sha256_of(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Compares `dir/<path>` with the pin: the size first, so a file of the wrong size is not read.
pub fn check_file(dir: &Path, file: &PinFile) -> Result<Status, String> {
    let path = dir.join(&file.path);
    let size = match std::fs::metadata(&path) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Status::Missing),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    if size != file.bytes {
        return Ok(Status::Differs { size, sha256: String::new() });
    }
    let sha256 = sha256_of(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(if sha256 == file.sha256 { Status::Ok } else { Status::Differs { size, sha256 } })
}

/// `--check`: every file of the model's directory against the pin, with no connection. The lines to print and
/// whether all files are as pinned. The drafter's files are optional: without `with_drafter` one that is not there is
/// named as OPTIONAL and does not count, but one that is there and wrong does.
pub fn check(pin: &Pin, dir: &Path, with_drafter: bool) -> Result<(Vec<String>, bool), String> {
    let mut lines = Vec::new();
    let mut all = true;
    let mut one = |f: &PinFile, at: &Path, optional: bool, lines: &mut Vec<String>| -> Result<(), String> {
        let line = match check_file(at, f)? {
            Status::Ok => format!("ok      {}", f.path),
            Status::Missing if optional => format!("OPTIONAL {} is not here (the drafter; `emberly-oxygen download --drafter` fetches it)", f.path),
            Status::Missing => {
                all = false;
                format!("MISSING {}", f.path)
            }
            Status::Differs { size, sha256 } => {
                all = false;
                if sha256.is_empty() {
                    format!("DIFFERS {} (size {size}, pinned {})", f.path, f.bytes)
                } else {
                    format!("DIFFERS {} (sha256 {sha256}, pinned {})", f.path, f.sha256)
                }
            }
        };
        lines.push(line);
        Ok(())
    };
    for f in pin.model_files() {
        one(f, dir, false, &mut lines)?;
    }
    for f in pin.drafter_files() {
        one(f, &drafter_dir(dir, f), !with_drafter, &mut lines)?;
    }
    Ok((lines, all))
}

/// Fetches every file of the pin's model directory that is not already as pinned into `dir`, reporting progress with
/// `say` (standard error). Anonymous: no token, no cookie. Stops at the first failure, naming the file.
pub fn download(pin: &Pin, dir: &Path, host: &str, with_drafter: bool, say: &mut dyn FnMut(&str)) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    say(&format!("model {} into {}", pin.model.name, dir.display()));
    let agent = ureq::AgentBuilder::new().user_agent(concat!("emberly-oxygen/", env!("CARGO_PKG_VERSION"))).build();
    for f in pin.model_files() {
        if check_file(dir, f)? == Status::Ok {
            say(&format!("{}: already here, size and SHA-256 match the pin", f.path));
            continue;
        }
        fetch(&agent, host, dir, f, say)?;
    }
    if with_drafter {
        for f in pin.drafter_files() {
            let at = drafter_dir(dir, f);
            std::fs::create_dir_all(&at).map_err(|e| format!("{}: {e}", at.display()))?;
            if check_file(&at, f)? == Status::Ok {
                say(&format!("{}: already here, size and SHA-256 match the pin", f.path));
                continue;
            }
            fetch(&agent, host, &at, f, say)?;
        }
    }
    Ok(())
}

fn fetch(agent: &ureq::Agent, host: &str, dir: &Path, f: &PinFile, say: &mut dyn FnMut(&str)) -> Result<(), String> {
    let dest = dir.join(&f.path);
    let part: PathBuf = dir.join(format!("{}.part", f.path));
    let url = format!("{}/{}/resolve/{}/{}", host.trim_end_matches('/'), f.repo, f.revision, f.path);
    // a stale file of another content is replaced when the new one is complete and right, not before
    let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if have > f.bytes {
        std::fs::remove_file(&part).map_err(|e| format!("{}: {e}", part.display()))?;
        have = 0;
    }
    if have < f.bytes {
        let mut request = agent.get(&url);
        if have > 0 {
            request = request.set("Range", &format!("bytes={have}-"));
            say(&format!("{}: resuming at byte {have} of {}", f.path, f.bytes));
        } else {
            say(&format!("{}: fetching {} bytes", f.path, f.bytes));
        }
        let response = request.call().map_err(|e| format!("{}: {url}: {e}", f.path))?;
        let append = have > 0 && response.status() == 206;
        let mut out = if append {
            OpenOptions::new().append(true).open(&part)
        } else {
            File::create(&part) // a server that ignored the range sends the whole file: start again
        }
        .map_err(|e| format!("{}: {e}", part.display()))?;
        let mut body = response.into_reader();
        let mut buf = vec![0u8; 1 << 20];
        let mut total = if append { have } else { 0 };
        let mut next_report = total + f.bytes / 10;
        loop {
            let n = match body.read(&mut buf) {
                Ok(n) => n,
                Err(e) => return Err(format!("{}: the transfer broke at byte {total} of {} ({e}); run `emberly-oxygen download` again to resume", f.path, f.bytes)),
            };
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n]).map_err(|e| format!("{}: {e}", part.display()))?;
            total += n as u64;
            if total >= next_report && f.bytes > 0 {
                say(&format!("{}: {}%", f.path, total * 100 / f.bytes));
                next_report = total + f.bytes / 10;
            }
        }
        out.flush().map_err(|e| format!("{}: {e}", part.display()))?;
        if total < f.bytes {
            return Err(format!("{}: the transfer ended at byte {total} of {}; run `emberly-oxygen download` again to resume", f.path, f.bytes));
        }
    }
    let size = std::fs::metadata(&part).map_err(|e| format!("{}: {e}", part.display()))?.len();
    let sha256 = sha256_of(&part).map_err(|e| format!("{}: {e}", part.display()))?;
    if size != f.bytes || sha256 != f.sha256 {
        let _ = std::fs::remove_file(&part);
        return Err(format!("{}: the downloaded file does not match the pin (size {size}, pinned {}; sha256 {sha256}, pinned {}); it was deleted", f.path, f.bytes, f.sha256));
    }
    std::fs::rename(&part, &dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    say(&format!("{}: done, size and SHA-256 match the pin", f.path));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_pin_parses_and_names_the_engines_files() {
        let pin = Pin::embedded();
        let names: Vec<&str> = pin.model_files().map(|f| f.path.as_str()).collect();
        for needed in ["gemma-4-26B_q4_0-it.gguf", "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"] {
            assert!(names.contains(&needed), "{needed} in {names:?}");
        }
        assert!(!names.iter().any(|n| n.contains("safetensors")), "the unquantized weights are not downloaded: {names:?}");
        assert_eq!(pin.model.directory, "gemma-4-26b-a4b-it");
    }
}
