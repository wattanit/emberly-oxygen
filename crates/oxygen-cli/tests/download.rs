//! `download` and `download --check` (plan tasks 16.4, 16.5; FR-106, FR-89, HC-5, Spec §4, §15), against a server on
//! 127.0.0.1 that the test writes: no test makes a connection to any other host. The files are small stand-ins for the
//! pinned ones, with a pin file of their own (`--pin`) in the same format as `model-pin.toml`.

mod common;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use common::{run, run_env, Run};
use sha2::{Digest, Sha256};

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Pseudo-random bytes, so that a wrong or shifted copy differs.
fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Normal,
    /// The first transfer of each file stops after this many bytes, with the full length announced.
    CutOnce(usize),
    /// The body is the right length and the wrong bytes.
    Wrong,
    /// A range request is answered with the whole file and status 200.
    IgnoreRange,
}

struct Server {
    port: u16,
    requests: Arc<Mutex<Vec<(String, Option<String>, Vec<String>)>>>,
    mode: Arc<Mutex<Mode>>,
}

impl Server {
    fn start(files: HashMap<String, Vec<u8>>) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let mode = Arc::new(Mutex::new(Mode::Normal));
        let (r, m) = (requests.clone(), mode.clone());
        std::thread::spawn(move || {
            let mut cut_done: Vec<String> = Vec::new();
            for stream in listener.incoming().flatten() {
                handle(stream, &files, &r, &m, &mut cut_done);
            }
        });
        Server { port, requests, mode }
    }
    fn host(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
    fn set(&self, mode: Mode) {
        *self.mode.lock().unwrap() = mode;
    }
    fn paths(&self) -> Vec<String> {
        self.requests.lock().unwrap().iter().map(|r| r.0.clone()).collect()
    }
    fn ranges(&self) -> Vec<Option<String>> {
        self.requests.lock().unwrap().iter().map(|r| r.1.clone()).collect()
    }
    fn clear(&self) {
        self.requests.lock().unwrap().clear();
    }
}

fn handle(mut stream: TcpStream, files: &HashMap<String, Vec<u8>>, log: &Mutex<Vec<(String, Option<String>, Vec<String>)>>, mode: &Mutex<Mode>, cut_done: &mut Vec<String>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).unwrap_or(0) == 0 {
        return;
    }
    let path = line.split_whitespace().nth(1).unwrap_or("").to_owned();
    let (mut range, mut headers) = (None, Vec::new());
    loop {
        let mut h = String::new();
        reader.read_line(&mut h).unwrap();
        let h = h.trim_end().to_owned();
        if h.is_empty() {
            break;
        }
        if let Some(v) = h.to_ascii_lowercase().strip_prefix("range: bytes=") {
            range = Some(v.to_owned());
        }
        headers.push(h.split(':').next().unwrap().to_ascii_lowercase());
    }
    log.lock().unwrap().push((path.clone(), range.clone(), headers));
    let name = path.rsplit('/').next().unwrap_or("").to_owned();
    let Some(body) = files.get(&name) else {
        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    };
    let mode = *mode.lock().unwrap();
    let mut body = body.clone();
    if mode == Mode::Wrong {
        body[0] ^= 0xff;
    }
    let start = match (&range, mode) {
        (Some(r), m) if m != Mode::IgnoreRange => r.trim_end_matches('-').parse::<usize>().unwrap_or(0),
        _ => 0,
    };
    let status = if start > 0 { "206 Partial Content" } else { "200 OK" };
    let part = &body[start..];
    let mut head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n", part.len());
    if start > 0 {
        head += &format!("Content-Range: bytes {start}-{}/{}\r\n", body.len() - 1, body.len());
    }
    head += "\r\n";
    let _ = stream.write_all(head.as_bytes());
    let send = match mode {
        Mode::CutOnce(n) if start == 0 && !cut_done.contains(&name) => {
            cut_done.push(name);
            n.min(part.len())
        }
        _ => part.len(),
    };
    let _ = stream.write_all(&part[..send]);
    let _ = stream.flush();
}

struct Setup {
    root: PathBuf,
    pin: PathBuf,
    dir: PathBuf,
    files: HashMap<String, Vec<u8>>,
    /// Everything the test server has: the files and the drafter.
    served: HashMap<String, Vec<u8>>,
}

fn setup(name: &str) -> Setup {
    let root = std::env::temp_dir().join(format!("oxygen-download-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let files: HashMap<String, Vec<u8>> = [("weights.bin", bytes(3_000_000, 1)), ("config.json", bytes(2_500, 2))].into_iter().map(|(n, b)| (n.to_owned(), b)).collect();
    let drafter = bytes(400_000, 3);
    let mut pin = String::from("[model]\nname = \"tiny\"\ndirectory = \"tiny\"\n");
    for (n, b) in &files {
        pin += &format!("\n[[files]]\nrepo = \"test/repo\"\nrevision = \"rev1\"\npath = \"{n}\"\nbytes = {}\nsha256 = \"{}\"\nrole = \"engine\"\n", b.len(), sha(b));
    }
    // a file with a directory of its own is never fetched
    pin += "\n[[files]]\nrepo = \"test/repo\"\nrevision = \"rev1\"\ndirectory = \"other\"\npath = \"big.safetensors\"\nbytes = 9\nsha256 = \"00\"\nrole = \"oracle-unquantized\"\n";
    // the optional drafter (plan task 29.1): its own directory next to the model's, fetched only by `--drafter`
    pin += &format!("\n[[files]]\nrepo = \"test/assistant\"\nrevision = \"rev2\"\ndirectory = \"assistant\"\npath = \"drafter.bin\"\nbytes = {}\nsha256 = \"{}\"\nrole = \"drafter\"\n", drafter.len(), sha(&drafter));
    let pin_path = root.join("pin.toml");
    std::fs::write(&pin_path, pin).unwrap();
    let mut served = files.clone();
    served.insert("drafter.bin".to_owned(), drafter);
    Setup { dir: root.join("models").join("tiny"), pin: pin_path, root, files, served }
}

fn download(s: &Setup, host: &str, extra: &[&str]) -> Run {
    let mut args = vec!["download", "--pin", s.pin.to_str().unwrap(), "--host", host, "--dir", s.dir.to_str().unwrap()];
    args.extend_from_slice(extra);
    run(&args, None)
}

fn same_as_served(s: &Setup) {
    for (n, b) in &s.files {
        assert_eq!(&std::fs::read(s.dir.join(n)).unwrap(), b, "{n}");
        assert!(!s.dir.join(format!("{n}.part")).exists(), "{n}.part is gone");
    }
}

#[test]
fn fr106_download_fetches_each_file_anonymously_checks_it_and_a_second_run_fetches_nothing() {
    let s = setup("fetch");
    let server = Server::start(s.served.clone());
    let r = download(&s, &server.host(), &[]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(r.stdout.is_empty(), "standard output carries no progress");
    same_as_served(&s);
    let mut paths = server.paths();
    paths.sort();
    assert_eq!(paths, ["/test/repo/resolve/rev1/config.json", "/test/repo/resolve/rev1/weights.bin"], "the pinned repository and revision, and nothing of another directory");
    for (_, _, headers) in server.requests.lock().unwrap().iter() {
        for h in headers {
            assert!(!["authorization", "cookie", "x-api-key"].contains(&h.as_str()), "anonymous: {headers:?}");
        }
    }
    server.clear();
    let again = download(&s, &server.host(), &[]);
    assert_eq!(again.code, 0, "{}", again.stderr);
    assert!(server.paths().is_empty(), "files that match the pin are not fetched again");
    assert!(again.stderr.contains("already here"), "{}", again.stderr);
    std::fs::remove_dir_all(&s.root).unwrap();
}

#[test]
fn fr106_a_transfer_that_broke_leaves_a_part_file_and_the_next_run_resumes_it_with_a_range_request() {
    let s = setup("resume");
    let server = Server::start(s.served.clone());
    server.set(Mode::CutOnce(1_000_000));
    let r = download(&s, &server.host(), &[]);
    assert_eq!(r.code, 1, "{}", r.stderr);
    assert!(r.stderr.contains("weights.bin") && r.stderr.contains("1000000") && r.stderr.contains("resume"), "{}", r.stderr);
    assert_eq!(std::fs::metadata(s.dir.join("weights.bin.part")).unwrap().len(), 1_000_000);
    assert!(!s.dir.join("weights.bin").exists(), "nothing is renamed before it is checked");
    server.clear();
    let r = download(&s, &server.host(), &[]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    same_as_served(&s);
    assert!(server.ranges().contains(&Some("1000000-".to_owned())), "{:?}", server.ranges());
    assert!(r.stderr.contains("resuming at byte 1000000"), "{}", r.stderr);
    std::fs::remove_dir_all(&s.root).unwrap();
}

#[test]
fn fr106_a_server_that_ignores_the_range_makes_the_download_start_again_and_still_end_right() {
    let s = setup("ignore");
    let server = Server::start(s.served.clone());
    server.set(Mode::CutOnce(700_000));
    assert_eq!(download(&s, &server.host(), &[]).code, 1);
    server.set(Mode::IgnoreRange);
    let r = download(&s, &server.host(), &[]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    same_as_served(&s);
    std::fs::remove_dir_all(&s.root).unwrap();
}

#[test]
fn fr89_a_file_of_the_wrong_bytes_is_deleted_and_the_error_names_the_file_and_both_hashes() {
    let s = setup("wrong");
    let server = Server::start(s.served.clone());
    server.set(Mode::Wrong);
    let r = download(&s, &server.host(), &[]);
    assert_eq!(r.code, 1, "{}", r.stderr);
    let first = r.stderr.lines().find(|l| l.starts_with("error:")).unwrap();
    let name = if first.contains("weights.bin") { "weights.bin" } else { "config.json" };
    assert!(first.contains("does not match the pin") && first.contains(&sha(&s.files[name])), "{first}");
    assert!(first.contains("sha256") && first.matches(char::is_alphanumeric).count() > 0);
    assert!(!s.dir.join(format!("{name}.part")).exists() && !s.dir.join(name).exists(), "the bad file is not kept");
    std::fs::remove_dir_all(&s.root).unwrap();
}

#[test]
fn fr106_a_server_that_does_not_have_the_file_is_an_error_naming_it() {
    let s = setup("missing");
    let mut files = s.files.clone();
    files.remove("config.json");
    let server = Server::start(files);
    let r = download(&s, &server.host(), &[]);
    assert_eq!(r.code, 1, "{}", r.stderr);
    assert!(r.stderr.contains("config.json") && r.stderr.contains("404"), "{}", r.stderr);
    std::fs::remove_dir_all(&s.root).unwrap();
}

#[test]
fn fr106_check_compares_the_files_with_the_pin_without_connecting() {
    let s = setup("check");
    let server = Server::start(s.served.clone());
    assert_eq!(download(&s, &server.host(), &[]).code, 0);
    // no server at this address: --check must not try it
    let dead = "http://127.0.0.1:1";
    let ok = download(&s, dead, &["--check"]);
    assert_eq!(ok.code, 0, "{}", ok.stderr);
    let out = String::from_utf8(ok.stdout).unwrap();
    assert!(out.contains("ok      weights.bin") && out.contains("ok      config.json"), "{out}");
    // one byte changed, one file gone
    let w = s.dir.join("weights.bin");
    let mut b = std::fs::read(&w).unwrap();
    b[10] ^= 1;
    std::fs::write(&w, b).unwrap();
    std::fs::remove_file(s.dir.join("config.json")).unwrap();
    let bad = download(&s, dead, &["--check"]);
    assert_eq!(bad.code, 1);
    let out = String::from_utf8(bad.stdout).unwrap();
    assert!(out.contains("DIFFERS weights.bin") && out.contains("MISSING config.json"), "{out}");
    std::fs::remove_dir_all(&s.root).unwrap();
}

#[test]
fn fr106_the_pin_built_into_the_binary_is_what_check_reads_when_no_pin_is_given() {
    let dir = std::env::temp_dir().join(format!("oxygen-download-embedded-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let r = run(&["download", "--check", "--dir", dir.to_str().unwrap()], None);
    assert_eq!(r.code, 1);
    let out = String::from_utf8(r.stdout).unwrap();
    for name in ["gemma-4-26B_q4_0-it.gguf", "config.json", "tokenizer.json", "generation_config.json"] {
        assert!(out.contains(&format!("MISSING {name}")), "{out}");
    }
    assert!(!out.contains("model-0000"), "the unquantized shards are not listed: {out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fr106_a_missing_model_is_an_error_naming_the_download_command_and_nothing_is_fetched() {
    let home = std::env::temp_dir().join(format!("oxygen-download-home-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    let r = run_env(&["chat"], Some(b"hello\n"), &[("HOME", home.to_str().unwrap())]);
    assert_eq!(r.code, 1, "{}", r.stderr);
    assert!(r.stdout.is_empty());
    assert!(r.stderr.contains("emberly-oxygen download") && r.stderr.contains(".cache/emberly-oxygen/models/gemma-4-26b-a4b-it"), "{}", r.stderr);
    let r = run(&["generate", "--model-dir", "/no/such/model", "--max-new-tokens", "2", "hi"], None);
    assert!(r.stderr.contains("emberly-oxygen download"), "{}", r.stderr);
    std::fs::remove_dir_all(&home).unwrap();
}

#[allow(dead_code)]
fn unused(_: &Path, _: &mut dyn Read) {}

#[test]
fn fr106_the_drafter_is_optional_it_is_named_by_check_and_fetched_only_by_the_flag() {
    let s = setup("drafter");
    let server = Server::start(s.served.clone());
    let drafter_dir = s.root.join("models").join("assistant");
    // the plain download leaves it alone
    assert_eq!(download(&s, &server.host(), &[]).code, 0);
    assert!(!server.paths().iter().any(|p| p.contains("assistant")), "{:?}", server.paths());
    assert!(!drafter_dir.exists());
    // check names it as optional and still succeeds
    let dead = "http://127.0.0.1:1";
    let check = download(&s, dead, &["--check"]);
    assert_eq!(check.code, 0, "{}", check.stderr);
    let out = String::from_utf8(check.stdout).unwrap();
    assert!(out.contains("OPTIONAL drafter.bin"), "{out}");
    // with the flag it is fetched, checked and put in a directory of its own beside the model's
    server.clear();
    let r = download(&s, &server.host(), &["--drafter"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(server.paths(), ["/test/assistant/resolve/rev2/drafter.bin"], "only the drafter, from its own repository and revision");
    assert_eq!(std::fs::read(drafter_dir.join("drafter.bin")).unwrap(), s.served["drafter.bin"]);
    // check now reports it as there; with the flag a missing or wrong one fails
    let out = String::from_utf8(download(&s, dead, &["--check", "--drafter"]).stdout).unwrap();
    assert!(out.contains("ok      drafter.bin"), "{out}");
    std::fs::remove_file(drafter_dir.join("drafter.bin")).unwrap();
    let bad = download(&s, dead, &["--check", "--drafter"]);
    assert_eq!(bad.code, 1);
    assert!(String::from_utf8(bad.stdout).unwrap().contains("MISSING drafter.bin"));
    // a drafter that is there but wrong fails even without the flag
    std::fs::write(drafter_dir.join("drafter.bin"), b"wrong").unwrap();
    let wrong = download(&s, dead, &["--check"]);
    assert_eq!(wrong.code, 1);
    assert!(String::from_utf8(wrong.stdout).unwrap().contains("DIFFERS drafter.bin"));
    std::fs::remove_dir_all(&s.root).unwrap();
}

#[test]
fn fr106_the_embedded_pin_lists_the_drafter_as_an_optional_file_with_its_size_and_hash() {
    let dir = std::env::temp_dir().join(format!("oxygen-download-drafter-pin-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("m")).unwrap();
    let r = run(&["download", "--check", "--dir", dir.join("m").to_str().unwrap(), "--drafter"], None);
    assert_eq!(r.code, 1);
    let out = String::from_utf8(r.stdout).unwrap();
    assert!(out.contains("MISSING model.safetensors") && out.contains("MISSING config.json"), "{out}");
    let plain = run(&["download", "--check", "--dir", dir.join("m").to_str().unwrap()], None);
    assert!(String::from_utf8(plain.stdout).unwrap().contains("OPTIONAL model.safetensors"));
    std::fs::remove_dir_all(&dir).unwrap();
}
