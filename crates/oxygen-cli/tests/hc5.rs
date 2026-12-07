//! HC-5 (plan task 16.1): the engine makes no network connection except to serve the local API, and the download is
//! explicit. `ureq`, which can reach any host, is used by the download module and by nothing else, and the library's
//! own dependency tree has no HTTP client.

use std::path::{Path, PathBuf};
use std::process::Command;

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let p = entry.path();
        if p.is_dir() {
            sources(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

fn users_of(word: &str) -> Vec<String> {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    sources(&crates.join("oxygen/src"), &mut files);
    sources(&crates.join("oxygen-cli/src"), &mut files);
    let mut users: Vec<String> = files
        .iter()
        .filter(|f| std::fs::read_to_string(f).unwrap().lines().any(|l| !l.trim_start().starts_with("//") && l.contains(word)))
        .map(|f| f.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    users.sort();
    users
}

#[test]
fn hc5_only_the_download_module_uses_ureq() {
    assert_eq!(users_of("ureq"), ["download.rs"]);
}

#[test]
fn hc5_the_check_sees_a_use_elsewhere() {
    // the control: the same scan, for a word that several files use, lists them
    assert!(users_of("tracing").len() > 1);
}

#[test]
fn hc5_the_library_has_no_http_client_in_its_dependency_tree() {
    let out = Command::new(env!("CARGO"))
        .args(["tree", "-p", "emberly-oxygen", "-e", "normal", "--prefix", "none", "--format", "{p}"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(out.status.success());
    let tree = String::from_utf8(out.stdout).unwrap();
    for client in ["ureq", "reqwest", "hyper", "curl", "rustls", "native-tls"] {
        assert!(!tree.lines().any(|l| l.split_whitespace().next() == Some(client)), "{client} in the library's tree");
    }
}
