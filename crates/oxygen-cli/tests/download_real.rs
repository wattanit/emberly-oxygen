//! One real download (plan task 19.3; FR-106, HC-5; the owner's decision: `config.json` only, 3,815 bytes): the
//! built-in pin's entry for `config.json` is fetched from the real host into a scratch directory and checked against
//! the pin. This is the only test that touches the network, and it is run by hand once per release:
//! `cargo test --release -p emberly-oxygen-cli --test download_real -- --ignored --nocapture`

mod common;

use common::run;

#[test]
#[ignore = "network: one real download of config.json, run once per release"]
fn fr106_a_real_download_of_config_json_matches_the_pin() {
    let pin_text = std::fs::read_to_string(common::root().join("model-pin.toml")).unwrap();
    let mut pin: toml::Table = toml::from_str(&pin_text).unwrap();
    let files = pin["files"].as_array_mut().unwrap();
    files.retain(|f| f["path"].as_str() == Some("config.json"));
    assert_eq!(files.len(), 1);
    let (bytes, sha) = (files[0]["bytes"].as_integer().unwrap(), files[0]["sha256"].as_str().unwrap().to_owned());
    let dir = std::env::temp_dir().join(format!("oxygen-real-download-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pin_file = dir.join("pin.toml");
    std::fs::write(&pin_file, toml::to_string(&pin).unwrap()).unwrap();
    let target = dir.join("models");
    let r = run(&["download", "--pin", pin_file.to_str().unwrap(), "--dir", target.to_str().unwrap()], None);
    println!("{}", r.stderr);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let got = std::fs::read(target.join("config.json")).unwrap();
    assert_eq!(got.len() as i64, bytes);
    use sha2::{Digest, Sha256};
    let hex: String = Sha256::digest(&got).iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, sha, "the file from the real host equals the pin");
    assert!(!target.join("config.json.part").exists());
    // and a second run finds it already there, and --check agrees
    let again = run(&["download", "--pin", pin_file.to_str().unwrap(), "--dir", target.to_str().unwrap()], None);
    assert!(again.stderr.contains("already here"), "{}", again.stderr);
    let check = run(&["download", "--check", "--pin", pin_file.to_str().unwrap(), "--dir", target.to_str().unwrap()], None);
    assert_eq!(check.code, 0, "{}", check.stderr);
    std::fs::remove_dir_all(&dir).unwrap();
}
