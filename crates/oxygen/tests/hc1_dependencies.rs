//! HC-1: no machine-learning framework, inference library, tokenizer library or linear-algebra library is a
//! dependency of the engine (Spec §15). The check reads the library's normal (non-dev) dependency tree.

use std::process::Command;

/// Name fragments of crates that implement what this project exists to build, or that bind a system
/// framework which does (MPS, MPSGraph, Core ML, Accelerate's BLAS).
const FORBIDDEN: &[&str] = &[
    "mps", "metal-performance", "coreml", "core-ml", "accelerate", "blas", "lapack", "matrixmultiply", "ndarray",
    "nalgebra", "faer", "candle", "burn", "tch", "torch", "onnx", "ort", "ggml", "llama", "mlx", "tokenizers",
    "sentencepiece", "tiktoken", "safetensors", "tract", "wgpu",
];

/// Names that look forbidden and are not: `ort` is a substring of ordinary words, so only whole names count
/// for the short fragments.
fn forbidden(names: &[String]) -> Vec<String> {
    names
        .iter()
        .filter(|n| {
            FORBIDDEN.iter().any(|f| if f.len() <= 4 { n.split(['-', '_']).any(|part| part == *f) } else { n.contains(f) })
        })
        .cloned()
        .collect()
}

fn normal_dependencies() -> Vec<String> {
    let out = Command::new(env!("CARGO"))
        .args(["tree", "-p", "emberly-oxygen", "-e", "normal", "--prefix", "none", "--format", "{p}"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("cargo tree");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter_map(|l| l.split_whitespace().next().map(str::to_owned))
        .collect()
}

#[test]
fn hc1_the_check_catches_a_forbidden_crate() {
    let names: Vec<String> =
        ["serde", "objc2-metal", "objc2-metal-performance-shaders", "mlx-rs", "accelerate-src", "ndarray", "tokenizers"]
            .map(String::from)
            .into();
    assert_eq!(forbidden(&names), ["objc2-metal-performance-shaders", "mlx-rs", "accelerate-src", "ndarray", "tokenizers"]);
    assert!(forbidden(&["objc2-metal".to_string(), "memmap2".to_string(), "sort".to_string()]).is_empty());
}

#[test]
fn hc1_the_engines_dependency_tree_has_no_inference_or_linear_algebra_crate() {
    let names = normal_dependencies();
    assert!(names.iter().any(|n| n == "objc2-metal"), "the tree is read: {names:?}");
    // `safetensors` is the 0.x reader written in this project (a module, not a crate), so no crate of that name
    assert_eq!(forbidden(&names), Vec::<String>::new(), "HC-1: {names:?}");
}
