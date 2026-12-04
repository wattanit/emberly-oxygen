//! The thread-count independence of FR-43 (S-6) on Qwen2.5, with its biases, in both weight modes
//! (FR-61, FR-67): the logits and every intermediate are bit-identical at 1 and 3 threads and at
//! the default count, through the batched pass and one token at a time. The bound is exactly 0.

mod common;

use common::fixtures::{discover, require_model_dir, workspace_root, Fixtures};
use common::harness::{engine_difference, run_engine, run_engine_by_steps, EngineRun};
use emberly_oxygen::{Model, WeightFormat};

/// Thread counts compared with one thread; `None` is the default count.
const COUNTS: [Option<usize>; 2] = [Some(3), None];

fn load() -> (Fixtures, std::path::PathBuf) {
    let root = workspace_root();
    let fixtures = discover(&root.join("fixtures"))
        .unwrap_or_else(|e| panic!("{e}"))
        .into_iter()
        .find(|f| f.manifest.model_id.starts_with("qwen2.5"))
        .expect("no Qwen fixtures");
    let dir = root.join("models").join(&fixtures.manifest.model_id);
    require_model_dir(&dir).unwrap_or_else(|e| panic!("{e}"));
    (fixtures, dir)
}

fn model(dir: &std::path::Path, threads: Option<usize>, format: WeightFormat) -> Model {
    Model::load_with_format(dir, threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())), format)
        .unwrap_or_else(|e| panic!("{e}"))
}

fn same(a: &EngineRun, b: &EngineRun) -> bool {
    let d = engine_difference(a, b);
    d.logits == 0.0 && d.intermediates == 0.0
}

fn batched_is_identical(format: WeightFormat) {
    let (fixtures, dir) = load();
    let one = model(&dir, Some(1), format);
    let baseline: Vec<EngineRun> = fixtures.manifest.prompts.iter().map(|p| run_engine(&one, &p.token_ids).unwrap()).collect();
    for threads in COUNTS {
        let m = model(&dir, threads, format);
        for (prompt, base) in fixtures.manifest.prompts.iter().zip(&baseline) {
            let got = run_engine(&m, &prompt.token_ids).unwrap();
            assert!(same(&got, base), "{}: {threads:?} threads changed a value ({:?})", prompt.id, engine_difference(&got, base).logits);
        }
    }
}

fn by_steps_is_identical(format: WeightFormat) {
    let (fixtures, dir) = load();
    let prompts = &fixtures.manifest.prompts;
    let shortest = prompts.iter().min_by_key(|p| p.token_ids.len()).unwrap();
    let longest = prompts.iter().max_by_key(|p| p.token_ids.len()).unwrap();
    let one = model(&dir, Some(1), format);
    for prompt in [shortest, longest] {
        let base = run_engine_by_steps(&one, &prompt.token_ids).unwrap();
        for threads in COUNTS {
            let got = run_engine_by_steps(&model(&dir, threads, format), &prompt.token_ids).unwrap();
            assert!(same(&got, &base), "{}: {threads:?} threads changed a value", prompt.id);
        }
    }
}

#[test]
fn qwen_batched_f32_is_bit_identical_at_every_thread_count() {
    batched_is_identical(WeightFormat::F32);
}

#[test]
fn qwen_batched_int8_is_bit_identical_at_every_thread_count() {
    batched_is_identical(WeightFormat::Int8);
}

#[test]
fn qwen_one_token_at_a_time_f32_is_bit_identical_at_every_thread_count() {
    by_steps_is_identical(WeightFormat::F32);
}

#[test]
fn qwen_one_token_at_a_time_int8_is_bit_identical_at_every_thread_count() {
    by_steps_is_identical(WeightFormat::Int8);
}
