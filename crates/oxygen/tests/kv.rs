//! The key-value cache layout (plan task 5.1; FR-91, FR-92, Spec §3.2): ring indexing and wrap, the window at every
//! position, the size formula, and the budget check. Pure arithmetic: no GPU.

use std::path::PathBuf;

use emberly_oxygen::kv::{KvError, KvPlan, Ring};
use emberly_oxygen::model::TextConfig;

fn config(path: &str) -> Option<TextConfig> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path);
    let text = std::fs::read_to_string(&p).ok()?;
    Some(TextConfig::from_json(&text).unwrap())
}

#[test]
fn spec3_2_the_ring_holds_window_plus_margin_positions_and_wraps_by_position_modulo_capacity() {
    let ring = Ring::new(16, 8);
    assert_eq!(ring.capacity(), 24);
    assert_eq!([ring.slot(0), ring.slot(23), ring.slot(24), ring.slot(25), ring.slot(100)], [0, 23, 0, 1, 4]);
    assert_eq!(Ring::new(1024, 1024).capacity(), 2048);
}

#[test]
fn spec3_2_a_query_sees_exactly_the_last_window_positions_at_every_position_and_the_ring_still_holds_them() {
    for (window, margin) in [(16usize, 8usize), (16, 0), (1024, 1024), (5, 1)] {
        let ring = Ring::new(window, margin);
        for pos in 0..(4 * ring.capacity() + 3) {
            let v = ring.visible(pos);
            assert_eq!(v.end, pos + 1, "the newest position is included");
            assert_eq!(v.len(), (pos + 1).min(window), "window {window} at {pos}");
            let mut slots: Vec<usize> = v.clone().map(|p| ring.slot(p)).collect();
            assert!(v.clone().all(|p| ring.holds(p, pos)), "a visible position is still in the ring");
            slots.sort();
            slots.dedup();
            assert_eq!(slots.len(), v.len(), "no two visible positions share a slot (window {window}, margin {margin}, at {pos})");
        }
    }
}

#[test]
fn spec3_2_the_margin_keeps_positions_the_window_no_longer_needs() {
    let ring = Ring::new(16, 8);
    // newest = 100: positions 77..=100 are in the ring (24 of them), 76 is gone; the window needs only 85..=100
    assert!(ring.holds(77, 100) && ring.holds(100, 100));
    assert!(!ring.holds(76, 100));
    assert_eq!(ring.visible(100), 85..101);
    // before the ring has filled nothing has been overwritten
    assert!(ring.holds(0, 23) && !ring.holds(0, 24));
}

#[test]
fn fr91_the_size_formula_matches_the_figures_worked_out_by_hand_for_the_real_model() {
    let Some(c) = config("../../models/gemma-4-26b-a4b-it/config.json") else {
        eprintln!("SKIPPED: the pinned config.json is not in models/");
        return;
    };
    let plan = KvPlan::new(&c, 32_768, 1024);
    // 25 sliding layers: (1024 + 1024) positions x 8 KV heads x 256 x 2 bytes, K and V
    let sliding = 2048u64 * 8 * 256 * 2 * 2;
    // 5 global layers: 32,768 positions x 2 KV heads x 512 x 2 bytes, K and V both stored
    let global = 32_768u64 * 2 * 512 * 2 * 2;
    assert_eq!(sliding, 16_777_216);
    assert_eq!(global, 134_217_728);
    assert_eq!(plan.bytes(), 25 * sliding + 5 * global);
    assert_eq!(plan.bytes(), 1_090_519_040);
    assert_eq!(plan.layer_bytes(0), sliding);
    assert_eq!(plan.layer_bytes(5), global);
    assert_eq!(plan.ring().capacity(), 2048);
    assert_eq!(plan.context(), 32_768);
}

#[test]
fn fr92_the_size_follows_the_context_length_for_global_layers_only() {
    let c = config("tests/data/tiny/tiny-q40/config.json").unwrap();
    let a = KvPlan::new(&c, 100, 8);
    let b = KvPlan::new(&c, 200, 8);
    // tiny: 5 sliding layers (2 KV heads x 64) and 1 global layer (1 KV head x 128)
    let sliding = 24u64 * 2 * 64 * 2 * 2;
    assert_eq!(a.layer_bytes(0), sliding);
    assert_eq!(b.layer_bytes(0), sliding, "a sliding layer does not grow with the context");
    assert_eq!(a.layer_bytes(5), 100 * 128 * 2 * 2);
    assert_eq!(b.layer_bytes(5), 200 * 128 * 2 * 2);
    assert_eq!(a.bytes(), 5 * sliding + 100 * 128 * 2 * 2);
}

#[test]
fn fr91_a_context_over_the_budget_is_refused_with_both_figures() {
    let c = config("tests/data/tiny/tiny-q40/config.json").unwrap();
    let plan = KvPlan::new(&c, 1_000_000, 8);
    let need = plan.bytes();
    let e = plan.check(need - 1).unwrap_err();
    assert!(matches!(e, KvError::OverBudget { .. }), "{e:?}");
    let msg = e.to_string();
    assert!(msg.contains(&need.to_string()) && msg.contains(&(need - 1).to_string()) && msg.contains("1000000"), "{msg}");
    plan.check(need).expect("exactly the budget is allowed");
    plan.check(u64::MAX).unwrap();
}
