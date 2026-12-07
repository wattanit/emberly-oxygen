//! S-21 on the real model (plan task 25.3; FR-94 to FR-97, S-21): every preset gives the greedy tokens of `balanced` on
//! five of the stored prompts (English, Thai, code), and the output says what each one cost in speed and which limit
//! bound. Slow tier: five engine loads and a few minutes.
//! `cargo test --release -p emberly-oxygen --test comfort_real -- --ignored --nocapture --test-threads=1`

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use emberly_oxygen::engine::{Engine, EngineOptions, Request};
use emberly_oxygen::governor::{Comfort, Limits, PRESET_NAMES};
use emberly_oxygen::meter::ThermalState;
use emberly_oxygen::Sampling;

mod hardware;
use hardware::{gpu, hardware};

const PROMPTS: [&str; 5] = ["english-short", "english-medium", "thai-short", "thai-medium", "code-rust"];
const NEW_TOKENS: usize = 24;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/gemma-4-26b-a4b-it")
}

fn prompts() -> Vec<(String, Vec<u32>)> {
    let text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../oracle/gemma_session_prompts.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    PROMPTS
        .iter()
        .map(|id| {
            let p = v["prompts"].as_array().unwrap().iter().find(|p| p["id"] == *id).unwrap_or_else(|| panic!("no prompt {id}"));
            (id.to_string(), p["prompt"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect())
        })
        .collect()
}

/// The tokens of every prompt, and a summary of what the limits cost.
fn run(comfort: Comfort) -> (Vec<Vec<u32>>, String) {
    let engine = Engine::start(&dir(), EngineOptions { context: 1024, margin: 64, kv_budget: None, idle_unload: None, reuse: true, comfort: Some(comfort) }).unwrap();
    let mut all = vec![];
    let (mut lost, mut speed, mut bound) = (0.0, 0.0, std::collections::BTreeSet::new());
    for (_, prompt) in prompts() {
        let req = Request { prompt, max_new_tokens: NEW_TOKENS, sampling: Sampling::default(), generator: None, stops: vec![], cancel: Arc::new(AtomicBool::new(false)) };
        let mut tokens = vec![];
        let f = engine.run(req, &mut |t| { tokens.push(t); true }).unwrap();
        speed += f.run_stats().tokens_per_second().unwrap_or(0.0);
        lost += f.governor.binding.speed_lost;
        if let Some(l) = f.governor.binding.limit {
            bound.insert(l.to_string());
        }
        all.push(tokens);
    }
    let n = PROMPTS.len() as f64;
    (all, format!("{:.1} tokens/s on average, {:.1} tokens/s lost to {}", speed / n, lost / n, if bound.is_empty() { "no limit".to_owned() } else { bound.into_iter().collect::<Vec<_>>().join(" and ") }))
}

#[test]
#[ignore = "slow tier: the real model, a few minutes"]
fn s21_every_preset_gives_the_tokens_of_balanced_on_five_prompts_on_the_real_model() {
    let _hw = hardware();
    let Some(_gpu) = gpu() else { return };
    let (want, summary) = run(Comfort::preset("balanced").unwrap());
    println!("S-21 balanced: {summary}");
    assert!(want.iter().all(|t| t.len() == NEW_TOKENS));
    let mut settings: Vec<(String, Comfort)> = PRESET_NAMES.iter().filter(|n| **n != "balanced").map(|n| (n.to_string(), Comfort::preset(n).unwrap())).collect();
    settings.push(("every limit strict".into(), Comfort { preset: "balanced", limits: Limits { thermal: ThermalState::Nominal, power_watts: Some(3.0), speed_cap: Some(30.0) } }));
    for (name, comfort) in settings {
        let (got, summary) = run(comfort);
        println!("S-21 {name}: {summary}");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "{name}: prompt {}: the tokens differ from balanced's", PROMPTS[i]);
        }
        println!("S-21 {name}: the tokens of all {} prompts equal balanced's", PROMPTS.len());
    }
}
