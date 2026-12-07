//! The comfort settings on the engine (plan task 24.6; S-21; FR-94 to FR-97, FR-99): every preset, and the ends of
//! each setting's range, give the greedy tokens of `balanced` exactly; a speed cap binds and is honoured; the stats
//! name the limit and what it cost.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use emberly_oxygen::engine::{Engine, EngineOptions, Finish, Request};
use emberly_oxygen::governor::{Comfort, Limit, Limits, PRESET_NAMES};
use emberly_oxygen::meter::ThermalState;
use emberly_oxygen::Sampling;

mod hardware;
use hardware::{gpu, hardware};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40")
}

fn engine(comfort: Option<Comfort>) -> Option<Engine> {
    gpu()?;
    Some(Engine::start(&dir(), EngineOptions { context: 160, margin: 8, kv_budget: None, idle_unload: None, reuse: true, comfort }).unwrap())
}

fn prompt() -> Vec<u32> {
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir().join("reference.json")).unwrap()).unwrap();
    meta["prompts"][0]["prompt"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

fn ask(e: &Engine, max_new: usize) -> (Vec<u32>, Finish) {
    let req = Request { prompt: prompt(), max_new_tokens: max_new, sampling: Sampling::default(), generator: None, stops: vec![], cancel: Arc::new(AtomicBool::new(false)) };
    let mut tokens = Vec::new();
    let finish = e.run(req, &mut |t| { tokens.push(t); true }).unwrap();
    (tokens, finish)
}

fn with(limits: Limits) -> Option<Comfort> {
    Some(Comfort { preset: "balanced", limits })
}

#[test]
fn s21_every_preset_and_the_ends_of_every_range_give_the_tokens_of_balanced_exactly() {
    let _hw = hardware();
    let Some(base) = engine(None) else { return };
    let (want, f) = ask(&base, 24);
    assert_eq!(want.len(), 24);
    assert_eq!(f.governor.preset, "balanced");
    let mut settings: Vec<(String, Option<Comfort>)> = PRESET_NAMES.iter().map(|n| (n.to_string(), Some(Comfort::preset(n).unwrap()))).collect();
    for thermal in [ThermalState::Nominal, ThermalState::Critical] {
        settings.push((format!("thermal {thermal:?}"), with(Limits { thermal, power_watts: None, speed_cap: None })));
    }
    for w in [0.001, 1000.0] {
        settings.push((format!("power {w}"), with(Limits { thermal: ThermalState::Critical, power_watts: Some(w), speed_cap: None })));
    }
    for c in [5.0, 100000.0] {
        settings.push((format!("cap {c}"), with(Limits { thermal: ThermalState::Critical, power_watts: None, speed_cap: Some(c) })));
    }
    // every limit at once, at its strictest
    settings.push(("all strict".into(), with(Limits { thermal: ThermalState::Nominal, power_watts: Some(0.001), speed_cap: Some(50.0) })));
    for (name, comfort) in settings {
        let e = engine(comfort).unwrap();
        let (got, _) = ask(&e, 24);
        assert_eq!(got, want, "{name}: the settings change the speed, never the tokens");
    }
}

#[test]
fn fr96_fr97_a_speed_cap_binds_is_honoured_and_the_stats_name_it() {
    let _hw = hardware();
    let Some(free) = engine(None) else { return };
    let (_, f) = ask(&free, 30);
    let free_speed = f.run_stats().tokens_per_second().unwrap();
    assert_eq!(f.governor.binding.limit, None);
    assert!(f.run_stats().report().contains("binding limit: none"), "{}", f.run_stats().report());
    let cap = 25.0;
    assert!(free_speed > cap * 2.0, "the tiny model decodes far faster than the cap: {free_speed}");
    let e = engine(with(Limits { thermal: ThermalState::Critical, power_watts: None, speed_cap: Some(cap) })).unwrap();
    let started = Instant::now();
    let (_, f) = ask(&e, 30);
    let stats = f.run_stats();
    let speed = stats.tokens_per_second().unwrap();
    assert!(speed <= cap * 1.02 && speed >= cap * 0.9, "honoured to 10%: {speed} against a cap of {cap}");
    assert!(started.elapsed().as_secs_f64() >= 29.0 / cap, "{:?}", started.elapsed());
    assert_eq!(f.governor.binding.limit, Some(Limit::SpeedCap));
    assert!(f.governor.binding.delay.as_secs_f64() > 0.5);
    let lost = f.governor.binding.speed_lost;
    assert!(lost > 0.0 && lost < free_speed * 1.5, "lost {lost}, free {free_speed}, held {speed}");
    let text = stats.report();
    assert!(text.contains("preset balanced") && text.contains("binding limit: speed cap") && text.contains("tokens/s"), "{text}");
}

#[test]
fn fr98_a_cancel_during_a_delay_ends_the_request_within_a_slice() {
    let _hw = hardware();
    let Some(e) = engine(with(Limits { thermal: ThermalState::Critical, power_watts: None, speed_cap: Some(1.0) })) else { return };
    let cancel = Arc::new(AtomicBool::new(false));
    let req = Request { prompt: prompt(), max_new_tokens: 50, sampling: Sampling::default(), generator: None, stops: vec![], cancel: cancel.clone() };
    let started = Instant::now();
    let mut n = 0;
    let f = e.run(req, &mut |_| { n += 1; n < 3 }).unwrap();
    assert_eq!(f.reason, emberly_oxygen::engine::StopReason::Cancelled);
    // at 1 token a second, three tokens take two seconds; the cancel comes at the third and nothing waits after it
    assert!(started.elapsed().as_secs_f64() < 3.5, "{:?}", started.elapsed());
}

#[test]
fn fr93_with_reuse_off_every_request_is_read_from_its_first_token_and_a_read_ahead_is_skipped() {
    let _hw = hardware();
    if gpu().is_none() {
        return;
    }
    let off = Engine::start(&dir(), EngineOptions { context: 160, margin: 8, kv_budget: None, idle_unload: None, reuse: false, comfort: None }).unwrap();
    let (a, fa) = ask(&off, 12);
    let (b, fb) = ask(&off, 12);
    assert_eq!((fa.reused_tokens, fb.reused_tokens), (0, 0));
    assert_eq!(a, b, "the same tokens as with reuse");
    let report = off.warm(prompt(), Default::default()).unwrap().recv().unwrap();
    assert_eq!((report.computed, report.skipped), (0, Some("cache reuse is off")));
}
