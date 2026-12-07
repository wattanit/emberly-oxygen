//! The governor's state machine (plan task 24.1; Spec §9; FR-94 to FR-97, FR-99), driven by a fake clock, a fake
//! thermal state and fake power readings. Nothing here touches the machine.

use std::time::Duration;

use emberly_oxygen::governor::{Comfort, Governor, Limit, Limits, Params, Sample, BALANCED_WATTS, PRESET_NAMES};
use emberly_oxygen::meter::ThermalState;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn limits(thermal: ThermalState, power: Option<f64>, cap: Option<f64>) -> Limits {
    Limits { thermal, power_watts: power, speed_cap: cap }
}

/// A reply of `tokens` tokens that each take `token` of work, with the machine in `thermal` and drawing `watts` while
/// it works (nothing while it waits). Returns the elapsed time, the governor and the average power over the reply.
fn reply(g: &mut Governor, tokens: usize, token: Duration, thermal: ThermalState, watts: f64) -> (Duration, f64) {
    let (t, whole, _) = reply_halves(g, tokens, token, thermal, watts);
    (t, whole)
}

/// As `reply`, also giving the average power over its second half.
fn reply_halves(g: &mut Governor, tokens: usize, token: Duration, thermal: ThermalState, watts: f64) -> (Duration, f64, f64) {
    let mut half = (Duration::ZERO, Duration::ZERO);
    let (mut t, mut work, mut last_t, mut last_work) = (Duration::ZERO, Duration::ZERO, Duration::ZERO, Duration::ZERO);
    for n in 1..=tokens {
        t += token;
        work += token;
        if g.due(t) {
            let span = (t - last_t).as_secs_f64();
            let w = watts * (work - last_work).as_secs_f64() / span;
            g.sample(Sample { at: t, thermal, watts: Some(w) });
            (last_t, last_work) = (t, work);
        }
        t += g.next_delay(n, t);
        if n == tokens / 2 {
            half = (t, work);
        }
    }
    (t, watts * work.as_secs_f64() / t.as_secs_f64(), watts * (work - half.1).as_secs_f64() / (t - half.0).as_secs_f64())
}

#[test]
fn s21_with_no_limit_binding_there_is_no_delay() {
    let mut g = Governor::new(Comfort::preset("balanced").unwrap().limits, Params::default());
    let (t, _) = reply(&mut g, 200, ms(15), ThermalState::Nominal, 20.0);
    assert_eq!(t, ms(15) * 200);
    let b = g.binding(200, t);
    assert_eq!((b.limit, b.delay, b.speed_lost), (None, Duration::ZERO, 0.0));
    // below the thermal limit even when warm: Fair is under Serious
    let mut g = Governor::new(Comfort::preset("balanced").unwrap().limits, Params::default());
    assert_eq!(reply(&mut g, 200, ms(15), ThermalState::Fair, 20.0).0, ms(15) * 200);
}

#[test]
fn fr96_at_or_above_the_thermal_limit_the_delay_lengthens_step_by_step_and_shortens_below_it_with_hysteresis() {
    let p = Params::default();
    let mut g = Governor::new(limits(ThermalState::Serious, None, None), p);
    let mut last = Duration::ZERO;
    for i in 1..=5u32 {
        g.sample(Sample { at: p.interval * i, thermal: ThermalState::Serious, watts: None });
        let d = g.next_delay(1, Duration::ZERO);
        assert_eq!(d, p.thermal_step * i, "one step per sample");
        assert!(d > last);
        last = d;
    }
    // above the limit counts too
    g.sample(Sample { at: p.interval * 6, thermal: ThermalState::Critical, watts: None });
    assert_eq!(g.next_delay(1, Duration::ZERO), p.thermal_step * 6);
    // below it, the delay holds for `calm_samples - 1` samples and then shortens, a step at a time
    let top = g.next_delay(1, Duration::ZERO);
    for i in 1..p.calm_samples as u32 {
        g.sample(Sample { at: p.interval * (6 + i), thermal: ThermalState::Fair, watts: None });
        assert_eq!(g.next_delay(1, Duration::ZERO), top, "held through the hysteresis");
    }
    g.sample(Sample { at: p.interval * 20, thermal: ThermalState::Fair, watts: None });
    assert_eq!(g.next_delay(1, Duration::ZERO), top - p.thermal_step);
    // a return to the limit in between restarts the hysteresis
    g.sample(Sample { at: p.interval * 21, thermal: ThermalState::Serious, watts: None });
    assert_eq!(g.next_delay(1, Duration::ZERO), top);
    g.sample(Sample { at: p.interval * 22, thermal: ThermalState::Fair, watts: None });
    assert_eq!(g.next_delay(1, Duration::ZERO), top);
    // a stricter limit binds at Fair
    let mut g = Governor::new(limits(ThermalState::Fair, None, None), p);
    g.sample(Sample { at: p.interval, thermal: ThermalState::Fair, watts: None });
    assert!(g.next_delay(1, Duration::ZERO) > Duration::ZERO);
}

#[test]
fn fr96_the_delay_is_never_longer_than_the_most() {
    let p = Params::default();
    let mut g = Governor::new(limits(ThermalState::Nominal, None, None), p);
    for i in 1..=1000u32 {
        g.sample(Sample { at: p.interval * i, thermal: ThermalState::Critical, watts: None });
    }
    assert_eq!(g.next_delay(1, Duration::ZERO), p.delay_max);
}

#[test]
fn fr96_the_power_averaged_over_the_last_seconds_is_held_at_or_below_the_limit() {
    let mut g = Governor::new(limits(ThermalState::Critical, Some(10.0), None), Params::default());
    // the machine draws 24 W while it works: with no delay that is far over 10 W
    let (_, average, later) = reply_halves(&mut g, 6000, ms(15), ThermalState::Nominal, 24.0);
    assert!(average < 24.0 * 0.6, "the delay brought the average down: {average}");
    // after it has settled, the average over the second half is at or near the limit (never above it by more than 10%)
    assert!(later <= 10.0 * 1.10, "{later}");
    assert!(later >= 10.0 * 0.6, "and the machine is not held far below the limit: {later}");
    // a limit above what the machine draws costs nothing
    let mut g = Governor::new(limits(ThermalState::Critical, Some(30.0), None), Params::default());
    let (t, _) = reply(&mut g, 500, ms(15), ThermalState::Nominal, 24.0);
    assert_eq!(t, ms(15) * 500);
}

#[test]
fn fr96_a_speed_cap_adds_the_delay_that_keeps_a_replys_average_at_or_below_it() {
    for cap in [5.0, 20.0, 40.0] {
        let mut g = Governor::new(limits(ThermalState::Critical, None, Some(cap)), Params::default());
        let (t, _) = reply(&mut g, 200, ms(10), ThermalState::Nominal, 20.0);
        let achieved = 200.0 / t.as_secs_f64();
        assert!(achieved <= cap * 1.001, "cap {cap}: {achieved}");
        assert!(achieved >= cap * 0.97, "cap {cap}: held to the cap, not far below it: {achieved}");
    }
    // a cap above the speed the machine can reach costs nothing
    let mut g = Governor::new(limits(ThermalState::Critical, None, Some(500.0)), Params::default());
    assert_eq!(reply(&mut g, 100, ms(10), ThermalState::Nominal, 20.0).0, ms(10) * 100);
}

#[test]
fn fr97_fr99_the_binding_limit_is_the_one_that_held_the_most_delay_and_the_speed_lost_is_what_it_cost() {
    // the cap alone
    let mut g = Governor::new(limits(ThermalState::Critical, None, Some(20.0)), Params::default());
    let (t, _) = reply(&mut g, 200, ms(10), ThermalState::Nominal, 20.0);
    let b = g.binding(200, t);
    assert_eq!(b.limit, Some(Limit::SpeedCap));
    assert!((b.delay.as_secs_f64() - (t.as_secs_f64() - 2.0)).abs() < 1e-6, "{b:?}");
    // speed with no delay is 199 / (t - delay) = 99.5 tokens/s; achieved 199 / t
    let expected = 199.0 / 1.99 - 199.0 / (t.as_secs_f64() - 0.01);
    assert!(b.speed_lost > 0.0 && (b.speed_lost - expected).abs() < 1.0, "{b:?} {expected}");
    // the thermal limit alone
    let mut g = Governor::new(limits(ThermalState::Fair, None, None), Params::default());
    let (t, _) = reply(&mut g, 400, ms(10), ThermalState::Serious, 20.0);
    assert_eq!(g.binding(400, t).limit, Some(Limit::Thermal));
    // the power limit alone
    let mut g = Governor::new(limits(ThermalState::Critical, Some(5.0), None), Params::default());
    let (t, _) = reply(&mut g, 600, ms(10), ThermalState::Nominal, 20.0);
    assert_eq!(g.binding(600, t).limit, Some(Limit::Power));
    // two at once: the one that holds more is named; a cap far under what the power limit allows wins
    let mut g = Governor::new(limits(ThermalState::Critical, Some(15.0), Some(5.0)), Params::default());
    let (t, _) = reply(&mut g, 100, ms(10), ThermalState::Nominal, 20.0);
    assert_eq!(g.binding(100, t).limit, Some(Limit::SpeedCap));
    // no delay, no speed lost
    let g = Governor::new(limits(ThermalState::Critical, None, None), Params::default());
    assert_eq!(g.binding(100, ms(1000)).speed_lost, 0.0);
}

#[test]
fn fr94_the_presets_have_the_values_of_spec_9_and_an_unknown_name_lists_them() {
    assert_eq!(PRESET_NAMES, ["balanced", "cool", "battery", "max"]);
    assert_eq!(Comfort::default(), Comfort::preset("balanced").unwrap());
    let l = |n: &str| Comfort::preset(n).unwrap().limits;
    assert_eq!(l("balanced"), limits(ThermalState::Serious, None, None));
    assert_eq!(l("max"), limits(ThermalState::Critical, None, None));
    assert_eq!(l("cool"), limits(ThermalState::Fair, Some(BALANCED_WATTS / 2.0), None));
    assert_eq!(l("battery"), limits(ThermalState::Fair, Some(BALANCED_WATTS / 3.0), None));
    let e = Comfort::preset("turbo").unwrap_err();
    for name in PRESET_NAMES {
        assert!(e.contains(name), "{e}");
    }
    assert!(e.contains("turbo"), "{e}");
    assert_eq!(Comfort::thermal_from_name("fair"), Ok(ThermalState::Fair));
    assert!(Comfort::thermal_from_name("hot").unwrap_err().contains("serious"));
}

#[test]
fn fr98_a_wait_ends_at_its_time_and_a_cancel_ends_it_within_a_slice() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;
    let t = Instant::now();
    emberly_oxygen::governor::wait(ms(100), &|| false);
    assert!(t.elapsed() >= ms(100) && t.elapsed() < ms(400), "{:?}", t.elapsed());
    let stop = AtomicBool::new(false);
    let t = Instant::now();
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(ms(50));
            stop.store(true, Ordering::SeqCst);
        });
        emberly_oxygen::governor::wait(Duration::from_secs(10), &|| stop.load(Ordering::SeqCst));
    });
    assert!(t.elapsed() < ms(500), "{:?}", t.elapsed());
}
