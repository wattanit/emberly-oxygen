//! The power cross-check's reader (plan task 13.4; FR-99, Spec §10): `powermetrics` output and the engine's own
//! `stats:` lines for the same minutes, set side by side. The input here is `scripts/testdata/`, written in the
//! format the tool documents; the real file is made by the owner with `sudo scripts/powermetrics-check.sh`.

use std::path::PathBuf;

use emberly_oxygen::meter::powercheck::{compare, parse_engine_stats, parse_powermetrics, render};

fn data(name: &str) -> String {
    std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scripts/testdata").join(name)).unwrap()
}

#[test]
fn powermetrics_output_gives_one_sample_per_interval_with_its_end_time_and_the_processor_sections_gpu_power() {
    let s = parse_powermetrics(&data("powermetrics-sample.txt")).unwrap();
    assert_eq!(s.len(), 3);
    assert_eq!(s.iter().map(|x| x.end_epoch).collect::<Vec<_>>(), vec![1796468401, 1796468402, 1796468403], "18:00:01 +0700 is 11:00:01 UTC");
    assert_eq!((s[0].cpu_mw, s[0].gpu_mw, s[0].ane_mw, s[0].combined_mw), (Some(1200.0), Some(10500.0), Some(0.0), Some(11700.0)));
    assert_eq!(s[1].gpu_mw, Some(11500.0));
}

#[test]
fn the_engines_stats_lines_give_its_windows_and_the_watts_it_could_read() {
    let r = parse_engine_stats(&data("power-engine-stats-sample.txt")).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!((r[0].start, r[0].end), (1796468400, 1796468404));
    assert_eq!((r[0].package_watts, r[0].gpu_watts, r[0].system_watts), (None, Some(10.5), Some(24.0)));
    let both = parse_engine_stats("window: 10 20\nstats: package power 13.20 W, energy 0.050 J per generated token; GPU power 10.50 W, GPU energy 0.040 J per generated token; system power 24.00 W\nwindow: 30 40\nstats: package power unavailable, energy per token unavailable (no IOReport)\n").unwrap();
    assert_eq!(both.len(), 2);
    assert_eq!((both[0].package_watts, both[0].gpu_watts, both[0].system_watts), (Some(13.2), Some(10.5), Some(24.0)));
    assert_eq!((both[1].package_watts, both[1].gpu_watts, both[1].system_watts), (None, None, None));
}

#[test]
fn a_run_is_compared_with_the_samples_that_end_inside_its_window() {
    let samples = parse_powermetrics(&data("powermetrics-sample.txt")).unwrap();
    let runs = parse_engine_stats(&data("power-engine-stats-sample.txt")).unwrap();
    let c = compare(&samples, &runs);
    assert_eq!(c.len(), 1);
    assert_eq!(c[0].samples, 3);
    assert!((c[0].powermetrics_gpu_watts.unwrap() - 10.5).abs() < 1e-9, "{:?}", c[0]);
    assert!((c[0].powermetrics_package_watts.unwrap() - 11.7).abs() < 1e-9);
    assert!((c[0].powermetrics_cpu_watts.unwrap() - 1.2).abs() < 1e-9);
    // a window that holds none of the samples says so instead of inventing a figure
    let mut elsewhere = runs.clone();
    elsewhere[0].start = 5000;
    elsewhere[0].end = 5004;
    let c = compare(&samples, &elsewhere);
    assert_eq!(c[0].samples, 0);
    assert_eq!(c[0].powermetrics_gpu_watts, None);
}

#[test]
fn the_rendering_shows_both_sides_the_ratio_and_that_no_bar_is_set_and_says_what_is_unavailable() {
    let samples = parse_powermetrics(&data("powermetrics-sample.txt")).unwrap();
    let runs = parse_engine_stats(&data("power-engine-stats-sample.txt")).unwrap();
    let text = render(&compare(&samples, &runs));
    assert!(text.contains("GPU") && text.contains("10.50 W"), "{text}");
    assert!(text.contains("1.00"), "the ratio of the engine's GPU power to powermetrics': {text}");
    assert!(text.contains("package") && text.contains("unavailable"), "the engine could not read package power: {text}");
    assert!(text.contains("no bar") || text.contains("No bar"), "{text}");
    let none = render(&compare(&samples, &{
        let mut r = runs.clone();
        r[0].start = 5000;
        r[0].end = 5004;
        r
    }));
    assert!(none.contains("no powermetrics samples"), "{none}");
}

#[test]
fn input_that_is_not_what_it_should_be_is_refused() {
    assert!(parse_powermetrics("hello").is_err());
    assert!(parse_engine_stats("stats: 1 prompt tokens, 2 generated tokens\n").is_err(), "no window line: the runs cannot be placed in time");
    assert!(parse_engine_stats("").is_err());
}
