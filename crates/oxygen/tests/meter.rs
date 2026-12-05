//! The meter (FR-99, Spec §10): the folding of channels into components, the interval arithmetic and the
//! unavailable paths on fake sources, and what the system really reports on this machine. The probes marked
//! `#[ignore]` are the spike of plan task 1.3 whose output is recorded in the plan, §5.

use std::time::Duration;

mod hardware;
use hardware::hardware;

use emberly_oxygen::meter::{
    classify, memory_footprint, thermal_state, ChannelEnergy, Component, EnergySource, IoReportSource, Meter, Smc,
    Unavailable,
};

fn ch(name: &str, joules: f64) -> ChannelEnergy {
    ChannelEnergy { group: "Energy Model".into(), subgroup: String::new(), unit: "mJ".into(), name: name.into(), joules }
}

struct Fake {
    result: Result<Vec<ChannelEnergy>, Unavailable>,
    start_fails: bool,
}

impl EnergySource for Fake {
    fn start(&mut self) -> Result<(), Unavailable> {
        if self.start_fails { Err(Unavailable::new_for_tests("no start")) } else { Ok(()) }
    }
    fn stop(&mut self) -> Result<Vec<ChannelEnergy>, Unavailable> {
        self.result.clone()
    }
}

#[test]
fn fr99_channels_are_classified_by_component_and_overlaps_are_ignored() {
    assert_eq!(classify("CPU Energy"), Some(Component::Cpu));
    assert_eq!(classify("GPU Energy"), Some(Component::Gpu));
    assert_eq!(classify("GPU"), Some(Component::Gpu));
    assert_eq!(classify("ANE"), Some(Component::Ane));
    assert_eq!(classify("DRAM"), Some(Component::Dram));
    // inside another channel's figure, or not one of the four: counted once or not at all
    for n in ["GPU SRAM", "PACC0_CPU", "EACC_CPU0_SRAM", "DISP", "AMCC", "PCIe Port 0 Energy"] {
        assert_eq!(classify(n), None, "{n}");
    }
}

#[test]
fn fr99_package_energy_is_the_sum_of_the_components_and_needs_cpu_and_gpu() {
    let e = Meter::fold(&[ch("CPU Energy", 6.0), ch("GPU Energy", 3.0), ch("ANE", 0.5), ch("DRAM", 0.5), ch("DISP", 99.0)], 2.0);
    assert_eq!(e.package_joules(), Some(10.0));
    assert_eq!(e.package_watts(), Some(5.0));
    assert_eq!(e.gpu_watts(), Some(1.5));
    // without a CPU reading nothing passes for the package
    let e = Meter::fold(&[ch("GPU Energy", 3.0), ch("ANE", 0.5)], 2.0);
    assert_eq!(e.package_joules(), None);
    assert_eq!(e.package_watts(), None);
    assert_eq!(e.gpu_watts(), Some(1.5));
}

#[test]
fn fr99_a_gpu_described_by_two_channels_is_counted_once() {
    let e = Meter::fold(&[ch("GPU", 2.0), ch("GPU Energy", 3.0)], 1.0);
    assert_eq!(e.gpu, Some(3.0));
}

#[test]
fn fr99_a_counter_that_does_not_move_is_unavailable_not_zero() {
    // 1 s with a CPU and DRAM figure of exactly zero: the counter is frozen (plan §5, Phase 1)
    let e = Meter::fold(&[ch("CPU Energy", 0.0), ch("DRAM", 0.0), ch("GPU Energy", 0.4), ch("ANE", 0.0)], 1.0);
    assert_eq!((e.cpu, e.dram), (None, None));
    assert_eq!(e.ane, Some(0.0), "an idle ANE really reads zero");
    assert_eq!(e.package_watts(), None);
    // an interval too short to show movement keeps its zero
    let e = Meter::fold(&[ch("CPU Energy", 0.0)], 0.01);
    assert_eq!(e.cpu, Some(0.0));
}

#[test]
fn fr99_a_gpu_energy_of_exactly_zero_over_an_interval_is_a_missed_reading_not_zero_watts() {
    // Found when the gate failed (plan §5): about one interval in ten the IOReport GPU Energy channel reads exactly
    // 0 J although the GPU idles at about 1 W and draws about 50 W under load. A real idle never reads 0.
    let e = Meter::fold(&[ch("GPU Energy", 0.0)], 1.0);
    assert_eq!(e.gpu, None);
    assert_eq!(e.gpu_watts(), None);
    // a short interval keeps its zero (too short to show movement), and a real reading is kept
    assert_eq!(Meter::fold(&[ch("GPU Energy", 0.0)], 0.01).gpu, Some(0.0));
    assert_eq!(Meter::fold(&[ch("GPU Energy", 1.1)], 1.0).gpu, Some(1.1));
}

#[test]
fn fr99_the_interval_runs_through_a_fake_source() {
    let _hw = hardware();
    let mut m = Meter::with_source(Box::new(Fake { result: Ok(vec![ch("CPU Energy", 1.0), ch("GPU Energy", 1.0)]), start_fails: false }));
    m.start();
    std::thread::sleep(Duration::from_millis(300));
    let e = m.stop().unwrap();
    assert!(e.seconds >= 0.3 && e.seconds < 3.0, "{}", e.seconds);
    assert_eq!(e.package_joules(), Some(2.0));
    assert!(e.package_watts().unwrap() > 2.0);
    assert_eq!(e.system_watts, None, "a fake source has no SMC");
}

#[test]
fn fr99_a_failing_source_reports_unavailable_and_the_caller_continues() {
    let mut m = Meter::with_source(Box::new(Fake { result: Err(Unavailable::new_for_tests("gone")), start_fails: false }));
    m.start();
    let err = m.stop().unwrap_err();
    assert!(err.to_string().contains("unavailable") && err.to_string().contains("gone"), "{err}");
    let mut m = Meter::with_source(Box::new(Fake { result: Ok(vec![]), start_fails: true }));
    m.start();
    assert!(m.stop().is_err());
    // the meter is reusable after a failure
    m.start();
    assert!(m.stop().is_err());
}

#[test]
fn fr99_thermal_state_and_memory_come_from_the_system() {
    let _hw = hardware();
    let _ = thermal_state().to_string();
    let footprint = memory_footprint().expect("proc_pid_rusage");
    assert!(footprint > 1_000_000, "{footprint}");
    let before = footprint;
    let held = vec![1u8; 200 << 20];
    std::hint::black_box(&held);
    assert!(memory_footprint().unwrap() > before + (100 << 20), "the footprint follows what the process holds");
}

#[test]
fn fr99_the_smc_gives_system_power_without_rights() {
    let _hw = hardware();
    let smc = Smc::open().expect("AppleSMC opens as the ordinary user");
    let w = smc.system_power_watts().expect("PSTR");
    assert!(w > 1.0 && w < 500.0, "{w} W");
    let mut m = Meter::system();
    m.start();
    m.sample_system_power();
    let e = m.stop();
    // IOReport may or may not give a package here; the SMC reading is there either way
    if let Ok(e) = e {
        assert!(e.system_watts.unwrap() > 1.0);
    }
}

fn burn_cpu(ms: u64) {
    let end = std::time::Instant::now() + Duration::from_millis(ms);
    let mut x = 1.0f64;
    while std::time::Instant::now() < end {
        for _ in 0..10_000 {
            x = (x * 1.000001).sin().abs() + 1.0;
        }
    }
    std::hint::black_box(x);
}

#[test]
#[ignore = "spike (plan task 1.3): the Energy Model channels over an idle second and a CPU burn"]
fn spike_ioreport_energy_model_channels() {
    let mut s = IoReportSource::new().expect("IOReport subscription as the ordinary user");
    for (label, burn) in [("idle 2 s", false), ("8-thread cpu burn 2 s", true)] {
        s.start().unwrap();
        if burn {
            let t: Vec<_> = (0..8).map(|_| std::thread::spawn(|| burn_cpu(2000))).collect();
            t.into_iter().for_each(|t| t.join().unwrap());
        } else {
            std::thread::sleep(Duration::from_millis(2000));
        }
        let ch = s.stop().unwrap();
        let nonzero = ch.iter().filter(|c| c.joules != 0.0).count();
        println!("--- {label}: {} channels, {nonzero} non-zero", ch.len());
        for c in ch.iter().filter(|c| c.joules != 0.0 || ["CPU Energy", "DRAM", "ANE", "GPU"].contains(&c.name.as_str())) {
            println!("{:<12} {:<10} {:>2} {:>10.4} J  {:?}", c.name, c.subgroup, c.unit, c.joules, classify(&c.name));
        }
    }
}

#[test]
#[ignore = "spike (plan task 1.3): how often the SMC's system power changes, and how soon after a load starts"]
fn spike_smc_cadence() {
    let smc = Smc::open().expect("AppleSMC");
    let t0 = std::time::Instant::now();
    let mut handles = vec![];
    let mut last = f32::NAN;
    while t0.elapsed() < Duration::from_millis(6000) {
        if t0.elapsed() > Duration::from_millis(1500) && handles.is_empty() {
            handles = (0..8).map(|_| std::thread::spawn(|| burn_cpu(2500))).collect();
        }
        let v = smc.system_power_watts().unwrap();
        if v != last {
            println!("PSTR {:>5} ms {v:.2} W   (load starts at 1500 ms, ends at 4000 ms)", t0.elapsed().as_millis());
            last = v;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}
