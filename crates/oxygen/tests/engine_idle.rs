//! Idle unloading and requests that are gone before they start (plan tasks 17.5, 17.6; FR-98, FR-99, FR-103, A-2):
//! after the idle period the engine drops the weights and the cache and the next request loads them again, correct,
//! and reporting the load time; the period restarts after each request, so nothing is unloaded in the middle of
//! work; a request already cancelled when its turn comes is not computed and leaves the cache as it was.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use emberly_oxygen::engine::{Engine, EngineOptions, Finish, Request, StopReason};
use emberly_oxygen::Sampling;

mod hardware;
use hardware::{gpu, hardware};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40")
}

fn engine(idle: Option<Duration>) -> Option<Engine> {
    gpu()?;
    Some(Engine::start(&dir(), EngineOptions { context: 160, margin: 8, kv_budget: None, idle_unload: idle, reuse: true, comfort: None }).unwrap())
}

fn request(prompt: &[u32], max_new: usize, cancel: Arc<AtomicBool>) -> Request {
    Request { prompt: prompt.to_vec(), max_new_tokens: max_new, sampling: Sampling::default(), generator: None, stops: vec![], cancel }
}

fn ask(e: &Engine, prompt: &[u32], max_new: usize) -> (Vec<u32>, Finish) {
    let mut tokens = Vec::new();
    let f = e.run(request(prompt, max_new, Default::default()), &mut |t| {
        tokens.push(t);
        true
    });
    (tokens, f.unwrap())
}

fn wait_until(what: &str, limit: Duration, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < limit, "gave up waiting for {what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

const PROMPT: [u32; 6] = [1, 40, 41, 42, 43, 44];

#[test]
fn fr98_after_the_idle_period_the_engine_unloads_and_the_next_request_loads_again_and_answers_as_before() {
    let _hw = hardware();
    let Some(e) = engine(Some(Duration::from_millis(400))) else { return };
    assert!(e.is_loaded());
    let (first, f1) = ask(&e, &PROMPT, 8);
    assert!(f1.load_time.is_none(), "the first request found the model loaded");
    wait_until("the unload", Duration::from_secs(10), || !e.is_loaded());
    let (again, f2) = ask(&e, &PROMPT, 8);
    assert_eq!(again, first, "the same reply after a reload");
    assert!(f2.load_time.is_some_and(|t| t > Duration::ZERO), "the load time is reported");
    assert_eq!(f2.reused_tokens, 0, "the cache went with the unload");
    assert!(e.is_loaded());
    assert!(f2.run_stats().report().contains("unloaded while idle and was loaded again in"), "{}", f2.run_stats().report());
    // loaded again: the cache works as before
    let (_, f3) = ask(&e, &PROMPT, 8);
    assert!(f3.load_time.is_none() && f3.reused_tokens > 0);
}

#[test]
fn fr98_the_period_restarts_after_each_request_so_work_in_progress_is_never_unloaded() {
    let _hw = hardware();
    let Some(e) = engine(Some(Duration::from_millis(600))) else { return };
    // requests 300 ms apart for 2.1 s: the model is loaded throughout, though more than the period has passed
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(2100) {
        let (_, f) = ask(&e, &PROMPT, 4);
        assert!(f.load_time.is_none(), "unloaded between requests that were closer than the period");
        assert!(e.is_loaded());
        std::thread::sleep(Duration::from_millis(300));
    }
}

#[test]
fn fr98_with_no_period_the_engine_stays_loaded_however_long_it_is_idle() {
    let _hw = hardware();
    let Some(e) = engine(None) else { return };
    std::thread::sleep(Duration::from_millis(800));
    assert!(e.is_loaded());
}

#[test]
fn fr103_a_request_cancelled_before_its_turn_is_not_computed_and_the_cache_stays_valid() {
    let _hw = hardware();
    let Some(e) = engine(None) else { return };
    let (first, _) = ask(&e, &PROMPT, 8);
    let before = e.computed_requests();
    let cancel = Arc::new(AtomicBool::new(true));
    let f = e.run(request(&[1, 200, 201, 202], 8, cancel.clone()), &mut |_| panic!("no token for a cancelled request")).unwrap();
    assert_eq!((f.reason, f.generated_tokens), (StopReason::Cancelled, 0));
    assert_eq!(e.computed_requests(), before, "nothing was computed");
    assert!(cancel.load(Ordering::SeqCst));
    let (again, f) = ask(&e, &PROMPT, 8);
    assert_eq!(again, first);
    assert!(f.reused_tokens > 0, "the cache of the request before the cancelled one is still there");
}

fn cpu_seconds() -> f64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: getrusage writes a rusage into the struct we own.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let t = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 * 1e-6;
    t(u.ru_utime) + t(u.ru_stime)
}

#[test]
fn fr98_an_idle_engine_with_the_timer_and_one_that_has_unloaded_use_almost_no_cpu() {
    let _hw = hardware();
    let Some(e) = engine(Some(Duration::from_secs(600))) else { return };
    ask(&e, &PROMPT, 4);
    let before = cpu_seconds();
    std::thread::sleep(Duration::from_secs(2));
    let used = cpu_seconds() - before;
    println!("with the timer: {used:.4} s of CPU over 2 idle seconds");
    assert!(used < 0.05, "waiting for the timer must block, not poll: {used} s");
    drop(e);
    let Some(e) = engine(Some(Duration::from_millis(300))) else { return };
    wait_until("the unload", Duration::from_secs(10), || !e.is_loaded());
    let before = cpu_seconds();
    std::thread::sleep(Duration::from_secs(2));
    let used = cpu_seconds() - before;
    println!("unloaded: {used:.4} s of CPU over 2 idle seconds");
    assert!(used < 0.05, "an unloaded engine waits for a request with no timer: {used} s");
}
