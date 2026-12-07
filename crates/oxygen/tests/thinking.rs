//! Thinking mode through a session (plan tasks 15.2, 15.4; FR-96, FR-33, FR-34, FR-35, S-22, Spec §6): a scripted
//! token sequence stands in for the model, so the reasoning and the reply are known; and on the tiny model a
//! thinking conversation replies the same with reuse as from an empty cache, although the next turn's rendering
//! drops the earlier reasoning (which sends the cache back past the margin: a pass from 0).

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use emberly_oxygen::chat::{Session, SessionOptions, Stops};
use emberly_oxygen::engine::{Engine, EngineError, EngineOptions, Finish, Request, StopReason};
use emberly_oxygen::meter::ThermalState;
use emberly_oxygen::{Sampling, SpmTokenizer};

mod hardware;
use hardware::{gpu, hardware};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40")
}

fn finish(prompt: usize, generated: usize) -> Finish {
    Finish {
        reason: StopReason::Stop,
        prompt_tokens: prompt,
        reused_tokens: 0,
        load_time: None,
        generated_tokens: generated,
        time_to_first_token: Duration::ZERO,
        decode_time: Duration::ZERO,
        generator: None,
        energy: Err("scripted".into()),
        thermal_start: ThermalState::Nominal,
        thermal_end: ThermalState::Nominal,
        memory_bytes: None,
        idle_prefill: Duration::ZERO,
        idle_prefill_tokens: 0,
        governor: emberly_oxygen::governor::Report { preset: "balanced".into(), limits: emberly_oxygen::governor::Comfort::default().limits, binding: Default::default() },
    }
}

fn session(thinking: bool) -> Session {
    Session::new(
        None,
        SessionOptions {
            context: 400,
            max_new_tokens: 100,
            sampling: Sampling::default(),
            thinking,
        },
    )
    .unwrap()
}

/// A model that answers with `script` (as text, then encoded) and records the prompts it was given.
fn scripted<'a>(
    tokenizer: &'a SpmTokenizer,
    script: &'a str,
    prompts: Rc<RefCell<Vec<Vec<u32>>>>,
) -> impl FnMut(Request, &mut dyn FnMut(u32) -> bool) -> Result<Finish, EngineError> + 'a {
    move |request, on_token| {
        prompts.borrow_mut().push(request.prompt.clone());
        let ids = tokenizer.encode(script).unwrap();
        for &t in &ids {
            if !on_token(t) {
                break;
            }
        }
        Ok(finish(request.prompt.len(), ids.len()))
    }
}

#[test]
fn fr96_a_thinking_turn_sends_the_reasoning_to_its_callback_and_the_history_carries_it_as_the_template_does()
 {
    let tokenizer = SpmTokenizer::load(&dir()).unwrap();
    let stops = Stops::load(&dir(), &tokenizer).unwrap();
    let mut s = session(true);
    let (mut text, mut thought, prompts) = (
        String::new(),
        String::new(),
        Rc::new(RefCell::new(Vec::new())),
    );
    let mut run = scripted(
        &tokenizer,
        "<|channel>thought\nAdd the two numbers.\n<channel|>The sum is 4.",
        prompts.clone(),
    );
    let t = s
        .turn_on(
            &mut run,
            &tokenizer,
            &stops,
            "2+2?",
            &mut |p| text.push_str(p),
            &mut |p| thought.push_str(p),
        )
        .unwrap();
    assert_eq!(text, "The sum is 4.");
    assert_eq!(thought, "Add the two numbers.\n");
    assert_eq!(t.text, "The sum is 4.");
    assert_eq!(t.reasoning.as_deref(), Some("Add the two numbers."));
    let m = &s.history().messages()[1];
    assert_eq!(
        (m.content.as_str(), m.reasoning.as_deref()),
        ("The sum is 4.", Some("Add the two numbers."))
    );
    // the thinking prompt has the thinking marker and no empty thought channel at its end
    let first = tokenizer.decode(&prompts.borrow()[0]).unwrap();
    assert!(
        first.contains("<|think|>") && first.ends_with("<|turn>model\n"),
        "{first}"
    );
    // the next turn drops the earlier reasoning, as the template does
    let mut run = scripted(
        &tokenizer,
        "<|channel>thought\n<channel|>Six.",
        prompts.clone(),
    );
    s.turn_on(
        &mut run,
        &tokenizer,
        &stops,
        "and 3+3?",
        &mut |_| {},
        &mut |_| {},
    )
    .unwrap();
    let second = tokenizer.decode(&prompts.borrow()[1]).unwrap();
    assert!(
        !second.contains("Add the two numbers") && second.contains("The sum is 4."),
        "{second}"
    );
}

#[test]
fn fr96_a_turn_cut_inside_its_thinking_is_recorded_closed_and_a_reply_with_no_thinking_is_all_reply()
 {
    let tokenizer = SpmTokenizer::load(&dir()).unwrap();
    let stops = Stops::load(&dir(), &tokenizer).unwrap();
    let mut s = session(true);
    let (mut text, mut thought, prompts) = (
        String::new(),
        String::new(),
        Rc::new(RefCell::new(Vec::new())),
    );
    let mut run = scripted(
        &tokenizer,
        "<|channel>thought\nI keep thinking and",
        prompts.clone(),
    );
    let t = s
        .turn_on(
            &mut run,
            &tokenizer,
            &stops,
            "hello",
            &mut |p| text.push_str(p),
            &mut |p| thought.push_str(p),
        )
        .unwrap();
    assert_eq!(
        (text.as_str(), thought.as_str(), t.text.as_str()),
        ("", "I keep thinking and", "")
    );
    assert_eq!(s.history().messages().len(), 2, "the turn is recorded");
    assert!(s.history().prompt().is_ok());
    let mut run = scripted(&tokenizer, "Just an answer.", prompts.clone());
    let (mut text, mut thought) = (String::new(), String::new());
    let t = s
        .turn_on(
            &mut run,
            &tokenizer,
            &stops,
            "again",
            &mut |p| text.push_str(p),
            &mut |p| thought.push_str(p),
        )
        .unwrap();
    assert_eq!(
        (text.as_str(), thought.as_str(), t.reasoning.as_deref()),
        ("Just an answer.", "", Some(""))
    );
}

fn engine_with(margin: usize) -> Option<Engine> {
    gpu()?;
    Some(
        Engine::start(
            &dir(),
            EngineOptions {
                context: 400,
                margin,
                kv_budget: None,
                idle_unload: None,
                reuse: true,
                comfort: None,
            },
        )
        .unwrap(),
    )
}

#[test]
fn s22_a_thinking_conversation_replies_the_same_with_reuse_as_from_an_empty_cache() {
    let _hw = hardware();
    for margin in [8, 64] {
        let Some(e) = engine_with(margin) else { return };
        let tokenizer = SpmTokenizer::load(&dir()).unwrap();
        let stops = Stops::load(&dir(), &tokenizer).unwrap();
        let conversation = |flush: bool| -> Vec<(String, usize)> {
            let mut s = Session::new(
                None,
                SessionOptions {
                    context: 400,
                    max_new_tokens: 12,
                    sampling: Sampling::default(),
                    thinking: true,
                },
            )
            .unwrap();
            ["hello world", "tell me more", "and then"]
                .iter()
                .map(|user| {
                    if flush {
                        for _ in 0..2 {
                            let req = Request {
                                prompt: vec![400, 401, 402],
                                max_new_tokens: 1,
                                sampling: Sampling::default(),
                                generator: None,
                                stops: vec![],
                                cancel: Arc::new(AtomicBool::new(false)),
                            };
                            e.run(req, &mut |_| true).unwrap();
                        }
                    }
                    let t = s.turn(&e, &tokenizer, &stops, user, &mut |_| {}).unwrap();
                    (t.text, t.stats.reused_tokens)
                })
                .collect()
        };
        let reused = conversation(false);
        let cold = conversation(true);
        assert_eq!(
            reused.iter().map(|x| &x.0).collect::<Vec<_>>(),
            cold.iter().map(|x| &x.0).collect::<Vec<_>>()
        );
        // the next turn's rendering drops what the model wrote before its answer: some turns roll back past the margin
        // of 8 and are passes from 0, the others reuse their common prefix; both reply as from an empty cache
        println!(
            "margin {margin}: reused tokens per turn with thinking: {:?}",
            reused.iter().map(|x| x.1).collect::<Vec<_>>()
        );
    }
}
