//! The workloads (FR-8, Req §9, Spec §12): a short chat of a few turns whose prompts grow from about 32 to about 512
//! tokens, and one long-prompt turn near the default context. Every engine gets the same messages; the replies the
//! earlier turns carry in the history are fixed text, not what any engine said, so that each turn's prompt is the
//! same for all of them and one engine's answer cannot change another's work. The sustained chat is one conversation of
//! growing prompts that is run over and over for a set time (`run::run_sustained`).

use super::openai::Msg;

/// The reply the history carries for an earlier turn.
pub const CANNED_REPLY: &str = "Understood. I have read that and I am ready for your next message.";

/// What a turn asks, after the passage that makes the prompt as long as the workload wants.
const ASK: &str = "Summarise the passage above in detail, and say what you think will happen next.";

const SENTENCES: [&str; 12] = [
    "The harbour town woke slowly, with fishing boats rocking against the pier while gulls argued over scraps.",
    "A baker opened her shutters and the smell of warm bread drifted down the narrow street toward the water.",
    "Engineers had spent the winter repairing the old lighthouse, replacing the lamp and painting the iron stairs.",
    "By noon the market was crowded with traders selling salted fish, woven baskets, copper pans and dried fruit.",
    "A schoolteacher led her class along the shore, naming shells and explaining how the tides follow the moon.",
    "Clouds gathered in the west, and the older sailors checked their ropes and spoke quietly about the weather.",
    "In the evening the harbour lights came on one by one, and the sound of an accordion carried over the quay.",
    "The mayor announced a plan to widen the road, which pleased the merchants and worried the people who lived there.",
    "Someone had left a map on the ferry, marked in pencil with a route that no timetable had ever listed.",
    "At night the lighthouse beam crossed the bay every ten seconds, steady as a clock nobody needed to wind.",
    "Travellers arriving by train asked for the same two things: a room with a view and a recommendation for supper.",
    "The old fisherman said the best catch of his life had come on a morning when nothing seemed to go right.",
];

/// The first `words` words of a fixed passage, repeated as often as needed.
pub fn passage(words: usize) -> String {
    SENTENCES.iter().cycle().flat_map(|s| s.split_whitespace()).take(words).collect::<Vec<_>>().join(" ")
}

#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    /// The user message of this turn.
    pub user: String,
    /// The prompt length this turn was sized for, in tokens (the whole conversation so far, rendered).
    pub target_tokens: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Workload {
    pub id: String,
    pub turns: Vec<Turn>,
    /// The most tokens of one reply.
    pub max_new_tokens: usize,
}

impl Workload {
    /// The messages of turn `index`: the earlier turns with the fixed replies, then this turn's user message.
    pub fn messages(&self, index: usize) -> Vec<Msg> {
        let mut out = vec![];
        for turn in &self.turns[..index] {
            out.push(Msg { role: "user", text: turn.user.clone() });
            out.push(Msg { role: "assistant", text: CANNED_REPLY.to_owned() });
        }
        out.push(Msg { role: "user", text: self.turns[index].user.clone() });
        out
    }
}

/// Builds a workload whose turn `i` has about `targets[i]` prompt tokens by `count`, which measures a conversation
/// (the engine's own tokenizer and template). Each user message is the shortest passage that reaches the target; a
/// target the conversation so far already exceeds gets the instruction alone, and a target no passage within a
/// generous length reaches is an error.
pub fn build(id: &str, targets: &[usize], max_new_tokens: usize, count: &dyn Fn(&[Msg]) -> usize) -> Result<Workload, String> {
    let mut workload = Workload { id: id.to_owned(), turns: vec![], max_new_tokens };
    for &target in targets {
        let index = workload.turns.len();
        workload.turns.push(Turn { user: ASK.to_owned(), target_tokens: target });
        let sized = |words: usize, w: &mut Workload| {
            w.turns[index].user = if words == 0 { ASK.to_owned() } else { format!("{}\n\n{ASK}", passage(words)) };
            count(&w.messages(index))
        };
        let (mut low, mut high) = (0usize, target * 2 + 64);
        if sized(high, &mut workload) < target {
            return Err(format!("{id}: no passage of {high} words reaches {target} prompt tokens"));
        }
        while low < high {
            let mid = (low + high) / 2;
            if sized(mid, &mut workload) >= target {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        sized(low, &mut workload);
    }
    Ok(workload)
}

/// The short chat's prompt sizes, in tokens.
pub const SHORT_TARGETS: [usize; 3] = [32, 128, 512];
/// Most tokens of a short-chat reply.
pub const SHORT_MAX_NEW: usize = 128;
/// Most tokens of the long turn's reply.
pub const LONG_MAX_NEW: usize = 64;

/// The sustained chat's prompt sizes, in tokens: a conversation that grows to about 2,000 tokens and starts again.
pub const SUSTAINED_TARGETS: [usize; 8] = [64, 160, 320, 512, 768, 1024, 1536, 2048];
/// Most tokens of a sustained-chat reply.
pub const SUSTAINED_MAX_NEW: usize = 256;
