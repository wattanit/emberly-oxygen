use std::path::Path;
use std::time::Instant;

use crate::fault::Fault;
use crate::forward;
use crate::kv_cache::KvCache;
use crate::pool::Pool;
use crate::safetensors::SafeTensors;
use crate::weights::{QWeights, Weights};
use crate::{Config, Error};

/// A loaded model (Spec §3, §5): its configuration and weights, read from the
/// files as published.
pub struct Model {
    config: Config,
    pub(crate) weights: ModelWeights,
    fault: Option<Fault>,
    pool: Pool,
    /// Whether `prefill` uses the blocked product (FR-46); always true unless a test or the benchmark
    /// asks for the 0.4.1 loop with the `bench-kernels` feature (FR-47's drift check).
    blocked: bool,
}

/// How the weight matrices are held in memory (FR-55, Spec §5): as the f32 values the
/// published file widens to, the default, or quantized to int8 at load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightFormat {
    #[default]
    F32,
    Int8,
}

/// The weights of a loaded model in one format or the other, never both (Spec §3).
pub(crate) enum ModelWeights {
    F32(Weights),
    Int8(QWeights),
}

impl ModelWeights {
    /// The f32 weights, for the paths that exist only for them. Panics for int8 weights
    /// (an internal invariant: the caller has already matched on the format).
    #[cfg(test)]
    pub(crate) fn f32(&self) -> &Weights {
        match self {
            ModelWeights::F32(w) => w,
            ModelWeights::Int8(_) => panic!("the model holds int8 weights"),
        }
    }
}

/// The thread count the release's sweep chose (FR-44, Spec §12): the count with
/// the highest decode speed at 512 tokens, ties within 2% to the faster prompt
/// at 644 tokens, which was 8 for release 0.4.1 and 12 for 0.4.2 on the benchmark
/// machine (plan 0.4.1 §5, plan 0.4.2 §5): the faster blocked prompt moved it.
pub const DEFAULT_THREADS: usize = 12;

/// The thread count `Model::load` uses: the sweep's choice, or the cores the
/// machine offers when there are fewer (1 when that is unknown).
fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(DEFAULT_THREADS)
}

/// One sequence being processed: the key-value cache lives here (Spec §2).
pub struct Session<'a> {
    model: &'a Model,
    pub(crate) cache: KvCache,
    capture: Option<Capture>,
}

/// Which logits a batched prompt pass returns (Spec §7): the last position's
/// only, which is all generation uses, or every position's, which the harness
/// checks (S-1, S-3). Every row costs a 49152-way unembedding, so only the
/// harness asks for them all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    Last,
    All,
}

/// The residual stream of the last processed token, for the harness (Spec §7).
/// `layers` holds the raw output of every decoder layer; `final_norm` is the
/// output after the final RMSNorm.
#[derive(Debug, Default, Clone)]
pub struct Capture {
    pub embedding: Vec<f32>,
    pub layers: Vec<Vec<f32>>,
    pub final_norm: Vec<f32>,
}

impl Model {
    /// Loads `config.json` and `model.safetensors` from a model directory.
    /// Unsupported configurations and files that do not match them are
    /// rejected by name (FR-12).
    pub fn load(model_dir: &Path) -> Result<Model, Error> {
        Model::load_with_threads(model_dir, default_threads())
    }

    /// As [`Model::load`], with `threads` threads in all for the matrix
    /// products (FR-44, Spec §2): the calling thread counts as one, so
    /// `threads - 1` persistent workers are created, and 1 reproduces the
    /// single-threaded engine. 0 is rejected naming `threads`.
    pub fn load_with_threads(model_dir: &Path, threads: usize) -> Result<Model, Error> {
        Model::load_with_format(model_dir, threads, WeightFormat::F32)
    }

    /// As [`Model::load_with_threads`], holding the weight matrices in `format` (FR-55). With
    /// `Int8` each matrix is quantized as it is read (Spec §5) and the load time includes it.
    pub fn load_with_format(model_dir: &Path, threads: usize, format: WeightFormat) -> Result<Model, Error> {
        let pool = Pool::new(threads)?;
        let start = Instant::now();
        let config = Config::load(model_dir)?;
        let file = SafeTensors::open(&model_dir.join("model.safetensors"))?;
        let weights = match format {
            WeightFormat::F32 => ModelWeights::F32(Weights::bind(&file, &config)?),
            WeightFormat::Int8 => ModelWeights::Int8(QWeights::bind_quantized(&file, &config)?),
        };
        let c = &config;
        tracing::info!(
            dir = %model_dir.display(),
            layers = c.layers,
            hidden_size = c.hidden_size,
            heads = c.heads,
            kv_heads = c.kv_heads,
            head_dim = c.head_dim,
            intermediate_size = c.intermediate_size,
            vocab_size = c.vocab_size,
            context_length = c.context_length,
            threads = pool.threads(),
            weights = ?format,
            load_ms = %format_args!("{:.3}", start.elapsed().as_secs_f64() * 1000.0),
            "model loaded"
        );
        Ok(Model { config, weights, fault: None, pool, blocked: true })
    }

    /// The number of threads the products use, the caller included (FR-44).
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The format the weight matrices are held in (FR-55).
    pub fn weight_format(&self) -> WeightFormat {
        match self.weights {
            ModelWeights::F32(_) => WeightFormat::F32,
            ModelWeights::Int8(_) => WeightFormat::Int8,
        }
    }

    /// The bytes the weights occupy in memory: four per f32 value, and for int8 matrices one per
    /// value and four per scale; the norms are f32 in both (FR-59).
    pub fn weight_bytes(&self) -> usize {
        fn layer<M>(l: &crate::weights::LayerWeights<M>, matrix: impl Fn(&M) -> usize) -> usize {
            [&l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj, &l.gate_proj, &l.up_proj, &l.down_proj]
                .into_iter()
                .map(&matrix)
                .sum::<usize>()
                + 4 * (l.attn_norm.data().len() + l.mlp_norm.data().len())
        }
        match &self.weights {
            ModelWeights::F32(w) => {
                let f32_matrix = |t: &crate::Tensor| 4 * t.data().len();
                f32_matrix(&w.embed_tokens) + 4 * w.final_norm.data().len() + w.layers.iter().map(|l| layer(l, f32_matrix)).sum::<usize>()
            }
            ModelWeights::Int8(w) => {
                let q_matrix = |t: &crate::QTensor| t.bytes();
                q_matrix(&w.embed_tokens) + 4 * w.final_norm.data().len() + w.layers.iter().map(|l| layer(l, q_matrix)).sum::<usize>()
            }
        }
    }

    /// A model built from parts already in memory, for tests that need a tiny one.
    #[cfg(test)]
    pub(crate) fn from_parts(config: Config, weights: Weights) -> Model {
        Model { config, weights: ModelWeights::F32(weights), fault: None, pool: Pool::new(1).expect("one thread"), blocked: true }
    }

    /// Makes the forward pass deliberately wrong in one known way, so a test can
    /// check that the harness notices (Spec §17). Only exists with the
    /// `negative-controls` feature, which a normal build never enables.
    #[cfg(feature = "negative-controls")]
    pub fn inject_fault(&mut self, fault: Fault) {
        if fault == Fault::SkippedRows {
            self.pool.skip_last_range();
        }
        if fault == Fault::UnfinishedTile {
            self.pool.leave_tiles_unfinished();
        }
        self.fault = Some(fault);
    }

    /// Makes `prefill` use the 0.4.1 matrix-matrix product (16 partial sums) instead of the blocked
    /// one, so the drift check of FR-47 can compare the two on the whole prompt set (Spec §11).
    /// Only exists with the `bench-kernels` feature, which a normal build never enables.
    #[cfg(feature = "bench-kernels")]
    pub fn use_unblocked_prefill(&mut self) {
        self.blocked = false;
    }

    /// The f32 weights the forward pass runs on. The int8 forward pass is built in the next phase
    /// of release 0.5.0 (plan 0.5.0, Phase 34): until then an int8 model loads and measures but
    /// does not run.
    fn f32_weights(&self) -> Result<&Weights, Error> {
        match &self.weights {
            ModelWeights::F32(w) => Ok(w),
            ModelWeights::Int8(_) => Err(Error::Unsupported {
                component: "weight format".into(),
                value: "int8: the forward pass does not run it yet".into(),
            }),
        }
    }

    /// Starts an empty sequence. Capture is off unless asked for.
    pub fn session(&self, capture: bool) -> Session<'_> {
        let c = &self.config;
        Session {
            model: self,
            cache: KvCache::new(c.layers, c.kv_heads, c.head_dim, c.context_length),
            capture: capture.then(Capture::default),
        }
    }
}

impl Session<'_> {
    /// Feeds the next token and returns the logits for that position (Spec §7).
    /// A token outside the vocabulary or a full context is rejected and leaves
    /// the session as it was.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        let weights = self.model.f32_weights()?;
        forward::step(
            &self.model.config,
            weights,
            &self.model.pool,
            &mut self.cache,
            token,
            self.capture.as_mut(),
            self.model.fault,
        )
    }

    /// Processes a whole prompt in one batched pass and returns its logits: the
    /// last position's (`vocab_size` values) or every position's, row after row
    /// (`tokens.len() × vocab_size`). The session must be empty: every caller
    /// starts a sequence with its prompt (Spec §2). An empty prompt, a token
    /// outside the vocabulary or a prompt longer than the context is rejected
    /// and leaves the session as it was (FR-18, FR-40).
    pub fn prefill(&mut self, tokens: &[u32], logits: Logits) -> Result<Vec<f32>, Error> {
        let weights = self.model.f32_weights()?;
        forward::prefill(
            &self.model.config,
            weights,
            &self.model.pool,
            &mut self.cache,
            tokens,
            logits,
            self.capture.as_mut(),
            self.model.fault,
            self.model.blocked,
        )
    }

    /// Capture of the last step; `None` when capture is off.
    pub fn capture(&self) -> Option<&Capture> {
        self.capture.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use tracing::Level;

    use super::*;
    use crate::test_log::collect;

    // FR-23, Spec §14: loading logs one info event with the configuration summary and the
    // load time, and nothing at the default level.
    #[test]
    fn load_logs_the_configuration_and_load_time_at_info() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/smollm2-135m");
        let (model, events) = collect(Some(Level::INFO), || Model::load(&dir).unwrap());
        assert_eq!(events.len(), 1, "{events:?}");
        let event = &events[0];
        assert_eq!((event.level, event.message()), (Level::INFO, "model loaded"));
        let c = model.config();
        for (field, value) in [
            ("layers", c.layers),
            ("hidden_size", c.hidden_size),
            ("heads", c.heads),
            ("kv_heads", c.kv_heads),
            ("head_dim", c.head_dim),
            ("intermediate_size", c.intermediate_size),
            ("vocab_size", c.vocab_size),
            ("context_length", c.context_length),
        ] {
            assert_eq!(event.get(field), Some(value.to_string().as_str()), "{field}");
        }
        assert_eq!(event.get("threads"), Some(model.threads().to_string().as_str()), "FR-44: the count is in the summary");
        assert!(event.get("load_ms").unwrap().parse::<f64>().unwrap() > 0.0);
        assert!(event.get("dir").unwrap().contains("smollm2-135m"));

        assert!(collect(Some(Level::WARN), || Model::load(&dir).unwrap()).1.is_empty());
    }

    // FR-44, Spec §2: 0 threads is rejected naming `threads`, before any file is read.
    #[test]
    fn zero_threads_is_rejected_naming_threads() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/smollm2-135m");
        let error = Model::load_with_threads(&dir, 0).err().expect("0 must be rejected");
        assert!(error.to_string().contains("threads"), "{error}");
        let error = Model::load_with_threads(Path::new("/no/such/dir"), 0).err().unwrap();
        assert!(error.to_string().contains("threads"), "rejected before the files are read: {error}");
    }

    // FR-44: the count is stored; `load` uses the sweep's default, capped at the cores the machine offers.
    #[test]
    fn the_thread_count_is_kept() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/smollm2-135m");
        for threads in [1, 3] {
            assert_eq!(Model::load_with_threads(&dir, threads).unwrap().threads(), threads);
        }
        let cores = std::thread::available_parallelism().unwrap().get();
        assert_eq!(Model::load(&dir).unwrap().threads(), cores.min(DEFAULT_THREADS));
    }

    // FR-43, S-6: the real model's logits are bit-identical at every thread count, through
    // `step` and through `prefill`.
    #[test]
    fn the_real_models_logits_do_not_depend_on_the_thread_count() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/smollm2-135m");
        let tokens = [504u32, 3575, 282, 4649, 314, 1056, 30];
        let run = |threads: usize| {
            let model = Model::load_with_threads(&dir, threads).unwrap();
            let mut stepped = model.session(false);
            let by_step: Vec<Vec<f32>> = tokens.iter().map(|&t| stepped.step(t).unwrap()).collect();
            let by_prefill = model.session(false).prefill(&tokens, Logits::All).unwrap();
            (by_step, by_prefill)
        };
        let want = run(1);
        for threads in [2, 3, 7] {
            assert!(run(threads) == want, "threads {threads} changed a logit");
        }
    }

    // FR-55, FR-59, Spec §5: an int8 model holds about a quarter of the f32 weights' bytes
    // (one byte a value and four bytes a block of 32, the norms in f32), reports its format, and the
    // default format is f32.
    #[test]
    fn an_int8_model_holds_about_a_quarter_of_the_f32_bytes() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/smollm2-135m");
        assert_eq!(WeightFormat::default(), WeightFormat::F32);
        let f32_model = Model::load_with_threads(&dir, 1).unwrap();
        let int8_model = Model::load_with_format(&dir, 1, WeightFormat::Int8).unwrap();
        assert_eq!(f32_model.weight_format(), WeightFormat::F32);
        assert_eq!(int8_model.weight_format(), WeightFormat::Int8);
        let (f, q) = (f32_model.weight_bytes(), int8_model.weight_bytes());
        // 134,515,008 parameters: 4 bytes each in f32, 1 + 4/32 in int8 for the matrices.
        assert!(f > 530_000_000 && f < 545_000_000, "f32 weights: {f} bytes");
        let ratio = q as f64 / f as f64;
        assert!((0.28..0.285).contains(&ratio), "int8 weights are {q} bytes, {ratio:.4} of the f32's");
    }

    // Spec §5: the int8 load is reported in the log with its format, and loading changes nothing else.
    #[test]
    fn the_load_event_names_the_weight_format() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/smollm2-135m");
        let (_, events) = collect(Some(Level::INFO), || Model::load_with_format(&dir, 1, WeightFormat::Int8).unwrap());
        assert_eq!(events.len(), 1, "{events:?}");
        assert_eq!(events[0].get("weights"), Some("Int8"));
        let (_, events) = collect(Some(Level::INFO), || Model::load(&dir).unwrap());
        assert_eq!(events[0].get("weights"), Some("F32"));
    }
}
