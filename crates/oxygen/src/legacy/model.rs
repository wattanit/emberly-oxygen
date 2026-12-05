use std::path::Path;
use std::time::Instant;

use crate::legacy::fault::Fault;
use crate::legacy::forward;
use crate::legacy::kv_cache::KvCache;
use crate::legacy::pool::Pool;
use crate::safetensors::SafeTensors;
use crate::legacy::weights::{QWeights, Weights};
use crate::{Config, Error};

/// A loaded model (Spec §3, §5): its configuration and weights, read from the
/// files as published.
pub struct Model {
    pub(crate) config: Config,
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

impl WeightFormat {
    /// The name `--weights` takes and the run statistics print.
    pub fn name(self) -> &'static str {
        match self {
            WeightFormat::F32 => "f32",
            WeightFormat::Int8 => "int8",
        }
    }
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

    /// [`Model::load`]'s thread count with the weights held in `format` (FR-55).
    pub fn load_with_default_threads(model_dir: &Path, format: WeightFormat) -> Result<Model, Error> {
        Model::load_with_format(model_dir, default_threads(), format)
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
    /// value and four per scale; the norms and the biases are f32 in both (FR-59, FR-61).
    pub fn weight_bytes(&self) -> usize {
        fn layer<M>(l: &crate::legacy::weights::LayerWeights<M>, matrix: impl Fn(&M) -> usize) -> usize {
            [&l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj, &l.gate_proj, &l.up_proj, &l.down_proj]
                .into_iter()
                .map(&matrix)
                .sum::<usize>()
                + 4 * (l.attn_norm.data().len() + l.mlp_norm.data().len())
                + l.qkv_bias.as_ref().map_or(0, |b| 4 * (b.q.data().len() + b.k.data().len() + b.v.data().len()))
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

    /// A model from weights in either format and a thread count, for tests that need an int8
    /// model or a pool of several threads without a file (Spec §17).
    #[cfg(test)]
    pub(crate) fn from_model_weights(config: Config, weights: ModelWeights, threads: usize) -> Model {
        Model { config, weights, fault: None, pool: Pool::new(threads).expect("threads"), blocked: true }
    }

    /// A model built from parts already in memory, for tests that need a tiny one.
    #[cfg(test)]
    pub(crate) fn from_parts(config: Config, weights: Weights) -> Model {
        Model { config, weights: ModelWeights::F32(weights), fault: None, pool: Pool::new(1).expect("one thread"), blocked: true }
    }

    /// Whether the injected fault is `NoRollback` (speculation only).
    pub(crate) fn skips_rollback(&self) -> bool {
        self.fault.is_some_and(|f| f.skips_rollback())
    }

    /// Whether the injected fault is `AcceptAll` (sampled speculation only).
    pub(crate) fn accepts_all(&self) -> bool {
        self.fault.is_some_and(|f| f.accepts_all())
    }

    /// Whether the injected fault is `ResidualFromTarget` (sampled speculation only).
    pub(crate) fn residual_from_target(&self) -> bool {
        self.fault.is_some_and(|f| f.residual_from_target())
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
        if fault == Fault::WrongScale {
            if let ModelWeights::Int8(w) = &mut self.weights {
                let middle = w.layers.len() / 2;
                w.layers[middle].down_proj.double_scales();
            }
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
        let (config, pool, fault) = (&self.model.config, &self.model.pool, self.model.fault);
        match &self.model.weights {
            ModelWeights::F32(w) => forward::step(config, w, pool, &mut self.cache, token, self.capture.as_mut(), fault),
            ModelWeights::Int8(w) => forward::step(config, w, pool, &mut self.cache, token, self.capture.as_mut(), fault),
        }
    }

    /// Processes a whole prompt in one batched pass and returns its logits: the
    /// last position's (`vocab_size` values) or every position's, row after row
    /// (`tokens.len() × vocab_size`). The session must be empty: every caller
    /// starts a sequence with its prompt (Spec §2). An empty prompt, a token
    /// outside the vocabulary or a prompt longer than the context is rejected
    /// and leaves the session as it was (FR-18, FR-40).
    pub fn prefill(&mut self, tokens: &[u32], logits: Logits) -> Result<Vec<f32>, Error> {
        let (config, pool, fault, blocked) =
            (&self.model.config, &self.model.pool, self.model.fault, self.model.blocked);
        let capture = self.capture.as_mut();
        match &self.model.weights {
            ModelWeights::F32(w) => forward::prefill(config, w, pool, &mut self.cache, tokens, logits, capture, fault, blocked),
            ModelWeights::Int8(w) => forward::prefill(config, w, pool, &mut self.cache, tokens, logits, capture, fault, blocked),
        }
    }

    /// Scores `tokens` at the positions after the ones already in the session, in one pass that
    /// reads each weight once, and returns every row's logits, `tokens.len() × vocab_size` values
    /// (FR-72, Spec §7). Row `t` equals, bit for bit, what [`Session::step`] would return for that
    /// token after the same earlier tokens, and the keys and values it leaves in the cache are
    /// the same too. An empty `tokens`, a token outside the vocabulary or more positions than the
    /// context holds is rejected and leaves the session as it was.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        let (config, pool, fault) = (&self.model.config, &self.model.pool, self.model.fault);
        match &self.model.weights {
            ModelWeights::F32(w) => forward::verify(config, w, pool, &mut self.cache, tokens, fault),
            ModelWeights::Int8(w) => forward::verify(config, w, pool, &mut self.cache, tokens, fault),
        }
    }

    /// A read-only view of the cache, for the tests of speculation.
    #[doc(hidden)]
    pub fn cache_view(&self) -> crate::legacy::speculate::CacheView<'_> {
        crate::legacy::speculate::CacheView::new(self)
    }

    /// How many positions the session's cache holds.
    pub(crate) fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// Drops the cache's positions from `len` on: the rollback of a rejected proposal (FR-74).
    pub(crate) fn truncate(&mut self, len: usize) {
        self.cache.truncate(len);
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

    // FR-57, S-6: in the int8 mode the real model's logits are bit-identical at every thread count,
    // through `step` and through `prefill`, and the two paths agree exactly with each other, because a
    // quantized element is one fixed order whatever the number of inputs (Spec §4).
    #[test]
    fn the_int8_logits_do_not_depend_on_the_thread_count() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/smollm2-135m");
        let tokens = [504u32, 3575, 282, 4649, 314, 1056, 30];
        let run = |threads: usize| {
            let model = Model::load_with_format(&dir, threads, WeightFormat::Int8).unwrap();
            let mut stepped = model.session(false);
            let by_step: Vec<Vec<f32>> = tokens.iter().map(|&t| stepped.step(t).unwrap()).collect();
            let by_prefill = model.session(false).prefill(&tokens, Logits::All).unwrap();
            (by_step, by_prefill)
        };
        let want = run(1);
        let flat: Vec<f32> = want.0.iter().flatten().copied().collect();
        assert!(flat == want.1, "int8 step and prefill differ");
        for threads in [2, 3, 7, 16] {
            assert!(run(threads) == want, "threads {threads} changed an int8 logit");
        }
    }

    // FR-55: the int8 model runs end to end and stays near the f32 model. A smoke bound, not S-12's
    // judgement (that is the deviation group's): 12 is the largest error measured on any prompt with
    // blocks of 32 or whole rows (plan 0.5.0 §7).
    #[test]
    fn the_int8_model_runs_and_stays_near_the_f32_model() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/smollm2-135m");
        let tokens = [504u32, 3575, 282, 4649, 314, 1056, 30];
        let want = Model::load_with_threads(&dir, 2).unwrap().session(false).prefill(&tokens, Logits::All).unwrap();
        let got = Model::load_with_format(&dir, 2, WeightFormat::Int8).unwrap().session(false).prefill(&tokens, Logits::All).unwrap();
        assert_eq!(got.len(), want.len());
        assert!(got.iter().all(|v| v.is_finite()));
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst > 0.0 && worst < 12.0, "largest logit difference {worst}");
    }
}
