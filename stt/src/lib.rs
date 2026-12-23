//! luna-stt — what was said: turns the command cut by luna-vad (16 kHz mono int16) into text with Cohere
//! Transcribe 2, on the CPU, through the ONNX Runtime the rest of Luna already uses.
//!
//! - [`Stt`]: encoder, greedy decoder with cache, how sure the model was, and the list of names;
//! - [`Mel`](mel::Mel): the features the model expects;
//! - [`Pieces`]: the text of a long speech, from its pieces;
//! - [`names`]: where a name of the list could be in a text;
//! - [`wav`]: a minimal mono int16 WAV reader.
//!
//! The model never says "nothing was said": noise can come out as an ordinary sentence. [`Transcript::confidence`]
//! is what tells those apart, and [`Transcript::doubtful`] compares it with the limit measured in stt_bench.

pub mod mel;
pub mod names;

pub use luna_common::wav;

use std::ops::Range;
use std::path::Path;

use ort::environment::Environment;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorRef};
use tokenizers::Tokenizer;

/// The sample rate everything runs at.
pub const RATE: usize = 16_000;

/// The encoder sees up to 35 s. Only longer audio is cut, at the quietest 100 ms of the last 5 s, as the model's own
/// pipeline does: for a short rest with no speech the model makes up a sentence. luna-vad's pieces (30 s at most, or
/// 35 s with the TV on) are never cut here.
const PIECE: usize = 35 * RATE;
const CUT_SEARCH: usize = 5 * RATE;
const QUIET: usize = RATE / 10;
/// No word fits in less than this, but the model would write one.
const SHORTEST: usize = RATE / 5;
/// What the model hears when it opens. Not zeros, which would not reach it.
static WARM_UP: [i16; 2 * RATE] = [1; 2 * RATE];
/// Far above any real speech; only a loop gets there.
const TOKENS_PER_S: usize = 12;
/// What a loop repeats has up to `PERIOD` tokens. Fewer than `LOOP` tokens repeated are not a loop.
const PERIOD: usize = 16;
const LOOP: usize = 8;

#[derive(Debug, Clone)]
pub struct Options {
    /// Threads of ONNX Runtime while it transcribes; none work between commands.
    pub threads: usize,
    /// ISO 639-1 code. Fixed on purpose: with short audio the model may guess another one.
    pub language: String,
    /// Names to look for when the text has something like them (see [`names::read_list`]).
    pub names: Vec<String>,
    /// How much less likely than the original (in nats, whole sentence) the text with the name may be.
    pub name_margin: f32,
}

impl Default for Options {
    fn default() -> Self {
        Options { threads: 4, language: "pt".into(), names: Vec::new(), name_margin: NAME_MARGIN }
    }
}

/// See stt_bench/README.md for how both were chosen.
pub const NAME_MARGIN: f32 = 6.0;
pub const MIN_CONFIDENCE: f32 = 0.7;

#[derive(Debug, Clone, Default)]
pub struct Transcript {
    pub text: String,
    /// Geometric mean of the probability of each token, end of text included: 0 to 1.
    pub confidence: f32,
    /// What the list of names changed.
    pub renamed: Vec<Renamed>,
    /// The text stopped at the limit of tokens, which only a model in a loop reaches: what was said after it is
    /// missing, and names were not looked for. Of an exact repetition in the end, one copy is left.
    pub unfinished: bool,
}

#[derive(Debug, Clone)]
pub struct Renamed {
    /// As the model wrote it.
    pub from: String,
    pub to: String,
    /// Log-probability of the text with the name minus that of the original; 0 when only the case changed.
    pub gain: f32,
}

impl Transcript {
    /// Probably not a command: noise, speech too unclear to act on, or a text with no end.
    pub fn doubtful(&self) -> bool {
        self.text.is_empty() || self.unfinished || self.confidence < MIN_CONFIDENCE
    }
}

/// The pieces of one command, for its last line.
#[derive(Debug, Default)]
pub struct Pieces {
    texts: Vec<String>,
    sure: bool,
    /// How many were lost to an error or cut in a loop: some of what was said is missing.
    pub failed: usize,
}

impl Pieces {
    pub fn add(&mut self, piece: &Transcript) {
        self.sure |= !piece.doubtful();
        self.failed += usize::from(piece.unfinished);
        self.texts.extend((!piece.text.is_empty()).then(|| piece.text.clone()));
    }

    pub fn text(&self) -> String {
        self.texts.join(" ")
    }

    /// Only when no piece was clear: noise in the last one says nothing about the others.
    pub fn doubtful(&self) -> bool {
        !self.sure
    }
}

struct Cache {
    /// Key and value of each layer's self-attention, one more position per token.
    own: Vec<DynValue>,
    len: usize,
}

struct Decoded {
    ids: Vec<i64>,
    /// Log-probability of each id, then of the end of the text if it got there.
    logps: Vec<f32>,
    unfinished: bool,
}

pub struct Stt {
    pub options: Options,
    mel: mel::Mel,
    encoder: Session,
    decoder: Decoder,
    tokenizer: Tokenizer,
    prompt: Vec<i64>,
    end: i64,
}

fn text_of<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> String + '_ {
    move |e| format!("{what}: {e}")
}

impl Stt {
    /// Opens a folder with the parakeet-rs export of Cohere Transcribe 2 or 2 Nano (int8).
    pub fn open(env: &Environment, folder: &Path, options: Options) -> Result<Self, String> {
        let file = folder.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let token = |t: &str| tokenizer.token_to_id(t).map(i64::from).ok_or_else(|| format!("{}: no token {t}", file.display()));
        // clean: hesitations are left out when the model hears them as such
        let mut prompt = Vec::new();
        for t in ["\u{2581}", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|clean|>"] {
            prompt.push(token(t)?);
        }
        prompt.push(token(&format!("<|{}|>", options.language))?);
        let end = token("<|endoftext|>")?;
        let mut stt = Stt {
            encoder: open_session(env, &folder.join("encoder_model_quantized.onnx"), options.threads)?,
            decoder: Decoder::open(env, &folder.join("decoder_model_merged_quantized.onnx"), options.threads)?,
            mel: mel::Mel::new(),
            tokenizer,
            prompt,
            end,
            options,
        };
        // the first run allocates and is several times slower: not on the first command
        stt.transcribe(&WARM_UP)?;
        Ok(stt)
    }

    /// 16 kHz mono samples of one command, of any length.
    pub fn transcribe(&mut self, audio: &[i16]) -> Result<Transcript, String> {
        let mut whole = Transcript::default();
        let (mut texts, mut logp, mut count) = (Vec::new(), 0.0, 0);
        for range in pieces(audio) {
            if !audible(&audio[range.clone()]) {
                continue;
            }
            let mel = self.mel.compute(&audio[range]);
            let hidden = self.encode(&mel)?;
            let decoded = self.decode(&hidden, mel.len() / mel::N_MELS * mel::HOP)?;
            whole.unfinished |= decoded.unfinished;
            logp += decoded.logps.iter().sum::<f32>();
            count += decoded.logps.len();
            let text = self.rename(&hidden, decoded, &mut whole.renamed)?;
            if !text.is_empty() {
                texts.push(text);
            }
        }
        whole.text = texts.join(" ");
        whole.confidence = if count == 0 { 0.0 } else { (logp / count as f32).exp() };
        Ok(whole)
    }

    fn encode(&mut self, mel: &[f32]) -> Result<DynValue, String> {
        let error = text_of("encoder");
        let input = TensorRef::from_array_view(([1, mel.len() / mel::N_MELS, mel::N_MELS], mel)).map_err(&error)?;
        let mut outputs = self.encoder.run(ort::inputs!["input_features" => input]).map_err(text_of("encoder"))?;
        outputs.remove("last_hidden_state").ok_or_else(|| "encoder: no last_hidden_state".into())
    }

    fn decode(&mut self, hidden: &DynValue, samples: usize) -> Result<Decoded, String> {
        let limit = 16 + samples * TOKENS_PER_S / RATE;
        let (scores, mut cache) = self.decoder.start(hidden, &self.prompt)?;
        greedy(scores, self.end, limit, |id| self.decoder.next(&[id], &mut cache))
    }

    fn text(&self, ids: &[i64]) -> Result<String, String> {
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        Ok(self.tokenizer.decode(&ids, true).map_err(text_of("tokenizer"))?.trim().to_string())
    }

    /// Writes the names of the list where the text has something like them and the audio agrees: the model
    /// scores the sentence with the name, and it only stays if it is not much less likely than the original.
    fn rename(&mut self, hidden: &DynValue, decoded: Decoded, renamed: &mut Vec<Renamed>) -> Result<String, String> {
        let text = self.text(&decoded.ids)?;
        if decoded.unfinished {
            // there is no whole sentence to compare, and a loop has a candidate at every turn: it could take minutes
            return Ok(text);
        }
        let with = |c: &names::Candidate, text: &str| format!("{}{}{}", &text[..c.range.start], c.name, &text[c.range.end..]);
        let original: f32 = decoded.logps.iter().sum();
        let least = original - self.options.name_margin;
        let mut fits = Vec::new();
        for c in names::candidates(&text, &self.options.names) {
            let logp = if c.same {
                Some(original)
            } else {
                let ids = self.ids(&with(&c, &text))?;
                self.score(hidden, &decoded, &ids, least)?
            };
            if let Some(logp) = logp {
                fits.push((logp - original, c));
            }
        }
        // where two names want the same words, the likelier one gets them
        fits.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut chosen: Vec<(f32, names::Candidate)> = Vec::new();
        for (gain, c) in fits {
            if chosen.iter().all(|(_, o)| c.range.end <= o.range.start || o.range.end <= c.range.start) {
                chosen.push((gain, c));
            }
        }
        chosen.sort_by_key(|(_, c)| c.range.start);
        renamed.extend(chosen.iter().map(|(gain, c)| Renamed { from: text[c.range.clone()].into(), to: c.name.clone(), gain: *gain }));
        // from the end, so the ranges before it stay valid
        Ok(chosen.iter().rev().fold(text, |text, (_, c)| with(c, &text)))
    }

    fn ids(&self, text: &str) -> Result<Vec<i64>, String> {
        let encoded = self.tokenizer.encode(text, false).map_err(text_of("tokenizer"))?;
        Ok(encoded.get_ids().iter().map(|&i| i64::from(i)).collect())
    }

    /// Log-probability of another text for the same audio, or None as soon as it falls below `least`. What it
    /// shares with the start of the decoded text is not computed again.
    fn score(&mut self, hidden: &DynValue, decoded: &Decoded, new: &[i64], least: f32) -> Result<Option<f32>, String> {
        let shared = decoded.ids.iter().zip(new).take_while(|(a, b)| a == b).count();
        let start: Vec<i64> = self.prompt.iter().chain(&new[..shared]).copied().collect();
        let mut logp: f32 = decoded.logps[..shared].iter().sum();
        let (mut scores, mut cache) = self.decoder.start(hidden, &start)?;
        for &id in &new[shared..] {
            logp += scores.logp(id);
            if logp < least {
                return Ok(None);
            }
            scores = self.decoder.next(&[id], &mut cache)?;
        }
        logp += scores.logp(self.end);
        Ok((logp >= least).then_some(logp))
    }
}

/// Logits of the next token.
struct Scores(Vec<f32>);

impl Scores {
    fn best(&self) -> (i64, f32) {
        let id = (0..self.0.len()).max_by(|&a, &b| self.0[a].total_cmp(&self.0[b])).unwrap_or(0) as i64;
        (id, self.logp(id))
    }

    fn logp(&self, id: i64) -> f32 {
        let top = self.0.iter().copied().fold(f32::MIN, f32::max);
        let sum: f64 = self.0.iter().map(|x| f64::from(x - top).exp()).sum();
        self.0[id as usize] - top - sum.ln() as f32
    }
}

struct Decoder {
    session: Session,
    /// Input names: "past_key_values.N.{decoder,encoder}.{key,value}", as (own, cross).
    own: Vec<String>,
    cross: Vec<String>,
    own_heads: usize,
    cross_heads: usize,
    head_size: usize,
    hidden_size: usize,
    /// Cross-attention of the current audio, computed by the first step.
    audio: Vec<DynValue>,
}

impl Decoder {
    fn open(env: &Environment, model: &Path, threads: usize) -> Result<Self, String> {
        let session = open_session(env, model, threads)?;
        let bad = |what: &str| format!("{}: {what}", model.display());
        let names = |part: &str| -> Vec<String> {
            let of = |n: &str| n.starts_with("past_key_values.") && n.contains(part);
            session.inputs().iter().map(|i| i.name().to_string()).filter(|n| of(n)).collect()
        };
        let size = |name: &str, axis: usize| -> Result<usize, String> {
            let input = session.inputs().iter().find(|i| i.name() == name).ok_or_else(|| bad(&format!("no input {name}")))?;
            let shape = input.dtype().tensor_shape().ok_or_else(|| bad(&format!("{name} is not a tensor")))?;
            shape.get(axis).and_then(|&n| usize::try_from(n).ok()).ok_or_else(|| bad(&format!("{name}: unexpected shape")))
        };
        let (own, cross) = (names(".decoder."), names(".encoder."));
        if own.is_empty() || own.len() != cross.len() {
            return Err(bad("not a merged Cohere Transcribe 2 decoder"));
        }
        Ok(Decoder {
            own_heads: size(&own[0], 1)?,
            cross_heads: size(&cross[0], 1)?,
            head_size: size(&own[0], 3)?,
            hidden_size: size("encoder_hidden_states", 2)?,
            own,
            cross,
            session,
            audio: Vec::new(),
        })
    }

    /// A new text for this audio: the prompt, and whatever is already known of the text.
    fn start(&mut self, hidden: &DynValue, ids: &[i64]) -> Result<(Scores, Cache), String> {
        let empty = |heads: usize| Tensor::<f32>::from_array(([1, heads, 0, self.head_size], Vec::new())).map(|t| t.into_dyn());
        let error = text_of("decoder cache");
        let own = (0..self.own.len()).map(|_| empty(self.own_heads)).collect::<Result<_, _>>().map_err(&error)?;
        self.audio = (0..self.cross.len()).map(|_| empty(self.cross_heads)).collect::<Result<_, _>>().map_err(&error)?;
        let mut cache = Cache { own, len: 0 };
        let scores = self.step(ids, &mut cache, Some(hidden))?;
        Ok((scores, cache))
    }

    fn next(&mut self, ids: &[i64], cache: &mut Cache) -> Result<Scores, String> {
        self.step(ids, cache, None)
    }

    fn step(&mut self, ids: &[i64], cache: &mut Cache, hidden: Option<&DynValue>) -> Result<Scores, String> {
        let error = text_of("decoder");
        let positions: Vec<i64> = (cache.len..cache.len + ids.len()).map(|i| i as i64).collect();
        // after the first step the graph only needs its cache: it appends what it gets here
        let nothing = Tensor::<f32>::from_array(([1, 0, self.hidden_size], Vec::new())).map_err(&error)?.into_dyn();
        let mut inputs: Vec<(&str, SessionInputValue)> = vec![
            ("input_ids", TensorRef::from_array_view(([1, ids.len()], ids)).map_err(&error)?.into()),
            ("position_ids", TensorRef::from_array_view(([1, ids.len()], &positions[..])).map_err(&error)?.into()),
            ("encoder_hidden_states", hidden.unwrap_or(&nothing).into()),
        ];
        inputs.extend(self.own.iter().map(String::as_str).zip(cache.own.iter().map(SessionInputValue::from)));
        inputs.extend(self.cross.iter().map(String::as_str).zip(self.audio.iter().map(SessionInputValue::from)));
        let mut outputs = self.session.run(inputs).map_err(text_of("decoder"))?;
        let mut take = |name: &String| {
            let name = name.replace("past_key_values", "present");
            outputs.remove(&name).ok_or_else(|| format!("decoder: no output {name}"))
        };
        cache.own = self.own.iter().map(&mut take).collect::<Result<_, _>>()?;
        cache.len += ids.len();
        if hidden.is_some() {
            self.audio = self.cross.iter().map(&mut take).collect::<Result<_, _>>()?;
        }
        let (shape, logits) = outputs["logits"].try_extract_tensor::<f32>().map_err(text_of("decoder logits"))?;
        let vocabulary = shape.last().map_or(0, |&n| n as usize);
        Ok(Scores(logits[logits.len() - vocabulary..].to_vec()))
    }
}

fn open_session(env: &Environment, model: &Path, threads: usize) -> Result<Session, String> {
    if !model.exists() {
        return Err(format!("model not found: {}", model.display()));
    }
    let f = |e: ort::Error<ort::session::builder::SessionBuilder>| format!("session options: {e}");
    let mut session = Session::builder(env)
        .map_err(text_of("create session"))?
        .with_intra_threads(threads)
        .map_err(f)?
        .with_inter_threads(1)
        .map_err(f)?
        // threads may wait for work actively during a run, never between commands
        .with_config_entry("session.force_spinning_stop", "1")
        .map_err(f)?;
    session.commit_from_file(model).map_err(|e| format!("open {}: {e}", model.display()))
}

/// The likeliest token each time, until the end of the text. Only a text that reaches the limit is taken for a loop:
/// people also say things twice, and stopping there would lose what they say next.
fn greedy(
    mut scores: Scores,
    end: i64,
    limit: usize,
    mut next: impl FnMut(i64) -> Result<Scores, String>,
) -> Result<Decoded, String> {
    let mut out = Decoded { ids: Vec::new(), logps: Vec::new(), unfinished: false };
    loop {
        let (best, logp) = scores.best();
        if best != end && out.ids.len() == limit {
            out.unfinished = true;
            out.ids.truncate(without_loop(&out.ids));
            out.logps.truncate(out.ids.len());
            return Ok(out);
        }
        out.logps.push(logp);
        if best == end {
            return Ok(out);
        }
        out.ids.push(best);
        scores = next(best)?;
    }
}

/// How many tokens to keep of a text that ends repeating itself: all up to the first copy.
fn without_loop(ids: &[i64]) -> usize {
    let repeated = |period: usize| (period..ids.len()).rev().take_while(|&i| ids[i] == ids[i - period]).count();
    let copies = (1..=PERIOD).filter(|&p| repeated(p) >= p.max(LOOP)).map(repeated).max();
    ids.len() - copies.unwrap_or(0)
}

/// Whether it is worth asking the model, which writes a sentence even for digital silence.
fn audible(audio: &[i16]) -> bool {
    audio.len() >= SHORTEST && audio.iter().any(|&s| s != 0)
}

fn pieces(audio: &[i16]) -> Vec<Range<usize>> {
    let mut cuts = Vec::new();
    let mut start = 0;
    while audio.len() - start > PIECE {
        let end = start + PIECE;
        let energy = |at: usize| audio[at..at + QUIET].iter().map(|&s| i64::from(s).pow(2)).sum::<i64>();
        let quietest = (end - CUT_SEARCH..end - QUIET).step_by(QUIET).min_by_key(|&at| energy(at)).unwrap_or(end - QUIET);
        let cut = quietest + QUIET / 2;
        cuts.push(start..cut);
        start = cut;
    }
    cuts.push(start..audio.len());
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_audio_is_cut_in_the_silence_and_loses_nothing() {
        assert_eq!(pieces(&vec![100; PIECE]), [0..PIECE]);
        assert_eq!(pieces(&vec![100; PIECE + 1]).len(), 2);
        let mut audio = vec![1000i16; 80 * RATE];
        audio[33 * RATE..33 * RATE + QUIET].fill(0);
        let p = pieces(&audio);
        assert_eq!(p[0], 0..33 * RATE + QUIET / 2);
        assert!(p.windows(2).all(|w| w[0].end == w[1].start) && p.last().unwrap().end == audio.len());
        assert!(p.iter().all(|r| r.len() <= PIECE));
        assert_eq!(pieces(&[]), [0..0]);
    }

    #[test]
    fn only_what_may_have_a_word_goes_to_the_model() {
        assert!(!audible(&[]) && !audible(&[1000; SHORTEST - 1]) && !audible(&[0; 5 * RATE]));
        let mut audio = [0; SHORTEST];
        audio[SHORTEST - 1] = 1;
        assert!(audible(&audio));
        assert!(audible(&WARM_UP), "the model would open cold");
    }

    const END: i64 = 99;

    /// The text of a model that writes these tokens and then the last `again` of them for ever, within 60 tokens.
    fn written(tokens: &[i64], again: usize) -> Decoded {
        let sure_of = |id: i64| Scores((0..=END).map(|i| if i == id { 9.0 } else { 0.0 }).collect());
        let mut rest = tokens.iter().chain(tokens[tokens.len() - again..].iter().cycle()).map(|&id| sure_of(id));
        let first = rest.next().unwrap();
        greedy(first, END, 60, |_| Ok(rest.next().unwrap())).unwrap()
    }

    #[test]
    fn what_comes_after_a_repeated_sentence_is_kept() {
        let said: Vec<i64> = [1, 2, 3, 4, 5, 6, 7, 8].repeat(2).into_iter().chain([20, 21, 22]).collect();
        let out = written(&[&said[..], &[END]].concat(), 0);
        assert_eq!(out.ids, said);
        assert_eq!(out.logps.len(), said.len() + 1);
        assert!(!out.unfinished);
    }

    #[test]
    fn a_loop_ends_with_one_copy_and_no_other_probability() {
        for period in [1, 3, 8, PERIOD] {
            let once: Vec<i64> = [50, 51].into_iter().chain(1..=period as i64).collect();
            let out = written(&once, period);
            assert_eq!(out.ids, once);
            assert_eq!(out.logps.len(), once.len());
            assert!(out.unfinished);
        }
    }

    #[test]
    fn a_text_that_stops_at_the_limit_without_repeating_is_kept_but_unfinished() {
        let sixty: Vec<i64> = (0..60).collect();
        let out = written(&[&sixty[..], &[60, END]].concat(), 0);
        assert!(out.ids == sixty && out.logps.len() == 60 && out.unfinished);
        let out = written(&[&sixty[..], &[END]].concat(), 0);
        assert!(out.ids == sixty && out.logps.len() == 61 && !out.unfinished);
        let cut = Transcript { text: "Um, dois".into(), confidence: 0.99, unfinished: true, ..Default::default() };
        assert!(cut.doubtful());
    }

    #[test]
    fn a_long_speech_is_doubtful_only_if_every_piece_is() {
        let piece = |text: &str, confidence| Transcript { text: text.into(), confidence, ..Default::default() };
        let mut pieces = Pieces::default();
        pieces.add(&piece("Hum.", 0.4));
        assert!(pieces.doubtful());
        pieces.add(&piece("Era uma vez", 0.95));
        pieces.add(&piece("", 0.0));
        pieces.add(&piece("Não.", 0.5));
        assert!(!pieces.doubtful());
        assert_eq!(pieces.text(), "Hum. Era uma vez Não.");
        assert_eq!(pieces.failed, 0);
        // a loop hides what was said after it, however sure the model was
        pieces.add(&Transcript { unfinished: true, ..piece("Não, não", 0.98) });
        assert!(!pieces.doubtful() && pieces.failed == 1);
    }

    #[test]
    fn scores_are_log_probabilities() {
        let s = Scores(vec![1.0, 3.0, 2.0]);
        assert_eq!(s.best().0, 1);
        let total: f32 = (0..3).map(|i| s.logp(i).exp()).sum();
        assert!((total - 1.0).abs() < 1e-6);
    }
}
