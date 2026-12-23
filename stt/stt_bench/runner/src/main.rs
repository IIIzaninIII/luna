//! stt_runner — transcribes a list of WAVs with one model, one at a time, and times each one.
//!
//! The first output line describes the load ({"load_ms": ...}); then one line per clip:
//! {"id": ..., "text": ..., "ms": ..., "ms_new": ..., "audio_s": ...}. `ms` goes from samples in memory to
//! text (median of the repetitions); `ms_new` is the first repetition alone.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use parakeet_rs::{CohereASR, ExecutionConfig, Nemotron, ParakeetTDT, TranscriptMode, Transcriber, ort};
use serde_json::{Value, json};

const USAGE: &str = "usage: stt_runner --engine cohere|tdt|nemotron --model DIR --list IN.jsonl --out OUT.jsonl --ort DLL
  --threads N       intra-op threads (default 4)
  --gpu 1           CUDA; stops if the DLL has no CUDA or it does not load
  --repeat N        times each clip N times and keeps the median (default 1)
  --pause S         waits S seconds before each clip, as between real commands (default 0)
  --mode M          cohere: clean (default) or verbatim
  --hotwords FILE   tdt, nemotron: one phrase per line
  --alpha A         strength of the hotwords (default 1.5)
IN.jsonl has {\"id\": ..., \"wav\": ...} lines; WAVs are 16 kHz mono int16.";

type Failure = Box<dyn std::error::Error>;

struct Options {
    engine: String,
    model: PathBuf,
    list: PathBuf,
    out: PathBuf,
    ort: PathBuf,
    threads: usize,
    gpu: bool,
    repeat: usize,
    pause: f64,
    mode: TranscriptMode,
    hotwords: Vec<String>,
    alpha: f32,
}

fn options() -> Result<Options, Failure> {
    let (mut engine, mut model, mut list, mut out, mut dll) = (None, None, None, None, None);
    let (mut threads, mut gpu, mut repeat, mut pause, mut alpha) = (4, false, 1, 0.0, 1.5);
    let (mut mode, mut hotwords) = (TranscriptMode::Clean, Vec::new());
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag.as_str() {
            "--engine" => engine = Some(value),
            "--model" => model = Some(value.into()),
            "--list" => list = Some(value.into()),
            "--out" => out = Some(value.into()),
            "--ort" => dll = Some(value.into()),
            "--threads" => threads = value.parse()?,
            "--gpu" => gpu = value == "1",
            "--repeat" => repeat = value.parse::<usize>()?.max(1),
            "--pause" => pause = value.parse()?,
            "--alpha" => alpha = value.parse()?,
            "--mode" => {
                mode = match value.as_str() {
                    "clean" => TranscriptMode::Clean,
                    "verbatim" => TranscriptMode::Verbatim,
                    other => return Err(format!("unknown mode {other}").into()),
                }
            }
            "--hotwords" => {
                let text = std::fs::read_to_string(&value)?;
                hotwords = text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect();
            }
            _ => return Err(format!("unknown option {flag}\n{USAGE}").into()),
        }
    }
    let missing = || Failure::from(USAGE);
    Ok(Options {
        engine: engine.ok_or_else(missing)?,
        model: model.ok_or_else(missing)?,
        list: list.ok_or_else(missing)?,
        out: out.ok_or_else(missing)?,
        ort: dll.ok_or_else(missing)?,
        threads,
        gpu,
        repeat,
        pause,
        mode,
        hotwords,
        alpha,
    })
}

enum Engine {
    Cohere(CohereASR, TranscriptMode),
    Tdt(ParakeetTDT),
    Nemotron(Nemotron),
}

impl Engine {
    fn load(o: &Options, config: ExecutionConfig) -> Result<Self, Failure> {
        let words: Vec<&str> = o.hotwords.iter().map(String::as_str).collect();
        Ok(match o.engine.as_str() {
            "cohere" if !words.is_empty() => return Err("Cohere Transcribe has no hotwords".into()),
            "cohere" => Engine::Cohere(CohereASR::from_pretrained(&o.model, Some(config))?, o.mode),
            "tdt" => {
                let mut m = ParakeetTDT::from_pretrained(&o.model, Some(config))?;
                m.set_hotwords(&words, o.alpha);
                Engine::Tdt(m)
            }
            "nemotron" => {
                let mut m = Nemotron::from_pretrained(&o.model, Some(config))?;
                m.set_target_lang("pt-BR")?;
                m.set_hotwords(&words, o.alpha);
                Engine::Nemotron(m)
            }
            other => return Err(format!("unknown engine {other}").into()),
        })
    }

    fn transcribe(&mut self, audio: &[f32]) -> Result<String, Failure> {
        Ok(match self {
            Engine::Cohere(m, mode) => m.transcribe(audio, Some("pt"), *mode, None)?.text,
            Engine::Tdt(m) => m.transcribe_samples(audio.to_vec(), 16_000, 1, None)?.text,
            // Whole clip in 560 ms chunks. The zeros let the last words out, as the crate's example does.
            Engine::Nemotron(m) => {
                let mut padded = audio.to_vec();
                padded.resize(audio.len() + m.chunk_samples(), 0.0);
                m.transcribe_audio(&padded)?
            }
        })
    }
}

fn read_wav(path: &Path) -> Result<Vec<f32>, Failure> {
    let mut reader = hound::WavReader::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let spec = reader.spec();
    if (spec.sample_rate, spec.channels, spec.bits_per_sample) != (16_000, 1, 16) {
        return Err(format!("{}: expected 16 kHz mono int16, got {spec:?}", path.display()).into());
    }
    let samples: Result<Vec<i16>, _> = reader.samples().collect();
    Ok(samples?.into_iter().map(|s| f32::from(s) / 32_768.0).collect())
}

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    let mid = times.len() / 2;
    if times.len() % 2 == 1 { times[mid] } else { (times[mid - 1] + times[mid]) / 2.0 }
}

fn run() -> Result<(), Failure> {
    let o = options()?;
    let environment = ort::init_from(&o.ort)?.with_name("stt_runner").with_telemetry(false).build()?;
    let mut config = ExecutionConfig::new().with_intra_threads(o.threads).with_environment(environment);
    if o.gpu {
        // parakeet-rs alone would fall back to the CPU in silence. The search of convolution
        // algorithms runs again for each new length (ms_new shows it); "Default" skips it, but then the
        // depthwise convolutions take a fallback path more than ten times slower.
        let cuda = ort::ep::CUDA::default().with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic);
        config = config.with_custom_configure(move |builder| {
            Ok(builder.with_execution_providers([cuda.clone().build().error_on_failure()])?)
        });
    }

    let start = Instant::now();
    let mut engine = Engine::load(&o, config)?;
    let load_ms = start.elapsed().as_secs_f64() * 1e3;

    // The first inference pays for lazy allocations: it is timed apart, on 2 s of silence.
    let start = Instant::now();
    engine.transcribe(&vec![0.0; 32_000])?;
    let first_ms = start.elapsed().as_secs_f64() * 1e3;

    let mut out = BufWriter::new(File::create(&o.out)?);
    writeln!(out, "{}", json!({"load_ms": load_ms, "first_ms": first_ms, "threads": o.threads, "gpu": o.gpu}))?;
    for line in BufReader::new(File::open(&o.list)?).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let item: Value = serde_json::from_str(&line)?;
        let wav = item["wav"].as_str().ok_or("list line without \"wav\"")?;
        let audio = read_wav(Path::new(wav))?;
        std::thread::sleep(Duration::from_secs_f64(o.pause));
        let mut times = Vec::with_capacity(o.repeat);
        let mut text = String::new();
        for _ in 0..o.repeat {
            let start = Instant::now();
            text = engine.transcribe(&audio)?;
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
        let audio_s = audio.len() as f64 / 16_000.0;
        let new = times[0]; // the first run on this length
        let ms = median(&mut times);
        writeln!(out, "{}", json!({"id": item["id"], "text": text.trim(), "ms": ms, "ms_new": new, "audio_s": audio_s}))?;
    }
    out.flush()?;
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::median;

    #[test]
    fn median_of_odd_and_even() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 2.0, 3.0]), 2.5);
    }
}
