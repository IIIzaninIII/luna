//! luna_engine — 24/7 runtime for the "ei luna" wake word (livekit-wakeword streaming model).
//!
//! Modes:
//!   luna_engine --list
//!   luna_engine --mic [N | name]       live; prints the detections (e.g. --mic A50)
//!   luna_engine --wav file.wav         offline; detections and max score (--json writes the scores)
//!   luna_engine --protocol             raw int16 on stdin, JSON lines on stdout
//!                                      (the protocol of the comparison harness's Python workers)
//! Options: --model X.onnx  --threshold 0.45  --ort onnxruntime.dll  --json out.json  --record a.wav
//!          --no-eco (no lower priority, no EcoQoS, no memory trimming)  --verbose
//!          --mine DIR [--collect 0.3]  (phase C: saves audio and score of every near trigger; see mining.rs)
//!          --micro X_micro_audio.onnx [--suspect 0.1]  (phase F: always-on micro → standard cascade)

mod capture;
mod detector;
mod mining;
mod process;
mod resample;
mod wav;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

use ort::session::Session;

use detector::{Cascade, Detector, FRAME, Gate, Livekit, RATE, Trigger};

/// Model and threshold in use since 2026-12-19 (evening): r2 at 0.45, trained with real recordings
/// and loud TV (see train/ei_luna_r2/RESULTS.md).
/// Before: r1 at 0.4 and 0.45; ei_luna_v2_tts at 0.7; and before that the v1 model at 0.5.
const DEFAULT_MODEL: &str = "models/ei_luna_r2.onnx";
const DEFAULT_THRESHOLD: f32 = 0.45;
/// onnxruntime.dll of the livekit-wakeword venv, relative to the folder that holds this repository.
const ORT_VENV: &str = "livekit-wakeword/.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll";
/// Minimum interval between detections.
const INTERVAL: u64 = 2 * RATE as u64;
/// Thresholds at which --wav mode lists detections in the JSON.
const THRESHOLDS: [f64; 10] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95];

enum Mode {
    List,
    Mic(Option<capture::Selector>),
    Wav(PathBuf),
    Protocol,
}

struct Options {
    mode: Mode,
    model: PathBuf,
    ort: Option<PathBuf>,
    threshold: f32,
    json: Option<PathBuf>,
    record: Option<PathBuf>,
    eco: bool,
    verbose: bool,
    mine: Option<PathBuf>,
    collect: f32,
    micro: Option<PathBuf>,
    suspect: f32,
}

const HELP: &str = "\
usage: luna_engine (--list | --mic [N | part of the name] | --wav FILE.wav | --protocol) [options]
  --model X.onnx    livekit-wakeword streaming model (default: models/ei_luna_r2.onnx, next to the
                    exe or in this repository)
  --threshold T     trigger threshold (default 0.45); minimum interval of 2 s between triggers
  --ort DLL         onnxruntime.dll (default: ORT_DYLIB_PATH, the exe folder, then the livekit-wakeword
                    venv next to this repository)
  --json OUT        (--wav) writes a summary and the per-frame scores
  --record FILE.wav (--mic) records the 16 kHz audio the model hears (to analyze later with --wav)
  --no-eco          does not lower the priority, turn on EcoQoS or trim memory
  --verbose         (--mic) prints the max score every 10 s
  --mine DIR        (--mic, --wav) saves 3 s before + 1 s after every score >= --collect
                    in DIR\\*.wav and DIR\\events.jsonl (phase C, false-alarm mining)
  --collect T       minimum score to save while mining (default 0.3)
  --micro X.onnx    cascade (phase F): the micro model (export_micro_audio.py) is always on and only
                    wakes the standard model when it goes above --suspect (default 0.1)";

fn read_options() -> Result<Options, String> {
    let mut a = std::env::args().skip(1).peekable();
    let mut mode = None;
    let mut o = Options {
        mode: Mode::List,
        model: default_model(),
        ort: None,
        threshold: DEFAULT_THRESHOLD,
        json: None,
        record: None,
        eco: true,
        verbose: false,
        mine: None,
        collect: 0.3,
        micro: None,
        suspect: 0.1,
    };
    let value = |a: &mut std::iter::Peekable<std::iter::Skip<std::env::Args>>, op: &str| {
        a.next().ok_or_else(|| format!("{op} needs a value"))
    };
    let number = |s: String, op: &str| s.parse::<f32>().map_err(|_| format!("{op} must be a number"));
    while let Some(arg) = a.next() {
        match arg.as_str() {
            "--list" => mode = Some(Mode::List),
            "--mic" => {
                let sel = match a.peek() {
                    Some(s) if !s.starts_with("--") => {
                        let s = a.next().unwrap();
                        Some(match s.parse() {
                            Ok(n) => capture::Selector::Index(n),
                            Err(_) => capture::Selector::Name(s),
                        })
                    }
                    _ => None,
                };
                mode = Some(Mode::Mic(sel));
            }
            "--wav" => mode = Some(Mode::Wav(value(&mut a, "--wav")?.into())),
            "--protocol" => mode = Some(Mode::Protocol),
            "--model" => o.model = value(&mut a, "--model")?.into(),
            "--ort" => o.ort = Some(value(&mut a, "--ort")?.into()),
            "--threshold" => o.threshold = number(value(&mut a, "--threshold")?, "--threshold")?,
            "--json" => o.json = Some(value(&mut a, "--json")?.into()),
            "--record" => o.record = Some(value(&mut a, "--record")?.into()),
            "--micro" => o.micro = Some(value(&mut a, "--micro")?.into()),
            "--suspect" => o.suspect = number(value(&mut a, "--suspect")?, "--suspect")?,
            "--mine" => o.mine = Some(value(&mut a, "--mine")?.into()),
            "--collect" => o.collect = number(value(&mut a, "--collect")?, "--collect")?,
            "--no-eco" => o.eco = false,
            "--verbose" => o.verbose = true,
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}\n{HELP}")),
        }
    }
    o.mode = mode.ok_or_else(|| HELP.to_string())?;
    Ok(o)
}

/// Folder of the executable.
fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf))
}

/// Repository root when running from engine/target/<profile>/luna_engine.exe.
fn repo_dir() -> Option<PathBuf> {
    exe_dir().and_then(|d| d.ancestors().nth(3).map(Path::to_path_buf))
}

/// models/ei_luna_r2.onnx next to the exe if it is there, otherwise in the repository.
fn default_model() -> PathBuf {
    let candidates = [exe_dir(), repo_dir()];
    for dir in candidates.iter().flatten() {
        let p = dir.join(DEFAULT_MODEL);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(DEFAULT_MODEL)
}

fn ort_path(o: &Options) -> PathBuf {
    if let Some(p) = &o.ort {
        return p.clone();
    }
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") {
        return p.into();
    }
    if let Some(p) = exe_dir().map(|d| d.join("onnxruntime.dll")) {
        if p.exists() {
            return p;
        }
    }
    match repo_dir().and_then(|r| r.parent().map(|b| b.join(ORT_VENV))) {
        Some(p) => p,
        None => PathBuf::from("onnxruntime.dll"),
    }
}

/// ONNX Runtime with 1 thread and no busy spinning (same as the comparison harness's
/// economical ONNX settings).
fn ort_environment(o: &Options) -> Result<ort::environment::Environment, String> {
    let dll = ort_path(o);
    ort::init_from(&dll)
        .map_err(|e| format!("load {}: {e}", dll.display()))?
        .with_name("luna_engine")
        .build()
        .map_err(|e| format!("create ORT environment: {e}"))
}

fn open_detector(env: &ort::environment::Environment, model: &Path) -> Result<Livekit, String> {
    if !model.exists() {
        return Err(format!("model not found: {}", model.display()));
    }
    let f = |e: ort::Error<ort::session::builder::SessionBuilder>| format!("session options: {e}");
    let mut session = Session::builder(env)
        .map_err(|e| format!("create session: {e}"))?
        .with_intra_threads(1)
        .map_err(f)?
        .with_inter_threads(1)
        .map_err(f)?
        .with_intra_op_spinning(false)
        .map_err(f)?
        .with_inter_op_spinning(false)
        .map_err(f)?
        // same as livekit's session_options() (only affects arm64)
        .with_config_entry("mlas.disable_kleidiai", "1")
        .map_err(f)?
        // no memory arena: ~2 MB less private memory, same speed
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(f)?;
    let session: Session = session
        .commit_from_file(model)
        .map_err(|e| format!("open {}: {e}", model.display()))?;
    Livekit::open(session, model)
}

/// The standard model alone or, with --micro, the micro → standard cascade (phase F).
fn new_detector(o: &Options) -> Result<Cascade, String> {
    // only one environment per process (ORT refuses a second one)
    let env = ort_environment(o)?;
    let standard = Cascade::standard_only(Box::new(open_detector(&env, &o.model)?));
    Ok(match &o.micro {
        Some(m) => standard.with_light(Box::new(open_detector(&env, m)?), o.suspect),
        None => standard,
    })
}

fn new_trigger(o: &Options, strict: bool) -> Result<Trigger, String> {
    // Extension point: Trigger::with_verifier(...) (a verifier in Rust, not planned).
    Ok(Trigger::new(Box::new(new_detector(o)?), Gate::new(o.threshold, INTERVAL, strict)))
}

/// Rounds like Python's `round(x, n)` (for ordinary values).
fn round_to(x: f64, places: i32) -> f64 {
    let m = 10f64.powi(places);
    (x * m).round() / m
}

fn json_text(s: &str) -> String {
    let mut r = String::with_capacity(s.len() + 2);
    r.push('"');
    for c in s.chars() {
        match c {
            '"' => r.push_str("\\\""),
            '\\' => r.push_str("\\\\"),
            c if (c as u32) < 0x20 => r.push_str(&format!("\\u{:04x}", c as u32)),
            c => r.push(c),
        }
    }
    r.push('"');
    r
}

// ---------------------------------------------------------------- --wav

/// Detections: score >= threshold and >= 2 s since the last one.
fn detections(times: &[f64], scores: &[f32], threshold: f64) -> Vec<f64> {
    let (mut out, mut last) = (Vec::new(), -1e9f64);
    for (t, &n) in times.iter().zip(scores) {
        if n as f64 >= threshold && t - last >= 2.0 {
            out.push(round_to(*t, 2));
            last = *t;
        }
    }
    out
}

fn percentile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q / 100.0 * (s.len() - 1) as f64;
    let (i, frac) = (pos.floor() as usize, pos - pos.floor());
    if i + 1 < s.len() { s[i] + (s[i + 1] - s[i]) * frac } else { s[i] }
}

fn wav_mode(o: &Options, file: &Path) -> Result<(), String> {
    let (mut audio, rate) = wav::read(file)?;
    if rate as usize != RATE {
        // same path as the microphone: float, resampler in 80 ms blocks, back to int16
        let mut r = resample::Resampler::new(rate);
        let x: Vec<f32> = audio.iter().map(|&s| s as f32 / 32768.0).collect();
        let mut y = Vec::with_capacity(audio.len() * RATE / rate as usize + FRAME);
        for block in x.chunks((rate as usize * 80 / 1000).max(1)) {
            r.process(block, &mut y);
        }
        audio = y.into_iter().map(resample::to_i16).collect();
        eprintln!("(resampled from {rate} Hz to 16 kHz)");
    }
    let mut det = new_detector(o)?;
    let mut miner = match &o.mine {
        Some(p) => Some(mining::Miner::new(p, o.collect, o.threshold, &o.model)?),
        None => None,
    };
    let mut frame = vec![0f32; FRAME];
    let (mut scores, mut times) = (Vec::new(), Vec::new());
    let mut spent = Duration::ZERO;
    let mut i = 0;
    while i + FRAME <= audio.len() {
        for (d, &s) in frame.iter_mut().zip(&audio[i..i + FRAME]) {
            *d = s as f32 / 32768.0;
        }
        let t0 = Instant::now();
        let score = det.feed(&frame)?;
        scores.push(score);
        spent += t0.elapsed();
        if let Some(m) = miner.as_mut() {
            m.feed(&audio[i..i + FRAME], score)?;
        }
        times.push((i + FRAME) as f64 / RATE as f64);
        i += FRAME;
    }
    if scores.is_empty() {
        return Err("audio shorter than 80 ms".into());
    }
    if let Some(m) = &miner {
        m.status()?;
    }
    let dur = audio.len() as f64 / RATE as f64;
    let ms_per_s = round_to(1000.0 * spent.as_secs_f64() / dur, 2);
    let v: Vec<f64> = scores.iter().map(|&n| n as f64).collect();
    let (mut imax, mut max) = (0, f64::MIN);
    for (k, &x) in v.iter().enumerate() {
        if x > max {
            (imax, max) = (k, x);
        }
    }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let p99 = percentile(&v, 99.0);
    let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let dets = detections(&times, &scores, o.threshold as f64);
    println!(
        "luna_engine {name}: max={:.4} at {:.2} s; {} detection(s) @{}: {:?} ({ms_per_s} ms/s)",
        max, times[imax], dets.len(), o.threshold, dets
    );
    if let Some((f, n)) = det.standard_usage() {
        println!("  cascade: standard awake {:.1}% of the time, {n} wake(s)", 100.0 * f);
    }

    if let Some(out) = &o.json {
        let mut j = String::new();
        j.push_str(&format!(
            "{{\"engine\": \"luna_engine\", \"model\": {}, \"results\": [{{\"file\": {}, \"duration_s\": {:?}, \"ms_per_s\": {:?}, \"score\": {{\"max\": {:?}, \"mean\": {:?}, \"p99\": {:?}, \"t_max\": {:?}, \"detections\": {{",
            json_text(&o.model.to_string_lossy()),
            json_text(&name),
            round_to(dur, 1),
            ms_per_s,
            round_to(max, 4),
            round_to(mean, 4),
            round_to(p99, 4),
            round_to(times[imax], 2)
        ));
        let parts: Vec<String> = THRESHOLDS
            .iter()
            .map(|&l| format!("\"{l:?}\": {:?}", detections(&times, &scores, l)))
            .collect();
        j.push_str(&parts.join(", "));
        j.push_str("}}, \"scores\": [");
        let ns: Vec<String> = scores.iter().map(|n| format!("{n:?}")).collect();
        j.push_str(&ns.join(", "));
        j.push_str("]}]}\n");
        std::fs::write(out, j).map_err(|e| format!("write {}: {e}", out.display()))?;
    }
    Ok(())
}

// ---------------------------------------------------------------- --protocol

/// Speaks the line protocol of the comparison harness's Python workers, whose JSON keys are
/// Portuguese and are kept as they are so the harness can read every engine the same way:
/// `{"pronto": true}` (ready), `{"det": true, "pos": .., "nota": ..}` (detection, score) and
/// `{"status": true, "ms_por_s": ..}` (ms of CPU per second of audio).
fn protocol_mode(o: &Options) -> Result<(), String> {
    const BLOCK: usize = 320; // 20 ms, like the harness's workers
    if o.eco {
        process::economize()?;
    }
    let mut trigger = new_trigger(o, true)?;
    if o.eco {
        process::trim_memory();
    }
    let out = std::io::stdout();
    let mut out = out.lock();
    let mut send = |line: String| -> Result<(), String> {
        out.write_all(line.as_bytes()).and_then(|_| out.write_all(b"\n")).and_then(|_| out.flush())
            .map_err(|e| format!("stdout: {e}"))
    };
    send("{\"pronto\": true}".into())?;
    let mut input = std::io::stdin().lock();
    let mut bytes = [0u8; BLOCK * 2];
    let mut block = [0i16; BLOCK];
    let (mut pos, mut spent) = (0u64, Duration::ZERO);
    let mut next_status = 10 * RATE as u64;
    loop {
        if input.read_exact(&mut bytes).is_err() {
            break; // end of input (or an incomplete block)
        }
        for (s, b) in block.iter_mut().zip(bytes.chunks_exact(2)) {
            *s = i16::from_le_bytes([b[0], b[1]]);
        }
        pos += BLOCK as u64;
        let t0 = Instant::now();
        let (_, det) = trigger.process(&block)?;
        spent += t0.elapsed();
        if let Some(d) = det {
            send(format!("{{\"det\": true, \"pos\": {}, \"nota\": {:?}}}", d.pos, round_to(d.score as f64, 2)))?;
        }
        if pos >= next_status {
            next_status += 10 * RATE as u64;
            let ms = 1000.0 * spent.as_secs_f64() / (pos as f64 / RATE as f64);
            send(format!("{{\"status\": true, \"ms_por_s\": {:?}}}", round_to(ms, 2)))?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- --mic

fn mic_mode(o: &Options, selector: Option<capture::Selector>) -> Result<(), String> {
    if o.eco {
        if let Err(e) = process::economize() {
            eprintln!("warning: {e}");
        }
    }
    let mut trigger = new_trigger(o, false)?;
    eprintln!("{} model {} loaded; threshold {}", process::now(), o.model.display(), o.threshold);
    let mut audio16 = Vec::with_capacity(2 * FRAME);
    let mut block: Vec<i16> = Vec::with_capacity(2 * FRAME);
    let (mut glitches, mut last_warning) = (0u64, None);
    let mut selector = selector.unwrap_or(capture::Selector::Default);
    let mut recorder = match &o.record {
        Some(c) => Some(wav::Recorder::create(c)?),
        None => None,
    };
    let mut miner = match &o.mine {
        Some(p) => {
            eprintln!("{} mining into {} (saves scores >= {})", process::now(), p.display(), o.collect);
            Some(mining::Miner::new(p, o.collect, o.threshold, &o.model)?)
        }
        None => None,
    };
    loop {
        let cap = match capture::open(&selector) {
            Ok(c) => c,
            // an index that does not exist at startup: probably a typo
            Err(e) if matches!(selector, capture::Selector::Index(_)) => return Err(e),
            Err(e) => {
                eprintln!("{} microphone unavailable: {e}; retrying in 5 s", process::now());
                std::thread::sleep(Duration::from_secs(5));
                continue;
            }
        };
        eprintln!("{} listening: {} ({} Hz, {} channel(s))", process::now(), cap.name, cap.rate, cap.channels);
        if let (capture::Selector::Index(_) | capture::Selector::Name(_), Some(id)) = (&selector, &cap.id) {
            selector = capture::Selector::Id(id.clone(), cap.name.clone());
        }
        let mut res = (cap.rate as usize != RATE).then(|| resample::Resampler::new(cap.rate));
        trigger.reset();
        let (mut window_max, mut window_samples) = (0f32, 0usize);
        let mut samples_since_open = 0usize;
        loop {
            match cap.rx.recv_timeout(Duration::from_secs(5)) {
                Ok(capture::Message::Audio(x)) => {
                    audio16.clear();
                    match res.as_mut() {
                        Some(r) => r.process(&x, &mut audio16),
                        None => audio16.extend_from_slice(&x),
                    }
                    block.clear();
                    block.extend(audio16.iter().map(|&v| resample::to_i16(v)));
                    let (score, det) = trigger.process(&block)?;
                    if let Some(g) = recorder.as_mut() {
                        g.write(&block)?;
                    }
                    if let Some(m) = miner.as_mut() {
                        m.feed(&block, score)?;
                    }
                    // 2 s after opening the microphone, give back the pages used only while loading
                    // (model, ORT, WASAPI): the working set drops from ~46 to ~19 MB and stays there
                    if samples_since_open < 2 * RATE {
                        samples_since_open += block.len();
                        if samples_since_open >= 2 * RATE && o.eco {
                            process::trim_memory();
                        }
                    }
                    if let Some(d) = det {
                        println!("{} detection score={:.2} (t={:.2} s)", process::now(), d.score, d.pos as f64 / RATE as f64);
                    }
                    if o.verbose {
                        window_max = window_max.max(score);
                        window_samples += block.len();
                        if window_samples >= 10 * RATE {
                            eprintln!("{} max score 10 s: {:.3} (glitches: {glitches})", process::now(), window_max);
                            (window_max, window_samples) = (0.0, 0);
                        }
                    }
                }
                Ok(capture::Message::Glitch) => {
                    glitches += 1;
                    if last_warning.is_none_or(|t: Instant| t.elapsed() >= Duration::from_secs(60)) {
                        eprintln!("{} audio glitch (WASAPI discontinuity); total: {glitches}", process::now());
                        last_warning = Some(Instant::now());
                    }
                }
                Ok(capture::Message::Error(e)) => {
                    eprintln!("{} capture error: {e}; reopening", process::now());
                    break;
                }
                Err(RecvTimeoutError::Timeout) => {
                    eprintln!("{} no audio for 5 s; reopening", process::now());
                    break;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        drop(cap);
        std::thread::sleep(Duration::from_secs(2));
    }
}

fn main() {
    let r = read_options().and_then(|mut o| match std::mem::replace(&mut o.mode, Mode::List) {
        Mode::List => capture::list(),
        Mode::Mic(sel) => mic_mode(&o, sel),
        Mode::Wav(file) => wav_mode(&o, &file),
        Mode::Protocol => protocol_mode(&o),
    });
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
