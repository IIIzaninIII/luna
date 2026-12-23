//! luna_engine — Luna's ear, 24/7: the "ei luna" wake word (livekit-wakeword streaming model), the command after
//! it (--comando) and what it says (--texto).
//!
//! Modes:
//!   luna_engine --version
//!   luna_engine --list
//!   luna_engine --mic [N | name]       live; prints the detections (e.g. --mic "A50 Mic")
//!   luna_engine --wav file.wav         offline; detections and max score (--json writes the scores)
//!   luna_engine --protocol             raw int16 on stdin, JSON lines on stdout
//!                                      (the protocol of the comparison harness's Python workers)
//! Options: --model X.onnx  --threshold 0.45  --ort onnxruntime.dll  --json out.json  --record a.wav
//!          --no-eco (no EcoQoS, no memory trimming, the priority it was started with)  --verbose
//!          --mine DIR [--collect 0.3]  (phase C: saves audio and score of every near trigger; see mining.rs)
//!          --micro X_micro_audio.onnx [--suspect 0.1]  (phase F: always-on micro → standard cascade)
//!          --comando  (after "ei luna", Silero VAD + Smart Turn cut the spoken command: ../vad)
//!          --texto  (--comando, and what was said in each command: ../stt)
//!          --cascata  (Silero always on; the wake-word model only runs while there is speech)

mod capture;
mod detector;
mod mining;
mod models;
mod modes;
mod options;
mod output;
mod process;
mod text;

use luna_common::note;

use options::Mode;

fn main() {
    let r = options::read(std::env::args().skip(1).collect()).and_then(|mut o| match std::mem::replace(&mut o.mode, Mode::List) {
        Mode::List => capture::list(),
        Mode::Mic(sel) => modes::mic::run(&o, sel),
        Mode::Wav(file) => modes::wav::run(&o, &file),
        Mode::Protocol => modes::protocol::run(&o),
    });
    if let Err(e) = r {
        note!("error: {e}");
        std::process::exit(1);
    }
}
