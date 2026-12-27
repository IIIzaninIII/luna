//! What `luna_brain`, `luna_engine`, `luna_vad`, `luna_stt` and `Luna` share.
//!
//! - [`files`]: where the models and onnxruntime.dll are;
//! - [`memory`]: what the user told Luna to remember;
//! - [`onnx`]: ONNX Runtime, and sessions with the economical settings;
//! - [`json`]: text as a JSON string;
//! - [`process`]: opening another program, and the time;
//! - [`settings`]: settings.json, which `Luna` writes and `luna_engine` reads;
//! - [`text`]: what more than one program does to a text;
//! - [`wav`]: a minimal mono int16 WAV reader;
//! - [`send`] and [`note!`]: a line on stdout, and one on stderr.

pub mod files;
pub mod json;
pub mod llms;
pub mod memory;
pub mod onnx;
pub mod process;
pub mod settings;
pub mod text;
pub mod vault;
pub mod wav;

use std::io::Write;

/// `eprintln!`, except that it does not end the program if nobody reads stderr anymore.
#[macro_export]
macro_rules! note {
    ($($text:tt)*) => {{
        let _ = std::io::Write::write_all(&mut std::io::stderr(), format!("{}\n", format_args!($($text)*)).as_bytes());
    }};
}

/// One line on stdout, whole: other threads may write there too.
pub fn send(line: &str) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{line}").and_then(|_| out.flush()).map_err(|e| format!("stdout: {e}"))
}

/// Rounds like Python's `round(x, n)` (for ordinary values).
pub fn round_to(x: f64, places: i32) -> f64 {
    let m = 10f64.powi(places);
    (x * m).round() / m
}
