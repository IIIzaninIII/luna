//! What Luna can do. Each tool has a name and arguments in JSON, as in `brain_bench/luna.py`, and gives the answer.

mod clock;
mod volume;

use serde_json::Value;

pub const UNKNOWN: &str = "Isso eu ainda não sei fazer.";

/// Does it, and what to answer; or why it failed, for the log.
pub fn call(tool: &str, args: &Value) -> Result<String, String> {
    let text = |key: &str| args[key].as_str().unwrap_or_default();
    match tool {
        "datetime" => clock::tell(text("what"), &luna_common::process::local_time()),
        "volume" => volume::change(text("action"), args["percent"].as_u64()),
        _ => Ok(UNKNOWN.into()),
    }
}

/// What to answer when the tool did not work.
pub fn failed(tool: &str) -> &'static str {
    match tool {
        "volume" => "Não consegui mudar o volume.",
        _ => "Não consegui fazer isso.",
    }
}
