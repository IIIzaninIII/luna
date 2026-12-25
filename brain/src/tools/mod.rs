//! What Luna can do. Each tool has a name and arguments in JSON, and gives what to say.

mod clock;
mod day;
pub mod list;
mod volume;

use serde_json::Value;

use crate::llm::Call;

pub use clock::NO_SUMS;

/// Does it, and what to say; or why it failed, for the log.
pub fn call((tool, args): &Call) -> Result<String, String> {
    match tool.as_str() {
        "datetime" => clock::say(text(args, "what")),
        "volume" => volume::change(text(args, "action"), whole(args, "percent")),
        _ => Ok(not_yet(tool).into()),
    }
}

/// The same, for the model: what it looks up is for it to answer with, and not to be said as it is.
pub fn call_for_model(call: &Call) -> Result<String, String> {
    if call.0 == "datetime" { Ok(clock::look(text(&call.1, "date"))) } else { self::call(call) }
}

/// What came out of a tool, with nothing of what is only for the model.
pub fn plain(result: &str) -> String {
    let result = result.split(NO_SUMS).next().unwrap_or_default();
    let result = result.split(clock::AGAIN).next().unwrap_or_default().trim();
    let mut letters = result.chars();
    let first = letters.next().map(|c| c.to_uppercase().to_string()).unwrap_or_default();
    let end = if result.ends_with(['.', '?', '!']) { "" } else { "." };
    first + letters.as_str() + end
}

/// Whether the model has something to do with what came out: to say it, or to use another tool.
pub fn goes_on(tool: &str) -> bool {
    ["datetime", "list_reminders", "cancel_reminder"].contains(&tool)
}

fn text<'a>(args: &'a Value, key: &str) -> &'a str {
    args[key].as_str().unwrap_or_default()
}

/// A model may write 30, 30.0, "30" or "30%".
fn whole(args: &Value, key: &str) -> Option<u64> {
    let v = &args[key];
    let n = v.as_f64().or_else(|| v.as_str()?.trim().trim_end_matches('%').trim_end().parse().ok())?;
    (n >= 0.0).then_some(n.round() as u64)
}

/// What works, for "o que você sabe fazer?".
pub const ABOUT: &str = "Por enquanto, digo a hora e a data, mudo o volume e converso com você. Abrir programas, tocar \
                         música, cuidar de lembretes e desligar o computador, eu ainda não sei.";

/// Whether it is more than a sentence of `not_yet`.
fn ready(tool: &str) -> bool {
    ["datetime", "volume", "ignore"].contains(&tool)
}

fn not_yet(tool: &str) -> &'static str {
    match tool {
        "open_app" => "Ainda não sei abrir programas.",
        "close_app" => "Ainda não sei fechar programas.",
        "media" | "play_music" => "Ainda não sei mexer com música.",
        "timer" | "reminder" | "list_reminders" | "cancel_reminder" => "Ainda não sei cuidar de lembretes e timers.",
        "power" => "Ainda não sei desligar o computador.",
        _ => "Isso eu ainda não sei fazer.",
    }
}

/// What to say when the tool did not work.
pub fn failed(tool: &str) -> &'static str {
    match tool {
        "volume" => "Não consegui mudar o volume.",
        _ => "Não consegui fazer isso.",
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn numbers_as_models_write_them() {
        for (v, n) in [(json!(30), Some(30)), (json!(30.0), Some(30)), (json!("30 %"), Some(30)), (json!(null), None), (json!(-3), None), (json!("x"), None)] {
            assert_eq!(whole(&json!({"percent": v}), "percent"), n, "{v}");
        }
    }

    #[test]
    fn nothing_that_is_only_for_the_model() {
        for (args, starts) in [(json!({}), None), (json!({"date": "25/12"}), None), (json!({"date": "x"}), Some("Não sei que dia é esse."))] {
            let said = plain(&call_for_model(&("datetime".into(), args)).unwrap());
            assert!(!said.contains("chame") && said.ends_with('.') && !said.ends_with(".."), "{said}");
            assert!(said.starts_with(char::is_uppercase) || said.starts_with(|c: char| c.is_ascii_digit()), "{said}");
            assert!(starts.is_none_or(|s| s == said), "{said}");
        }
    }

    #[test]
    fn every_tool_says_something() {
        for t in list::all(&[]).as_array().unwrap() {
            let name = t["function"]["name"].as_str().unwrap();
            if name != "volume" {
                assert!(call_for_model(&(name.into(), json!({}))).is_ok_and(|said| !said.is_empty()), "{name}");
            }
        }
        // what is not here yet is told to the model, for it to use the tool and not to answer by itself
        for t in list::all(&[]).as_array().unwrap() {
            let (name, told) = (t["function"]["name"].as_str().unwrap(), t["function"]["description"].as_str().unwrap());
            assert_eq!(told.contains("Ainda não funciona"), not_yet(name).starts_with("Ainda não sei"), "{name}");
        }
        // what is not here yet is said, and never as if it was done
        assert!(call(&("power".into(), json!({"action": "off"}))).unwrap().starts_with("Ainda não sei"));
    }
}
