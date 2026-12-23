//! Text as a JSON string.

use std::io::IsTerminal;

/// `s` in quotes. Windows PowerShell 5.1 reads a pipe in another encoding than UTF-8 and spoils the accents, so only a
/// console gets them as they are; everything else gets `\u00e9`, the same text to any reader of JSON.
pub fn text(s: &str) -> String {
    quoted(s, std::io::stdout().is_terminal())
}

fn quoted(s: &str, accents: bool) -> String {
    let mut r = String::with_capacity(s.len() + 2);
    r.push('"');
    for c in s.chars() {
        match c {
            '"' => r.push_str("\\\""),
            '\\' => r.push_str("\\\\"),
            c if c >= ' ' && (c.is_ascii() || accents) => r.push(c),
            c => r.extend(c.encode_utf16(&mut [0; 2]).iter().map(|unit| format!("\\u{unit:04x}"))),
        }
    }
    r.push('"');
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accents_survive_any_encoding_of_the_pipe() {
        let s = "C:\\vídeos \"é\"\n\u{1f600}";
        assert_eq!(quoted(s, false), r#""C:\\v\u00eddeos \"\u00e9\"\u000a\ud83d\ude00""#);
        assert_eq!(quoted(s, true), "\"C:\\\\vídeos \\\"é\\\"\\u000a\u{1f600}\"");
    }
}
