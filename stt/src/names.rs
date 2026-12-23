//! Names the model does not know how to spell ("Javan" for "Djavan"). This module only finds where a word of the
//! list could be; whether the audio supports it is for the model to say (see `Stt::transcribe`).

use std::io::Write;
use std::ops::Range;
use std::path::Path;

/// A stretch of the text that sounds or looks like a name of the list.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub range: Range<usize>,
    pub name: String,
    /// Only upper and lower case differ, so there is nothing to ask the audio.
    pub same: bool,
}

/// Lower case, no accents, letters and digits only.
fn fold(text: &str) -> Vec<char> {
    text.chars()
        .flat_map(char::to_lowercase)
        .filter(|c| c.is_alphanumeric())
        .map(|c| match c {
            'á' | 'à' | 'â' | 'ã' | 'ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ç' => 'c',
            'ñ' => 'n',
            c => c,
        })
        .collect()
}

fn distance(a: &[char], b: &[char]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let cost = (row[j + 1] + 1).min(row[j] + 1).min(diagonal + usize::from(x != y));
            diagonal = std::mem::replace(&mut row[j + 1], cost);
        }
    }
    row[b.len()]
}

/// Byte ranges of the words of a text, without the punctuation around them.
fn words(text: &str) -> Vec<Range<usize>> {
    let mut found: Vec<Range<usize>> = Vec::new();
    let mut open = false;
    for (i, c) in text.char_indices() {
        let end = i + c.len_utf8();
        if !c.is_alphanumeric() {
            open = false;
        } else if open {
            found.last_mut().unwrap().end = end;
        } else {
            found.push(i..end);
            open = true;
        }
    }
    found
}

/// Where each name could be: as many words, up to a third of the letters away; or the same letters split in one
/// word more or less ("you tube"). Names of fewer than 4 letters need the same letters: too many words look
/// like them. A hyphen or an apostrophe ends a word on both sides, but where that leaves a short piece in the name, the
/// text needs one too: "e mais" is not "E-mail", nor "da vida" "D'Ávila".
pub fn candidates(text: &str, names: &[String]) -> Vec<Candidate> {
    let words = words(text);
    let mut found = Vec::new();
    for name in names {
        let letters = fold(name);
        let size = name.split_whitespace().count();
        let pieces: Vec<usize> = self::words(name).into_iter().map(|r| fold(&name[r]).len()).collect();
        let long = pieces.iter().all(|&letters| letters >= 4);
        let limit = if letters.len() < 4 { 0 } else { letters.len() / 3 };
        for n in size.saturating_sub(1).max(1)..=size.max(pieces.len()) + 1 {
            for (i, group) in words.windows(n).enumerate() {
                let range = group[0].start..group[n - 1].end;
                let written = &text[range.clone()];
                // the "Ávila" of "D'Ávila" is not the whole name
                let glued = |a: usize, b: usize| b < words.len() && !text[words[a].end..words[b].start].contains(char::is_whitespace);
                let part = n < pieces.len() && ((i > 0 && glued(i - 1, i)) || glued(i + n - 1, i + n));
                let joined = || written.split_whitespace().count() == size;
                let near = (n == size && !part) || (n == pieces.len() && (long || joined()));
                let limit = if near { limit } else { 0 };
                if !letters.is_empty() && !names.iter().any(|n| n == written) && distance(&fold(written), &letters) <= limit {
                    let same = written.to_lowercase() == name.to_lowercase();
                    found.push(Candidate { range, name: name.clone(), same });
                }
            }
        }
    }
    found
}

/// The list in a file, in UTF-8 or as Windows PowerShell 5.1 writes it, in UTF-16. A name in any other encoding is left
/// out, with a warning: guessing would write it wrong.
pub fn read_file(file: &Path) -> Result<Vec<String>, String> {
    let bytes = std::fs::read(file).map_err(|e| format!("read {}: {e}", file.display()))?;
    let (names, unreadable): (Vec<_>, Vec<_>) = read_list(&decode(&bytes)).into_iter().partition(|n| !n.contains('\u{fffd}'));
    if !unreadable.is_empty() {
        let n = unreadable.len();
        let _ = writeln!(std::io::stderr(), "warning: {}: {n} name(s) not in UTF-8 left out; save the file as UTF-8", file.display());
    }
    Ok(names)
}

/// `>>` does not look at what is in the file: Windows PowerShell 5.1 adds UTF-16, and the other shells UTF-8. Nor does it
/// end a last line that had no end.
fn decode(bytes: &[u8]) -> String {
    let utf16 = |b: &[u8], unit: fn([u8; 2]) -> u16| {
        String::from_utf16_lossy(&b.chunks_exact(2).map(|c| unit([c[0], c[1]])).collect::<Vec<_>>())
    };
    let (mut wide, mut rest) = match bytes {
        [0xfe, 0xff, rest @ ..] => return utf16(rest, u16::from_be_bytes),
        [0xff, 0xfe, rest @ ..] => (true, rest),
        _ => (false, bytes),
    };
    // the second byte of a letter in UTF-16, up to U+08FF: names in UTF-8 have none of these
    let high = |b: &u8| *b < 9;
    let mut text = String::new();
    while !rest.is_empty() {
        let end = if wide {
            // an end of line with none beside it is in UTF-8, which starts after the last one before it
            let alone = |&i: &usize| rest[i] == b'\n' && !high(&rest[i - 1]) && !rest.get(i + 1).is_some_and(high);
            let line = (1..rest.len()).find(alone);
            line.map_or(rest.len(), |i| rest[..i].iter().rposition(high).map_or(0, |last| last + 1))
        } else {
            rest.iter().position(high).map_or(rest.len(), |second| second.saturating_sub(1))
        };
        let part = &rest[..end];
        text += &if wide { utf16(part, u16::from_le_bytes) } else { String::from_utf8_lossy(part).into_owned() };
        text.push('\n');
        (wide, rest) = (!wide, &rest[end..]);
    }
    text
}

/// One name per line; empty lines and lines starting with # do not count.
pub fn read_list(text: &str) -> Vec<String> {
    text.trim_start_matches('\u{feff}')
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(text: &str, name: &str) -> Vec<(String, bool)> {
        candidates(text, &[name.into()]).into_iter().map(|c| (text[c.range].to_string(), c.same)).collect()
    }

    #[test]
    fn finds_the_misspelled_name_without_its_punctuation() {
        assert_eq!(found("Toca aquela música do Javan.", "Djavan"), [("Javan".to_string(), false)]);
        assert_eq!(found("Toca Djavan.", "Djavan"), []);
    }

    #[test]
    fn only_a_change_of_case_skips_the_audio() {
        assert_eq!(found("abre o youtube", "YouTube"), [("youtube".to_string(), true)]);
        assert_eq!(found("abre o you tube", "YouTube"), [("you tube".to_string(), false)]);
        // "para" is a word of its own: the audio decides if it was the state
        assert_eq!(found("vai para casa", "Pará"), [("para".to_string(), false)]);
    }

    #[test]
    fn neighbours_are_not_swallowed() {
        assert_eq!(found("fala com a Marina", "Marina"), []);
        assert_eq!(found("música do Djavan", "Djavan"), []);
        // what already is a name of the list does not become another one
        assert_eq!(candidates("fala com a Sara", &["Sara".into(), "Lara".into()]), []);
    }

    #[test]
    fn short_or_distant_words_are_left_alone() {
        assert_eq!(found("liga a luz da sala", "Lua"), []);
        assert_eq!(found("abre a planilha de gastos", "Djavan"), []);
    }

    #[test]
    fn a_hyphen_or_an_apostrophe_keeps_the_tolerance() {
        let one = |text: &str| vec![(text.to_string(), false)];
        assert_eq!(found("liga para o Jean-Pol.", "Jean-Paul"), one("Jean-Pol"));
        assert_eq!(found("liga para o Jean Pol.", "Jean-Paul"), one("Jean Pol"));
        assert_eq!(found("liga para o Jeanpol.", "Jean-Paul"), one("Jeanpol"));
        for text in ["D'Ávela", "D’Avela", "Davela"] {
            assert_eq!(found(&format!("fala com {text} agora"), "D'Ávila"), one(text));
        }
        assert_eq!(found("abre o e-meil", "E-mail"), one("e-meil"));
        assert_eq!(found("liga para o Jean-Paul", "Jean-Paul"), []);
        assert_eq!(found("fala com D'Ávila agora", "D'Ávila"), []); // not "D'D'Ávila"
        assert_eq!(found("e mais uma coisa da vida", "E-mail"), []);
        assert_eq!(found("e mais uma coisa da vida", "D'Ávila"), []);
    }

    #[test]
    fn list_skips_comments() {
        assert_eq!(read_list("\u{feff}# cantores\nDjavan\n\n  Marisa Monte \n"), ["Djavan", "Marisa Monte"]);
    }

    #[test]
    fn list_is_read_as_windows_writes_it() {
        let list = "Djavan\r\nÉrica\r\n";
        let little: Vec<u8> = list.encode_utf16().flat_map(u16::to_le_bytes).collect();
        let big: Vec<u8> = list.encode_utf16().flat_map(u16::to_be_bytes).collect();
        for bytes in [
            list.as_bytes().to_vec(),
            [b"\xef\xbb\xbf", list.as_bytes()].concat(),
            [b"\xff\xfe", &little[..]].concat(),
            [b"\xfe\xff", &big[..]].concat(),
        ] {
            assert_eq!(read_list(&decode(&bytes)), ["Djavan", "Érica"], "{bytes:x?}");
        }
        // `>>` in PowerShell 5.1, on a UTF-8 file: with an end in its last line, or not
        for sao in ["São\r\n", "São\n", "São"].map(str::as_bytes) {
            assert_eq!(read_list(&decode(&[sao, &little].concat())), ["São", "Djavan", "Érica"]);
            assert_eq!(read_list(&decode(&[sao, &little[16..]].concat())), ["São", "Érica"]);
        }
        let far: Vec<u8> = "Łukasz\r\n".encode_utf16().flat_map(u16::to_le_bytes).collect();
        assert_eq!(read_list(&decode(&[b"Gal\n", &far[..]].concat())), ["Gal", "Łukasz"]);
        // and in the others, on a file of PowerShell 5.1, by turns
        for (end, other) in [(little.len(), "São\r\nGal\r\n"), (little.len() - 4, "São\nGal\n")] {
            let turns = [b"\xff\xfe", &little[..end], other.as_bytes(), &little, other.as_bytes()].concat();
            assert_eq!(read_list(&decode(&turns)), ["Djavan", "Érica", "São", "Gal", "Djavan", "Érica", "São", "Gal"]);
        }
        assert_eq!(read_list(&decode(b"\xff\xfeGal\r\n")), ["Gal"]);
    }

    #[test]
    fn a_name_in_another_encoding_is_left_out() {
        let file = std::env::temp_dir().join(format!("luna_stt_names_{}.txt", std::process::id()));
        std::fs::write(&file, b"Djavan\r\n\xc9rica\r\nMarisa Monte").unwrap(); // Set-Content in PowerShell 5.1
        assert_eq!(read_file(&file).unwrap(), ["Djavan", "Marisa Monte"]);
        std::fs::remove_file(&file).unwrap();
        assert!(read_file(&file).is_err());
    }
}
