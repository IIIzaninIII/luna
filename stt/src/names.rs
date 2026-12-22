//! Names the model does not know how to spell ("Javan" for "Djavan"). This module only finds where a word of the
//! list could be; whether the audio supports it is for the model to say (see `Stt::transcribe`).

use std::ops::Range;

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
/// like them.
pub fn candidates(text: &str, names: &[String]) -> Vec<Candidate> {
    let words = words(text);
    let mut found = Vec::new();
    for name in names {
        let letters = fold(name);
        let size = name.split_whitespace().count();
        let limit = if letters.len() < 4 { 0 } else { letters.len() / 3 };
        for n in size.saturating_sub(1).max(1)..=size + 1 {
            for group in words.windows(n) {
                let range = group[0].start..group[n - 1].end;
                let written = &text[range.clone()];
                let limit = if n == size { limit } else { 0 };
                if !letters.is_empty() && !names.iter().any(|n| n == written) && distance(&fold(written), &letters) <= limit {
                    let same = written.to_lowercase() == name.to_lowercase();
                    found.push(Candidate { range, name: name.clone(), same });
                }
            }
        }
    }
    found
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
    fn list_skips_comments() {
        assert_eq!(read_list("\u{feff}# cantores\nDjavan\n\n  Marisa Monte \n"), ["Djavan", "Marisa Monte"]);
    }
}
