//! What more than one program does to a text.

/// Lower case, no accents, no punctuation.
pub fn plain(text: &str) -> String {
    let letter = |c| match c {
        'à'..='å' => 'a',
        'ç' => 'c',
        'è'..='ë' => 'e',
        'ì'..='ï' => 'i',
        'ñ' => 'n',
        'ò'..='ö' => 'o',
        'ù'..='ü' => 'u',
        'a'..='z' | '0'..='9' | '%' => c,
        _ => ' ',
    };
    // an accent may also come after its letter
    let text = text.to_lowercase();
    let letters: String = text.chars().filter(|c| !('\u{300}'..='\u{36f}').contains(c)).map(letter).collect();
    letters.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn capital(text: &str) -> String {
    let mut letters = text.chars();
    letters.next().map(|c| c.to_uppercase().to_string()).unwrap_or_default() + letters.as_str()
}
