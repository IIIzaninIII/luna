//! Minimal reader for mono int16 PCM WAV (the same as luna-vad's).

use std::path::Path;

/// Returns (samples, rate).
pub fn read(path: &Path) -> Result<(Vec<i16>, u32), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = |m: &str| format!("{}: {m}", path.display());
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("not a WAV (RIFF/WAVE)"));
    }
    let mut pos = 12;
    let mut format: Option<(u16, u16, u32, u16)> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = pos + 8;
        let end = (body + size).min(bytes.len());
        match id {
            b"fmt " if end - body >= 16 => {
                let c = &bytes[body..end];
                let u16_ = |i: usize| u16::from_le_bytes([c[i], c[i + 1]]);
                let u32_ = |i: usize| u32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
                format = Some((u16_(0), u16_(2), u32_(4), u16_(14)));
            }
            b"data" => {
                let (tag, channels, rate, bits) = format.ok_or_else(|| bad("data chunk before fmt"))?;
                // 1 = PCM; 0xFFFE = WAVE_FORMAT_EXTENSIBLE (accepted if the rest matches)
                if !(tag == 1 || tag == 0xFFFE) || channels != 1 || rate == 0 || bits != 16 {
                    return Err(bad(&format!(
                        "use mono int16 WAV, preferably 16 kHz (found format {tag}, {channels} channel(s), {rate} Hz, {bits} bits)"
                    )));
                }
                let samples = bytes[body..end]
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]))
                    .collect();
                return Ok((samples, rate));
            }
            _ => {}
        }
        pos = body + size + (size & 1);
    }
    Err(bad("no data chunk"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_cut_anywhere_is_an_error_or_shorter() {
        let path = std::env::temp_dir().join(format!("luna_stt_cut_{}.wav", std::process::id()));
        let mut whole = b"RIFF\x2c\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data\x08\0\0\0".to_vec();
        whole.extend([7, 0].repeat(4));
        for n in 0..whole.len() {
            std::fs::write(&path, &whole[..n]).unwrap();
            assert_eq!(read(&path).ok(), (n >= 44).then(|| (vec![7; (n - 44) / 2], 16_000)), "{n} bytes");
        }
        std::fs::remove_file(path).unwrap();
    }
}
