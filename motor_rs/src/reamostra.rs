//! Reamostragem em streaming para 16 kHz: FIR polifásico windowed-sinc (janela de Kaiser, ~90 dB),
//! porte de `livekit/wakeword/_resample.py`, com estado entre chamadas.

use crate::detector::TAXA;

const ATENUACAO_DB: f64 = 90.0;
const TRANSICAO: f64 = 0.1; // banda de transição, fração do Nyquist menor

fn mdc(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { mdc(b, a % b) }
}

/// Bessel modificada de ordem 0 (série), para a janela de Kaiser.
fn bessel_i0(x: f64) -> f64 {
    let (mut soma, mut termo, mut k) = (1.0, 1.0, 1.0);
    let y = x * x / 4.0;
    loop {
        termo *= y / (k * k);
        soma += termo;
        if termo < soma * 1e-17 {
            return soma;
        }
        k += 1.0;
    }
}

pub struct Reamostrador {
    up: u64,
    down: u64,
    taps: usize,
    /// banco[p][k]: peso da entrada i - k para uma saída na fase p.
    banco: Vec<Vec<f32>>,
    historico: Vec<f32>,
    vistos: u64,
    feitos: u64,
    janela: Vec<f32>,
}

impl Reamostrador {
    pub fn new(taxa: u32) -> Self {
        let taxa = taxa as u64;
        let g = mdc(taxa, TAXA as u64);
        let (up, down) = (TAXA as u64 / g, taxa / g);
        let nyq = 0.5 / up.max(down) as f64;
        let largura = TRANSICAO * nyq;
        let beta = 0.1102 * (ATENUACAO_DB - 8.7);
        let n = ((ATENUACAO_DB - 7.95) / (2.285 * 2.0 * std::f64::consts::PI * largura)).ceil() as u64 | 1;
        let taps = n.div_ceil(up) as usize;
        let n = taps * up as usize;
        let corte = nyq - largura / 2.0;
        let i0b = bessel_i0(beta);
        let mut h: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 - (n as f64 - 1.0) / 2.0;
                let x = 2.0 * corte * t;
                let sinc = if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
                let r = if n > 1 { 2.0 * i as f64 / (n as f64 - 1.0) - 1.0 } else { 0.0 };
                let kaiser = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b;
                2.0 * corte * sinc * kaiser
            })
            .collect();
        let soma: f64 = h.iter().sum();
        for v in &mut h {
            *v *= up as f64 / soma;
        }
        let banco = (0..up as usize)
            .map(|p| (0..taps).map(|k| h[k * up as usize + p] as f32).collect())
            .collect();
        Reamostrador {
            up,
            down,
            taps,
            banco,
            historico: vec![0.0; taps - 1],
            vistos: 0,
            feitos: 0,
            janela: Vec::new(),
        }
    }

    /// Acrescenta a `saida` as amostras a 16 kHz que `audio` completa.
    pub fn processar(&mut self, audio: &[f32], saida: &mut Vec<f32>) {
        let h = self.taps - 1;
        self.janela.clear();
        self.janela.extend_from_slice(&self.historico);
        self.janela.extend_from_slice(audio);
        let base = self.vistos as i64 - h as i64; // índice absoluto de janela[0]
        self.vistos += audio.len() as u64;
        if self.vistos * self.up > 0 {
            let ultimo = (self.vistos * self.up - 1) / self.down;
            for m in self.feitos..=ultimo {
                let i = (m * self.down / self.up) as i64;
                let p = (m * self.down % self.up) as usize;
                let fim = (i - base) as usize; // janela[fim] = entrada i
                let pesos = &self.banco[p];
                let mut acc = 0f32;
                for (k, w) in pesos.iter().enumerate() {
                    acc += self.janela[fim - k] * w;
                }
                saida.push(acc);
            }
            self.feitos = ultimo + 1;
        }
        let n = self.janela.len();
        self.historico.clear();
        self.historico.extend_from_slice(&self.janela[n - h..]);
    }
}

/// float em [-1, 1] -> int16, como chega pelo protocolo (inverso exato de `s / 32768`).
pub fn para_i16(v: f32) -> i16 {
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

#[cfg(test)]
mod testes {
    use super::*;

    #[test]
    fn senoide_48k_preserva_amplitude() {
        let mut r = Reamostrador::new(48_000);
        let x: Vec<f32> = (0..48_000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin()).collect();
        let mut y = Vec::new();
        for bloco in x.chunks(480) {
            r.processar(bloco, &mut y);
        }
        assert_eq!(y.len(), 16_000);
        let pico = y[8000..].iter().fold(0f32, |a, &b| a.max(b.abs()));
        assert!((pico - 1.0).abs() < 0.01, "pico {pico}");
    }
}
