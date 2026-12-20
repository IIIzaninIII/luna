//! Captura do microfone com cpal (WASAPI, modo compartilhado).
//!
//! A callback do cpal roda no período do dispositivo (~10 ms no modo compartilhado; o cpal não
//! deixa mudar isso). Ela só faz a média dos canais e acumula 80 ms; a thread principal (que roda
//! o modelo) acorda uma vez a cada 80 ms. A thread do cpal sai do EcoQoS e o buffer do WASAPI é
//! de 200 ms: com EcoQoS nela, o WASAPI chegou a perder amostras (descontinuidades).

use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, ErrorKind, FromSample, SampleFormat, SizedSample, Stream, StreamConfig};

pub enum Mensagem {
    Audio(Vec<f32>),
    /// Descontinuidade no buffer do WASAPI (soluço de áudio): não é fatal.
    Soluco,
    /// Erro que pede reabrir o microfone (desconectado, trocado...).
    Erro(String),
}

pub struct Captura {
    _fluxo: Stream,
    pub rx: Receiver<Mensagem>,
    pub taxa: u32,
    pub canais: u16,
    pub nome: String,
    pub id: Option<cpal::DeviceId>,
}

/// Qual microfone abrir. Depois da primeira abertura por índice, reabre pelo ID do dispositivo:
/// se o headset (sem fio) desligar, os índices mudam e o índice antigo seria outro microfone.
pub enum Seletor {
    Padrao,
    Indice(usize),
    /// Primeiro microfone cujo nome contém o texto (sem diferenciar maiúsculas).
    Nome(String),
    Id(cpal::DeviceId, String),
}

fn dispositivos() -> Result<Vec<cpal::Device>, String> {
    let host = cpal::default_host();
    Ok(host
        .input_devices()
        .map_err(|e| format!("listar dispositivos: {e}"))?
        .collect())
}

pub fn listar() -> Result<(), String> {
    let host = cpal::default_host();
    let padrao = host.default_input_device().and_then(|d| d.id().ok());
    println!("Microfones (host {:?}):", host.id());
    for (i, d) in dispositivos()?.iter().enumerate() {
        let marca = if d.id().ok().is_some() && d.id().ok() == padrao { "*" } else { " " };
        let cfg = match d.default_input_config() {
            Ok(c) => format!("{} Hz, {} canal(is), {:?}", c.sample_rate(), c.channels(), c.sample_format()),
            Err(e) => format!("(sem configuração: {e})"),
        };
        println!("{marca}[{i}] {d}  — {cfg}");
    }
    println!("(* = padrão do Windows; use --microfone N ou --microfone \"parte do nome\")");
    Ok(())
}

/// Abre o microfone escolhido e começa a capturar.
pub fn abrir(seletor: &Seletor) -> Result<Captura, String> {
    let dispositivo = match seletor {
        Seletor::Indice(i) => dispositivos()?
            .into_iter()
            .nth(*i)
            .ok_or_else(|| format!("não há microfone de índice {i} (veja --listar)"))?,
        Seletor::Padrao => cpal::default_host()
            .default_input_device()
            .ok_or("nenhum microfone padrão")?,
        Seletor::Nome(parte) => {
            let p = parte.to_lowercase();
            dispositivos()?
                .into_iter()
                .find(|d| d.to_string().to_lowercase().contains(&p))
                .ok_or_else(|| format!("nenhum microfone com \"{parte}\" no nome"))?
        }
        Seletor::Id(id, nome) => cpal::default_host()
            .device_by_id(id)
            .ok_or_else(|| format!("{nome} não está disponível"))?,
    };
    let nome = dispositivo.to_string();
    let id = dispositivo.id().ok();
    let suportada = dispositivo
        .default_input_config()
        .map_err(|e| format!("configuração de {nome}: {e}"))?;
    let formato = suportada.sample_format();
    let mut cfg: StreamConfig = suportada.config();
    // Buffer do WASAPI de 200 ms: o período da callback não muda (~10 ms), mas a captura tolera
    // a thread atrasar até 200 ms sem perder amostras.
    cfg.buffer_size = BufferSize::Fixed(cfg.sample_rate / 5);
    let (tx, rx) = sync_channel(64);
    let fluxo = match formato {
        SampleFormat::F32 => construir::<f32>(&dispositivo, &cfg, tx),
        SampleFormat::I16 => construir::<i16>(&dispositivo, &cfg, tx),
        SampleFormat::I32 => construir::<i32>(&dispositivo, &cfg, tx),
        SampleFormat::U16 => construir::<u16>(&dispositivo, &cfg, tx),
        outro => return Err(format!("formato de amostra não suportado: {outro:?}")),
    }?;
    fluxo.play().map_err(|e| format!("iniciar captura: {e}"))?;
    Ok(Captura { _fluxo: fluxo, rx, taxa: cfg.sample_rate, canais: cfg.channels, nome, id })
}

fn construir<T>(dispositivo: &cpal::Device, cfg: &StreamConfig, tx: SyncSender<Mensagem>) -> Result<Stream, String>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let canais = cfg.channels as usize;
    let alvo = (cfg.sample_rate as usize * 80 / 1000).max(1);
    let mut acc: Vec<f32> = Vec::with_capacity(alvo);
    let tx_erro = tx.clone();
    let mut primeira = true;
    dispositivo
        .build_input_stream::<T, _, _>(
            cfg.clone(),
            move |dados: &[T], _| {
                if primeira {
                    primeira = false;
                    crate::processo::thread_sem_eco();
                }
                for quadro in dados.chunks_exact(canais) {
                    let soma: f32 = quadro.iter().map(|&x| x.to_sample::<f32>()).sum();
                    acc.push(soma / canais as f32);
                    if acc.len() >= alvo {
                        let cheio = std::mem::replace(&mut acc, Vec::with_capacity(alvo));
                        let _ = tx.try_send(Mensagem::Audio(cheio));
                    }
                }
            },
            move |e: cpal::Error| {
                let m = if e.kind() == ErrorKind::Xrun { Mensagem::Soluco } else { Mensagem::Erro(e.to_string()) };
                let _ = tx_erro.try_send(m);
            },
            None,
        )
        .map_err(|e| format!("abrir fluxo de captura: {e}"))
}
