//! Microphone capture with cpal (WASAPI, shared mode).
//!
//! The cpal callback runs at the device period (~10 ms in shared mode; cpal does not let us change
//! it). It only averages the channels and accumulates 80 ms; the main thread (which runs the model)
//! wakes once every 80 ms. The cpal thread leaves EcoQoS and the WASAPI buffer is 200 ms: with
//! EcoQoS on that thread, WASAPI sometimes dropped samples (discontinuities).

use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, ErrorKind, FromSample, SampleFormat, SizedSample, Stream, StreamConfig};

pub enum Message {
    Audio(Vec<f32>),
    /// Discontinuity in the WASAPI buffer (audio glitch): not fatal.
    Glitch,
    /// An error that requires reopening the microphone (disconnected, switched...).
    Error(String),
}

pub struct Capture {
    _stream: Stream,
    pub rx: Receiver<Message>,
    pub rate: u32,
    pub channels: u16,
    pub name: String,
    pub id: Option<cpal::DeviceId>,
}

/// Which microphone to open. After the first opening by index, it reopens by device ID:
/// if the (wireless) headset turns off, the indices change and the old index would be another mic.
pub enum Selector {
    Default,
    Index(usize),
    /// First microphone whose name contains the text (case-insensitive).
    Name(String),
    Id(cpal::DeviceId, String),
}

fn devices() -> Result<Vec<cpal::Device>, String> {
    let host = cpal::default_host();
    Ok(host
        .input_devices()
        .map_err(|e| format!("list devices: {e}"))?
        .collect())
}

pub fn list() -> Result<(), String> {
    let host = cpal::default_host();
    let default = host.default_input_device().and_then(|d| d.id().ok());
    println!("Microphones (host {:?}):", host.id());
    for (i, d) in devices()?.iter().enumerate() {
        let mark = if d.id().ok().is_some() && d.id().ok() == default { "*" } else { " " };
        let cfg = match d.default_input_config() {
            Ok(c) => format!("{} Hz, {} channel(s), {:?}", c.sample_rate(), c.channels(), c.sample_format()),
            Err(e) => format!("(no configuration: {e})"),
        };
        println!("{mark}[{i}] {d}  — {cfg}");
    }
    println!("(* = Windows default; use --mic N or --mic \"part of the name\")");
    Ok(())
}

/// Opens the chosen microphone and starts capturing.
pub fn open(selector: &Selector) -> Result<Capture, String> {
    let device = match selector {
        Selector::Index(i) => devices()?
            .into_iter()
            .nth(*i)
            .ok_or_else(|| format!("there is no microphone with index {i} (see --list)"))?,
        Selector::Default => cpal::default_host()
            .default_input_device()
            .ok_or("no default microphone")?,
        Selector::Name(part) => {
            let p = part.to_lowercase();
            devices()?
                .into_iter()
                .find(|d| d.to_string().to_lowercase().contains(&p))
                .ok_or_else(|| format!("no microphone with \"{part}\" in its name"))?
        }
        Selector::Id(id, name) => cpal::default_host()
            .device_by_id(id)
            .ok_or_else(|| format!("{name} is not available"))?,
    };
    let name = device.to_string();
    let id = device.id().ok();
    let supported = device
        .default_input_config()
        .map_err(|e| format!("configuration of {name}: {e}"))?;
    let format = supported.sample_format();
    let mut cfg: StreamConfig = supported.config();
    // 200 ms WASAPI buffer: the callback period does not change (~10 ms), but capture tolerates
    // the thread running up to 200 ms late without losing samples.
    cfg.buffer_size = BufferSize::Fixed(cfg.sample_rate / 5);
    let (tx, rx) = sync_channel(64);
    let stream = match format {
        SampleFormat::F32 => build::<f32>(&device, &cfg, tx),
        SampleFormat::I16 => build::<i16>(&device, &cfg, tx),
        SampleFormat::I32 => build::<i32>(&device, &cfg, tx),
        SampleFormat::U16 => build::<u16>(&device, &cfg, tx),
        other => return Err(format!("unsupported sample format: {other:?}")),
    }?;
    stream.play().map_err(|e| format!("start capture: {e}"))?;
    Ok(Capture { _stream: stream, rx, rate: cfg.sample_rate, channels: cfg.channels, name, id })
}

fn build<T>(device: &cpal::Device, cfg: &StreamConfig, tx: SyncSender<Message>) -> Result<Stream, String>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = cfg.channels as usize;
    let target = (cfg.sample_rate as usize * 80 / 1000).max(1);
    let mut acc: Vec<f32> = Vec::with_capacity(target);
    let tx_err = tx.clone();
    let mut first = true;
    device
        .build_input_stream::<T, _, _>(
            cfg.clone(),
            move |data: &[T], _| {
                if first {
                    first = false;
                    crate::process::thread_without_eco();
                }
                for frame in data.chunks_exact(channels) {
                    let sum: f32 = frame.iter().map(|&x| x.to_sample::<f32>()).sum();
                    acc.push(sum / channels as f32);
                    if acc.len() >= target {
                        let full = std::mem::replace(&mut acc, Vec::with_capacity(target));
                        let _ = tx.try_send(Message::Audio(full));
                    }
                }
            },
            move |e: cpal::Error| {
                let m = if e.kind() == ErrorKind::Xrun { Message::Glitch } else { Message::Error(e.to_string()) };
                let _ = tx_err.try_send(m);
            },
            None,
        )
        .map_err(|e| format!("open capture stream: {e}"))
}
