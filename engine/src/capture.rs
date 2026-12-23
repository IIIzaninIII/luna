//! Microphone capture with cpal (WASAPI, shared mode).
//!
//! The cpal callback runs at the device period (~10 ms in shared mode; cpal does not let us change
//! it). It only averages the channels and accumulates 80 ms; the main thread (which runs the model)
//! wakes once every 80 ms. If it takes more than 5 s to come back, audio is dropped, and it is told how much. The cpal thread leaves EcoQoS and the WASAPI buffer is 200 ms: with
//! EcoQoS on that thread, WASAPI sometimes dropped samples (discontinuities).

use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, ErrorKind, FromSample, SampleFormat, SizedSample, Stream, StreamConfig};

pub enum Message {
    Audio(Vec<f32>),
    /// So many samples were dropped here: the main thread was busy, and the channel was full.
    Dropped(usize),
    /// The capture stopped here for so many ms, as when the computer sleeps, and went on by itself.
    Stopped(u64),
    /// Discontinuity in the WASAPI buffer (audio glitch): not fatal.
    Glitch,
    /// An error that requires reopening the microphone (disconnected, switched...).
    Error(String),
}

/// The callback comes every 10 ms. After this long without it, the audio before and after are two different moments.
const STOPPED_MS: u64 = 2000;

/// Takes the audio from the callback to the main thread, in blocks of 80 ms.
struct Feeder {
    tx: SyncSender<Message>,
    channels: usize,
    target: usize,
    block: Vec<f32>,
    /// Samples dropped since the last block that got through.
    dropped: usize,
    /// When the callback last came, by a clock that also counts the time asleep; and a stop still to be told.
    last_ms: Option<u64>,
    stopped_ms: u64,
}

impl Feeder {
    fn new(tx: SyncSender<Message>, channels: u16, rate: u32) -> Self {
        let target = (rate as usize * 80 / 1000).max(1);
        let block = Vec::with_capacity(target);
        Feeder { tx, channels: channels as usize, target, block, dropped: 0, last_ms: None, stopped_ms: 0 }
    }

    fn feed<T: SizedSample>(&mut self, data: &[T], now_ms: u64)
    where
        f32: FromSample<T>,
    {
        let away = now_ms.saturating_sub(self.last_ms.unwrap_or(now_ms));
        self.last_ms = Some(now_ms);
        if away >= STOPPED_MS {
            self.block.clear(); // less than 80 ms from before the stop
            self.stopped_ms += away;
        }
        for frame in data.chunks_exact(self.channels) {
            let sum: f32 = frame.iter().map(|&x| x.to_sample::<f32>()).sum();
            self.block.push(sum / self.channels as f32);
            if self.block.len() >= self.target {
                self.send();
            }
        }
    }

    fn send(&mut self) {
        let block = std::mem::replace(&mut self.block, Vec::with_capacity(self.target));
        if self.dropped > 0 && self.tx.try_send(Message::Dropped(self.dropped)).is_ok() {
            self.dropped = 0;
        }
        if self.stopped_ms > 0 && self.tx.try_send(Message::Stopped(self.stopped_ms)).is_ok() {
            self.stopped_ms = 0;
        }
        let n = block.len();
        if self.dropped > 0 || self.stopped_ms > 0 || self.tx.try_send(Message::Audio(block)).is_err() {
            self.dropped += n;
        }
    }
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
    crate::send(&format!("Microphones (host {:?}):", host.id()))?;
    for (i, d) in devices()?.iter().enumerate() {
        let mark = if d.id().ok().is_some() && d.id().ok() == default { "*" } else { " " };
        let cfg = match d.default_input_config() {
            Ok(c) => format!("{} Hz, {} channel(s), {:?}", c.sample_rate(), c.channels(), c.sample_format()),
            Err(e) => format!("(no configuration: {e})"),
        };
        crate::send(&format!("{mark}[{i}] {d}  — {cfg}"))?;
    }
    crate::send("(* = Windows default; use --mic N or --mic \"part of the name\")")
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
    let tx_err = tx.clone();
    let mut feeder = Feeder::new(tx, cfg.channels, cfg.sample_rate);
    let mut first = true;
    device
        .build_input_stream::<T, _, _>(
            cfg.clone(),
            move |data: &[T], _| {
                if first {
                    first = false;
                    crate::process::thread_without_eco();
                }
                feeder.feed(data, crate::process::uptime_ms());
            },
            move |e: cpal::Error| {
                let m = if e.kind() == ErrorKind::Xrun { Message::Glitch } else { Message::Error(e.to_string()) };
                let _ = tx_err.try_send(m);
            },
            None,
        )
        .map_err(|e| format!("open capture stream: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is in the channel: the value of each block, or minus the samples dropped or the ms stopped.
    fn received(rx: &Receiver<Message>) -> Vec<f32> {
        let value = |m| match m {
            Message::Audio(x) => x[0],
            Message::Dropped(n) => -(n as f32),
            Message::Stopped(ms) => -(ms as f32),
            _ => panic!(),
        };
        rx.try_iter().map(value).collect()
    }

    #[test]
    fn the_main_thread_is_told_what_was_dropped_and_where() {
        let (tx, rx) = sync_channel(3);
        let mut feeder = Feeder::new(tx, 2, 100); // blocks of 8 samples, of 2 channels each
        let mut say = |blocks: std::ops::Range<u8>| {
            for k in blocks {
                feeder.feed(&[[f32::from(k) + 0.5, f32::from(k) - 0.5]; 8].concat(), 0);
            }
        };
        say(1..4);
        assert_eq!(received(&rx), [1.0, 2.0, 3.0]);
        say(4..10); // busy: 7, 8 and 9 do not fit
        assert_eq!(received(&rx), [4.0, 5.0, 6.0]);
        say(10..12);
        assert_eq!(received(&rx), [-24.0, 10.0, 11.0]);
        // with room only for the warning, what comes next is dropped too
        say(12..16);
        assert!(matches!(rx.try_recv(), Ok(Message::Audio(_))));
        say(16..17);
        assert_eq!(received(&rx), [13.0, 14.0, -8.0]);
        say(17..18);
        assert_eq!(received(&rx), [-8.0, 17.0]);
    }

    #[test]
    fn a_stop_of_the_capture_is_told_before_the_audio_after_it() {
        let (tx, rx) = sync_channel(4);
        let mut feeder = Feeder::new(tx, 1, 100);
        feeder.feed(&[1.0f32; 12], 5000); // the first one is never a stop
        feeder.feed(&[2.0f32; 4], 6900); // late, but no audio is known to be missing
        assert_eq!(received(&rx), [1.0, 1.0]);
        feeder.feed(&[3.0f32; 4], 6910);
        feeder.feed(&[4.0f32; 8], 60_000); // what was left from before is not mixed with it
        feeder.feed(&[5.0f32; 8], 60_010);
        assert_eq!(received(&rx), [-53_090.0, 4.0, 5.0]);
        // with no room, it waits
        feeder.feed(&[6.0f32; 40], 60_020);
        feeder.feed(&[7.0f32; 8], 63_020);
        assert_eq!(received(&rx), [6.0; 4]);
        feeder.feed(&[8.0f32; 8], 63_030);
        assert_eq!(received(&rx), [-16.0, -3000.0, 8.0]);
    }
}
