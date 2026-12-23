//! Microphone capture with cpal (WASAPI, shared mode).
//!
//! The cpal callback runs at the device period (~10 ms in shared mode; cpal does not let us change
//! it). It only averages the channels and accumulates 80 ms; the main thread (which runs the model)
//! wakes once every 80 ms. If it takes more than 5 s to come back, audio is dropped, and it is told how much. The cpal thread leaves EcoQoS and the WASAPI buffer is 200 ms: with
//! EcoQoS on that thread, WASAPI sometimes dropped samples (discontinuities).

use std::ops::Range;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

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

/// Blocks of audio that wait for the main thread: 5 s.
const QUEUE: usize = 64;

/// What comes out of the capture, in the main thread.
pub struct Inbox {
    rx: Receiver<Message>,
    /// An error that found the channel full, and how many messages in it are still to be read before the error.
    late: Arc<OnceLock<String>>,
    before: Range<usize>,
}

impl Inbox {
    pub fn next(&mut self, timeout: Duration) -> Result<Message, RecvTimeoutError> {
        let Some(e) = self.late.get() else { return self.rx.recv_timeout(timeout) };
        let left = self.before.next().and_then(|_| self.rx.try_recv().ok());
        Ok(left.unwrap_or_else(|| Message::Error(e.clone())))
    }
}

fn channel(size: usize) -> (SyncSender<Message>, Arc<OnceLock<String>>, Inbox) {
    let (tx, rx) = sync_channel(size);
    let late = Arc::new(OnceLock::new());
    (tx, late.clone(), Inbox { rx, late, before: 0..size })
}

/// An error must get there even with the channel full: nothing else asks for the microphone to be reopened.
fn report(tx: &SyncSender<Message>, late: &OnceLock<String>, error: String) {
    if tx.try_send(Message::Error(error.clone())).is_err() {
        let _ = late.set(error);
    }
}

pub struct Capture {
    _stream: Stream,
    pub inbox: Inbox,
    pub rate: u32,
    pub channels: u16,
    pub name: String,
    /// The name asked for is the name of other microphones too.
    pub doubt: Option<String>,
    pub id: Option<cpal::DeviceId>,
}

/// Which microphone to open. After the first opening by index or name, it reopens by device ID:
/// if the (wireless) headset turns off, the indices change and the old index would be another mic.
pub enum Selector {
    Default,
    Index(usize),
    /// The microphone whose name contains the text (case-insensitive); see `by_name`.
    Name(String),
    /// The device ID and the full name, for when a new driver gives the microphone another ID.
    Id(cpal::DeviceId, String),
}

/// The position of the microphone with this ID or, with no such ID, of the only one with exactly this name.
fn by_id<T: PartialEq>(ids: &[Option<T>], id: &T, names: impl FnOnce() -> Vec<String>, name: &str) -> Option<usize> {
    if let Some(i) = ids.iter().position(|x| x.as_ref() == Some(id)) {
        return Some(i);
    }
    let names = names();
    let mut same = (0..names.len()).filter(|&i| names[i] == name);
    same.next().filter(|_| same.next().is_none())
}

fn devices() -> Result<Vec<cpal::Device>, String> {
    let host = cpal::default_host();
    Ok(host
        .input_devices()
        .map_err(|e| format!("list devices: {e}"))?
        .collect())
}

/// None if it cannot be read, as when the device has just gone away. `Device::to_string` would panic then.
fn name_of(d: &cpal::Device) -> Option<String> {
    d.description().ok().map(|x| x.name().to_string())
}

/// What a headset or a sound card offers for recording what is being played.
const OUTPUTS: [&str; 6] = ["stream out", "output", "saída", "stereo mix", "mixagem estéreo", "loopback"];

/// The position of the microphone with `part` in its name, and a warning if there are others or if it looks like an
/// output. Between several, the one with exactly that name, or the only one that does not look like an output, or the first.
fn by_name(names: &[String], part: &str) -> Option<(usize, Option<String>)> {
    let low: Vec<String> = names.iter().map(|n| n.to_lowercase()).collect();
    let part_low = part.to_lowercase();
    if let Some(i) = low.iter().position(|n| *n == part_low) {
        return Some((i, None));
    }
    let found: Vec<usize> = (0..low.len()).filter(|&i| low[i].contains(&part_low)).collect();
    let output = |name: &str| OUTPUTS.iter().any(|o| name.contains(o));
    let mut inputs = found.iter().filter(|&&i| !output(&low[i]));
    let i = match (inputs.next(), inputs.next()) {
        (Some(&only), None) => only,
        _ => *found.first()?,
    };
    let all: Vec<&str> = found.iter().map(|&i| names[i].as_str()).collect();
    let doubt = match all.len() {
        1 if output(&low[i]) && !output(&part_low) => Some(format!("\"{}\" looks like an output, and is the only one with \"{part}\"", names[i])),
        1 => None,
        n => Some(format!("--mic \"{part}\" is in {n} names: {}; using {}", all.join(", "), names[i])),
    };
    Some((i, doubt))
}

pub fn list() -> Result<(), String> {
    let host = cpal::default_host();
    let default = host.default_input_device().and_then(|d| d.id().ok());
    luna_common::send(&format!("Microphones (host {:?}):", host.id()))?;
    for (i, d) in devices()?.iter().enumerate() {
        let mark = if d.id().ok().is_some() && d.id().ok() == default { "*" } else { " " };
        let cfg = match d.default_input_config() {
            Ok(c) => format!("{} Hz, {} channel(s), {:?}", c.sample_rate(), c.channels(), c.sample_format()),
            Err(e) => format!("(no configuration: {e})"),
        };
        let name = name_of(d).unwrap_or("(no name)".into());
        luna_common::send(&format!("{mark}[{i}] {name}  — {cfg}"))?;
    }
    luna_common::send("(* = Windows default; use --mic N or --mic \"part of the name\")")
}

/// Whether it is an index that does not exist: probably a typo. Any other error may pass.
pub fn no_such_index(selector: &Selector) -> bool {
    matches!(selector, Selector::Index(i) if devices().is_ok_and(|d| *i >= d.len()))
}

/// Opens the chosen microphone and starts capturing.
pub fn open(selector: &Selector) -> Result<Capture, String> {
    let mut doubt = None;
    let device = match selector {
        Selector::Index(i) => devices()?
            .into_iter()
            .nth(*i)
            .ok_or_else(|| format!("there is no microphone with index {i} (see --list)"))?,
        Selector::Default => cpal::default_host()
            .default_input_device()
            .ok_or("no default microphone")?,
        Selector::Name(part) => {
            let mut all = devices()?;
            let names: Vec<String> = all.iter().map(|d| name_of(d).unwrap_or_default()).collect();
            let (i, warning) =
                by_name(&names, part).ok_or_else(|| format!("no microphone with \"{part}\" in its name"))?;
            doubt = warning;
            all.swap_remove(i)
        }
        Selector::Id(id, name) => {
            let mut all = devices()?;
            let ids: Vec<_> = all.iter().map(|d| d.id().ok()).collect();
            let names = || all.iter().map(|d| name_of(d).unwrap_or_default()).collect();
            let i = by_id(&ids, id, names, name).ok_or_else(|| format!("{name} is not available"))?;
            all.swap_remove(i)
        }
    };
    let name = name_of(&device).unwrap_or_else(|| match selector {
        Selector::Id(_, name) => name.clone(),
        _ => "(microphone with no name)".into(),
    });
    let id = device.id().ok();
    let supported = device
        .default_input_config()
        .map_err(|e| format!("configuration of {name}: {e}"))?;
    let format = supported.sample_format();
    let mut cfg: StreamConfig = supported.config();
    // 200 ms WASAPI buffer: the callback period does not change (~10 ms), but capture tolerates
    // the thread running up to 200 ms late without losing samples.
    cfg.buffer_size = BufferSize::Fixed(cfg.sample_rate / 5);
    let (tx, late, inbox) = channel(QUEUE);
    let stream = match format {
        SampleFormat::F32 => build::<f32>(&device, &cfg, tx, late),
        SampleFormat::I16 => build::<i16>(&device, &cfg, tx, late),
        SampleFormat::I32 => build::<i32>(&device, &cfg, tx, late),
        SampleFormat::U16 => build::<u16>(&device, &cfg, tx, late),
        other => return Err(format!("unsupported sample format: {other:?}")),
    }?;
    stream.play().map_err(|e| format!("start capture: {e}"))?;
    Ok(Capture { _stream: stream, inbox, rate: cfg.sample_rate, channels: cfg.channels, name, doubt, id })
}

fn build<T>(
    device: &cpal::Device,
    cfg: &StreamConfig,
    tx: SyncSender<Message>,
    late: Arc<OnceLock<String>>,
) -> Result<Stream, String>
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
                if e.kind() == ErrorKind::Xrun {
                    let _ = tx_err.try_send(Message::Glitch);
                } else {
                    report(&tx_err, &late, e.to_string());
                }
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
    fn a_name_that_fits_several_microphones_is_told() {
        let names = ["Headset (A50 Stream Out)", "Headset (A50 Mic)", "Mic 2", "Mic 21"].map(String::from);
        let (i, doubt) = by_name(&names, "a50").unwrap();
        assert_eq!(i, 1);
        let doubt = doubt.unwrap();
        assert!(doubt.contains(&names[0]) && doubt.ends_with("using Headset (A50 Mic)"), "{doubt}");
        assert_eq!(by_name(&names, "A50 Stream Out"), Some((0, None))); // as asked
        let (i, doubt) = by_name(&names[..1], "A50").unwrap(); // the microphone is not there yet
        assert!(i == 0 && doubt.unwrap().contains("looks like an output"));
        assert_eq!(by_name(&names, "mic 2"), Some((2, None))); // the whole name
        let (i, doubt) = by_name(&names, "mic").unwrap(); // several inputs: the first of all, as before
        assert!(i == 1 && doubt.is_some());
        assert_eq!(by_name(&names, "usb"), None);
    }

    #[test]
    fn a_microphone_with_a_new_id_is_found_by_its_whole_name() {
        let find = |ids: [u8; 3], names: [&str; 3]| {
            by_id(&ids.map(Some), &7, || names.map(String::from).to_vec(), "Mic (A50)")
        };
        assert_eq!(find([5, 7, 6], ["Mic (A50)", "x", "y"]), Some(1)); // the ID, whatever the name
        assert_eq!(find([5, 6, 8], ["x", "Mic (A50) 2", "Mic (A50)"]), Some(2));
        assert_eq!(find([5, 6, 8], ["x", "Mic (A50)", "Mic (A50)"]), None); // which one?
        assert_eq!(find([5, 6, 8], ["x", "Mic (A50) 2", "y"]), None);
    }

    #[test]
    fn an_error_gets_there_even_with_the_channel_full() {
        let (tx, late, mut inbox) = channel(3);
        let mut next = || match inbox.next(Duration::ZERO) {
            Ok(Message::Audio(x)) => x[0].to_string(),
            Ok(Message::Error(e)) => e,
            _ => "nothing".into(),
        };
        let say = |x: f32| tx.try_send(Message::Audio(vec![x])).is_ok();
        assert!(say(1.0));
        report(&tx, &late, "first".into());
        assert_eq!([next(), next(), next()], ["1", "first", "nothing"]);
        assert!(say(2.0) && say(3.0) && say(4.0));
        report(&tx, &late, "second".into());
        assert_eq!(next(), "2");
        assert!(say(5.0)); // the audio may go on: it cannot put the error off forever
        assert_eq!([next(), next(), next()], ["3", "4", "second"]);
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
