//! The volume of Windows, on the device that is the default now.

use windows::Win32::Media::Audio::Endpoints::IAudioEndpointVolume;
use windows::Win32::Media::Audio::{IMMDeviceEnumerator, MMDeviceEnumerator, eConsole, eRender};
use windows::Win32::System::Com::{CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx};

/// How much "louder" and "lower" are, in points of the 100.
const STEP: u32 = 10;

/// What changes: the new volume, from 0 to 100, and whether it is muted.
#[derive(Debug, PartialEq)]
struct Change {
    volume: Option<u32>,
    muted: Option<bool>,
}

fn plan(action: &str, percent: Option<u64>, now: u32) -> Result<Change, String> {
    let percent = percent.map(|p| p.min(100) as u32);
    let change = |volume: u32| {
        // as the keys of the keyboard do: whoever turns it up wants to hear
        let muted = (volume > 0 && action != "down").then_some(false);
        Change { volume: Some(volume), muted }
    };
    Ok(match action {
        "set" => change(percent.ok_or("no percent")?),
        "up" => change((now + percent.unwrap_or(STEP)).min(100)),
        "down" => change(now.saturating_sub(percent.unwrap_or(STEP))),
        "mute" => Change { volume: None, muted: Some(true) },
        "unmute" => Change { volume: None, muted: Some(false) },
        _ => return Err(format!("no {action:?}")),
    })
}

fn device() -> windows::core::Result<IAudioEndpointVolume> {
    unsafe {
        // already done in this thread is not an error
        CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
        let devices: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
        devices.GetDefaultAudioEndpoint(eRender, eConsole)?.Activate(CLSCTX_ALL, None)
    }
}

pub fn change(action: &str, percent: Option<u64>) -> Result<String, String> {
    let failed = |e: windows::core::Error| e.to_string();
    // another device may be the default since the last time
    let device = device().map_err(failed)?;
    let now = || unsafe { device.GetMasterVolumeLevelScalar() }.map(|v| (v * 100.0).round() as u32).map_err(failed);
    let change = plan(action, percent, now()?)?;
    unsafe {
        if let Some(v) = change.volume {
            device.SetMasterVolumeLevelScalar(v as f32 / 100.0, std::ptr::null()).map_err(failed)?;
        }
        if let Some(muted) = change.muted {
            device.SetMute(muted, std::ptr::null()).map_err(failed)?;
        }
    }
    Ok(if change.muted == Some(true) { "Som desligado.".into() } else { format!("Volume em {}%.", now()?) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_changes() {
        let change = |action, percent, now| plan(action, percent, now).unwrap();
        let to = |volume, muted| Change { volume: Some(volume), muted };
        assert_eq!(change("set", Some(30), 80), to(30, Some(false)));
        assert_eq!(change("set", Some(0), 80), to(0, None));
        assert_eq!(change("up", None, 95), to(100, Some(false)));
        assert_eq!(change("up", Some(5), 40), to(45, Some(false)));
        assert_eq!(change("down", None, 4), to(0, None));
        assert_eq!(change("down", Some(900), 50), to(0, None));
        assert_eq!(change("mute", None, 50), Change { volume: None, muted: Some(true) });
        assert!(plan("set", None, 50).is_err() && plan("louder", None, 50).is_err());
    }
}
