//! The volume of Windows, on the device that is the default now, and the one of each program, as in its mixer.

use windows::Win32::Media::Audio::Endpoints::IAudioEndpointVolume;
use windows::Win32::Media::Audio::{
    AudioSessionStateExpired, DEVICE_STATE_ACTIVE, IAudioSessionControl2, IAudioSessionManager2, IMMDeviceEnumerator,
    ISimpleAudioVolume, MMDeviceEnumerator, eConsole, eRender,
};
use windows::Win32::System::Com::{CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx};
use windows::core::Interface;

/// How much "louder" and "lower" are, in points of the 100.
const STEP: u32 = 10;

/// What changes: the new volume, from 0 to 100, and whether it is muted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change {
    pub volume: Option<u32>,
    pub muted: Option<bool>,
}

/// Up or down from `now`. The percentage is of what there is: 80% down from 50 is 10. With none, it is a step.
pub fn moved(up: bool, percent: Option<u64>, now: u32) -> u32 {
    let to = match percent.map(|p| p.min(100) as u32) {
        // of nothing, it would be nothing
        None | Some(0) => return if up { (now + STEP).min(100) } else { now.saturating_sub(STEP) },
        Some(p) if up && now == 0 => p,
        Some(p) if up => ((now * (100 + p) + 50) / 100).max(now + 1),
        Some(p) => ((now * (100 - p) + 50) / 100).min(now.saturating_sub(1)),
    };
    to.min(100)
}

pub fn plan(action: &str, percent: Option<u64>, now: u32) -> Result<Change, String> {
    let change = |volume: u32| {
        // as the keys of the keyboard do: whoever turns it up wants to hear
        let muted = (volume > 0 && action != "down").then_some(false);
        Change { volume: Some(volume), muted }
    };
    Ok(match action {
        "set" => change(percent.ok_or("no percent")?.min(100) as u32),
        "up" | "down" => change(moved(action == "up", percent, now)),
        "mute" => Change { volume: None, muted: Some(true) },
        "unmute" => Change { volume: None, muted: Some(false) },
        _ => return Err(format!("no {action:?}")),
    })
}

fn devices() -> windows::core::Result<IMMDeviceEnumerator> {
    unsafe {
        // already done in this thread is not an error
        CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
        CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
    }
}

/// The sound of each program, in every device, and the process that it is of.
fn sessions() -> windows::core::Result<Vec<(u32, ISimpleAudioVolume)>> {
    let mut out = Vec::new();
    unsafe {
        let all = devices()?.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)?;
        for i in 0..all.GetCount()? {
            // one device that fails does not hide the others
            let Ok(manager) = all.Item(i).and_then(|d| d.Activate::<IAudioSessionManager2>(CLSCTX_ALL, None)) else { continue };
            let Ok(list) = manager.GetSessionEnumerator() else { continue };
            for n in 0..list.GetCount().unwrap_or(0) {
                let Ok(one) = list.GetSession(n).and_then(|s| s.cast::<IAudioSessionControl2>()) else { continue };
                // 0: the sounds of Windows itself
                let pid = one.GetProcessId().unwrap_or(0);
                if pid != 0 && one.GetState().is_ok_and(|s| s != AudioSessionStateExpired) {
                    out.push((pid, one.cast()?));
                }
            }
        }
    }
    Ok(out)
}

/// The processes that have a sound open, and the volume of each.
pub fn mixer() -> Result<Vec<(u32, u32)>, String> {
    let all = sessions().map_err(|e| e.to_string())?;
    let volume = |v: &ISimpleAudioVolume| unsafe { v.GetMasterVolume() }.map(|v| (v * 100.0).round() as u32);
    Ok(all.iter().filter_map(|(pid, v)| Some((*pid, volume(v).ok()?))).collect())
}

pub fn mix(pids: &[u32], change: Change) -> Result<(), String> {
    let set = || -> windows::core::Result<()> {
        for (_, one) in sessions()?.iter().filter(|s| pids.contains(&s.0)) {
            unsafe {
                if let Some(v) = change.volume {
                    one.SetMasterVolume(v as f32 / 100.0, std::ptr::null())?;
                }
                if let Some(muted) = change.muted {
                    one.SetMute(muted, std::ptr::null())?;
                }
            }
        }
        Ok(())
    };
    set().map_err(|e| e.to_string())
}

fn device() -> windows::core::Result<IAudioEndpointVolume> {
    unsafe {
        devices()?.GetDefaultAudioEndpoint(eRender, eConsole)?.Activate(CLSCTX_ALL, None)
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

    /// Only looks, and says how many there are: which ones is of the user.
    #[test]
    #[ignore = "needs a sound card"]
    fn the_programs_with_sound() {
        let all = mixer().unwrap();
        println!("{} with sound", all.len());
        assert!(all.iter().all(|s| s.0 != 0 && s.1 <= 100));
    }

    /// A sound of this test, which is never started: nothing is heard.
    #[test]
    #[ignore = "needs a sound card"]
    fn the_volume_of_this_program() {
        use windows::Win32::Media::Audio::{AUDCLNT_SHAREMODE_SHARED, IAudioClient};
        let own = std::process::id();
        let mine = || mixer().unwrap().into_iter().find(|s| s.0 == own).map(|s| s.1);
        let client: IAudioClient = unsafe {
            let device = devices().unwrap().GetDefaultAudioEndpoint(eRender, eConsole).unwrap();
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None).unwrap();
            let format = client.GetMixFormat().unwrap();
            client.Initialize(AUDCLNT_SHAREMODE_SHARED, 0, 1_000_000, 0, format, None).unwrap();
            client
        };
        let whole: Vec<_> = mixer().unwrap().into_iter().filter(|s| s.0 != own).collect();
        for to in [50, 10, 100] {
            mix(&[own], Change { volume: Some(to), muted: None }).unwrap();
            assert_eq!(mine(), Some(to));
        }
        // and of no other
        assert_eq!(mixer().unwrap().into_iter().filter(|s| s.0 != own).collect::<Vec<_>>(), whole);
        drop(client);
    }

    #[test]
    fn what_changes() {
        let change = |action, percent, now| plan(action, percent, now).unwrap();
        let to = |volume, muted| Change { volume: Some(volume), muted };
        assert_eq!(change("set", Some(30), 80), to(30, Some(false)));
        assert_eq!(change("set", Some(0), 80), to(0, None));
        assert_eq!(change("up", None, 95), to(100, Some(false)));
        assert_eq!(change("up", Some(50), 40), to(60, Some(false)));
        assert_eq!(change("down", None, 4), to(0, None));
        assert_eq!(change("down", Some(900), 50), to(0, None));
        // of what there is, and never nothing
        for (up, percent, now, then) in [
            (false, 80, 100, 20),
            (false, 80, 50, 10),
            (false, 100, 50, 0),
            (false, 5, 3, 2),
            (false, 5, 0, 0),
            (true, 10, 50, 55),
            (true, 80, 100, 100),
            (true, 5, 3, 4),
            (true, 30, 0, 30),
        ] {
            assert_eq!(moved(up, Some(percent), now), then, "{up} {percent} {now}");
        }
        assert_eq!(change("mute", None, 50), Change { volume: None, muted: Some(true) });
        assert!(plan("set", None, 50).is_err() && plan("louder", None, 50).is_err());
    }
}
