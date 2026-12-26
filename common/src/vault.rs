//! What gives Luna access to the user's Spotify, in the Credential Manager of Windows: only this user reads it, and only in
//! this computer. It is in no file of Luna's.

use std::ptr::{null, null_mut};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use windows_sys::Win32::Foundation::GetLastError;
use windows_sys::Win32::Security::Credentials::{
    CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC, CREDENTIALW, CredDeleteW, CredFree, CredReadW, CredWriteW,
};

pub const SPOTIFY: &str = "Luna/Spotify";
/// What the user lets Luna do there: to play and to know where, then the songs and the playlists that are the user's.
pub const SCOPES: &str = "user-modify-playback-state user-read-playback-state user-library-read user-library-modify \
                          playlist-read-private playlist-modify-private playlist-modify-public user-top-read";
/// How long Spotify takes a login for, no matter how much it is used.
const LASTS_DAYS: u64 = 180;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Access {
    /// The Client ID of the app that the user created.
    pub client: String,
    /// Empty: Spotify does not take it anymore, and the user has to log in again.
    pub refresh: String,
    /// When the user logged in, in seconds since 1970.
    pub since: u64,
    /// What Spotify gave of `SCOPES`. Empty: from when Luna only played.
    pub scopes: String,
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO).as_secs()
}

impl Access {
    /// Whether the user has let Luna do all that she can.
    pub fn is_whole(&self) -> bool {
        SCOPES.split(' ').all(|s| self.scopes.split(' ').any(|has| has == s))
    }

    /// Until the user has to log in again.
    pub fn days_left(&self) -> u64 {
        if self.refresh.is_empty() { 0 } else { (self.since + LASTS_DAYS * 86_400).saturating_sub(now()) / 86_400 }
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

pub fn read(name: &str) -> Option<Access> {
    let mut found: *mut CREDENTIALW = null_mut();
    let bytes = unsafe {
        if CredReadW(wide(name).as_ptr(), CRED_TYPE_GENERIC, 0, &mut found) == 0 {
            return None;
        }
        let bytes = match (*found).CredentialBlobSize as usize {
            0 => Vec::new(),
            n => std::slice::from_raw_parts((*found).CredentialBlob, n).to_vec(),
        };
        CredFree(found.cast());
        bytes
    };
    let v: Value = serde_json::from_slice(&bytes).ok()?;
    let text = |key: &str| Some(v[key].as_str()?.to_string());
    Some(Access {
        client: text("client")?,
        refresh: text("refresh")?,
        since: v["since"].as_u64()?,
        scopes: text("scopes").unwrap_or_default(),
    })
}

pub fn write(name: &str, access: &Access) -> Result<(), String> {
    let mut bytes = json!({"client": access.client, "refresh": access.refresh, "since": access.since, "scopes": access.scopes})
        .to_string()
        .into_bytes();
    let (mut name, mut user) = (wide(name), wide("Luna"));
    let new = CREDENTIALW {
        Type: CRED_TYPE_GENERIC,
        TargetName: name.as_mut_ptr(),
        CredentialBlobSize: bytes.len() as u32,
        CredentialBlob: bytes.as_mut_ptr(),
        Persist: CRED_PERSIST_LOCAL_MACHINE,
        UserName: user.as_mut_ptr(),
        ..Default::default()
    };
    if unsafe { CredWriteW(&new, 0) } != 0 { Ok(()) } else { Err(format!("CredWriteW: {}", unsafe { GetLastError() })) }
}

/// True if it was there.
pub fn forget(name: &str) -> bool {
    unsafe { CredDeleteW(wide(name).as_ptr(), CRED_TYPE_GENERIC, 0) != 0 }
}

/// The SHA-256 of something short.
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    use windows_sys::Win32::Security::Cryptography::{BCRYPT_SHA256_ALG_HANDLE, BCryptHash};
    let mut out = [0; 32];
    let status =
        unsafe { BCryptHash(BCRYPT_SHA256_ALG_HANDLE, null(), 0, bytes.as_ptr(), bytes.len() as u32, out.as_mut_ptr(), 32) };
    assert_eq!(status, 0, "BCryptHash");
    out
}

/// Bytes that nobody can guess.
pub fn random<const N: usize>() -> [u8; N] {
    use windows_sys::Win32::Security::Cryptography::{BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom};
    let mut out = [0; N];
    let status = unsafe { BCryptGenRandom(null_mut(), out.as_mut_ptr(), N as u32, BCRYPT_USE_SYSTEM_PREFERRED_RNG) };
    assert_eq!(status, 0, "BCryptGenRandom");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_read_and_forgotten() {
        let name = format!("Luna/test {}", std::process::id());
        assert_eq!((read(&name), forget(&name)), (None, false));
        let mut access =
            Access { client: "abc".into(), refresh: "r".repeat(400), since: now() - 86_400 * 170 - 60, scopes: SCOPES.into() };
        write(&name, &access).unwrap();
        assert_eq!((read(&name).as_ref(), access.days_left(), access.is_whole()), (Some(&access), 9, true));
        access.scopes = "user-modify-playback-state user-read-playback-state".into();
        assert!(!access.is_whole());
        access.refresh.clear();
        write(&name, &access).unwrap();
        assert_eq!((read(&name).as_ref(), access.days_left()), (Some(&access), 0));
        assert!(forget(&name) && read(&name).is_none());
    }

    #[test]
    fn hashes_and_random_bytes() {
        assert_eq!(sha256(b"abc")[..4], [0xba, 0x78, 0x16, 0xbf]);
        assert_ne!(random::<16>(), random::<16>());
    }
}
