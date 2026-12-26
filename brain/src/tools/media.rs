//! What is playing, in any program: the same that the keys of the keyboard control. What it is called is only for the user,
//! never for the model (see `kept`): Spotify does not allow it, and Windows does not say where a title came from.

use std::time::Duration;

use windows::Media::Control::{
    GlobalSystemMediaTransportControlsSession as Session, GlobalSystemMediaTransportControlsSessionManager as Manager,
    GlobalSystemMediaTransportControlsSessionPlaybackStatus as Status,
};
use windows::core::HSTRING;

use super::machine::{Machine, com};
use crate::think::spoken;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Player {
    /// The program, as Windows calls it.
    pub id: String,
    pub playing: bool,
    pub title: String,
    pub artist: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Key {
    Play,
    Pause,
    Next,
    Previous,
}

pub const NOTHING: &str = "Não tem nada tocando.";
pub const NO_PLAYER: &str = "Não achei nenhuma música aberta para continuar.";
pub const ALREADY: &str = "Já está tocando.";
const REFUSED: &str = "O programa que está tocando não aceitou esse comando.";
pub const PAUSED: &str = "Pausei.";
pub const GOES_ON: &str = "Continuando.";
pub const NEXT: &str = "Pulei.";
pub const PREVIOUS: &str = "Voltei.";
/// Everything that Luna says about it, but for the names.
pub const SAYS: [&str; 8] = [NOTHING, NO_PLAYER, ALREADY, REFUSED, PAUSED, GOES_ON, NEXT, PREVIOUS];

/// How long a program takes to change the song.
const CHANGES: Duration = Duration::from_millis(800);

/// With no emoji, unless there is nothing else in it.
pub fn shown(name: &str) -> String {
    Some(spoken(name)).filter(|n| !n.is_empty()).unwrap_or_else(|| name.trim().into())
}

/// "Música, de Fulano", as in "Está tocando ...".
fn name(p: &Player) -> Option<String> {
    let (title, artist) = (shown(&p.title), shown(&p.artist));
    (!title.is_empty()).then(|| if artist.is_empty() { title } else { format!("{title}, de {artist}") })
}

pub fn control(machine: &dyn Machine, action: &str) -> Result<String, String> {
    let players = machine.players()?;
    let playing = players.iter().find(|p| p.playing);
    let Some(player) = playing.or(players.first()) else {
        return Ok(if action == "play" { NO_PLAYER } else { NOTHING }.into());
    };
    let press = |key: Key, done: &str| Ok(if machine.press(&player.id, key)? { done } else { REFUSED }.to_string());
    match action {
        "info" => Ok(match name(player) {
            Some(name) => format!("{} {name}.", if player.playing { "Está tocando" } else { "Está pausada:" }),
            None if player.playing => "Tem algo tocando, mas o programa não diz o que é.".into(),
            None => NOTHING.into(),
        }),
        "pause" if playing.is_none() => Ok(NOTHING.into()),
        // a video in the browser too: what is wanted is silence
        "pause" => {
            let mut done = false;
            for p in players.iter().filter(|p| p.playing) {
                done |= machine.press(&p.id, Key::Pause)?;
            }
            Ok(if done { PAUSED } else { REFUSED }.into())
        }
        "play" if playing.is_some() => Ok(ALREADY.into()),
        "play" => press(Key::Play, GOES_ON),
        "next" => press(Key::Next, NEXT),
        "previous" => {
            let said = press(Key::Previous, PREVIOUS)?;
            // many of them only go back to the start of the song the first time
            std::thread::sleep(CHANGES);
            let same = |p: &Player| p.id == player.id && (&p.title, &p.artist) == (&player.title, &player.artist);
            if said == PREVIOUS && !player.title.is_empty() && machine.players()?.iter().any(same) {
                return press(Key::Previous, PREVIOUS);
            }
            Ok(said)
        }
        _ => Err(format!("no {action:?}")),
    }
}

/// The one that Windows would control first.
fn sessions() -> windows::core::Result<Vec<Session>> {
    com()?;
    let manager = Manager::RequestAsync()?.join()?;
    let first = manager.GetCurrentSession().ok();
    let id = |s: &Session| s.SourceAppUserModelId().unwrap_or_default();
    let mut all: Vec<Session> = manager.GetSessions()?.into_iter().collect();
    all.sort_by_key(|s| first.as_ref().is_none_or(|f| id(f) != id(s)));
    Ok(all)
}

pub fn players() -> windows::core::Result<Vec<Player>> {
    let text = |t: windows::core::Result<HSTRING>| t.map(|t| t.to_string_lossy()).unwrap_or_default();
    let one = |s: &Session| {
        // a program that has just opened may have no name to say yet
        let song = s.TryGetMediaPropertiesAsync().and_then(|p| p.join()).ok();
        Player {
            id: text(s.SourceAppUserModelId()),
            playing: s.GetPlaybackInfo().and_then(|i| i.PlaybackStatus()).is_ok_and(|p| p == Status::Playing),
            title: song.as_ref().map(|p| text(p.Title())).unwrap_or_default(),
            artist: song.as_ref().map(|p| text(p.Artist())).unwrap_or_default(),
        }
    };
    Ok(sessions()?.iter().map(one).collect())
}

/// Whether the program took it.
pub fn press(id: &str, key: Key) -> windows::core::Result<bool> {
    let all = sessions()?;
    let Some(s) = all.iter().find(|s| s.SourceAppUserModelId().is_ok_and(|i| i.to_string_lossy() == id)) else {
        return Ok(false);
    };
    match key {
        Key::Play => s.TryPlayAsync(),
        Key::Pause => s.TryPauseAsync(),
        Key::Next => s.TrySkipNextAsync(),
        Key::Previous => s.TrySkipPreviousAsync(),
    }?
    .join()
}
