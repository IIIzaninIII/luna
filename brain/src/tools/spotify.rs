//! Playing by the name, with the Web API of Spotify and the account that the user connected in the settings. What Spotify
//! answers stays here and in what is said to the user: the model never reads it, as their terms ask (see `kept`). The log
//! has only the status of each answer.

use std::collections::HashSet;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use luna_common::vault::Access;
use luna_common::{note, process};
use regex::Regex;
use serde_json::{Value, json};

use super::apps::App;
use super::machine::Machine;
use super::media::{Key, shown};
use super::remote::bare;
use crate::shortcut::plain;
use crate::web::{Ask, FORM, JSON, encode, form};

const API: &str = "https://api.spotify.com/v1";
pub const TOKEN: &str = "https://accounts.spotify.com/api/token";
/// The most that Spotify gives without asking is 5, and nobody sees the list.
const RESULTS: &str = "5";
/// How long the program of Spotify takes to open and to be known by its servers.
const OPENS: Duration = Duration::from_secs(25);
/// When it only skipped the one that was playing.
pub const ANOTHER: &str = "Tocando outra de";
pub const TRACK: &str = "Tocando a faixa";
/// How a song may be, which no name says: the start of each word.
const MOODS: [&str; 15] = [
    "calm", "tranquil", "lent", "trist", "animad", "agitad", "romantic", "suave", "pesad", "acustic", "feliz", "alegre",
    "relax", "antig", "leve",
];
/// From here on, the user is told to log in again.
const SOON_DAYS: u64 = 7;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Trouble {
    /// Nobody connected it.
    Off,
    Expired,
    Refused,
    Busy,
    Offline,
    Nothing,
    NoDevice,
    /// The user logged in before Luna asked for this permission.
    NoScope,
    /// Nothing is playing, in any device.
    Quiet,
    /// Not with what is playing now.
    NotNow,
    NoVolume,
    NoSongs,
    NoList,
    NotYours,
    NoTrack,
    NoAlbum,
    NoStyle,
    Other(u16),
}

impl Trouble {
    const ALL: [Trouble; 18] = [
        Trouble::Off,
        Trouble::Expired,
        Trouble::Refused,
        Trouble::Busy,
        Trouble::Offline,
        Trouble::Nothing,
        Trouble::NoDevice,
        Trouble::NoScope,
        Trouble::Quiet,
        Trouble::NotNow,
        Trouble::NoVolume,
        Trouble::NoSongs,
        Trouble::NoList,
        Trouble::NotYours,
        Trouble::NoTrack,
        Trouble::NoAlbum,
        Trouble::NoStyle,
        Trouble::Other(0),
    ];

    pub fn say(self) -> &'static str {
        match self {
            Trouble::Off => "Para isso, conecte o Spotify nas configurações da Luna.",
            Trouble::Expired => "O acesso ao Spotify venceu. Entre de novo nas configurações da Luna.",
            Trouble::Refused => "O Spotify não deixou. Isso só funciona com uma conta Premium.",
            Trouble::Busy => "O Spotify pediu para esperar. Tente de novo daqui a pouco.",
            Trouble::Offline => "Não consegui falar com o Spotify. Veja se a internet está funcionando.",
            Trouble::Nothing => "Não achei isso no Spotify.",
            Trouble::NoDevice => "Não achei o Spotify aberto. Abra o programa e peça de novo.",
            Trouble::NoScope => "Para isso, falta uma permissão: entre de novo no Spotify, nas configurações da Luna.",
            Trouble::Quiet => "Não tem nada tocando no Spotify.",
            Trouble::NotNow => "O Spotify não deixou fazer isso agora.",
            Trouble::NoVolume => "O aparelho que está tocando não deixa mudar o volume.",
            Trouble::NoSongs => "Não achei músicas suas no Spotify.",
            Trouble::NoList => "Não achei essa playlist entre as suas.",
            Trouble::NotYours => "O Spotify não deixou mudar essa playlist. Ela precisa ser sua.",
            Trouble::NoTrack => "Esse álbum não tem essa faixa.",
            Trouble::NoAlbum => "Não sei de qual álbum, porque não tem nenhum tocando no Spotify. Diga o nome dele.",
            Trouble::NoStyle => "Não achei músicas desse gênero no Spotify. Se quiser uma playlist, é só pedir.",
            Trouble::Other(_) => "O Spotify deu um erro, e não consegui fazer isso.",
        }
    }
}

/// Whether it is a sentence with nothing of Spotify's in it.
pub fn is_ours(said: &str) -> bool {
    Trouble::ALL.iter().any(|t| t.say() == said)
}

struct Token {
    text: String,
    until: Instant,
    /// What it was made with: another login makes another.
    from: String,
}

#[derive(Default)]
pub struct Spotify {
    token: Mutex<Option<Token>>,
    /// What was asked for last, for "toca outra dela" not to start the same song again.
    last: Mutex<Option<String>>,
    /// The last album that it played or saw playing, for when nothing is.
    album: Mutex<Option<String>>,
    warned: Mutex<bool>,
}

/// What to play, as the tool has it.
#[derive(Default)]
pub struct Music<'a> {
    pub query: &'a str,
    pub kind: &'a str,
    /// Which one of an album, or 0. From its end, -1 is the last.
    pub track: i64,
    /// Any one of the album.
    pub random: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Artist,
    Track,
    Album,
    Playlist,
    Show,
}
use Kind::*;

#[derive(Debug, PartialEq)]
pub(super) struct Found {
    kind: Kind,
    pub uri: String,
    /// Of a track: for something to come after it.
    album: Option<String>,
    /// Of an album: how many it has.
    tracks: Option<u64>,
    pub name: String,
    artist: String,
}

impl Found {
    /// A playlist of the user's.
    pub fn list(uri: String, name: &str) -> Found {
        Found { kind: Playlist, uri, album: None, tracks: None, name: shown(name), artist: String::new() }
    }

    fn album(v: &Value) -> Option<Found> {
        let (uri, name) = (v["uri"].as_str()?.into(), shown(v["name"].as_str()?));
        let artist = shown(v["artists"][0]["name"].as_str().unwrap_or_default());
        Some(Found { kind: Album, uri, album: None, tracks: v["total_tracks"].as_u64().filter(|n| *n > 0), name, artist })
    }

    /// "Vento, de Fulano".
    pub fn named(&self) -> String {
        if self.artist.is_empty() { self.name.clone() } else { format!("{}, de {}", self.name, self.artist) }
    }

    /// `song`: the name of the track, if it is known.
    fn say(&self, track: u64, song: Option<String>) -> String {
        let name = self.named();
        match self.kind {
            Artist => format!("Tocando {}.", self.name),
            Track | Show => format!("Tocando {name}."),
            Album if track > 0 => {
                let last = if self.tracks == Some(track) { "a última " } else { "" };
                let which = match song {
                    Some(song) => format!("{track}, {song},"),
                    None if last.is_empty() => track.to_string(),
                    None => format!("{track},"),
                };
                format!("{TRACK} {which} {last}do álbum {name}.")
            }
            Album => format!("Tocando o álbum {name}."),
            Playlist => format!("Tocando a playlist {}.", self.name),
        }
    }

    /// Which one of the album it is, or 0. From the end, -1 is the last one.
    fn place(&self, track: i64) -> Result<u64, Trouble> {
        let from_start = track.unsigned_abs();
        match (self.kind, self.tracks) {
            (Album, Some(all)) if from_start > all => Err(Trouble::NoTrack),
            (Album, Some(all)) if track < 0 => Ok(all + 1 - from_start),
            (Album, None) if track < 0 => Err(Trouble::Other(0)),
            (Album, _) => Ok(from_start),
            _ => Ok(0),
        }
    }

    /// What to send, from the best to the simplest. `track`: which one of the album, or 0.
    fn bodies(&self, track: u64) -> Vec<Value> {
        match (self.kind, &self.album) {
            // alone, the music would end with it
            (Track, Some(album)) => {
                vec![json!({"context_uri": album, "offset": {"uri": self.uri}}), json!({"uris": [self.uri]})]
            }
            (Track, None) => vec![json!({"uris": [self.uri]})],
            // with the shuffle on, an album would start anywhere
            (Album, _) => {
                let mut out = vec![json!({"context_uri": self.uri, "offset": {"position": track.saturating_sub(1)}})];
                out.extend((track == 0).then(|| json!({"context_uri": self.uri})));
                out
            }
            _ => vec![json!({"context_uri": self.uri})],
        }
    }
}

/// "Outra música de Gal Costa" is searched as "Gal Costa", and is about somebody, whatever the model says.
fn cleaned(query: &str) -> (&str, bool) {
    let mut left = query.trim();
    let (mut any, mut of) = (false, false);
    while let Some((word, rest)) = left.split_once(' ') {
        let noise = match plain(word).as_str() {
            "outra" | "outro" | "outras" | "outros" | "uma" | "um" | "umas" | "uns" | "alguma" | "algumas" | "mais"
            | "musicas" => true,
            // "Música de Brinquedo" is an album
            "musica" | "cancao" | "coisa" => any,
            "de" | "do" | "da" | "dos" | "das" => {
                of |= any;
                any
            }
            _ => false,
        };
        if !noise {
            break;
        }
        (left, any) = (rest.trim_start(), true);
    }
    (left, of)
}

pub(super) fn words(text: &str) -> HashSet<String> {
    const SMALL: [&str; 17] =
        ["a", "o", "as", "os", "e", "de", "da", "do", "das", "dos", "com", "pra", "para", "the", "of", "and", "feat"];
    let text = plain(text);
    let all = || text.split(' ').filter(|w| !w.is_empty()).map(String::from);
    let some: HashSet<String> = all().filter(|w| !SMALL.contains(&w.as_str())).collect();
    // "The The"
    if some.is_empty() { all().collect() } else { some }
}

/// The one that was meant. `kind`: what the model says that it is, which it may get wrong. The names decide, then the kind,
/// and then the order of Spotify.
pub(super) fn choose(results: &Value, query: &str, kind: &str) -> Option<Found> {
    let asked = words(query);
    let mut best: Option<(f64, Found)> = None;
    for (list, of, likely) in [
        ("artists", Artist, 0.3),
        ("tracks", Track, 0.2),
        ("albums", Album, 0.1),
        ("playlists", Playlist, 0.0),
        ("shows", Show, 0.0),
    ] {
        // only when it was asked for
        if of == Playlist && kind != "playlist" {
            continue;
        }
        // some come null
        for (i, item) in results[list]["items"].as_array().into_iter().flatten().enumerate() {
            let (Some(name), Some(uri)) = (item["name"].as_str().filter(|n| !n.is_empty()), item["uri"].as_str()) else {
                continue;
            };
            let artist = item["artists"][0]["name"].as_str().unwrap_or_default();
            // "Construção - Remasterizado", "Baby (Ao Vivo)"
            let title = name.split(" - ").next().unwrap_or(name).split(" (").next().unwrap_or(name);
            let (title, by) = (words(title), words(artist));
            let part = |of: usize, all: usize| if all == 0 { 0.0 } else { of as f64 / all as f64 };
            let answered = part(asked.iter().filter(|w| title.contains(*w) || by.contains(*w)).count(), asked.len());
            let whole = part(title.iter().filter(|w| asked.contains(*w)).count(), title.len());
            let said = match (kind, of) {
                ("song", Track) | ("artist", Artist) | ("album", Album) | ("playlist", Playlist) => 0.75,
                _ => 0.0,
            };
            let score = 3.0 * answered + whole + likely + said - 0.02 * i as f64;
            if best.as_ref().is_none_or(|(s, _)| score > *s) {
                let album = item["album"]["uri"].as_str().filter(|_| of == Track).map(String::from);
                let tracks = item["total_tracks"].as_u64().filter(|n| of == Album && *n > 0);
                let (name, artist) = (shown(name), shown(artist));
                best = Some((score, Found { kind: of, uri: uri.into(), album, tracks, name, artist }));
            }
        }
    }
    best.map(|(_, found)| found)
}

/// No name, or "esse álbum", "o álbum atual", "o álbum que está tocando".
pub(super) fn is_this_album(query: &str) -> bool {
    static THIS: LazyLock<Regex> = LazyLock::new(|| {
        let now = "atual|de agora|que (eu )?(ta|to|esta|estou) (tocando|ouvindo|escutando)";
        Regex::new(&format!(
            "^((o |a )?((d?ess|d?est)e |mesmo |do )?(album|disco)( ({now}))?|((o )?(album|disco) )?d?(ess|est)a (musica|faixa)|(o )?(atual|mesmo)|(d?ess|d?est)e)?$"
        ))
        .unwrap()
    });
    THIS.is_match(&plain(query))
}

/// "Uma calma de Fulano" is not any song of theirs.
fn has_mood(asked: &str, artist: &str) -> bool {
    let artist = words(artist);
    words(asked).iter().any(|w| !artist.contains(w) && MOODS.iter().any(|m| w.starts_with(m)))
}

/// Where to play: where it already does, or else in this computer. Never in a phone that is quiet somewhere.
fn device(devices: &Value, here: &str) -> Option<String> {
    let all: Vec<&Value> =
        devices["devices"].as_array()?.iter().filter(|d| d["is_restricted"] != true && d["id"].is_string()).collect();
    let is_here = |d: &&&Value| d["name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case(here));
    let computer = |d: &&&Value| d["type"].as_str().is_some_and(|t| t.eq_ignore_ascii_case("computer"));
    let found =
        all.iter().find(|d| d["is_active"] == true).or_else(|| all.iter().find(is_here)).or_else(|| all.iter().find(computer));
    Some(found?["id"].as_str()?.into())
}

impl Spotify {
    fn token(&self, machine: &dyn Machine, new: bool) -> Result<String, Trouble> {
        let access = machine.access().ok_or(Trouble::Off)?;
        if access.refresh.is_empty() {
            return Err(Trouble::Expired);
        }
        let mut token = self.token.lock().unwrap();
        if let Some(t) = token.as_ref().filter(|t| !new && t.from == access.refresh && Instant::now() < t.until) {
            return Ok(t.text.clone());
        }
        *token = None;
        let body = form(&[("grant_type", "refresh_token"), ("refresh_token", &access.refresh), ("client_id", &access.client)]);
        let answer =
            machine.web(&Ask { method: "POST", url: TOKEN, token: None, body: Some((FORM, &body)) }).map_err(offline)?;
        let v: Value = serde_json::from_str(&answer.body).unwrap_or_default();
        let (Some(text), 200) = (v["access_token"].as_str(), answer.status) else {
            note!("{} spotify: no token, {}", process::now(), answer.status);
            if v["error"] == "invalid_grant" {
                // it will not work again
                keep(machine, &Access { refresh: String::new(), ..access });
                return Err(Trouble::Expired);
            }
            return Err(match answer.status {
                429 => Trouble::Busy,
                _ if v["error"] == "invalid_client" => Trouble::Expired,
                s => Trouble::Other(s),
            });
        };
        let mut from = access.refresh.clone();
        if let Some(refresh) = v["refresh_token"].as_str().filter(|r| !r.is_empty() && *r != access.refresh) {
            // the old one stops working
            from = refresh.into();
            keep(machine, &Access { refresh: refresh.into(), ..access });
        }
        // a minute less, for it not to end on the way
        let lasts = v["expires_in"].as_u64().unwrap_or(3600).saturating_sub(60);
        *token = Some(Token { text: text.into(), until: Instant::now() + Duration::from_secs(lasts), from });
        Ok(text.into())
    }

    /// For what is the user's: the songs that they like, and their playlists.
    pub(super) fn allowed(&self, machine: &dyn Machine) -> Result<(), Trouble> {
        let access = machine.access().ok_or(Trouble::Off)?;
        if access.is_whole() || access.refresh.is_empty() { Ok(()) } else { Err(Trouble::NoScope) }
    }

    pub(super) fn search(&self, machine: &dyn Machine, query: &str, types: &str) -> Result<Value, Trouble> {
        let path = format!("/search?{}", form(&[("q", query), ("type", types), ("limit", RESULTS)]));
        self.call(machine, "GET", &path, None)
    }

    pub(super) fn call(&self, machine: &dyn Machine, method: &str, path: &str, body: Option<&Value>) -> Result<Value, Trouble> {
        let (url, body) = (format!("{API}{path}"), body.map(Value::to_string));
        for again in [false, true] {
            let token = self.token(machine, again)?;
            let ask = Ask { method, url: &url, token: Some(&token), body: body.as_ref().map(|b| (JSON, b.as_str())) };
            let answer = machine.web(&ask).map_err(offline)?;
            if (200..300).contains(&answer.status) {
                return Ok(serde_json::from_str(&answer.body).unwrap_or_default());
            }
            let what = path.split('?').next().unwrap_or_default();
            note!("{} spotify: {method} {what}, {}", process::now(), answer.status);
            match answer.status {
                401 if !again => {}
                401 => return Err(Trouble::Expired),
                403 => {
                    let v: Value = serde_json::from_str(&answer.body).unwrap_or_default();
                    let has = |word: &str| {
                        ["message", "reason"].iter().any(|k| plain(v["error"][*k].as_str().unwrap_or("")).contains(word))
                    };
                    return Err(match () {
                        _ if has("scope") => Trouble::NoScope,
                        _ if has("premium") => Trouble::Refused,
                        _ => Trouble::NotNow,
                    });
                }
                429 => return Err(Trouble::Busy),
                s => return Err(Trouble::Other(s)),
            }
        }
        unreachable!("the second time returns")
    }

    /// Where to play, and whether the program had to be opened for it.
    fn device(&self, machine: &dyn Machine, app: Option<&App>) -> Result<(String, bool), Trouble> {
        let here = std::env::var("COMPUTERNAME").unwrap_or_default();
        let look = || Ok(device(&self.call(machine, "GET", "/me/player/devices", None)?, &here));
        if let Some(id) = look()? {
            return Ok((id, false));
        }
        machine.open(app.ok_or(Trouble::NoDevice)?, false).map_err(|e| {
            note!("{} open_app failed: {e}", process::now());
            Trouble::NoDevice
        })?;
        let start = Instant::now();
        while start.elapsed() < OPENS {
            std::thread::sleep(Duration::from_secs(1));
            if let Some(id) = look()? {
                return Ok((id, true));
            }
        }
        Err(Trouble::NoDevice)
    }

    fn start(&self, machine: &dyn Machine, bodies: &[Value], device: &str, opened: bool) -> Result<(), Trouble> {
        let path = format!("/me/player/play?{}", form(&[("device_id", device)]));
        let mut last = Trouble::Nothing;
        // one that has just opened may take a while to obey
        for time in 0..if opened { 4 } else { 1 } {
            if time > 0 {
                std::thread::sleep(Duration::from_secs(1));
            }
            for body in bodies {
                match self.call(machine, "PUT", &path, Some(body)) {
                    Err(e @ Trouble::Other(_)) => last = e,
                    end => return end.map(|_| ()),
                }
            }
        }
        Err(last)
    }

    /// `app`: the program of Spotify, if it is installed.
    pub fn play(
        &self,
        machine: &dyn Machine,
        app: Option<&App>,
        &Music { query, kind, track, random }: &Music,
    ) -> Result<String, Trouble> {
        if let "liked" | "top" = kind {
            let (uris, said) = if random {
                let songs = self.some_of(machine, kind)?;
                let of = if kind == "liked" { "das suas curtidas" } else { "das que você mais ouve" };
                let said = format!("Tocando {}, {of}.", songs[0].1);
                (songs.into_iter().map(|s| s.0).collect(), said)
            } else {
                self.songs(machine, kind)?
            };
            self.put_on(machine, app, &[json!({"uris": uris})])?;
            return Ok(self.with_notice(machine, said));
        }
        if let "any" | "for_me" = kind {
            let (uris, said) = self.play_any(machine, kind == "for_me")?;
            self.put_on(machine, app, &[json!({"uris": uris})])?;
            return Ok(self.with_notice(machine, said));
        }
        let (asked, of) = cleaned(query);
        let kind = match kind {
            "album_of" => kind,
            _ if track != 0 || random && kind.is_empty() => "album",
            "song" if of => "artist",
            _ => kind,
        };
        let asked: String = asked.chars().take(200).collect();
        let this_album = ["album", "album_of"].contains(&kind) && is_this_album(&asked);
        if plain(&asked).is_empty() && !this_album {
            return Err(Trouble::Nothing);
        }
        if kind == "style" {
            let (uris, said) = self.play_style(machine, &asked)?;
            self.put_on(machine, app, &[json!({"uris": uris})])?;
            return Ok(self.with_notice(machine, said));
        }
        if let "podcast" | "rare" | "newest" = kind {
            let (bodies, said) = if kind == "podcast" {
                self.episode(machine, &asked)?
            } else {
                self.song_of(machine, &asked, kind == "newest")?
            };
            self.put_on(machine, app, &bodies)?;
            return Ok(self.with_notice(machine, said));
        }
        let types = if kind == "playlist" { "track,artist,album,playlist" } else { "track,artist,album" };
        // of the lists with that name, the one that is the user's
        let own = match kind {
            "playlist" => self.own_list(machine, &asked),
            _ if this_album => Some(self.album_now(machine)?),
            "album_of" => Some(self.album_with(machine, &asked)?),
            _ => None,
        };
        let mut found = match own {
            Some(list) => list,
            None => choose(&self.search(machine, &asked, types)?, &asked, kind).ok_or(Trouble::Nothing)?,
        };
        let mood = found.kind == Artist && has_mood(&asked, &found.name);
        let again = found.kind == Artist && !mood && self.last.lock().unwrap().as_ref() == Some(&found.uri);
        let playing = |machine: &dyn Machine| machine.players().ok()?.into_iter().find(|p| p.playing && is_spotify(&p.id));
        if track < 0 && found.tracks.is_none() && found.kind == Album {
            found.tracks = self.tracks(machine, &found.uri, 1)?["total"].as_u64();
        }
        let (track, song) = if random && found.kind == Album {
            let asked = words(&asked);
            let named = |song: &str| kind == "album_of" && words(&bare(song)).is_subset(&asked);
            let (track, song) = self.any_of(machine, &found.uri, &named)?;
            (track, Some(song))
        } else {
            (found.place(track)?, None)
        };
        let said = match again.then(|| playing(machine)).flatten() {
            Some(p) if machine.press(&p.id, Key::Next) == Ok(true) => format!("{ANOTHER} {}.", found.name),
            _ => {
                self.put_on(machine, app, &found.bodies(track))?;
                // only now, for the music not to wait for it
                let song = song.or_else(|| (track > 0).then(|| self.title(machine, &found.uri, track))?);
                found.say(track, song)
            }
        };
        *self.last.lock().unwrap() = Some(found.uri);
        Ok(self.with_notice(machine, said))
    }

    /// The name of a track of an album. The search does not bring it.
    fn title(&self, machine: &dyn Machine, album: &str, track: u64) -> Option<String> {
        let found = self.tracks(machine, album, track).ok()?;
        found["items"][0]["name"].as_str().map(shown).filter(|name| !name.is_empty())
    }

    /// One track of an album, and how many it has.
    fn tracks(&self, machine: &dyn Machine, album: &str, track: u64) -> Result<Value, Trouble> {
        let id = encode(album.rsplit(':').next().unwrap_or_default());
        self.call(machine, "GET", &format!("/albums/{id}/tracks?limit=1&offset={}", track - 1), None)
    }

    /// The album of the song that is playing, or paused. With none, the last one that there was.
    pub(super) fn album_now(&self, machine: &dyn Machine) -> Result<Found, Trouble> {
        let now = self.call(machine, "GET", "/me/player?additional_types=track%2Cepisode", None)?;
        if let Some(found) = Found::album(&now["item"]["album"]) {
            *self.album.lock().unwrap() = Some(found.uri.clone());
            return Ok(found);
        }
        let last = self.album.lock().unwrap().clone().ok_or(Trouble::NoAlbum)?;
        let id = encode(last.rsplit(':').next().unwrap_or_default());
        Found::album(&self.call(machine, "GET", &format!("/albums/{id}"), None)?).ok_or(Trouble::NoAlbum)
    }

    /// The album that a song is in, and not its single, if both come.
    fn album_with(&self, machine: &dyn Machine, song: &str) -> Result<Found, Trouble> {
        let results = self.search(machine, song, "track")?;
        let found = choose(&results, song, "song").ok_or(Trouble::Nothing)?;
        let same = |s: &&Value| {
            let name = |v: &Value| v["name"].as_str().map(shown).unwrap_or_default();
            name(&s["artists"][0]) == found.artist && bare(&name(s)) == bare(&found.name)
        };
        let albums = || results["tracks"]["items"].as_array().into_iter().flatten().filter(same).map(|s| &s["album"]);
        let album = albums().find(|a| a["album_type"] == "album").or_else(|| albums().next());
        album.and_then(Found::album).ok_or(Trouble::Nothing)
    }

    fn put_on(&self, machine: &dyn Machine, app: Option<&App>, bodies: &[Value]) -> Result<(), Trouble> {
        let (device, opened) = self.device(machine, app)?;
        // "outra dela" is of what was asked for by its name
        *self.last.lock().unwrap() = None;
        self.start(machine, bodies, &device, opened)?;
        let from = bodies.first().and_then(|b| b["context_uri"].as_str());
        *self.album.lock().unwrap() = from.filter(|uri| uri.contains("album:")).map(String::from);
        Ok(())
    }

    /// And, once, that the login is about to end.
    fn with_notice(&self, machine: &dyn Machine, mut said: String) -> String {
        let days = machine.access().map_or(0, |a| a.days_left());
        if days <= SOON_DAYS && !std::mem::replace(&mut *self.warned.lock().unwrap(), true) {
            let when = match days {
                0 => "hoje".to_string(),
                1 => "amanhã".into(),
                n => format!("daqui a {n} dias"),
            };
            said += &format!(" O acesso ao Spotify vence {when}: entre de novo nas configurações da Luna.");
        }
        said
    }
}

/// The program itself, and not a page in the browser.
fn is_spotify(id: &str) -> bool {
    plain(id).contains("spotify")
}

fn offline(e: String) -> Trouble {
    note!("{} spotify: {e}", process::now());
    Trouble::Offline
}

fn keep(machine: &dyn Machine, access: &Access) {
    if let Err(e) = machine.keep(access) {
        note!("{} spotify: {e}", process::now());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_searched() {
        for (query, clean) in [
            ("outra música de Gal Costa", ("Gal Costa", true)),
            ("músicas do Djavan", ("Djavan", true)),
            ("um samba", ("samba", false)),
            ("Música de Brinquedo", ("Música de Brinquedo", false)),
            ("De volta", ("De volta", false)),
            ("Outra", ("Outra", false)),
            (" Águas de Março ", ("Águas de Março", false)),
        ] {
            assert_eq!(cleaned(query), clean, "{query}");
        }
    }

    fn list(kind: &str, items: &[(&str, &str)]) -> (String, Value) {
        let one = |(i, (name, by)): (usize, &(&str, &str))| json!({"name": name, "uri": format!("{kind}:{i}"), "artists": [{"name": by}]});
        (format!("{kind}s"), json!({"items": items.iter().enumerate().map(one).collect::<Vec<_>>()}))
    }

    #[test]
    fn which_one_was_meant() {
        let results: Value = [
            list("artist", &[("Lagoa", ""), ("Os Lagartos", "")]),
            list("track", &[("Pedra - Remasterizado 2009", "Outro"), ("Pedra", "Os Lagartos"), ("Lagoa Azul", "Lagoa")]),
            list("album", &[("Pedra e Rio", "Os Lagartos"), ("Lagoa", "Lagoa")]),
            list("playlist", &[("Para dormir", ""), ("Pedra", "")]),
        ]
        .into_iter()
        .collect::<serde_json::Map<_, _>>()
        .into();
        for (query, kind, uri) in [
            ("Lagoa", "artist", "artist:0"),
            ("Lagoa", "album", "album:1"),
            ("Lagoa", "", "artist:0"),
            ("lagartos", "song", "artist:1"),
            ("Pedra", "song", "track:0"),
            ("Pedra dos Lagartos", "song", "track:1"),
            ("Pedra", "playlist", "playlist:1"),
            ("Pedra e Rio, Os Lagartos", "song", "album:0"),
            ("Lagoa Azul", "artist", "track:2"),
        ] {
            assert_eq!(choose(&results, query, kind).unwrap().uri, uri, "{query} {kind}");
        }
        assert_eq!(
            (choose(&json!({}), "x", ""), choose(&json!({"tracks": {"items": [null, {"name": ""}]}}), "x", "")),
            (None, None)
        );
    }

    #[test]
    fn where_to_play() {
        let one = |id: &str, name: &str, kind: &str, active: bool, restricted: bool| json!({"id": id, "name": name, "type": kind, "is_active": active, "is_restricted": restricted});
        let find = |all: &[Value]| device(&json!({"devices": all}), "MESA");
        let (phone, other, pc) = (
            one("1", "Celular", "Smartphone", false, false),
            one("2", "SALA", "Computer", false, false),
            one("3", "Mesa", "Computer", false, false),
        );
        assert_eq!(find(&[phone.clone(), other.clone(), pc.clone()]).as_deref(), Some("3"));
        assert_eq!(find(&[phone.clone(), other]).as_deref(), Some("2"));
        assert_eq!(find(&[one("4", "Caixa", "Speaker", true, false), pc.clone()]).as_deref(), Some("4"));
        assert_eq!(find(&[one("5", "TV", "TV", true, true), pc]).as_deref(), Some("3"));
        assert_eq!(find(&[phone, json!({"id": null, "name": "MESA", "type": "Computer", "is_active": true})]), None);
        assert_eq!(device(&json!({}), "MESA"), None);
    }
}
