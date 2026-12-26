//! What else can be asked of Spotify: the queue, the order, the time, the volume, where it plays, and what is of the user
//! there. As in `spotify`, the names that come are for the user only: the model reads what `read` lets it.

use std::sync::LazyLock;

use luna_common::vault;
use regex::Regex;
use serde_json::{Value, json};

use super::machine::Machine;
use super::media::{ALREADY, GOES_ON, NEXT, PAUSED, PREVIOUS, shown};
use super::spotify::{Found, Spotify, Trouble, choose, is_this_album, words};
use super::volume::moved;
use crate::shortcut::{number, plain};
use crate::web::{encode, form};

/// "Avança a música", with no number.
const SKIPS_S: u64 = 30;
/// The most that Spotify gives at once, of what is the user's.
const PAGE: usize = 50;
/// And how many times it is asked: each one counts for the limit of the account.
const PAGES: usize = 4;

/// And of the albums of an artist.
const ARTIST_PAGE: usize = 10;
/// "Umas músicas dela na fila", with no number, and the most that it puts there: each one is a request.
const SOME: u64 = 5;
const MOST_QUEUED: u64 = 30;

/// The orders with nothing to look up: what each one changes and to what, and what to say.
const ORDERS: [(&str, [&str; 3], &str); 6] = [
    ("shuffle_on", ["shuffle", "state", "true"], "Ordem aleatória ligada."),
    ("shuffle_off", ["shuffle", "state", "false"], "Ordem aleatória desligada."),
    ("repeat_song", ["repeat", "state", "track"], "Vou repetir esta música."),
    ("repeat_all", ["repeat", "state", "context"], "Vou repetir tudo."),
    ("repeat_off", ["repeat", "state", "off"], "Parei de repetir."),
    ("restart", ["seek", "position_ms", "0"], "Voltei para o começo."),
];
const EMPTY: &str = "Não tem nada na fila.";
/// It has no way to take anything out of the queue.
const NO_CLEAR: &str = "O Spotify não me deixa tirar músicas da fila. Isso só dá para fazer no aplicativo dele.";
const NO_LEVEL: &str = "Diga o volume, de 0 a 100.";
const NO_NAME: &str = "Que nome a playlist vai ter?";
const WHICH_LIST: &str = "Em qual playlist?";
/// How what has a name starts, and what the model reads instead. Empty: there is only a number in it, and it reads it.
const NAMED: [(&str, &str); 14] = [
    ("Avancei ", ""),
    ("Voltei ", ""),
    ("Volume do Spotify em ", ""),
    ("Pus na fila: ", "Pus na fila."),
    ("Pus na fila o álbum ", "Pus na fila o álbum inteiro."),
    ("Só consegui pôr na fila ", "Só consegui pôr na fila uma parte do álbum."),
    ("Depois vem ", "Falei o nome da próxima, mas não guardo esse nome."),
    ("Curti ", "Curti a música."),
    ("Tirei das curtidas: ", "Tirei a música das curtidas."),
    ("Agora toca em ", "Passei a música para o outro aparelho."),
    ("Não achei esse aparelho", "Não achei esse aparelho, e disse quais o Spotify vê."),
    ("Pus na playlist ", "Pus a música na playlist."),
    ("Criei a playlist ", "Criei a playlist."),
    // after the others that start like it
    ("Pus ", "Pus as músicas na fila."),
];

/// What the model may read of what `more` said.
pub fn read(said: &str) -> &str {
    let fixed = [EMPTY, NO_CLEAR, NO_LEVEL, NO_NAME, WHICH_LIST].contains(&said) || ORDERS.iter().any(|o| o.2 == said);
    if fixed || super::spotify::is_ours(said) {
        return said;
    }
    match NAMED.iter().find(|(start, _)| said.starts_with(start)) {
        Some((_, "")) => said,
        Some((_, read)) => read,
        None => "Feito.",
    }
}

/// What was asked for, as the tool has it.
#[derive(Default)]
pub struct Wish<'a> {
    pub action: &'a str,
    pub query: &'a str,
    pub playlist: &'a str,
    pub amount: Option<u64>,
}

/// What is playing, or paused, in any of the user's devices.
struct Now {
    uri: String,
    name: String,
    at_ms: u64,
    playing: bool,
    /// None: it cannot be changed.
    volume: Option<u64>,
}

/// One of the user's playlists.
struct List {
    name: String,
    uri: String,
    id: String,
}

/// "Vento - Ao Vivo" and "Vento (Demo)" are "vento".
pub(super) fn bare(name: &str) -> String {
    plain(name.split([',', '-', '(']).next().unwrap_or_default())
}

fn any(n: usize) -> usize {
    u64::from_le_bytes(vault::random()) as usize % n
}

pub(super) fn shuffle<T>(all: &mut [T]) {
    for i in (1..all.len()).rev() {
        all.swap(i, any(i + 1));
    }
}

/// Other pages at once, to come after the first songs: when they are over, Spotify goes back to the first one. It is no trouble
/// if they do not come.
fn more(songs: &mut Vec<(String, String)>, page: impl Fn() -> Result<Vec<(String, String)>, Trouble> + Sync) {
    const PAGES_MORE: usize = 4;
    let found: Vec<_> = std::thread::scope(|scope| {
        let all: Vec<_> = (0..PAGES_MORE).map(|_| scope.spawn(&page)).collect();
        all.into_iter().filter_map(|t| t.join().ok()?.ok()).flatten().collect()
    });
    for song in found {
        if !songs.iter().any(|s| s.0 == song.0) {
            songs.push(song);
        }
    }
}

/// What goes with a mood, or nothing if a genre was said.
fn genres(style: &str) -> &'static [&'static str] {
    const FILLERS: [&str; 14] =
        ["musica", "musicas", "algo", "coisa", "alguma", "uma", "um", "bem", "mais", "para", "pra", "de", "a", "o"];
    const MOODS: [(&[&str], &[&str]); 6] = [
        (&["calm", "tranquil", "relax", "suave", "leve", "lent"], &["chill", "acoustic", "mpb"]),
        (&["dormir", "sono"], &["sleep", "ambient", "chill"]),
        (&["estud", "foco", "concentr", "trabalh"], &["lo-fi", "study", "ambient"]),
        (&["trist"], &["sad", "blues", "acoustic"]),
        (&["animad", "agitad", "feliz", "alegre", "festa", "danc"], &["dance", "party", "pop"]),
        (&["romantic", "amor"], &["romance", "r&b", "soul"]),
    ];
    let style = plain(style);
    let Some(first) = style.split_whitespace().find(|w| !FILLERS.contains(w)) else { return &[] };
    MOODS.iter().find(|(said, _)| said.iter().any(|m| first.starts_with(m))).map_or(&[], |(_, genres)| genres)
}

/// "Rock dos anos 80" is "rock", and what the search calls these years.
fn years(style: &str) -> (String, String) {
    static YEARS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\s*\b(d[eo]s? )?anos ((19|20)?(\d)0|[a-z]+)\b").unwrap());
    let Some(found) = YEARS.captures(style) else { return (style.trim().into(), String::new()) };
    let Some(decade) = number(&plain(&found[2])).filter(|n| n % 10 == 0) else { return (style.trim().into(), String::new()) };
    let first = match decade {
        1900.. => decade,
        30..=90 => 1900 + decade,
        _ => 2000 + decade,
    };
    (YEARS.replace(style, "").trim().into(), format!("year:{first}-{}", first + 9))
}

/// "Vento, de Fulano", of a song or of an episode.
fn named(item: &Value) -> Option<String> {
    let name = shown(item["name"].as_str().filter(|n| !n.trim().is_empty())?);
    let by = item["artists"][0]["name"].as_str().or(item["show"]["name"].as_str()).map(shown).unwrap_or_default();
    Some(if by.is_empty() { name } else { format!("{name}, de {by}") })
}

/// Whether it is about the one that is playing.
fn is_this(query: &str) -> bool {
    static THIS: LazyLock<Regex> = LazyLock::new(|| {
        let which = "( (atual|que (esta|ta) tocando|de agora))?";
        Regex::new(&format!("^((((a|ess[ae]|est[ae]) )?(musica|faixa|cancao)|ess[ae]|est[ae]|isso|a atual){which})?$")).unwrap()
    });
    THIS.is_match(&plain(query))
}

/// The one of these names that was said: with all of the words, or else with `least` of them. The shortest of the best.
fn which<'a>(names: impl Iterator<Item = &'a str>, said: &str, least: f64) -> Option<usize> {
    const NOISE: [&str; 6] = ["minha", "meu", "playlist", "lista", "musicas", "chamada"];
    let mut asked = words(said);
    if asked.iter().any(|w| !NOISE.contains(&w.as_str())) {
        asked.retain(|w| !NOISE.contains(&w.as_str()));
    }
    let mut best: Option<(f64, usize, usize)> = None;
    for (i, name) in names.enumerate() {
        let name = words(name);
        let part = asked.iter().filter(|w| name.contains(*w)).count() as f64 / asked.len().max(1) as f64;
        if part > 0.0 && part >= least && best.is_none_or(|(p, len, _)| part > p || part == p && name.len() < len) {
            best = Some((part, name.len(), i));
        }
    }
    best.map(|(_, _, i)| i)
}

/// The device that was said, by its name or by what it is, or the names of all of them.
fn where_to(devices: &Value, said: &str, here: &str) -> Result<(String, String), Vec<String>> {
    const TYPES: [(&str, &[&str]); 7] = [
        ("smartphone", &["celular", "telefone", "iphone", "smartphone"]),
        ("tablet", &["tablet", "ipad"]),
        ("computer", &["computador", "pc", "notebook", "aqui"]),
        ("tv", &["tv", "televisao"]),
        ("speaker", &["caixa", "caixinha", "som", "alexa", "echo"]),
        ("automobile", &["carro"]),
        ("gameconsole", &["videogame", "console", "playstation", "xbox"]),
    ];
    let all: Vec<(&str, String, String)> = devices["devices"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|d| d["is_restricted"] != true)
        .filter_map(|d| {
            let kind = d["type"].as_str().unwrap_or_default().to_lowercase().replace([' ', '_'], "");
            Some((d["id"].as_str()?, d["name"].as_str()?.to_string(), kind))
        })
        .collect();
    let asked = words(said);
    let kinds: Vec<&str> =
        TYPES.iter().filter(|(_, names)| names.iter().any(|n| asked.contains(*n))).map(|(kind, _)| *kind).collect();
    let of_kind = || all.iter().filter(|d| kinds.contains(&d.2.as_str()));
    let found = which(all.iter().map(|d| d.1.as_str()), said, 1.0)
        .map(|i| &all[i])
        .or_else(|| of_kind().find(|d| d.1.eq_ignore_ascii_case(here)))
        .or_else(|| of_kind().next())
        .or_else(|| which(all.iter().map(|d| d.1.as_str()), said, 0.5).map(|i| &all[i]));
    match found {
        Some((id, name, _)) => Ok((id.to_string(), shown(name))),
        None => Err(all.iter().map(|d| shown(&d.1)).collect()),
    }
}

impl Spotify {
    /// An order to whatever is playing.
    fn order(&self, machine: &dyn Machine, method: &str, path: &str, fields: &[(&str, &str)]) -> Result<(), Trouble> {
        let path = if fields.is_empty() { path.to_string() } else { format!("{path}?{}", form(fields)) };
        match self.call(machine, method, &path, None) {
            // no device is on
            Err(Trouble::Other(404)) => Err(Trouble::Quiet),
            end => end.map(|_| ()),
        }
    }

    fn now(&self, machine: &dyn Machine) -> Result<Now, Trouble> {
        let v = self.call(machine, "GET", "/me/player?additional_types=track%2Cepisode", None)?;
        let item = &v["item"];
        let (Some(uri), Some(name)) = (item["uri"].as_str(), named(item)) else { return Err(Trouble::Quiet) };
        Ok(Now {
            uri: uri.into(),
            name,
            at_ms: v["progress_ms"].as_u64().unwrap_or(0),
            playing: v["is_playing"] == true,
            volume: v["device"]["volume_percent"].as_u64().filter(|_| v["device"]["supports_volume"] != false),
        })
    }

    /// The song that was said, or the one that is playing: its address and its name.
    fn song(&self, machine: &dyn Machine, query: &str) -> Result<(String, String), Trouble> {
        if is_this(query) {
            return self.now(machine).map(|now| (now.uri, now.name));
        }
        let query: String = query.chars().take(200).collect();
        let found = choose(&self.search(machine, &query, "track")?, &query, "song").ok_or(Trouble::Nothing)?;
        Ok((found.uri.clone(), found.named()))
    }

    /// The pieces of a long list of the user's, until its end.
    fn all(&self, machine: &dyn Machine, path: &str) -> Result<Vec<Value>, Trouble> {
        self.pages(machine, &format!("{path}?"), PAGE, PAGES)
    }

    fn pages(&self, machine: &dyn Machine, path: &str, size: usize, most: usize) -> Result<Vec<Value>, Trouble> {
        let mut out = Vec::new();
        for page in 0..most {
            let v = self.call(machine, "GET", &format!("{path}limit={size}&offset={}", page * size), None)?;
            let Some(items) = v["items"].as_array() else { break };
            out.extend(items.iter().cloned());
            if items.len() < size {
                break;
            }
        }
        Ok(out)
    }

    fn lists(&self, machine: &dyn Machine) -> Result<Vec<List>, Trouble> {
        let text = |v: &Value| v.as_str().map(String::from);
        let all = self.all(machine, "/me/playlists")?;
        Ok(all
            .iter()
            .filter_map(|v| Some(List { name: text(&v["name"])?, uri: text(&v["uri"])?, id: text(&v["id"])? }))
            .collect())
    }

    /// One of the user's own, which has all of the words. With no permission to look, there is none.
    pub(super) fn own_list(&self, machine: &dyn Machine, said: &str) -> Option<Found> {
        self.allowed(machine).ok()?;
        let mut all = self.lists(machine).ok()?;
        let list = all.swap_remove(which(all.iter().map(|l| l.name.as_str()), said, 1.0)?);
        Some(Found::list(list.uri, &list.name))
    }

    /// The addresses of the songs that the user likes ("liked") or listens to the most ("top"), and what to say.
    pub(super) fn songs(&self, machine: &dyn Machine, kind: &str) -> Result<(Vec<String>, String), Trouble> {
        self.allowed(machine)?;
        let liked = kind == "liked";
        let all = if liked {
            self.all(machine, "/me/tracks")?
        } else {
            let top = self.call(machine, "GET", &format!("/me/top/tracks?limit={PAGE}"), None)?;
            top["items"].as_array().cloned().unwrap_or_default()
        };
        let uri = |v: &Value| if liked { &v["track"]["uri"] } else { &v["uri"] }.as_str().map(String::from);
        let uris: Vec<String> = all.iter().filter_map(uri).collect();
        let said = match uris.len() {
            0 => return Err(Trouble::NoSongs),
            n if liked && n >= PAGE * PAGES => format!("Tocando as suas {n} curtidas mais recentes."),
            _ if liked => "Tocando as suas músicas curtidas.".into(),
            _ => "Tocando as que você mais ouve.".into(),
        };
        Ok((uris, said))
    }

    /// Songs that the user likes, or listens to the most, in any order: their addresses and names.
    pub(super) fn some_of(&self, machine: &dyn Machine, kind: &str) -> Result<Vec<(String, String)>, Trouble> {
        self.allowed(machine)?;
        let mut all = if kind == "liked" {
            let page = |at: usize| self.call(machine, "GET", &format!("/me/tracks?limit={PAGE}&offset={at}"), None);
            let first = page(0)?;
            // from all of them, and not only from the last ones
            match any((first["total"].as_u64().unwrap_or(0) as usize).saturating_sub(PAGE) + 1) {
                0 => first,
                at => page(at)?,
            }
        } else {
            self.call(machine, "GET", &format!("/me/top/tracks?limit={PAGE}"), None)?
        };
        let song = |v: Value| {
            let song = if kind == "liked" { &v["track"] } else { &v };
            Some((song["uri"].as_str()?.to_string(), named(song)?))
        };
        let items = all["items"].as_array_mut().map(std::mem::take).unwrap_or_default();
        let mut songs: Vec<_> = items.into_iter().filter_map(song).collect();
        shuffle(&mut songs);
        if songs.is_empty() { Err(Trouble::NoSongs) } else { Ok(songs) }
    }

    /// The last episode of a podcast: what to send, from the best to the simplest, and what to say.
    pub(super) fn episode(&self, machine: &dyn Machine, query: &str) -> Result<(Vec<Value>, String), Trouble> {
        let shows = self.search(machine, query, "show")?;
        let show = choose(&shows, query, "podcast").ok_or(Trouble::Nothing)?;
        let id = show.uri.rsplit(':').next().unwrap_or_default();
        let all = self.call(machine, "GET", &format!("/shows/{}/episodes?limit=20", encode(id)), None)?;
        // the order that they come in is not documented. Of the same day, the first
        let date = |e: &&Value| e["release_date"].as_str().unwrap_or_default().to_string();
        let episodes = all["items"].as_array().into_iter().flatten().filter(|e| e["uri"].is_string());
        let last = episodes.rev().max_by_key(date).ok_or(Trouble::Nothing)?;
        let bodies = vec![json!({"uris": [last["uri"]]}), json!({"context_uri": show.uri, "offset": {"uri": last["uri"]}})];
        let name = shown(last["name"].as_str().unwrap_or_default());
        Ok((bodies, format!("Tocando {name}, de {}.", show.name)))
    }

    /// The songs of an album, in their order.
    fn songs_in(&self, machine: &dyn Machine, album: &str) -> Result<Vec<Value>, Trouble> {
        let id = encode(album.rsplit(':').next().unwrap_or_default());
        let all = self.call(machine, "GET", &format!("/albums/{id}/tracks?limit={PAGE}"), None)?;
        Ok(all["items"].as_array().cloned().unwrap_or_default())
    }

    /// All of an album, in its order. Spotify takes them one by one.
    fn queue_album(&self, machine: &dyn Machine, query: &str) -> Result<String, Trouble> {
        let query: String = query.chars().take(200).collect();
        let album = if is_this_album(&query) {
            self.album_now(machine)?
        } else {
            choose(&self.search(machine, &query, "album")?, &query, "album").ok_or(Trouble::Nothing)?
        };
        let songs = self.songs_in(machine, &album.uri)?;
        let uris: Vec<&str> = songs.iter().filter_map(|s| s["uri"].as_str()).collect();
        if uris.is_empty() {
            return Err(Trouble::Nothing);
        }
        match self.enqueue(machine, &uris)? {
            done if done < uris.len() => {
                Ok(format!("Só consegui pôr na fila {done} das {} músicas do álbum {}.", uris.len(), album.named()))
            }
            _ => Ok(format!("Pus na fila o álbum {}.", album.named())),
        }
    }

    /// One by one, until one fails: how many went in. If none did, why.
    fn enqueue(&self, machine: &dyn Machine, uris: &[&str]) -> Result<usize, Trouble> {
        for (done, uri) in uris.iter().enumerate() {
            match self.order(machine, "POST", "/me/player/queue", &[("uri", uri)]) {
                Err(e) if done == 0 => return Err(e),
                Err(_) => return Ok(done),
                Ok(()) => {}
            }
        }
        Ok(uris.len())
    }

    /// Any songs of an artist, by their addresses and names, from at least so many of the albums.
    fn draw(&self, machine: &dyn Machine, artist: &str, many: usize, least: usize) -> Result<Vec<(String, String)>, Trouble> {
        let mut songs = self.all_drawn(machine, artist, many, least)?;
        songs.truncate(many);
        Ok(songs)
    }

    /// The same, with all that came in these albums.
    fn all_drawn(
        &self,
        machine: &dyn Machine,
        artist: &str,
        many: usize,
        least: usize,
    ) -> Result<Vec<(String, String)>, Trouble> {
        const SHORT_MS: u64 = 60_000;
        let id = encode(artist.rsplit(':').next().unwrap_or_default());
        let path = format!("/artists/{id}/albums?include_groups=album%2Csingle&");
        let mut albums = self.pages(machine, &path, ARTIST_PAGE, if least > 1 { PAGES } else { 1 })?;
        albums.retain(|a| a["uri"].is_string());
        let (mut songs, mut titles, mut seen) = (Vec::new(), Vec::new(), 0);
        while !albums.is_empty() && (seen < least || songs.len() < many) {
            let album = albums.swap_remove(any(albums.len()));
            seen += 1;
            for song in self.songs_in(machine, album["uri"].as_str().unwrap_or_default())? {
                let title = bare(song["name"].as_str().unwrap_or_default());
                let long = song["duration_ms"].as_u64().is_none_or(|ms| ms >= SHORT_MS);
                let (Some(uri), Some(name)) = (song["uri"].as_str(), named(&song)) else { continue };
                if long && !titles.contains(&title) {
                    songs.push((uri.to_string(), name));
                    titles.push(title);
                }
            }
        }
        shuffle(&mut songs);
        Ok(songs)
    }

    fn queue_artist(&self, machine: &dyn Machine, query: &str, many: usize) -> Result<String, Trouble> {
        const ALBUMS: usize = 3;
        let query: String = query.chars().take(200).collect();
        let who = choose(&self.search(machine, &query, "artist")?, &query, "artist").ok_or(Trouble::Nothing)?;
        let songs = self.draw(machine, &who.uri, many, ALBUMS)?;
        if songs.is_empty() {
            return Err(Trouble::Nothing);
        }
        let done = self.enqueue(machine, &songs.iter().map(|s| s.0.as_str()).collect::<Vec<_>>())?;
        Ok(format!("Pus {done} {} de {} na fila.", if done == 1 { "música" } else { "músicas" }, who.name))
    }

    /// Songs that nobody named. `style`: of a genre, if it is not empty. `mine`: each one of an artist that the user listens to, or else of anybody.
    fn queue_any(&self, machine: &dyn Machine, many: usize, mine: bool, style: &str) -> Result<String, Trouble> {
        let artists = if mine { self.artists(machine)? } else { Vec::new() };
        let (mut left, mut songs) = (Vec::new(), Vec::<(String, String)>::new());
        // some artist or year may have nothing, and more may be asked for than there are artists
        for _ in 0..many * 2 {
            if songs.len() == many {
                break;
            }
            let new = if !style.is_empty() {
                let mut new = self.of_style(machine, style)?.1;
                new.retain(|n| !songs.iter().any(|s| s.0 == n.0));
                // the rest of them, but for the last, which is for below
                let last = new.pop();
                songs.extend(new.into_iter().take(many - songs.len() - 1));
                last
            } else if mine {
                if left.is_empty() {
                    left = artists.clone();
                }
                let artist = left.swap_remove(any(left.len()));
                self.draw(machine, &artist, 1, 1)?.pop()
            } else {
                self.anything(machine)?.pop()
            };
            songs.extend(new.filter(|n| !songs.iter().any(|s| s.0 == n.0)));
        }
        if songs.is_empty() {
            return Err(Trouble::Nothing);
        }
        let done = self.enqueue(machine, &songs.iter().map(|s| s.0.as_str()).collect::<Vec<_>>())?;
        Ok(match done {
            1 => format!("Pus na fila: {}.", songs[0].1),
            _ if mine => format!("Pus {done} músicas na fila, de artistas que você ouve."),
            _ if !style.is_empty() => format!("Pus {done} músicas desse gênero na fila."),
            _ => format!("Pus {done} músicas aleatórias na fila."),
        })
    }

    /// The ones that the user listens to the most.
    fn artists(&self, machine: &dyn Machine) -> Result<Vec<String>, Trouble> {
        self.allowed(machine)?;
        let top = self.call(machine, "GET", &format!("/me/top/artists?limit={PAGE}"), None)?;
        let uri = |a: &Value| a["uri"].as_str().map(String::from);
        let all: Vec<String> = top["items"].as_array().into_iter().flatten().filter_map(uri).collect();
        if all.is_empty() { Err(Trouble::NoSongs) } else { Ok(all) }
    }

    /// The same, to play now: the one that was asked for, and some more like it to come after.
    pub(super) fn play_any(&self, machine: &dyn Machine, mine: bool) -> Result<(Vec<String>, String), Trouble> {
        let mut songs = Vec::new();
        for _ in 0..3 {
            songs = if mine { self.of_each(machine)? } else { self.anything(machine)? };
            if !songs.is_empty() {
                break;
            }
        }
        let said = format!("Tocando {}.", songs.first().ok_or(Trouble::Nothing)?.1);
        if !mine {
            more(&mut songs, || self.anything(machine));
        }
        Ok((songs.into_iter().map(|s| s.0).collect(), said))
    }

    /// Songs of some artists that the user listens to, one of each and then again: never two in a row of the same one.
    fn of_each(&self, machine: &dyn Machine) -> Result<Vec<(String, String)>, Trouble> {
        const ARTISTS: usize = 10;
        const EACH: usize = 5;
        /// Looked up at once: one by one, the music would take seconds to start.
        const TOGETHER: usize = 4;
        let mut artists = self.artists(machine)?;
        shuffle(&mut artists);
        artists.truncate(ARTISTS);
        let mut of_them: Vec<Vec<(String, String)>> = Vec::new();
        let mut trouble = None;
        for some in artists.chunks(TOGETHER) {
            let found: Vec<_> = std::thread::scope(|scope| {
                let all: Vec<_> = some.iter().map(|a| scope.spawn(|| self.all_drawn(machine, a, 1, 1))).collect();
                all.into_iter().map(|t| t.join().unwrap_or(Err(Trouble::Other(0)))).collect()
            });
            for one in found {
                match one {
                    Ok(mut new) => {
                        // two of them may have made a song together
                        new.retain(|n| !of_them.iter().flatten().any(|s| s.0 == n.0));
                        of_them.push(new);
                    }
                    Err(e) => trouble = Some(e),
                }
            }
            // it may have been asked to wait
            if trouble.is_some() {
                break;
            }
        }
        let mut songs = Vec::new();
        for i in 0..EACH {
            let round: Vec<_> = of_them.iter().filter_map(|s| s.get(i).cloned()).collect();
            if i > 0 && round.len() < 2 {
                break;
            }
            songs.extend(round);
        }
        match trouble {
            Some(e) if songs.is_empty() => Err(e),
            _ => Ok(songs),
        }
    }

    /// Songs of any year, in any order. Spotify has no draw of its own: they are from what its search brings.
    fn anything(&self, machine: &dyn Machine) -> Result<Vec<(String, String)>, Trouble> {
        const FIRST: usize = 1960;
        const YEAR_S: u64 = 31_556_952;
        let now = std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_secs());
        let last = (1970 + (now / YEAR_S) as usize).max(FIRST);
        self.drawn(machine, &format!("year:{}", FIRST + any(last - FIRST + 1)))
    }

    /// Songs of a style, by what Spotify says that each one is. "Samba antigo" is of "samba".
    /// With the search that found them.
    fn of_style(&self, machine: &dyn Machine, style: &str) -> Result<(String, Vec<(String, String)>), Trouble> {
        let (style, years) = years(style);
        // nothing is of the genre "calmo"
        for name in genres(&style) {
            let query = format!("genre:\"{name}\" {years}").trim_end().to_string();
            let songs = self.drawn(machine, &query)?;
            if !songs.is_empty() {
                return Ok((query, songs));
            }
        }
        let mut words: Vec<&str> = style.split_whitespace().collect();
        while !words.is_empty() {
            let name = words.join(" ");
            // it may be written with no accents
            let mut names = vec![name.clone(), plain(&name)];
            names.dedup();
            for name in names {
                let query = format!("genre:\"{name}\" {years}").trim_end().to_string();
                let songs = self.drawn(machine, &query)?;
                if !songs.is_empty() {
                    return Ok((query, songs));
                }
            }
            words.pop();
        }
        Err(Trouble::NoStyle)
    }

    /// One to play now, and some more like it to come after.
    pub(super) fn play_style(&self, machine: &dyn Machine, style: &str) -> Result<(Vec<String>, String), Trouble> {
        let (query, mut songs) = self.of_style(machine, style)?;
        let said = format!("Tocando {}.", songs[0].1);
        more(&mut songs, || self.drawn(machine, &query));
        Ok((songs.into_iter().map(|s| s.0).collect(), said))
    }

    /// Some of what a search brings, from any of its first pages and in any order.
    fn drawn(&self, machine: &dyn Machine, query: &str) -> Result<Vec<(String, String)>, Trouble> {
        const DEEP: usize = 20;
        // the last ones may be empty
        for page in [any(DEEP), 0] {
            let offset = (page * ARTIST_PAGE).to_string();
            let path = format!("/search?{}", form(&[("q", query), ("type", "track"), ("limit", "10"), ("offset", &offset)]));
            let found = self.call(machine, "GET", &path, None)?;
            let song = |s: &Value| Some((s["uri"].as_str()?.to_string(), named(s)?));
            let mut songs: Vec<_> = found["tracks"]["items"].as_array().into_iter().flatten().filter_map(song).collect();
            if !songs.is_empty() {
                shuffle(&mut songs);
                return Ok(songs);
            }
            if found["tracks"]["total"] == 0 {
                break;
            }
        }
        Ok(Vec::new())
    }

    /// Any track of an album: its place and its name. Not one that `known` says that the user has named, if there is another.
    pub(super) fn any_of(
        &self,
        machine: &dyn Machine,
        album: &str,
        known: &dyn Fn(&str) -> bool,
    ) -> Result<(u64, String), Trouble> {
        let all = self.songs_in(machine, album)?;
        let all: Vec<(u64, &str)> = (1..).zip(&all).filter_map(|(i, s)| Some((i, s["name"].as_str()?))).collect();
        let mut new: Vec<_> = all.iter().filter(|s| !known(s.1)).collect();
        if new.is_empty() {
            new = all.iter().collect();
        }
        if new.is_empty() {
            return Err(Trouble::Nothing);
        }
        let (track, name) = new[any(new.len())];
        Ok((*track, shown(name)))
    }

    /// The newest song of an artist, or one that is not among the best known: what to send, and what to say. The model makes
    /// them up, and Spotify says how popular something is only by what the search brings first.
    pub(super) fn song_of(&self, machine: &dyn Machine, query: &str, newest: bool) -> Result<(Vec<Value>, String), Trouble> {
        const SHORT_MS: u64 = 60_000;
        let who = choose(&self.search(machine, query, "artist")?, query, "artist").ok_or(Trouble::Nothing)?;
        let id = encode(who.uri.rsplit(':').next().unwrap_or_default());
        let albums = |groups: &str, pages: usize| {
            let mut all = self.pages(machine, &format!("/artists/{id}/albums?include_groups={groups}&"), ARTIST_PAGE, pages)?;
            all.retain(|a| a["uri"].is_string());
            Ok(all)
        };
        let songs = |album: &Value| {
            let mut all = self.songs_in(machine, album["uri"].as_str().unwrap_or_default())?;
            all.retain(|s| s["uri"].is_string() && s["name"].is_string());
            Ok(all)
        };
        let found = |album: &Value, song: &Value| {
            let name = shown(song["name"].as_str().unwrap_or_default());
            let bodies =
                vec![json!({"context_uri": album["uri"], "offset": {"uri": song["uri"]}}), json!({"uris": [song["uri"]]})];
            Ok((bodies, format!("Tocando {name}, {}de {}.", if newest { "a mais nova " } else { "" }, who.name)))
        };
        if newest {
            // the order that they come in is not documented
            let all = albums("album%2Csingle", PAGES)?;
            let last = all.iter().max_by_key(|a| a["release_date"].as_str().unwrap_or_default()).ok_or(Trouble::Nothing)?;
            return found(last, songs(last)?.first().ok_or(Trouble::Nothing)?);
        }
        let title = |s: &Value| bare(s["name"].as_str().unwrap_or_default());
        let path =
            format!("/search?{}", form(&[("q", &format!("artist:\"{}\"", who.name)), ("type", "track"), ("limit", "10")]));
        let known = self.call(machine, "GET", &path, None)?;
        let known: Vec<String> = known["tracks"]["items"].as_array().into_iter().flatten().map(title).collect();
        let mut all = albums("album", 1)?;
        if all.is_empty() {
            all = albums("single", 1)?;
        }
        for _ in 0..all.len().min(3) {
            let album = all.swap_remove(any(all.len()));
            let mut songs = songs(&album)?;
            songs.retain(|s| !known.contains(&title(s)) && s["duration_ms"].as_u64().is_none_or(|ms| ms >= SHORT_MS));
            if !songs.is_empty() {
                return found(&album, &songs[any(songs.len())]);
            }
        }
        Err(Trouble::Nothing)
    }

    pub fn more(&self, machine: &dyn Machine, wish: &Wish) -> Result<String, Trouble> {
        let set = |[what, key, value]: [&str; 3]| self.order(machine, "PUT", &format!("/me/player/{what}"), &[(key, value)]);
        let (query, list) = (wish.query.trim(), wish.playlist.trim());
        if let Some((_, what, said)) = ORDERS.iter().find(|o| o.0 == wish.action) {
            return set(*what).map(|_| said.to_string());
        }
        Ok(match wish.action {
            "queue" => {
                if query.is_empty() {
                    return Err(Trouble::Nothing);
                }
                let (uri, name) = self.song(machine, query)?;
                self.order(machine, "POST", "/me/player/queue", &[("uri", &uri)])?;
                format!("Pus na fila: {name}.")
            }
            "queue_album" => return self.queue_album(machine, query),
            "queue_artist" => {
                let many = wish.amount.filter(|n| *n > 0).unwrap_or(SOME).min(MOST_QUEUED) as usize;
                return self.queue_artist(machine, query, many);
            }
            "queue_any" | "queue_for_me" => {
                let many = wish.amount.unwrap_or(1).clamp(1, MOST_QUEUED) as usize;
                return self.queue_any(machine, many, wish.action == "queue_for_me", "");
            }
            "queue_liked" => {
                let mut songs = self.some_of(machine, "liked")?;
                songs.truncate(wish.amount.unwrap_or(1).clamp(1, MOST_QUEUED) as usize);
                match self.enqueue(machine, &songs.iter().map(|s| s.0.as_str()).collect::<Vec<_>>())? {
                    1 => format!("Pus na fila: {}.", songs[0].1),
                    done => format!("Pus {done} das suas curtidas na fila."),
                }
            }
            "queue_style" if query.is_empty() => return Err(Trouble::Nothing),
            "queue_style" => {
                let many = wish.amount.unwrap_or(1).clamp(1, MOST_QUEUED) as usize;
                return self.queue_any(machine, many, false, query);
            }
            "clear_queue" => NO_CLEAR.into(),
            "next_up" => match named(&self.call(machine, "GET", "/me/player/queue", None)?["queue"][0]) {
                Some(name) => format!("Depois vem {name}."),
                None => EMPTY.into(),
            },
            "forward" | "back" => {
                let seconds = wish.amount.filter(|n| *n > 0).unwrap_or(SKIPS_S).min(24 * 3600);
                let (at, by, on) = (self.now(machine)?.at_ms, seconds * 1000, wish.action == "forward");
                set(["seek", "position_ms", &if on { at + by } else { at.saturating_sub(by) }.to_string()])?;
                let unit = if seconds == 1 { "segundo" } else { "segundos" };
                format!("{} {seconds} {unit}.", if on { "Avancei" } else { "Voltei" })
            }
            "volume" | "volume_up" | "volume_down" => {
                let to = match (wish.action, wish.amount) {
                    ("volume", None) => return Ok(NO_LEVEL.into()),
                    ("volume", Some(to)) => to,
                    (action, by) => {
                        let now = self.now(machine)?.volume.ok_or(Trouble::NoVolume)?;
                        moved(action == "volume_up", by, now as u32) as u64
                    }
                }
                .min(100);
                set(["volume", "volume_percent", &to.to_string()])?;
                format!("Volume do Spotify em {to}%.")
            }
            "move" => {
                let here = std::env::var("COMPUTERNAME").unwrap_or_default();
                match where_to(&self.call(machine, "GET", "/me/player/devices", None)?, query, &here) {
                    Ok((id, name)) => {
                        let body = json!({"device_ids": [id], "play": true});
                        self.call(machine, "PUT", "/me/player", Some(&body)).map_err(|e| match e {
                            Trouble::Other(404) => Trouble::Quiet,
                            e => e,
                        })?;
                        format!("Agora toca em {name}.")
                    }
                    Err(all) if all.is_empty() => return Err(Trouble::NoDevice),
                    Err(all) => format!("Não achei esse aparelho. O Spotify vê: {}.", all.join(", ")),
                }
            }
            "like" | "unlike" => {
                self.allowed(machine)?;
                let ((uri, name), like) = (self.song(machine, query)?, wish.action == "like");
                self.order(machine, if like { "PUT" } else { "DELETE" }, "/me/library", &[("uris", &uri)])?;
                if like { format!("Curti {name}.") } else { format!("Tirei das curtidas: {name}.") }
            }
            "add_to_playlist" => {
                self.allowed(machine)?;
                // "põe essa na Treino", with the name in the wrong place
                let (query, list) = if list.is_empty() { ("", query) } else { (query, list) };
                if is_this(list) {
                    return Ok(WHICH_LIST.into());
                }
                let mut all = self.lists(machine)?;
                let found = which(all.iter().map(|l| l.name.as_str()), list, 0.5).ok_or(Trouble::NoList)?;
                let (list, (uri, name)) = (all.swap_remove(found), self.song(machine, query)?);
                let path = format!("/playlists/{}/items", encode(&list.id));
                self.call(machine, "POST", &path, Some(&json!({"uris": [uri]}))).map_err(|e| match e {
                    Trouble::NotNow | Trouble::Refused => Trouble::NotYours,
                    e => e,
                })?;
                format!("Pus na playlist {}: {name}.", shown(&list.name))
            }
            "create_playlist" => {
                self.allowed(machine)?;
                let name: String = if list.is_empty() { query } else { list }.chars().take(100).collect();
                if name.is_empty() {
                    return Ok(NO_NAME.into());
                }
                self.call(machine, "POST", "/me/playlists", Some(&json!({"name": name, "public": false})))?;
                format!("Criei a playlist {}.", shown(&name))
            }
            _ => return Err(Trouble::Nothing),
        })
    }

    /// When nothing plays in this computer, it may be in another device, where the user sent it.
    pub fn away(&self, machine: &dyn Machine, action: &str) -> Result<String, Trouble> {
        let now = self.now(machine)?;
        let done = |method: &str, what: &str, said: &str| {
            self.order(machine, method, &format!("/me/player/{what}"), &[]).map(|_| said.to_string())
        };
        match action {
            "info" => Ok(format!("{} {}.", if now.playing { "Está tocando" } else { "Está pausada:" }, now.name)),
            "play" if now.playing => Ok(ALREADY.into()),
            "play" => done("PUT", "play", GOES_ON),
            _ if !now.playing => Err(Trouble::Quiet),
            "pause" => done("PUT", "pause", PAUSED),
            "next" => done("POST", "next", NEXT),
            "previous" => done("POST", "previous", PREVIOUS),
            _ => Err(Trouble::Nothing),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_one_that_is_playing() {
        for query in ["", "essa", "Essa música", "a música atual", "a música que está tocando", "isso"] {
            assert!(is_this(query), "{query}");
        }
        for query in ["Essa Moça Inventada", "Rio Claro", "música de dormir", "a"] {
            assert!(!is_this(query), "{query}");
        }
    }

    #[test]
    fn a_playlist_by_its_name() {
        let names = ["Treino pesado", "Treino", "Para estudar", "Playlist"];
        let find = |said: &str, least: f64| which(names.into_iter(), said, least).map(|i| names[i]);
        assert_eq!(find("treino", 1.0), Some("Treino"));
        assert_eq!(find("minha playlist de treino pesado", 1.0), Some("Treino pesado"));
        assert_eq!(find("Estudar", 1.0), Some("Para estudar"));
        assert_eq!((find("treino leve", 1.0), find("treino leve", 0.5)), (None, Some("Treino")));
        assert_eq!((find("viagem", 0.5), find("", 0.5), find("playlist", 1.0)), (None, None, Some("Playlist")));
    }

    #[test]
    fn a_device_by_its_name_or_by_what_it_is() {
        let one = |id: &str, name: &str, kind: &str| json!({"id": id, "name": name, "type": kind});
        let all = json!({"devices": [
            one("1", "SALA", "Computer"), one("2", "Mesa", "Computer"), one("3", "Aparelho X", "Smartphone"),
            one("4", "Cozinha", "Speaker"), {"id": "5", "name": "Quarto", "type": "TV", "is_restricted": true},
        ]});
        for (said, id) in [
            ("celular", "3"),
            ("o meu celular", "3"),
            ("computador", "2"),
            ("sala", "1"),
            ("caixa de som", "4"),
            ("cozinha", "4"),
            ("caixa da cozinha", "4"),
            ("aparelho x", "3"),
        ] {
            assert_eq!(where_to(&all, said, "MESA").unwrap().0, id, "{said}");
        }
        for said in ["tv", "quarto", "", "carro"] {
            assert_eq!(where_to(&all, said, "MESA").unwrap_err(), ["SALA", "Mesa", "Aparelho X", "Cozinha"], "{said}");
        }
    }

    #[test]
    fn the_genres_of_a_mood() {
        for (said, first) in [
            ("calmo", Some("chill")),
            ("música para estudar", Some("lo-fi")),
            ("samba", None),
            ("rock calmo", None),
            ("", None),
        ] {
            assert_eq!(genres(said).first().copied(), first, "{said}");
        }
    }

    #[test]
    fn the_years_of_a_style() {
        for (said, style, when) in [
            ("rock dos anos 80", "rock", "year:1980-1989"),
            ("Anos noventa", "", "year:1990-1999"),
            ("pop de anos 2000", "pop", "year:2000-2009"),
            ("samba", "samba", ""),
            ("rock de muitos anos atrás", "rock de muitos anos atrás", ""),
        ] {
            assert_eq!(years(said), (style.to_string(), when.to_string()), "{said}");
        }
    }
}
