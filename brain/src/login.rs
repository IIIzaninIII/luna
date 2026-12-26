//! `luna_brain --spotify CLIENT_ID`: the user logs in to Spotify in the browser, and what comes back goes to the Credential
//! Manager. There is no secret of the app in it (it is the PKCE of OAuth), and Luna never sees the password.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use luna_common::vault::{self, Access};
use luna_common::{note, send};
use serde_json::Value;

use crate::tools::{machine, spotify::TOKEN};
use crate::web::{self, Answer, Ask, FORM, form};

const LOGIN: &str = "https://accounts.spotify.com/authorize";
/// Spotify takes any port with PKCE, but the one that the user wrote there has less that can go wrong.
const PORT: u16 = 8817;
const GIVES_UP: Duration = Duration::from_secs(5 * 60);

type Web<'a> = &'a dyn Fn(&Ask) -> Result<Answer, String>;

fn base64(bytes: &[u8]) -> String {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let piece = |three: &[u8]| {
        let n = three.iter().fold(0u32, |n, b| n << 8 | u32::from(*b)) << (8 * (3 - three.len()));
        (0..=three.len()).map(move |i| char::from(LETTERS[(n >> (18 - 6 * i)) as usize & 63])).collect::<String>()
    };
    bytes.chunks(3).map(piece).collect()
}

/// A Client ID is 32 digits in hexadecimal.
fn is_client(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

fn decode(text: &str) -> String {
    let (mut out, mut left) = (Vec::new(), text.as_bytes());
    while let Some((b, rest)) = left.split_first() {
        let code = (*b == b'%')
            .then(|| rest.get(..2).and_then(|h| u8::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok()))
            .flatten();
        out.push(code.unwrap_or(if *b == b'+' { b' ' } else { *b }));
        left = &rest[if code.is_some() { 2 } else { 0 }..];
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn field(query: &str, name: &str) -> Option<String> {
    query.split('&').filter_map(|f| f.split_once('=')).find(|(k, _)| *k == name).map(|(_, v)| decode(v))
}

/// The path that the browser asked for.
fn asked(stream: &TcpStream) -> Option<String> {
    stream.set_nonblocking(false).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(2))).ok()?;
    let mut line = String::new();
    // nobody else has so long an address
    BufReader::new(std::io::Read::take(stream, 8 << 10)).read_line(&mut line).ok()?;
    Some(line.strip_prefix("GET ")?.split(' ').next()?.into())
}

fn page(mut stream: &TcpStream, status: &str, text: &str) {
    let html = format!(
        "<!doctype html><html lang=\"pt-BR\"><meta charset=\"utf-8\"><title>Luna</title>\
         <body style=\"font: 20px system-ui; margin: 15vh auto; max-width: 30em; text-align: center\"><p>{text}</p>"
    );
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        html.len()
    );
    // the login does not depend on it
    let _ = stream.write_all((head + &html).as_bytes());
}

/// The error is one word, for the window to explain.
fn connect(
    client: &str,
    listener: &TcpListener,
    open: impl FnOnce(&str),
    web: Web,
    gives_up: Duration,
) -> Result<Access, &'static str> {
    let error = |e: std::io::Error| {
        note!("spotify: {e}");
        "port"
    };
    let address = format!("http://{}/callback", listener.local_addr().map_err(error)?);
    let (verifier, state) = (base64(&vault::random::<48>()), base64(&vault::random::<18>()));
    let challenge = base64(&vault::sha256(verifier.as_bytes()));
    let fields = [
        ("client_id", client),
        ("response_type", "code"),
        ("redirect_uri", &address),
        ("state", &state),
        ("scope", vault::SCOPES),
        ("code_challenge_method", "S256"),
        ("code_challenge", &challenge),
    ];
    open(&format!("{LOGIN}?{}", form(&fields)));
    listener.set_nonblocking(true).map_err(error)?;
    let start = Instant::now();
    while start.elapsed() < gives_up {
        let Ok((stream, _)) = listener.accept() else {
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        let path = asked(&stream).unwrap_or_default();
        // any page can send the browser here: only who knows the state comes from this login
        let Some(query) = path.strip_prefix("/callback?").filter(|q| field(q, "state").as_ref() == Some(&state)) else {
            page(&stream, "404 Not Found", "Não há nada aqui.");
            continue;
        };
        let end = match field(query, "code") {
            Some(code) => exchange(client, &address, &code, &verifier, web),
            None if field(query, "error").as_deref() == Some("access_denied") => Err("denied"),
            None => Err("refused"),
        };
        let text = if end.is_ok() {
            "Pronto! Pode fechar esta página e voltar para a Luna."
        } else {
            "Não deu certo. Volte para a Luna para ver o motivo."
        };
        page(&stream, "200 OK", text);
        return end;
    }
    Err("late")
}

fn exchange(client: &str, address: &str, code: &str, verifier: &str, web: Web) -> Result<Access, &'static str> {
    let fields = [
        ("grant_type", "authorization_code"),
        ("code", code),
        ("redirect_uri", address),
        ("client_id", client),
        ("code_verifier", verifier),
    ];
    let answer = web(&Ask { method: "POST", url: TOKEN, token: None, body: Some((FORM, &form(&fields))) }).map_err(|e| {
        note!("spotify: {e}");
        "offline"
    })?;
    let v: Value = serde_json::from_str(&answer.body).unwrap_or_default();
    match v["refresh_token"].as_str() {
        Some(refresh) if answer.status == 200 && !refresh.is_empty() => {
            // it only says which ones when they are not all that were asked for, or always: it may be either
            let scopes = v["scope"].as_str().unwrap_or(vault::SCOPES).into();
            Ok(Access { client: client.into(), refresh: refresh.into(), since: vault::now(), scopes })
        }
        _ => {
            note!("spotify: no token, {}", answer.status);
            Err("refused")
        }
    }
}

/// One line in stdout: {"spotify": "connected"}, or why not.
pub fn run(client: &str) -> Result<i32, String> {
    let client = client.trim();
    let end = if !is_client(client) {
        Err("client")
    } else {
        match TcpListener::bind(("127.0.0.1", PORT)).or_else(|_| TcpListener::bind("127.0.0.1:0")) {
            Ok(listener) => {
                let open = |url: &str| {
                    if let Err(e) = machine::explorer(url, true) {
                        note!("spotify: the browser: {e}");
                    }
                };
                connect(client, &listener, open, &web::send, GIVES_UP)
            }
            Err(e) => {
                note!("spotify: {e}");
                Err("port")
            }
        }
    };
    let end = end.and_then(|access| {
        vault::write(vault::SPOTIFY, &access).map_err(|e| {
            note!("spotify: {e}");
            "vault"
        })
    });
    send(&format!("{{\"spotify\": \"{}\"}}", end.err().unwrap_or("connected")))?;
    Ok(i32::from(end.is_err()))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::io::Read;

    use super::*;

    const CLIENT: &str = "0123456789abcdef0123456789ABCDEF";

    #[test]
    fn small_things() {
        assert_eq!(
            (base64(b"").as_str(), base64(b"f"), base64(b"fo"), base64(b"foo")),
            ("", "Zg".into(), "Zm8".into(), "Zm9v".into())
        );
        assert_eq!(base64(&[0xfb, 0xff, 0xfe]), "-__-");
        assert_eq!(base64(&vault::random::<48>()).len(), 64);
        assert_eq!((decode("a%20b+c%C3%A7%"), field("x=1&code=a%2Fb", "code")), ("a b cç%".into(), Some("a/b".into())));
        assert!(is_client(CLIENT) && !is_client("abc") && !is_client(&CLIENT.replace('0', "g")));
    }

    /// The browser goes to these paths, where STATE is the right one: what is written in each page, and the end.
    fn login(paths: &[&'static str], web: Web) -> (Vec<String>, Result<Access, &'static str>, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (to, paths) = (listener.local_addr().unwrap(), paths.to_vec());
        let (mut browser, mut opened) = (None, String::new());
        let open = |url: &str| {
            opened = url.into();
            let state = field(url.split_once('?').unwrap().1, "state").unwrap();
            browser = Some(std::thread::spawn(move || {
                let get = |path: &&str| {
                    let mut stream = TcpStream::connect(to).unwrap();
                    write!(stream, "GET {} HTTP/1.1\r\nHost: x\r\n\r\n", path.replace("STATE", &state)).unwrap();
                    let mut page = String::new();
                    let _ = stream.read_to_string(&mut page);
                    page
                };
                paths.iter().map(get).collect()
            }));
        };
        let end = connect(CLIENT, &listener, open, web, Duration::from_secs(3));
        (browser.unwrap().join().unwrap(), end, opened)
    }

    #[test]
    fn the_whole_login() {
        let sent = RefCell::new(String::new());
        let web = |ask: &Ask| {
            assert_eq!((ask.method, ask.url, ask.token), ("POST", TOKEN, None));
            *sent.borrow_mut() = ask.body.unwrap().1.into();
            Ok(Answer { status: 200, body: r#"{"access_token": "a", "refresh_token": "r", "expires_in": 3600}"#.into() })
        };
        let (pages, end, opened) =
            login(&["/favicon.ico", "/callback?code=evil&state=x", "/callback?code=good&state=STATE"], &web);
        let access = end.unwrap();
        assert_eq!((access.client.as_str(), access.refresh.as_str()), (CLIENT, "r"));
        assert!(access.days_left() >= 179);
        assert!(pages[0].contains("404") && pages[1].contains("404") && pages[2].contains("Pronto!"), "{pages:?}");
        // the browser never gets the verifier, only what is made of it
        let (sent, query) = (sent.into_inner(), opened.split_once('?').unwrap().1);
        let verifier = field(&sent, "code_verifier").unwrap();
        assert_eq!(field(query, "code_challenge").unwrap(), base64(&vault::sha256(verifier.as_bytes())));
        assert!(
            !opened.contains(&verifier)
                && field(&sent, "code").unwrap() == "good"
                && field(query, "response_type").unwrap() == "code"
        );
        assert_eq!(field(&sent, "redirect_uri"), field(query, "redirect_uri"));
    }

    #[test]
    fn what_can_go_wrong() {
        let never = |_: &Ask| -> Result<Answer, String> { panic!("nothing to ask") };
        assert_eq!(login(&["/callback?error=access_denied&state=STATE"], &never).1, Err("denied"));
        assert_eq!(login(&["/callback?error=x&state=STATE"], &never).1, Err("refused"));
        assert_eq!(login(&["/"], &never).1, Err("late"));
        let wrong = |_: &Ask| Ok(Answer { status: 400, body: r#"{"error": "invalid_grant"}"#.into() });
        assert_eq!(login(&["/callback?code=c&state=STATE"], &wrong).1, Err("refused"));
        assert_eq!(login(&["/callback?code=c&state=STATE"], &|_: &Ask| Err("x".into())).1, Err("offline"));
    }
}
