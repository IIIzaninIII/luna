//! Requests to the internet, by the WinHTTP of Windows: it has the TLS, the certificates and the proxy of the user.

use std::ffi::c_void;
use std::ptr::{null, null_mut};

use windows_sys::Win32::Foundation::GetLastError;
use windows_sys::Win32::Networking::WinHttp::*;

pub struct Ask<'a> {
    pub method: &'a str,
    pub url: &'a str,
    /// Of the user, for the Authorization header.
    pub token: Option<&'a str>,
    /// Its type, and what it has.
    pub body: Option<(&'a str, &'a str)>,
}

#[derive(Clone, Debug, Default)]
pub struct Answer {
    pub status: u16,
    pub body: String,
}

pub const FORM: &str = "application/x-www-form-urlencoded";
pub const JSON: &str = "application/json";
/// To find the address, to connect, to send and to wait for each piece of the answer.
const TIMEOUTS_MS: [i32; 4] = [5_000, 5_000, 8_000, 8_000];
/// No answer that Luna asks for is this long.
const MOST: usize = 4 << 20;

/// One of WinHTTP's, closed in the end.
struct Handle(*mut c_void);

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { WinHttpCloseHandle(self.0) };
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

/// Whether it is encrypted, the server, the port and the rest. With no encryption, only this computer.
fn parts(url: &str) -> Option<(bool, &str, u16, String)> {
    let (scheme, rest) = url.split_once("://")?;
    let (server, path) = rest.split_once('/').unwrap_or((rest, ""));
    let (host, port) = match server.split_once(':') {
        Some((host, port)) => (host, port.parse().ok()?),
        None => (server, if scheme == "https" { 443 } else { 80 }),
    };
    (scheme == "https" || scheme == "http" && host == "127.0.0.1").then(|| (scheme == "https", host, port, format!("/{path}")))
}

/// The error never has the address, which has what was asked for.
pub fn send(ask: &Ask) -> Result<Answer, String> {
    let (secure, host, port, path) = parts(ask.url).ok_or("not an address")?;
    let error = |what: &str| format!("{what}: {}", unsafe { GetLastError() });
    let open = |handle: *mut c_void, what: &str| if handle.is_null() { Err(error(what)) } else { Ok(Handle(handle)) };
    let done = |ok: i32, what: &str| if ok == 0 { Err(error(what)) } else { Ok(()) };
    let mut headers = String::new();
    if let Some(token) = ask.token {
        headers += &format!("Authorization: Bearer {token}\r\n");
    }
    if let Some((kind, _)) = ask.body {
        headers += &format!("Content-Type: {kind}\r\n");
    }
    if headers.lines().count() != usize::from(ask.token.is_some()) + usize::from(ask.body.is_some()) {
        return Err("a line break in a header".into());
    }
    let (headers, body) = (wide(&headers), ask.body.map_or("", |b| b.1).as_bytes());
    unsafe {
        let session =
            open(WinHttpOpen(wide("Luna").as_ptr(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, null(), null(), 0), "WinHttpOpen")?;
        let [find, connect, send, receive] = TIMEOUTS_MS;
        done(WinHttpSetTimeouts(session.0, find, connect, send, receive), "WinHttpSetTimeouts")?;
        let server = open(WinHttpConnect(session.0, wide(host).as_ptr(), port, 0), "WinHttpConnect")?;
        let flags = if secure { WINHTTP_FLAG_SECURE } else { 0 };
        let (method, path) = (wide(ask.method), wide(&path));
        let request = WinHttpOpenRequest(server.0, method.as_ptr(), path.as_ptr(), null(), null(), null(), flags);
        let request = open(request, "WinHttpOpenRequest")?;
        // the token is for this server only
        let not: u32 = WINHTTP_DISABLE_REDIRECTS | WINHTTP_DISABLE_COOKIES;
        done(WinHttpSetOption(request.0, WINHTTP_OPTION_DISABLE_FEATURE, (&raw const not).cast(), 4), "WinHttpSetOption")?;
        let n = body.len() as u32;
        let sent = WinHttpSendRequest(request.0, headers.as_ptr(), headers.len() as u32 - 1, body.as_ptr().cast(), n, n, 0);
        done(sent, "WinHttpSendRequest")?;
        done(WinHttpReceiveResponse(request.0, null_mut()), "WinHttpReceiveResponse")?;
        let (mut status, mut size) = (0u32, 4u32);
        let what = WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER;
        let read = WinHttpQueryHeaders(request.0, what, null(), (&raw mut status).cast(), &mut size, null_mut());
        done(read, "WinHttpQueryHeaders")?;
        let (mut out, mut piece) = (Vec::new(), [0u8; 16 << 10]);
        loop {
            let mut n = 0;
            done(WinHttpReadData(request.0, piece.as_mut_ptr().cast(), piece.len() as u32, &mut n), "WinHttpReadData")?;
            if n == 0 {
                break;
            }
            out.extend_from_slice(&piece[..n as usize]);
            if out.len() > MOST {
                return Err("the answer is too long".into());
            }
        }
        Ok(Answer { status: status as u16, body: String::from_utf8_lossy(&out).into_owned() })
    }
}

/// As it goes in an address or in a form.
pub fn encode(text: &str) -> String {
    let plain = |b: u8| b.is_ascii_alphanumeric() || b"-._~".contains(&b);
    text.bytes().map(|b| if plain(b) { char::from(b).to_string() } else { format!("%{b:02X}") }).collect()
}

/// `a=1&b=2`.
pub fn form(fields: &[(&str, &str)]) -> String {
    fields.iter().map(|(k, v)| format!("{k}={}", encode(v))).collect::<Vec<_>>().join("&")
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    use super::*;

    #[test]
    fn addresses() {
        assert_eq!(parts("https://example.com/a/b?c=1"), Some((true, "example.com", 443, "/a/b?c=1".into())));
        assert_eq!(parts("http://127.0.0.1:8000"), Some((false, "127.0.0.1", 8000, "/".into())));
        assert_eq!((parts("http://example.com/"), parts("file:///c:/"), parts("x")), (None, None, None));
        assert_eq!(form(&[("q", "Águas de março & 1"), ("limit", "5")]), "q=%C3%81guas%20de%20mar%C3%A7o%20%26%201&limit=5");
    }

    #[test]
    fn what_goes_and_what_comes() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1/play?x=1", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for answer in [
                "200 OK\r\nContent-Length: 8\r\n\r\n{\"é\":1}",
                "302 Found\r\nLocation: /other\r\nContent-Length: 0\r\n\r\n",
                "204 No Content\r\n\r\n",
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                let (mut text, mut piece) = (String::new(), [0; 4096]);
                while !text.contains("\r\n\r\n") || text.contains("Content-Length: 2") && !text.ends_with("{}") {
                    let n = stream.read(&mut piece).unwrap();
                    text += &String::from_utf8_lossy(&piece[..n]);
                }
                stream.write_all(format!("HTTP/1.1 {answer}").as_bytes()).unwrap();
                seen.push(text);
            }
            seen
        });
        let answer = send(&Ask { method: "PUT", url: &url, token: Some("abc"), body: Some((JSON, "{}")) }).unwrap();
        assert_eq!((answer.status, answer.body.as_str()), (200, "{\"é\":1}"));
        // the token does not follow to another address
        assert_eq!(send(&Ask { method: "GET", url: &url, token: Some("abc"), body: None }).unwrap().status, 302);
        // an order with nothing in it: a server may refuse it with no length
        assert_eq!(send(&Ask { method: "PUT", url: &url, token: Some("abc"), body: None }).unwrap().status, 204);
        let seen = server.join().unwrap();
        assert!(seen[2].contains("Content-Length: 0\r\n"), "{}", seen[2]);
        assert!(
            seen[0].starts_with("PUT /v1/play?x=1 HTTP/1.1\r\n") && seen[0].contains("Authorization: Bearer abc\r\n"),
            "{}",
            seen[0]
        );
        assert!(send(&Ask { method: "GET", url: &url, token: Some("a\r\nb"), body: None }).is_err());
        // nobody there
        assert!(send(&Ask { method: "GET", url: &url, token: None, body: None }).unwrap_err().starts_with("WinHttp"));
    }
}
