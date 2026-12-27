//! Asking the language model, by the API of OpenAI that llama-server has. In this computer only, so with no TLS.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// With nothing new for this long, the server is stuck.
const SILENCE: Duration = Duration::from_secs(10);
/// The same, after a tool: there is little to read, and what came out of it can be said without the model. Gemma 4 12B
/// sometimes opens and closes its reasoning there with nothing in it, and never stops.
const AFTER_TOOL: Duration = Duration::from_secs(4);
const LONGEST: Duration = Duration::from_secs(60);
/// The reasoning included: a story, and never the whole context.
const MAX_TOKENS: u32 = 1200;

#[derive(Clone, Debug)]
pub struct Address {
    pub port: u16,
    /// Any program and any page open in the browser reaches the port: without the key, it answers none of them.
    pub key: String,
    /// For the template of the model, in JSON, or nothing.
    pub template: &'static str,
}

/// The name of a tool, and its arguments.
pub type Call = (String, Value);

#[derive(Debug, Default, PartialEq)]
pub struct Reply {
    /// What it thought before that, for itself.
    pub reasoning: String,
    pub text: String,
    pub calls: Vec<Call>,
    /// It reached MAX_TOKENS.
    pub cut: bool,
    pub tokens: u64,
}

/// Ends what nobody waits for, when somebody speaks: the server leaves it as soon as the connection falls.
#[derive(Default)]
pub struct Stop(AtomicU64);

impl Stop {
    /// How many times somebody spoke.
    pub fn now(&self) -> u64 {
        self.0.load(Relaxed)
    }

    pub fn stop(&self) {
        self.0.fetch_add(1, Relaxed);
    }
}

/// What may be stopped, and how many times it had been when it was decided to ask.
pub type Until<'a> = Option<(&'a Stop, u64)>;

/// What comes from the server. In Windows nothing wakes a read that waits, so what may be stopped looks again and again.
struct Coming<'a> {
    stream: TcpStream,
    silence: Duration,
    until: Until<'a>,
}

impl Read for Coming<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let Some((stop, seen)) = self.until else { return self.stream.read(out) };
        let start = Instant::now();
        loop {
            if stop.now() != seen {
                return Err(io::Error::other("somebody spoke"));
            }
            match self.stream.read(out) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock && start.elapsed() < self.silence => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                end => return end,
            }
        }
    }
}

/// The body of an answer, whole or in the pieces of HTTP.
struct Body<'a> {
    from: BufReader<Coming<'a>>,
    chunked: bool,
    left: usize,
    ended: bool,
}

impl Read for Body<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if !self.chunked {
            return self.from.read(out);
        }
        if self.ended || out.is_empty() {
            return Ok(0);
        }
        if self.left == 0 {
            let mut size = String::new();
            self.from.read_line(&mut size)?;
            let digits = size.trim().split(';').next().unwrap_or_default();
            self.left = usize::from_str_radix(digits, 16).map_err(|_| io::ErrorKind::InvalidData)?;
            self.ended = self.left == 0;
            if self.ended {
                return Ok(0);
            }
        }
        let most = out.len().min(self.left);
        let n = self.from.read(&mut out[..most])?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.left -= n;
        if self.left == 0 {
            self.from.read_line(&mut String::new())?;
        }
        Ok(n)
    }
}

/// The status, and the body to read.
fn request<'a>(to: &Address, what: &str, body: &str, silence: Duration, until: Until<'a>) -> io::Result<(u16, Body<'a>)> {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, to.port));
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(silence))?;
    stream.set_write_timeout(Some(silence))?;
    let head = format!(
        "{what} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        to.port,
        to.key,
        body.len()
    );
    stream.write_all((head + body).as_bytes())?;
    stream.set_nonblocking(until.is_some())?;
    let mut from = BufReader::new(Coming { stream, silence, until });
    let mut line = String::new();
    from.read_line(&mut line)?;
    let status = line.split(' ').nth(1).and_then(|s| s.parse().ok()).ok_or(io::ErrorKind::InvalidData)?;
    let mut chunked = false;
    loop {
        line.clear();
        if from.read_line(&mut line)? == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let header = line.trim().to_ascii_lowercase();
        chunked |= header.starts_with("transfer-encoding:") && header.ends_with("chunked");
        if header.is_empty() {
            return Ok((status, Body { from, chunked, left: 0, ended: false }));
        }
    }
}

/// Whether the model is loaded.
pub fn ready(to: &Address) -> bool {
    request(to, "GET /health", "", Duration::from_secs(2), None).is_ok_and(|(status, _)| status == 200)
}

pub fn chat(to: &Address, messages: &[Value], tools: &Value) -> Result<Reply, String> {
    let after_tool = messages.last().is_some_and(|m| m["role"] == "tool");
    ask(to, messages, tools, MAX_TOKENS, if after_tool { AFTER_TOOL } else { SILENCE }, None)
}

/// Reads the instructions and the tools, which stay read, for the first question not to wait for that.
pub fn warm_up(to: &Address, messages: &[Value], tools: &Value) -> Result<(), String> {
    ask(to, messages, tools, 1, Duration::from_secs(120), None).map(drop)
}

/// The same as `chat`, or as `warm_up` with 1 token, for what nobody waits for.
pub fn aside(to: &Address, messages: &[Value], tools: &Value, tokens: u32, until: (&Stop, u64)) -> Result<Reply, String> {
    ask(to, messages, tools, tokens, SILENCE, Some(until))
}

/// The errors go to the log, so they never have what was said or answered.
fn ask(
    to: &Address,
    messages: &[Value],
    tools: &Value,
    max_tokens: u32,
    silence: Duration,
    until: Until,
) -> Result<Reply, String> {
    let failed = |e: io::Error| match e.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => format!("nothing came in {} s", silence.as_secs()),
        _ => e.to_string(),
    };
    let start = Instant::now();
    // the same as in brain_bench, which measured it
    let mut body = json!({
        "messages": messages, "tools": tools, "tool_choice": "auto", "parallel_tool_calls": true,
        "temperature": 0.2, "top_p": 0.95, "max_tokens": max_tokens, "stream": true,
    });
    if let Ok(template) = serde_json::from_str::<Value>(to.template) {
        body["chat_template_kwargs"] = template;
    }
    let (status, body) = request(to, "POST /v1/chat/completions", &body.to_string(), silence, until).map_err(failed)?;
    if status != 200 {
        return Err(format!("HTTP {status}"));
    }
    let (mut reply, mut calls, mut ended) = (Reply::default(), Vec::<(String, String)>::new(), false);
    for line in BufReader::new(body).lines() {
        if start.elapsed() > silence.max(LONGEST) {
            return Err(format!("not done in {} s", silence.max(LONGEST).as_secs()));
        }
        let line = line.map_err(failed)?;
        let Some(data) = line.strip_prefix("data:").map(str::trim) else { continue };
        if data == "[DONE]" {
            break;
        }
        let event: Value = serde_json::from_str(data).map_err(|_| "a line that is not JSON")?;
        if event.get("error").is_some() {
            return Err(format!("error {} {}", event["error"]["code"], event["error"]["type"]));
        }
        if let Some(n) = event["timings"]["predicted_n"].as_u64() {
            reply.tokens = n;
        }
        let choice = &event["choices"][0];
        if let Some(why) = choice["finish_reason"].as_str() {
            (ended, reply.cut) = (true, why == "length");
        }
        reply.reasoning += choice["delta"]["reasoning_content"].as_str().unwrap_or_default();
        reply.text += choice["delta"]["content"].as_str().unwrap_or_default();
        for piece in choice["delta"]["tool_calls"].as_array().into_iter().flatten() {
            let i = piece["index"].as_u64().unwrap_or(0) as usize;
            if i > calls.len() {
                return Err("a call out of order".into());
            }
            if i == calls.len() {
                calls.push(Default::default());
            }
            calls[i].0 += piece["function"]["name"].as_str().unwrap_or_default();
            calls[i].1 += piece["function"]["arguments"].as_str().unwrap_or_default();
        }
    }
    // half an answer is not an answer
    if !ended {
        return Err("it stopped halfway".into());
    }
    reply.text = reply.text.trim().into();
    for (name, args) in calls {
        let args = if args.trim().is_empty() { json!({}) } else { serde_json::from_str(&args).unwrap_or_default() };
        if !args.is_object() {
            return Err(format!("arguments of {name} that are not an object"));
        }
        reply.calls.push((name, args));
    }
    Ok(reply)
}

#[cfg(test)]
pub mod tests {
    use std::net::TcpListener;

    use super::*;

    /// A server with these answers, one for each request, which gives what it was asked.
    pub fn server(answers: Vec<String>) -> (Address, std::thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address =
            Address { port: listener.local_addr().unwrap().port(), key: "k".into(), template: r#"{"enable_thinking":false}"# };
        let serve = move |answer: String| {
            let (mut stream, _) = listener.accept().unwrap();
            let mut from = BufReader::new(stream.try_clone().unwrap());
            let (mut head, mut size) = (String::new(), 0);
            while !head.ends_with("\r\n\r\n") {
                let start = head.len();
                from.read_line(&mut head).unwrap();
                size = head[start..].strip_prefix("Content-Length: ").map_or(size, |n| n.trim().parse().unwrap());
            }
            let mut body = vec![0; size];
            from.read_exact(&mut body).unwrap();
            // in small pieces, as the network may do. Who asked leaves at the end of the answer, before the last of them
            for piece in answer.as_bytes().chunks(7) {
                if stream.write_all(piece).is_err() {
                    break;
                }
            }
            head + &String::from_utf8(body).unwrap()
        };
        (address, std::thread::spawn(move || answers.into_iter().map(serve).collect()))
    }

    /// An answer in events, each in a piece of HTTP.
    pub fn events(events: &[Value]) -> String {
        let mut out = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n".to_string();
        for data in events.iter().map(Value::to_string).chain(["[DONE]".into()]) {
            let line = format!("data: {data}\n\n");
            out += &format!("{:x}\r\n{line}\r\n", line.len());
        }
        out + "0\r\n\r\n"
    }

    pub fn delta(delta: Value) -> Value {
        json!({"choices": [{"delta": delta, "finish_reason": null}]})
    }

    pub fn end(why: &str) -> Value {
        json!({"choices": [{"delta": {}, "finish_reason": why}], "timings": {"predicted_n": 42}})
    }

    fn one(answer: String) -> Result<Reply, String> {
        let (address, asked) = server(vec![answer]);
        let reply =
            ask(&address, &[json!({"role": "user", "content": "Olá"})], &json!([]), 9, Duration::from_millis(500), None);
        let asked = asked.join().unwrap().remove(0);
        assert!(asked.starts_with("POST /v1/chat/completions HTTP/1.1\r\n") && asked.contains("Authorization: Bearer k\r\n"));
        assert!(asked.contains("\"content\":\"Olá\""));
        reply
    }

    #[test]
    fn a_text_in_pieces() {
        let pieces = [
            json!({"role": "assistant"}),
            json!({"reasoning_content": "Hmm."}),
            json!({"content": " Olá, "}),
            json!({"content": "tudo bem?"}),
        ];
        let all: Vec<_> = pieces.into_iter().map(delta).chain([end("stop")]).collect();
        assert_eq!(
            one(events(&all)),
            Ok(Reply { reasoning: "Hmm.".into(), text: "Olá, tudo bem?".into(), tokens: 42, ..Default::default() })
        );
        let cut = one(events(&[delta(json!({"content": "Era uma"})), end("length")])).unwrap();
        assert!(cut.cut && cut.text == "Era uma");
    }

    #[test]
    fn two_calls_in_pieces() {
        let call = |i, name: Option<&str>, args| {
            delta(json!({"tool_calls": [{"index": i, "function": {"name": name, "arguments": args}}]}))
        };
        let all = [
            call(0, Some("volume"), ""),
            call(0, None, "{\"action\": \"set\","),
            call(0, None, " \"percent\": 30}"),
            call(1, Some("list_reminders"), ""),
            end("tool_calls"),
        ];
        let calls = vec![("volume".into(), json!({"action": "set", "percent": 30})), ("list_reminders".into(), json!({}))];
        assert_eq!(one(events(&all)).unwrap().calls, calls);
        for wrong in ["{\"action\": ", "[1]", "3"] {
            assert!(one(events(&[call(0, Some("volume"), wrong), end("tool_calls")])).is_err(), "{wrong}");
        }
    }

    #[test]
    fn what_goes_wrong_has_nothing_of_what_was_said() {
        let good = events(&[delta(json!({"content": "segredo"})), end("stop")]);
        let half = good.find("[DONE]").unwrap();
        let answers = [
            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 7\r\n\r\nsegredo".to_string(),
            events(&[json!({"error": {"code": 500, "type": "server_error", "message": "segredo"}})]),
            // the connection falls: in the middle of the answer, before its end, and with no answer at all
            good[..half - 200].into(),
            events(&[delta(json!({"content": "segredo"}))]),
            String::new(),
            "HTTP/1.1 200 OK\r\n\r\ndata: segredo\n\n".into(),
        ];
        for answer in answers {
            let e = one(answer.clone()).expect_err(&answer);
            assert!(!e.contains("segredo") && !e.is_empty(), "{e}");
        }
    }

    #[test]
    fn a_server_that_is_stuck_or_not_there() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = Address { port: listener.local_addr().unwrap().port(), key: String::new(), template: "" };
        let start = Instant::now();
        let e = ask(&address, &[], &json!([]), 9, Duration::from_millis(300), None).unwrap_err();
        assert!(e.starts_with("nothing came") && start.elapsed() < Duration::from_secs(5), "{e}");
        drop(listener);
        assert!(!ready(&address) && chat(&address, &[], &json!([])).is_err());
    }
}
