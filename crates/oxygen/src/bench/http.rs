//! A minimal HTTP/1.1 client over `std::net` (no new dependency, Spec §15): one request per connection, a JSON body
//! out, and the response read as it arrives, so that the time of each server-sent event is the time it reached us.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// Reads a chunked body (`Transfer-Encoding: chunked`) as a plain byte stream.
pub struct Chunked<R: BufRead> {
    inner: R,
    left: usize,
    done: bool,
}

impl<R: BufRead> Chunked<R> {
    pub fn new(inner: R) -> Self {
        Self { inner, left: 0, done: false }
    }
}

impl<R: BufRead> Read for Chunked<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        if self.left == 0 {
            let mut line = String::new();
            if self.inner.read_line(&mut line)? == 0 {
                self.done = true;
                return Ok(0);
            }
            let size = line.trim().split(';').next().unwrap_or("");
            self.left = usize::from_str_radix(size, 16).map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("bad chunk size {size:?}")))?;
            if self.left == 0 {
                self.done = true;
                return Ok(0);
            }
        }
        let want = buf.len().min(self.left);
        let n = self.inner.read(&mut buf[..want])?;
        if n == 0 {
            self.done = true;
            return Ok(0);
        }
        self.left -= n;
        if self.left == 0 {
            let mut crlf = String::new();
            self.inner.read_line(&mut crlf)?; // the line break after the chunk's data
        }
        Ok(n)
    }
}

/// The status line and headers of a response.
#[derive(Debug, PartialEq)]
pub struct Head {
    pub status: u16,
    pub chunked: bool,
    pub content_length: Option<usize>,
}

pub fn read_head(reader: &mut impl BufRead) -> Result<Head, String> {
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|e| format!("reading the response: {e}"))?;
    let status = line.split_whitespace().nth(1).and_then(|s| s.parse().ok()).ok_or_else(|| format!("not an HTTP response: {line:?}"))?;
    let (mut chunked, mut content_length) = (false, None);
    loop {
        line.clear();
        if reader.read_line(&mut line).map_err(|e| format!("reading the response: {e}"))? == 0 {
            return Err("the response ended inside its headers".into());
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            match name.trim().to_ascii_lowercase().as_str() {
                "transfer-encoding" => chunked = value.to_ascii_lowercase().contains("chunked"),
                "content-length" => content_length = value.trim().parse().ok(),
                _ => {}
            }
        }
    }
    Ok(Head { status, chunked, content_length })
}

fn connect(addr: &str, timeout: Duration) -> Result<TcpStream, String> {
    let stream = TcpStream::connect(addr).map_err(|e| format!("connecting to {addr}: {e}"))?;
    stream.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    stream.set_nodelay(true).ok();
    Ok(stream)
}

fn send(addr: &str, method: &str, path: &str, body: Option<&str>, timeout: Duration) -> Result<(Head, Box<dyn BufRead>), String> {
    let mut stream = connect(addr, timeout)?;
    let body = body.unwrap_or("");
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAccept: text/event-stream, application/json\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).map_err(|e| format!("sending to {addr}: {e}"))?;
    let mut reader = BufReader::new(stream);
    let head = read_head(&mut reader)?;
    let body: Box<dyn BufRead> = if head.chunked {
        Box::new(BufReader::new(Chunked::new(reader)))
    } else if let Some(n) = head.content_length {
        Box::new(BufReader::new(reader.take(n as u64)))
    } else {
        Box::new(reader)
    };
    Ok((head, body))
}

/// A GET; the status and the whole body.
pub fn get(addr: &str, path: &str, timeout: Duration) -> Result<(u16, String), String> {
    let (head, mut body) = send(addr, "GET", path, None, timeout)?;
    let mut text = String::new();
    body.read_to_string(&mut text).map_err(|e| format!("reading the body: {e}"))?;
    Ok((head.status, text))
}

/// A POST of `json` whose response is a stream of server-sent events: `on_data` receives the payload of each `data:`
/// line with the instant it was read, and returns false to stop reading. A status other than 200 is an error that
/// carries the response body.
pub fn post_events(addr: &str, path: &str, json: &str, timeout: Duration, on_data: &mut dyn FnMut(&str, Instant) -> bool) -> Result<(), String> {
    let (head, mut body) = send(addr, "POST", path, Some(json), timeout)?;
    if head.status != 200 {
        let mut text = String::new();
        body.read_to_string(&mut text).ok();
        return Err(format!("{addr}{path}: status {}: {}", head.status, text.trim()));
    }
    let mut line = String::new();
    loop {
        line.clear();
        let n = body.read_line(&mut line).map_err(|e| format!("reading the event stream: {e}"))?;
        if n == 0 {
            return Ok(());
        }
        let at = Instant::now();
        if let Some(data) = line.trim_end().strip_prefix("data:") {
            if !on_data(data.trim_start(), at) {
                return Ok(());
            }
        }
    }
}
