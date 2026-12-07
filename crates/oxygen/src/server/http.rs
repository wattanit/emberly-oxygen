//! Just enough HTTP/1.1 for a local API: one request per connection, a body of a stated or chunked length, replies
//! that end with the connection. No dependency (plan §5, Phase 17: `tiny_http` cannot see a client that left).

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;

use super::api::ApiError;

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    /// The path without a query string.
    pub path: String,
    pub body: Vec<u8>,
}

const MAX_HEADERS: usize = 16 * 1024;

/// Reads one request. Errors are the reply to send; `None` means the client left before sending anything.
pub fn read_request(stream: &mut TcpStream, max_body: usize) -> Result<Option<HttpRequest>, ApiError> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| ApiError::new(500, e.to_string()))?);
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => return Err(ApiError::new(408, "timed out waiting for the request")),
        Err(_) => return Ok(None),
    }
    let mut parts = line.split_whitespace();
    let (Some(method), Some(target), Some(version)) = (parts.next(), parts.next(), parts.next()) else {
        return Err(ApiError::new(400, "malformed request line"));
    };
    if !version.starts_with("HTTP/1.") {
        return Err(ApiError::new(505, format!("unsupported HTTP version {version}")));
    }
    let (method, path) = (method.to_owned(), target.split('?').next().unwrap_or("").to_owned());
    let (mut length, mut chunked, mut expect_continue, mut seen) = (None, false, false, line.len());
    loop {
        let mut h = String::new();
        match reader.read_line(&mut h) {
            Ok(0) => return Err(ApiError::new(400, "the request ended inside its headers")),
            Ok(n) => seen += n,
            Err(_) => return Err(ApiError::new(408, "timed out reading the headers")),
        }
        if seen > MAX_HEADERS {
            return Err(ApiError::new(431, "the request headers are too large"));
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        let Some((name, value)) = h.split_once(':') else { return Err(ApiError::new(400, "malformed header")) };
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "content-length" => length = Some(value.parse::<usize>().map_err(|_| ApiError::new(400, "invalid Content-Length"))?),
            "transfer-encoding" => chunked = value.to_ascii_lowercase().contains("chunked"),
            "expect" => expect_continue = value.eq_ignore_ascii_case("100-continue"),
            _ => {}
        }
    }
    let too_large = || ApiError::new(413, format!("the request body is larger than {max_body} bytes"));
    let mut body = Vec::new();
    if chunked {
        if expect_continue {
            let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        }
        loop {
            let mut size = String::new();
            reader.read_line(&mut size).map_err(|_| ApiError::new(408, "timed out reading the body"))?;
            let n = usize::from_str_radix(size.trim().split(';').next().unwrap_or(""), 16).map_err(|_| ApiError::new(400, "malformed chunk size"))?;
            if n == 0 {
                // trailers, up to the blank line
                loop {
                    let mut t = String::new();
                    if reader.read_line(&mut t).unwrap_or(0) == 0 || t.trim().is_empty() {
                        break;
                    }
                }
                break;
            }
            if body.len() + n > max_body {
                return Err(too_large());
            }
            let start = body.len();
            body.resize(start + n, 0);
            reader.read_exact(&mut body[start..]).map_err(|_| ApiError::new(400, "the body ended early"))?;
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf).map_err(|_| ApiError::new(400, "malformed chunk"))?;
        }
    } else if let Some(n) = length {
        if n > max_body {
            return Err(too_large());
        }
        if expect_continue && n > 0 {
            let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        }
        body.resize(n, 0);
        reader.read_exact(&mut body).map_err(|_| ApiError::new(400, "the body ended before its Content-Length"))?;
    }
    Ok(Some(HttpRequest { method, path, body }))
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    }
}

/// The status line and headers, ending the header block. The body follows and ends with the connection.
pub fn write_head(stream: &mut impl Write, status: u16, content_type: &str, length: Option<usize>, extra: &[(&str, String)]) -> io::Result<()> {
    let mut head = format!("HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nConnection: close\r\n", reason(status));
    if let Some(n) = length {
        head += &format!("Content-Length: {n}\r\n");
    }
    for (k, v) in extra {
        head += &format!("{k}: {v}\r\n");
    }
    head += "\r\n";
    stream.write_all(head.as_bytes())
}

pub fn write_json(stream: &mut impl Write, status: u16, body: &str, extra: &[(&str, String)]) -> io::Result<()> {
    write_head(stream, status, "application/json", Some(body.len()), extra)?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}
