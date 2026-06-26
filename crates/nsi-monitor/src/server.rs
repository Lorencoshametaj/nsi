//! A hand-rolled HTTP/1.1 server exposing the dashboard + an SSE stream.
//!
//! Routes:
//! - `GET /` → `200 text/html` with the self-contained [`dashboard`].
//! - `GET /events` → `200 text/event-stream`, pushing a JSON [`MonitorState`]
//!   snapshot as a Server-Sent-Events `data:` frame at a fixed cadence
//!   (≈15–20 Hz) until the client disconnects or the server is stopped.
//! - anything else → `404`.
//!
//! It is `std`-only: [`TcpListener`] with a short accept timeout polling a
//! shared stop flag, one worker thread per connection. No external crates, no
//! async runtime.
//!
//! [`dashboard`]: crate::dashboard

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::dashboard::dashboard_html;
use crate::sink::MonitorSink;

/// Configuration for a [`MonitorServer`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Address to bind (e.g. `127.0.0.1:0` to pick a free port).
    pub addr: SocketAddr,
    /// Interval between SSE snapshot pushes.
    pub push_interval: Duration,
}

impl ServerConfig {
    /// Builds a config bound to loopback on `port` at a ~16 Hz push cadence.
    #[must_use]
    pub fn loopback(port: u16) -> Self {
        Self {
            addr: SocketAddr::from(([127, 0, 0, 1], port)),
            push_interval: Duration::from_millis(60),
        }
    }
}

/// A running monitor HTTP server. Drop or [`stop`](MonitorServer::stop) it to
/// shut down cleanly; the bound [`local_addr`](MonitorServer::local_addr) is
/// available immediately after [`start`](MonitorServer::start).
pub struct MonitorServer {
    local_addr: SocketAddr,
    stop: Arc<AtomicBool>,
    accept: Option<JoinHandle<()>>,
}

impl MonitorServer {
    /// Binds and starts serving for `sink`, spawning the accept loop on its own
    /// thread. Returns immediately; the server runs until stopped/dropped.
    pub fn start(sink: Arc<MonitorSink>, config: ServerConfig) -> std::io::Result<Self> {
        let listener = TcpListener::bind(config.addr)?;
        // A short read/accept timeout lets the accept loop notice the stop flag.
        listener.set_nonblocking(false)?;
        let local_addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));

        let accept_stop = stop.clone();
        let push_interval = config.push_interval;
        let accept = thread::spawn(move || {
            accept_loop(listener, sink, accept_stop, push_interval);
        });

        Ok(Self {
            local_addr,
            stop,
            accept: Some(accept),
        })
    }

    /// The actually-bound local address (useful when binding to port `0`).
    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Signals the accept loop to stop and joins it.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Nudge the blocking accept by opening a throwaway connection.
        let _ = TcpStream::connect(self.local_addr);
        if let Some(h) = self.accept.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MonitorServer {
    fn drop(&mut self) {
        if self.accept.is_some() {
            self.stop();
        }
    }
}

/// The accept loop: accept connections and hand each to a worker thread. Worker
/// threads are detached; they observe the stop flag and finish on their own.
fn accept_loop(
    listener: TcpListener,
    sink: Arc<MonitorSink>,
    stop: Arc<AtomicBool>,
    push_interval: Duration,
) {
    for stream in listener.incoming() {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let stream = match stream {
            Ok(s) => s,
            Err(_) => continue,
        };
        let sink = sink.clone();
        let stop = stop.clone();
        thread::spawn(move || {
            let _ = handle_connection(stream, sink, stop, push_interval);
        });
    }
}

/// Parses the request line and dispatches to the right handler.
fn handle_connection(
    mut stream: TcpStream,
    sink: Arc<MonitorSink>,
    stop: Arc<AtomicBool>,
    push_interval: Duration,
) -> std::io::Result<()> {
    let path = match read_request_path(&mut stream)? {
        Some(p) => p,
        None => return Ok(()),
    };
    match path.as_str() {
        "/" | "/index.html" => serve_html(&mut stream, dashboard_html()),
        "/events" => serve_events(stream, sink, stop, push_interval),
        _ => serve_status(&mut stream, 404, "Not Found", "text/plain", b"not found"),
    }
}

/// Reads the HTTP request head and returns the requested path (the second token
/// of the request line). Returns `None` if the stream closed before a line.
fn read_request_path(stream: &mut TcpStream) -> std::io::Result<Option<String>> {
    let mut buf = [0u8; 1024];
    let mut acc: Vec<u8> = Vec::with_capacity(256);
    loop {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            return Ok(None);
        }
        acc.extend_from_slice(&buf[..n]);
        // We only need the request line (up to the first CRLF).
        if let Some(pos) = acc.windows(2).position(|w| w == b"\r\n") {
            let line = String::from_utf8_lossy(&acc[..pos]).to_string();
            let path = line.split_whitespace().nth(1).map(|s| s.to_string());
            return Ok(path);
        }
        if acc.len() > 8192 {
            // Oversized request line; give up.
            return Ok(None);
        }
    }
}

/// Writes a `200 OK` HTML response.
fn serve_html(stream: &mut TcpStream, body: &str) -> std::io::Result<()> {
    serve_status(stream, 200, "OK", "text/html; charset=utf-8", body.as_bytes())
}

/// Writes a complete, fixed-length HTTP response.
fn serve_status(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {code} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {len}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\
         \r\n",
        len = body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

/// Streams Server-Sent-Events: a JSON snapshot pushed every `push_interval`
/// until the client disconnects (write error) or the server stops.
fn serve_events(
    mut stream: TcpStream,
    sink: Arc<MonitorSink>,
    stop: Arc<AtomicBool>,
    push_interval: Duration,
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
        Content-Type: text/event-stream\r\n\
        Cache-Control: no-store\r\n\
        Connection: close\r\n\
        \r\n";
    stream.write_all(head.as_bytes())?;
    stream.flush()?;

    loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let json = sink.snapshot().to_json_string();
        // SSE frame: `data: <payload>\n\n`. The snapshot JSON is single-line
        // (the emitter never emits raw newlines), so one data line suffices.
        let frame = format!("data: {json}\n\n");
        if stream.write_all(frame.as_bytes()).is_err() {
            break; // client disconnected
        }
        if stream.flush().is_err() {
            break;
        }
        thread::sleep(push_interval);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sink::MonitorSinkConfig;
    use nsi_dsp::{Pipeline, PipelineConfig};
    use std::io::BufRead;
    use std::time::Instant;

    fn test_sink() -> Arc<MonitorSink> {
        let pcfg = PipelineConfig::extracellular(4, 30_000.0);
        let pipe = Pipeline::new(pcfg);
        Arc::new(MonitorSink::new(pipe, MonitorSinkConfig::new(4, 30_000.0)))
    }

    /// Reads the full response head + body for a fixed-length response.
    fn http_get(addr: SocketAddr, path: &str) -> (String, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes())
            .unwrap();
        let mut buf = Vec::new();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut tmp = [0u8; 4096];
        loop {
            match s.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(_) => break,
            }
        }
        let text = String::from_utf8_lossy(&buf).to_string();
        let (head, body) = match text.split_once("\r\n\r\n") {
            Some((h, b)) => (h.to_string(), b.to_string()),
            None => (text, String::new()),
        };
        (head, body)
    }

    #[test]
    fn root_returns_html_dashboard() {
        let mut srv = MonitorServer::start(test_sink(), ServerConfig::loopback(0)).unwrap();
        let addr = srv.local_addr();
        let (head, body) = http_get(addr, "/");
        assert!(head.starts_with("HTTP/1.1 200"), "head: {head}");
        assert!(head.contains("text/html"), "content-type missing: {head}");
        assert!(body.contains("<canvas"), "no canvas in body");
        assert!(body.contains("EventSource"), "no EventSource in body");
        srv.stop();
    }

    #[test]
    fn unknown_path_404() {
        let mut srv = MonitorServer::start(test_sink(), ServerConfig::loopback(0)).unwrap();
        let (head, _) = http_get(srv.local_addr(), "/nope");
        assert!(head.starts_with("HTTP/1.1 404"), "head: {head}");
        srv.stop();
    }

    #[test]
    fn events_streams_sse_data_line() {
        let mut cfg = ServerConfig::loopback(0);
        cfg.push_interval = Duration::from_millis(10);
        let mut srv = MonitorServer::start(test_sink(), cfg).unwrap();
        let addr = srv.local_addr();

        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(b"GET /events HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        s.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
        let mut reader = std::io::BufReader::new(s);

        // Read the header block + at least one `data:` line within a timeout.
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut saw_content_type = false;
        let mut saw_data = false;
        let mut line = String::new();
        while Instant::now() < deadline && !(saw_content_type && saw_data) {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let l = line.to_ascii_lowercase();
                    if l.contains("content-type") && l.contains("text/event-stream") {
                        saw_content_type = true;
                    }
                    if line.starts_with("data:") {
                        saw_data = true;
                        // The payload must be valid MonitorState JSON.
                        let payload = line["data:".len()..].trim();
                        assert!(
                            crate::state::MonitorState::parse(payload).is_some(),
                            "SSE data is not a valid snapshot: {payload}"
                        );
                    }
                }
                Err(_) => continue,
            }
        }
        assert!(saw_content_type, "no text/event-stream content-type");
        assert!(saw_data, "no SSE data line within timeout");
        srv.stop();
    }
}
