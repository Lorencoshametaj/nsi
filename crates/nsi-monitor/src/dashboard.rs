//! The self-contained dashboard HTML.
//!
//! Everything — CSS, JS, and markup — is inline, with **no external resources**
//! (no CDN, no fonts, no images): it renders with no internet. The page opens an
//! [`EventSource`] on `/events` and draws a multi-channel scope, a spike raster,
//! per-channel firing-rate bars, and metric readouts onto HTML5 canvases.

/// Returns the complete dashboard HTML document.
#[must_use]
pub fn dashboard_html() -> &'static str {
    DASHBOARD_HTML
}

const DASHBOARD_HTML: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NSI Monitor</title>
<style>
  :root { --bg:#0b0e14; --panel:#141a24; --fg:#cdd6f4; --muted:#7f8aa3;
          --accent:#89b4fa; --spike:#f38ba8; --grid:#222b3a; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  header { padding:10px 16px; background:var(--panel); display:flex;
           align-items:center; gap:16px; flex-wrap:wrap; border-bottom:1px solid var(--grid); }
  header h1 { font-size:15px; margin:0; color:var(--accent); letter-spacing:1px; }
  #status { font-size:12px; color:var(--muted); }
  .metrics { display:flex; gap:18px; flex-wrap:wrap; margin-left:auto; }
  .metric { font-size:12px; }
  .metric b { color:var(--fg); font-size:14px; }
  .metric span { color:var(--muted); }
  main { padding:14px; display:grid; gap:14px;
         grid-template-columns: 2fr 1fr; }
  .panel { background:var(--panel); border:1px solid var(--grid); border-radius:6px; padding:10px; }
  .panel h2 { font-size:12px; margin:0 0 8px; color:var(--muted); font-weight:600;
              text-transform:uppercase; letter-spacing:1px; }
  canvas { width:100%; display:block; background:#0a0d13; border-radius:4px; }
  .full { grid-column: 1 / -1; }
</style>
</head>
<body>
<header>
  <h1>NSI MONITOR</h1>
  <div id="status">connecting&hellip;</div>
  <div class="metrics">
    <div class="metric"><b id="m_fps">0</b> <span>frames/s</span></div>
    <div class="metric"><b id="m_mbs">0</b> <span>MB/s</span></div>
    <div class="metric"><b id="m_p50">0</b> <span>jitter p50 ms</span></div>
    <div class="metric"><b id="m_p99">0</b> <span>jitter p99 ms</span></div>
    <div class="metric"><b id="m_spk">0</b> <span>spikes</span></div>
    <div class="metric"><b id="m_units">0</b> <span>units</span></div>
    <div class="metric"><b id="m_stim">0</b> <span>stims</span></div>
  </div>
</header>
<main>
  <section class="panel">
    <h2>Multi-channel scope (decimated)</h2>
    <canvas id="scope" width="900" height="360"></canvas>
  </section>
  <section class="panel">
    <h2>Firing rate (Hz)</h2>
    <canvas id="rates" width="380" height="360"></canvas>
  </section>
  <section class="panel full">
    <h2>Spike raster (recent)</h2>
    <canvas id="raster" width="1300" height="220"></canvas>
  </section>
</main>
<script>
"use strict";
var state = null;
// NB: a global `var status` aliases the magic `window.status` string property,
// which coerces any assigned element to a string — so the status node would
// never update. Use a distinct, non-magic name.
var statusEl = document.getElementById("status");

function fmt(x, d) { return (typeof x === "number" && isFinite(x)) ? x.toFixed(d) : "0"; }

function setMetrics(s) {
  document.getElementById("m_fps").textContent = fmt(s.frames_per_s, 1);
  document.getElementById("m_mbs").textContent = fmt(s.mb_per_s, 3);
  document.getElementById("m_p50").textContent = fmt((s.jitter_p50_ns||0)/1e6, 3);
  document.getElementById("m_p99").textContent = fmt((s.jitter_p99_ns||0)/1e6, 3);
  document.getElementById("m_spk").textContent = (s.spikes_total||0).toString();
  document.getElementById("m_units").textContent = (s.unit_count||0).toString();
  document.getElementById("m_stim").textContent = (s.stim_count||0).toString();
}

function clear(ctx, w, h) {
  ctx.fillStyle = "#0a0d13"; ctx.fillRect(0, 0, w, h);
}

function drawScope(s) {
  var cv = document.getElementById("scope");
  var ctx = cv.getContext("2d");
  var w = cv.width, h = cv.height;
  clear(ctx, w, h);
  var traces = s.waveforms || [];
  if (traces.length === 0) return;
  var lane = h / traces.length;
  for (var t = 0; t < traces.length; t++) {
    var samples = traces[t].samples || [];
    var y0 = lane * t + lane / 2;
    // baseline + label
    ctx.strokeStyle = "#1b2433"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, y0); ctx.lineTo(w, y0); ctx.stroke();
    ctx.fillStyle = "#7f8aa3"; ctx.font = "11px monospace";
    ctx.fillText("ch " + traces[t].channel, 4, lane * t + 12);
    if (samples.length < 2) continue;
    // auto-scale per trace
    var mx = 1e-9;
    for (var i = 0; i < samples.length; i++) { var a = Math.abs(samples[i]); if (a > mx) mx = a; }
    var amp = (lane * 0.42) / mx;
    ctx.strokeStyle = "#89b4fa"; ctx.lineWidth = 1;
    ctx.beginPath();
    for (var i = 0; i < samples.length; i++) {
      var x = (i / (samples.length - 1)) * w;
      var y = y0 - samples[i] * amp;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}

function drawRates(s) {
  var cv = document.getElementById("rates");
  var ctx = cv.getContext("2d");
  var w = cv.width, h = cv.height;
  clear(ctx, w, h);
  var rates = s.firing_rate_hz || {};
  var keys = Object.keys(rates).map(Number).sort(function(a,b){return a-b;});
  if (keys.length === 0) return;
  if (keys.length > 8) keys = keys.slice(0, 8); // cap to the first 8 channels, like the scope
  var mx = 1e-9;
  for (var i = 0; i < keys.length; i++) { if (rates[keys[i]] > mx) mx = rates[keys[i]]; }
  var bar = h / keys.length;
  for (var i = 0; i < keys.length; i++) {
    var v = rates[keys[i]] || 0;
    var bw = (v / mx) * (w - 70);
    var y = bar * i + 2;
    ctx.fillStyle = "#a6e3a1";
    ctx.fillRect(60, y, Math.max(0, bw), bar - 4);
    ctx.fillStyle = "#7f8aa3"; ctx.font = "11px monospace";
    ctx.fillText("ch " + keys[i], 4, y + bar / 2 + 3);
    ctx.fillStyle = "#cdd6f4";
    ctx.fillText(fmt(v, 1), 62 + Math.max(0, bw), y + bar / 2 + 3);
  }
}

function drawRaster(s) {
  var cv = document.getElementById("raster");
  var ctx = cv.getContext("2d");
  var w = cv.width, h = cv.height;
  clear(ctx, w, h);
  var spikes = s.raster || [];
  if (spikes.length === 0) return;
  // time window from min..max t_mono_ns (fall back to index ordering).
  var tmin = Infinity, tmax = -Infinity, anyT = false;
  for (var i = 0; i < spikes.length; i++) {
    var t = spikes[i].t_mono_ns || 0;
    if (t > 0) { anyT = true; if (t < tmin) tmin = t; if (t > tmax) tmax = t; }
  }
  var nch = Math.max(1, s.n_channels || 1);
  for (var i = 0; i < spikes.length; i++) {
    var sp = spikes[i];
    var x;
    if (anyT && tmax > tmin) {
      x = ((sp.t_mono_ns - tmin) / (tmax - tmin)) * (w - 4) + 2;
    } else {
      x = (i / Math.max(1, spikes.length - 1)) * (w - 4) + 2;
    }
    var y = ((sp.channel + 0.5) / nch) * h;
    ctx.fillStyle = (sp.unit_id >= 0)
      ? "hsl(" + ((sp.unit_id * 67) % 360) + ",70%,65%)"
      : "#f38ba8";
    ctx.fillRect(x, y - 5, 2, 10);
  }
}

function render() {
  if (!state) return;
  setMetrics(state);
  drawScope(state);
  drawRates(state);
  drawRaster(state);
}

function connect() {
  var es = new EventSource("/events");
  es.onopen = function() { statusEl.textContent = "connected"; statusEl.style.color = "#a6e3a1"; };
  es.onerror = function() { statusEl.textContent = "disconnected"; statusEl.style.color = "#f38ba8"; };
  es.onmessage = function(ev) {
    statusEl.textContent = "live"; statusEl.style.color = "#a6e3a1";
    try { state = JSON.parse(ev.data); render(); } catch (e) {}
  };
}
connect();
</script>
</body>
</html>
"##;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dashboard_is_self_contained() {
        let html = dashboard_html();
        assert!(html.contains("<canvas"), "missing canvas element");
        assert!(html.contains("EventSource"), "missing EventSource");
        assert!(html.contains("/events"), "missing /events endpoint");
        // No external resources: no http(s) URLs anywhere in the document.
        assert!(!html.contains("http://"), "external http resource present");
        assert!(!html.contains("https://"), "external https resource present");
        assert!(!html.contains("//cdn"), "CDN reference present");
    }

    #[test]
    fn status_indicator_updates_on_stream() {
        let html = dashboard_html();
        // The status node must be driven on connect/message/error.
        assert!(html.contains("onopen"), "no onopen handler");
        assert!(html.contains("onmessage"), "no onmessage handler");
        assert!(html.contains("onerror"), "no onerror handler");
        // Must NOT use a global `var status`, which aliases the magic
        // `window.status` string and silently drops element assignments.
        assert!(
            !html.contains("var status "),
            "global `var status` aliases window.status and breaks updates"
        );
        // The handlers should move the indicator off "connecting".
        assert!(
            html.contains("\"connected\"") || html.contains("\"live\""),
            "no connected/live status transition"
        );
    }
}
