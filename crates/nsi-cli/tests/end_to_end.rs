//! End-to-end integration test for the `nsid` library entry point.
//!
//! Exercises the full system the way a user would: synth -> store, replay ->
//! DSP -> store (+ closed loop), then re-reads the output stores and asserts
//! round-trip fidelity, that spikes were detected, and that no command panics.
//!
//! Everything runs against the public `nsi_cli::run` surface plus the
//! `nsi-store` readers; no internal CLI types are touched.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use nsi_store::{OpenEphysReader, ZarrReader};

/// A unique scratch directory for one test, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("nsi-e2e-{tag}-{}-{}", std::process::id(), nanos));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Invokes `nsid` with `args`, returning `(exit_code, stdout)`.
fn nsid(args: &[&str]) -> (i32, String) {
    let argv: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    let mut buf: Vec<u8> = Vec::new();
    let code = nsi_cli::run(&argv, &mut buf);
    (code, String::from_utf8_lossy(&buf).into_owned())
}

fn s(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

#[test]
fn synth_replay_dsp_store_loop_round_trip() {
    let sc = Scratch::new("rt");
    let synth = sc.path("synth.zarr");
    let processed = sc.path("processed.zarr");

    // 1. Synthesize a recording with the emulator -> Zarr store (no DSP).
    let (code, o) = nsid(&[
        "run",
        "--source",
        "emu",
        "--rate",
        "30000",
        "--channels",
        "6",
        "--pipeline",
        "", // passthrough: persist the raw synthesized traces
        "--sink",
        &format!("zarr:{}", s(&synth)),
        "--frames",
        "25",
    ]);
    assert_eq!(code, 0, "synth run failed: {o}");

    // The synth store must be readable and well-shaped.
    let zr = ZarrReader::open(&synth).expect("open synth zarr");
    assert_eq!(zr.n_channels(), 6);
    assert!((zr.sample_rate_hz() - 30_000.0).abs() < 1.0);
    let synth_samples = zr.n_samples();
    assert_eq!(synth_samples, 25 * 1024, "samples/ch round-trip");

    // 2. Replay the synth store through DSP (filter+CAR+detect) into a new
    //    Zarr store, driving the closed loop on detected spikes.
    let (code, o) = nsid(&[
        "run",
        "--source",
        &format!("file:{}", s(&synth)),
        "--pipeline",
        "filter,car,detect",
        "--sink",
        &format!("zarr:{}", s(&processed)),
        "--closed-loop",
    ]);
    assert_eq!(code, 0, "replay/dsp/loop run failed: {o}");
    // The report must show spikes detected and stims issued.
    assert!(o.contains("spikes detected:"), "no spike report: {o}");
    let spikes = parse_after(&o, "spikes detected: ").expect("spike count");
    assert!(spikes > 0, "expected >0 spikes, got {spikes}\n{o}");
    assert!(o.contains("closed loop:"), "no closed-loop report: {o}");
    let stims = parse_after(&o, "closed loop: ").expect("stim count");
    assert_eq!(stims, spikes, "every spike should trigger a stim (EverySpike)");

    // 3. Read back the processed store: geometry preserved, samples present.
    let pr = ZarrReader::open(&processed).expect("open processed zarr");
    assert_eq!(pr.n_channels(), 6);
    assert_eq!(pr.n_samples(), synth_samples, "processed sample count matches");
    let back = pr.read_interleaved(0, pr.n_samples() as usize).expect("read back");
    assert_eq!(back.len(), (pr.n_samples() as usize) * 6);
}

#[test]
fn demo_is_self_contained_and_passes() {
    let sc = Scratch::new("demo");
    let (code, o) = nsid(&[
        "demo",
        "--out",
        &s(&sc.0),
        "--channels",
        "4",
        "--frames",
        "16",
    ]);
    assert_eq!(code, 0, "demo failed:\n{o}");
    assert!(o.contains("RESULT: PASS"), "demo did not PASS:\n{o}");
    assert!(o.contains("spikes detected:"), "demo missing spike report:\n{o}");
}

#[test]
fn record_transcode_between_formats_is_faithful() {
    let sc = Scratch::new("xc");
    let zarr = sc.path("rec.zarr");
    let oe = sc.path("rec_oe");

    // emu -> Zarr
    let (code, _) = nsid(&[
        "record",
        "--out",
        &s(&zarr),
        "--device",
        "emu",
        "--channels",
        "3",
        "--rate",
        "20000",
        "--frames",
        "10",
        "--chunk",
        "512",
    ]);
    assert_eq!(code, 0);

    // Zarr -> Open Ephys (transcode via the file device)
    let (code, _) = nsid(&[
        "record",
        "--out",
        &s(&oe),
        "--device",
        "file",
        "--input",
        &s(&zarr),
        "--format",
        "openephys",
        "--chunk",
        "512",
    ]);
    assert_eq!(code, 0);

    // Both stores must agree byte-for-byte on the leading samples.
    let zr = ZarrReader::open(&zarr).unwrap();
    let oer = OpenEphysReader::open(&oe).unwrap();
    assert_eq!(zr.n_channels(), oer.n_channels());
    assert_eq!(zr.n_samples(), oer.n_samples());
    let a = zr.read_interleaved(0, 256).unwrap();
    let b = oer.read_interleaved(0, 256).unwrap();
    assert_eq!(a, b, "Zarr and Open Ephys disagree after transcode");
}

/// Parses the first integer appearing immediately after `marker` in `text`.
fn parse_after(text: &str, marker: &str) -> Option<u64> {
    let idx = text.find(marker)? + marker.len();
    let rest = &text[idx..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}
