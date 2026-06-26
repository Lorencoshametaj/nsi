//! Byte-exact Intan RHX TCP protocol constants and the waveform-block decoder.
//!
//! All values here were transcribed from the **official Intan-RHX source**
//! (GPL, Intan Technologies) and the RHX user guide, not guessed. Citations:
//!
//! - Magic numbers — `Engine/API/Hardware/rhxglobals.h`:
//!   ```text
//!   const uint32_t TCPWaveformMagicNumber = 0x2ef07a08;
//!   const uint32_t TCPSpikeMagicNumber    = 0x3ae2710f;
//!   ```
//!   <https://github.com/Intan-Technologies/Intan-RHX/blob/main/Engine/API/Hardware/rhxglobals.h>
//!
//! - Frames per block (`FramesPerBlock = 128`) — `Engine/Processing/systemstate.h`:
//!   <https://github.com/Intan-Technologies/Intan-RHX/blob/main/Engine/Processing/systemstate.h>
//!
//! - Block framing & byte layout — `Engine/Threads/tcpdataoutputthread.cpp`.
//!   The writer loop emits, per data block of 128 frames:
//!     * once per block (`i % FramesPerBlock == 0`): the 4-byte
//!       `TCPWaveformMagicNumber`;
//!     * per frame: a 4-byte `uint32_t timestamp` (RHX samples since run start;
//!       monotonically `+1` per frame), then for each enabled amplifier channel
//!       (and any enabled band: WIDE/LOW/HIGH) a 2-byte `uint16_t thisSample`.
//!   Frame/block sizes (same file):
//!   ```text
//!   numBytesPerFrame     = 4 + 2 * (totalEnabledBands + ... );
//!   numBytesPerDataBlock = 4 + (FramesPerBlock * numBytesPerFrame);
//!   ```
//!   All scalars are written with `(const char*)(&var)` — i.e. **host-native
//!   little-endian** on the x86/ARM hosts RHX targets.
//!   <https://github.com/Intan-Technologies/Intan-RHX/blob/main/Engine/Threads/tcpdataoutputthread.cpp>
//!
//! - Amplifier-sample → microvolts: `0.195 * (sample - 32768)` µV — confirmed in
//!   `Engine/Processing/rhxdatareader.cpp` (`*pWrite = 0.195F * (adcValue - 32768)`),
//!   `Engine/Processing/XPUInterfaces/cpuinterface.cpp`, and the inverse encode in
//!   `Engine/API/Synthetic/synthdatablockgenerator.cpp`
//!   (`round(electrodeMicrovolts / 0.195) + 32768`).
//!   <https://github.com/Intan-Technologies/Intan-RHX/blob/main/Engine/Processing/rhxdatareader.cpp>
//!
//! - Command port default 5000 / waveform-data socket default 127.0.0.1:5001 —
//!   `Engine/Processing/tcpcommunicator.h` (`int port_ = 5000`) and
//!   `Engine/Processing/systemstate.cpp`
//!   (`StateTCPCommunicatorItem("TCPWaveformDataSocket", ..., "127.0.0.1", 5001, ...)`).
//!   <https://github.com/Intan-Technologies/Intan-RHX/blob/main/Engine/Processing/tcpcommunicator.h>
//!
//! - Text command grammar (`get`/`set`/`execute`, `set runmode run|stop`,
//!   `execute clearalldataoutputs`, `set <chan>.tcpdataoutputenabled true`,
//!   `set TCPWaveformDataOutput.Status Connect`) — `Engine/Processing/commandparser.cpp`
//!   and the RHX user guide "Remote TCP Control" section
//!   (<https://intantech.com/files/Intan_RHX_user_guide.pdf>).
//!   <https://github.com/Intan-Technologies/Intan-RHX/blob/main/Engine/Processing/commandparser.cpp>

use nsi_core::error::{NsiError, Result};

/// `TCPWaveformMagicNumber` — prefixes every waveform data block.
/// (`rhxglobals.h`: `const uint32_t TCPWaveformMagicNumber = 0x2ef07a08;`)
pub const WAVEFORM_MAGIC_NUMBER: u32 = 0x2ef0_7a08;

/// `TCPSpikeMagicNumber` — prefixes spike chunks (unused by this driver, kept
/// for completeness). (`rhxglobals.h`.)
pub const SPIKE_MAGIC_NUMBER: u32 = 0x3ae2_710f;

/// `FramesPerBlock` — number of timestamped frames in one waveform data block.
/// (`systemstate.h`: `const int FramesPerBlock = 128;`)
pub const FRAMES_PER_BLOCK: usize = 128;

/// Bytes of the per-block magic number prefix (`sizeof(uint32_t)`).
pub const MAGIC_BYTES: usize = 4;

/// Bytes of the per-frame timestamp (`sizeof(uint32_t timestamp)`).
pub const TIMESTAMP_BYTES: usize = 4;

/// Bytes per amplifier sample (`sizeof(uint16_t thisSample)`).
pub const SAMPLE_BYTES: usize = 2;

/// RHX default text **command** port (`tcpcommunicator.h`: `int port_ = 5000`).
pub const DEFAULT_COMMAND_PORT: u16 = 5000;

/// RHX default binary **waveform-data** port
/// (`systemstate.cpp`: `"TCPWaveformDataSocket", ..., 5001`).
pub const DEFAULT_DATA_PORT: u16 = 5001;

/// ADC midscale: a `uint16` sample of 32768 corresponds to 0 µV.
pub const SAMPLE_MIDSCALE: i32 = 32768;

/// Amplifier least-significant-bit step, microvolts (`0.195 µV/LSB`).
pub const MICROVOLTS_PER_LSB: f64 = 0.195;

/// Bytes in one frame given `n_channels` enabled amplifier channels (one band
/// each): `numBytesPerFrame = 4 + 2 * n_channels`.
#[inline]
#[must_use]
pub const fn frame_bytes(n_channels: usize) -> usize {
    TIMESTAMP_BYTES + SAMPLE_BYTES * n_channels
}

/// Bytes in one whole waveform data block:
/// `numBytesPerDataBlock = 4 + FramesPerBlock * numBytesPerFrame`.
#[inline]
#[must_use]
pub const fn block_bytes(n_channels: usize) -> usize {
    MAGIC_BYTES + FRAMES_PER_BLOCK * frame_bytes(n_channels)
}

/// Convert a raw RHX amplifier `uint16` sample to microvolts:
/// `0.195 * (sample - 32768)`.
#[inline]
#[must_use]
pub fn sample_to_microvolts(sample: u16) -> f64 {
    MICROVOLTS_PER_LSB * (sample as i32 - SAMPLE_MIDSCALE) as f64
}

/// Inverse of [`sample_to_microvolts`]: encode microvolts as a raw `uint16`
/// (`round(uv / 0.195) + 32768`), saturating to the `u16` range. Used by the
/// mock server to synthesize byte-exact blocks.
#[inline]
#[must_use]
pub fn microvolts_to_sample(uv: f64) -> u16 {
    let raw = (uv / MICROVOLTS_PER_LSB).round() as i64 + SAMPLE_MIDSCALE as i64;
    raw.clamp(0, u16::MAX as i64) as u16
}

/// One decoded waveform data block: a per-frame timestamp column and the raw
/// `uint16` amplifier samples in **interleaved** (`frame-major, channel-minor`)
/// order — exactly the NSI default payload layout for `n_channels`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedBlock {
    /// `FRAMES_PER_BLOCK` RHX timestamps, one per frame (samples since run start).
    pub timestamps: Vec<u32>,
    /// `FRAMES_PER_BLOCK * n_channels` raw samples, interleaved per frame.
    pub samples: Vec<u16>,
}

/// Encode a waveform data block in the **exact** RHX wire format:
/// `[magic u32][ (ts u32)(s0 u16)(s1 u16)... ] * FRAMES_PER_BLOCK`, all
/// little-endian. `timestamps.len()` must be [`FRAMES_PER_BLOCK`] and
/// `samples.len()` must be `FRAMES_PER_BLOCK * n_channels`.
///
/// This is the encoder the mock server uses; the driver only ever *decodes*.
/// Sharing the constants here is what makes the round-trip test a genuine wire
/// test rather than a tautology.
pub fn encode_block(timestamps: &[u32], samples: &[u16], n_channels: usize) -> Result<Vec<u8>> {
    if timestamps.len() != FRAMES_PER_BLOCK {
        return Err(NsiError::InvalidArgument(
            "encode_block: timestamps.len() must equal FRAMES_PER_BLOCK",
        ));
    }
    if samples.len() != FRAMES_PER_BLOCK * n_channels {
        return Err(NsiError::InvalidArgument(
            "encode_block: samples.len() must equal FRAMES_PER_BLOCK * n_channels",
        ));
    }
    let mut out = Vec::with_capacity(block_bytes(n_channels));
    out.extend_from_slice(&WAVEFORM_MAGIC_NUMBER.to_le_bytes());
    for f in 0..FRAMES_PER_BLOCK {
        out.extend_from_slice(&timestamps[f].to_le_bytes());
        let base = f * n_channels;
        for c in 0..n_channels {
            out.extend_from_slice(&samples[base + c].to_le_bytes());
        }
    }
    debug_assert_eq!(out.len(), block_bytes(n_channels));
    Ok(out)
}

/// Decode one waveform data block from `buf`, which must be exactly
/// [`block_bytes`]`(n_channels)` long. Validates the leading magic number and
/// returns the per-frame timestamps plus the interleaved raw samples.
///
/// Returns [`NsiError::Io`] on a bad magic number or short buffer — a corrupt
/// stream is a transport fault, surfaced not silently dropped.
pub fn decode_block(buf: &[u8], n_channels: usize) -> Result<DecodedBlock> {
    let expected = block_bytes(n_channels);
    if buf.len() != expected {
        return Err(NsiError::Io("waveform block has wrong length"));
    }
    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if magic != WAVEFORM_MAGIC_NUMBER {
        return Err(NsiError::Io("waveform block magic number mismatch"));
    }

    let mut timestamps = Vec::with_capacity(FRAMES_PER_BLOCK);
    let mut samples = Vec::with_capacity(FRAMES_PER_BLOCK * n_channels);
    let mut off = MAGIC_BYTES;
    for _ in 0..FRAMES_PER_BLOCK {
        let ts = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        timestamps.push(ts);
        off += TIMESTAMP_BYTES;
        for _ in 0..n_channels {
            let s = u16::from_le_bytes([buf[off], buf[off + 1]]);
            samples.push(s);
            off += SAMPLE_BYTES;
        }
    }
    debug_assert_eq!(off, expected);
    Ok(DecodedBlock {
        timestamps,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_sizes_match_rhx_formula() {
        // numBytesPerFrame = 4 + 2*N ; numBytesPerDataBlock = 4 + 128*frame
        assert_eq!(frame_bytes(0), 4);
        assert_eq!(frame_bytes(32), 4 + 64);
        assert_eq!(block_bytes(32), 4 + 128 * (4 + 64));
    }

    #[test]
    fn microvolts_round_trip_at_midscale() {
        assert_eq!(sample_to_microvolts(SAMPLE_MIDSCALE as u16), 0.0);
        assert_eq!(microvolts_to_sample(0.0), SAMPLE_MIDSCALE as u16);
        // 0.195 µV is one LSB above midscale.
        assert!((sample_to_microvolts(SAMPLE_MIDSCALE as u16 + 1) - 0.195).abs() < 1e-9);
        assert_eq!(microvolts_to_sample(0.195), SAMPLE_MIDSCALE as u16 + 1);
    }

    #[test]
    fn encode_decode_round_trip() {
        let n = 4usize;
        let ts: Vec<u32> = (100..100 + FRAMES_PER_BLOCK as u32).collect();
        let samples: Vec<u16> = (0..FRAMES_PER_BLOCK * n).map(|i| (i % 65536) as u16).collect();
        let bytes = encode_block(&ts, &samples, n).unwrap();
        assert_eq!(bytes.len(), block_bytes(n));
        // Magic prefix is byte-exact.
        assert_eq!(&bytes[0..4], &WAVEFORM_MAGIC_NUMBER.to_le_bytes());
        let decoded = decode_block(&bytes, n).unwrap();
        assert_eq!(decoded.timestamps, ts);
        assert_eq!(decoded.samples, samples);
    }

    #[test]
    fn decode_rejects_bad_magic() {
        let n = 2usize;
        let mut bytes = encode_block(
            &(0..FRAMES_PER_BLOCK as u32).collect::<Vec<_>>(),
            &vec![0u16; FRAMES_PER_BLOCK * n],
            n,
        )
        .unwrap();
        bytes[0] ^= 0xFF;
        assert!(matches!(decode_block(&bytes, n), Err(NsiError::Io(_))));
    }
}
