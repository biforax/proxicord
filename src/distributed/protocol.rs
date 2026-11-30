//! Binary message protocol for distributed vector search.
//!
//! # Wire Format
//!
//! ```text
//! ┌──────────┬──────────────┬────────────────────┐
//! │ Type (1B)│ Length (4B)  │ Payload (N bytes)   │
//! └──────────┴──────────────┴────────────────────┘
//! ```
//!
//! All multi-byte integers are little-endian. Payloads are bincode-encoded.

use serde::{de::DeserializeOwned, Serialize};
use std::io::{self, Read, Write};
use std::net::TcpStream;

/// Message type tag.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MsgType {
    /// Search query: contains query vector, k, dimension.
    Query = 1,
    /// Search response: contains results (id, distance pairs).
    Response = 2,
    /// Heartbeat ping.
    Heartbeat = 3,
    /// Heartbeat ack / generic OK.
    Ok = 4,
    /// Error response.
    Error = 5,
    /// Index info request.
    IndexInfo = 6,
    /// Index info response.
    IndexInfoResponse = 7,
}

impl MsgType {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Query),
            2 => Some(Self::Response),
            3 => Some(Self::Heartbeat),
            4 => Some(Self::Ok),
            5 => Some(Self::Error),
            6 => Some(Self::IndexInfo),
            7 => Some(Self::IndexInfoResponse),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Query payload
// ---------------------------------------------------------------------------

/// A distributed search query sent from coordinator to worker.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SearchQuery {
    /// The query vector.
    pub query: Vec<f32>,
    /// Number of nearest neighbors to return.
    pub k: usize,
    /// Dimension of the query vector.
    pub dim: usize,
    /// Optional: only search specific shard IDs (empty = all assigned shards).
    pub shard_filter: Vec<usize>,
}

// ---------------------------------------------------------------------------
// Response payload
// ---------------------------------------------------------------------------

/// A single search result.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct SearchResult {
    /// Global vector ID (across all shards).
    pub id: u32,
    /// Squared L2 distance.
    pub distance: f32,
}

/// A search response sent from worker to coordinator.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SearchResponse {
    /// Results from this shard (sorted by distance ascending, up to k).
    pub results: Vec<SearchResult>,
    /// Which shard these results came from.
    pub shard_id: usize,
    /// Total vectors in this shard.
    pub shard_size: usize,
    /// Search time in microseconds.
    pub search_time_us: u64,
}

// ---------------------------------------------------------------------------
// Index info
// ---------------------------------------------------------------------------

/// Index information for a shard.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ShardInfo {
    pub shard_id: usize,
    pub dim: usize,
    pub n_vectors: usize,
    pub nlist: usize,
    pub build_ms: f64,
}

// ---------------------------------------------------------------------------
// Wire protocol: encode / decode
// ---------------------------------------------------------------------------

/// Encode a message into the wire format and write it to a stream.
pub fn encode_and_send(
    stream: &mut TcpStream,
    msg_type: MsgType,
    payload: &[u8],
) -> io::Result<()> {
    let len = payload.len() as u32;
    let mut header = [0u8; 5];
    header[0] = msg_type as u8;
    header[1..5].copy_from_slice(&len.to_le_bytes());
    stream.write_all(&header)?;
    stream.write_all(payload)?;
    stream.flush()?;
    Ok(())
}

/// Read a single message from a stream.
/// Returns `(MsgType, payload_bytes)`.
pub fn recv_message(stream: &mut TcpStream) -> io::Result<(MsgType, Vec<u8>)> {
    let mut header = [0u8; 5];
    stream.read_exact(&mut header)?;
    let msg_type = MsgType::from_u8(header[0]).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown msg type {}", header[0]),
        )
    })?;
    let len = u32::from_le_bytes([header[1], header[2], header[3], header[4]]) as usize;

    // Guard against absurdly large messages (100 MB limit)
    if len > 100 * 1024 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("message too large: {len} bytes"),
        ));
    }

    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload)?;
    Ok((msg_type, payload))
}

// ---------------------------------------------------------------------------
// Typed helpers
// ---------------------------------------------------------------------------

/// Encode a typed payload with bincode.
pub fn encode<T: Serialize>(value: &T) -> Vec<u8> {
    bincode::serialize(value).expect("bincode serialize failed")
}

/// Decode a typed payload with bincode.
pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> io::Result<T> {
    bincode::deserialize(bytes).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("bincode deserialize: {e}"),
        )
    })
}

/// Send a typed message.
pub fn send<T: Serialize>(stream: &mut TcpStream, msg_type: MsgType, value: &T) -> io::Result<()> {
    let payload = encode(value);
    encode_and_send(stream, msg_type, &payload)
}

/// Receive a typed message.
pub fn recv<T: DeserializeOwned>(stream: &mut TcpStream) -> io::Result<(MsgType, T)> {
    let (msg_type, payload) = recv_message(stream)?;
    let value = decode(&payload)?;
    Ok((msg_type, value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msg_type_roundtrip() {
        for t in [
            MsgType::Query,
            MsgType::Response,
            MsgType::Heartbeat,
            MsgType::Ok,
            MsgType::Error,
        ] {
            let back = MsgType::from_u8(t as u8).unwrap();
            assert_eq!(t, back);
        }
        assert!(MsgType::from_u8(255).is_none());
    }

    #[test]
    fn encode_decode_query() {
        let q = SearchQuery {
            query: vec![1.0, 2.0, 3.0],
            k: 10,
            dim: 3,
            shard_filter: vec![],
        };
        let bytes = encode(&q);
        let back: SearchQuery = decode(&bytes).unwrap();
        assert_eq!(back.query, q.query);
        assert_eq!(back.k, q.k);
    }

    #[test]
    fn encode_decode_response() {
        let r = SearchResponse {
            results: vec![SearchResult {
                id: 42,
                distance: 0.5,
            }],
            shard_id: 0,
            shard_size: 1000,
            search_time_us: 123,
        };
        let bytes = encode(&r);
        let back: SearchResponse = decode(&bytes).unwrap();
        assert_eq!(back.results.len(), 1);
        assert_eq!(back.results[0].id, 42);
    }
}
