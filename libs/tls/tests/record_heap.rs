//! No plaintext of an outgoing record is left in a freed heap block: the agent's request head
//! (which carries the API key) is sealed in the output buffer, and a reallocation between the
//! copy and the sealing would free a block holding the key.
//!
//! This binary's global allocator scans every block freed while it is armed for the needle
//! (part of the fake key). Its own test binary, so the allocator touches no other test.
//! Covered: the request heads the agent builds for both providers (with and without the
//! Anthropic beta header), keys of 8 to 512 bytes, with and without a body, written into an
//! output buffer of every length/capacity state it can be in after a handshake (empty with
//! the capacity left by earlier flights, or holding unsent records), and the error path
//! (sealing refused: the plaintext must not stay in the buffer's spare capacity).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst};

use vibe_tls::CipherSuite;
use vibe_tls::testing::push_records;

struct Scan;

static ARMED: AtomicBool = AtomicBool::new(false);
static HITS: AtomicUsize = AtomicUsize::new(0);
static NEEDLE: [AtomicU8; 16] = [const { AtomicU8::new(0) }; 16];
static NEEDLE_LEN: AtomicUsize = AtomicUsize::new(0);

fn needle_matches(block: &[u8]) -> bool {
    let n = NEEDLE_LEN.load(SeqCst);
    if n == 0 || block.len() < n {
        return false;
    }
    block.windows(n).any(|w| {
        w.iter()
            .zip(&NEEDLE[..n])
            .all(|(b, x)| *b == x.load(SeqCst))
    })
}

// SAFETY: allocation is delegated to the system allocator unchanged; `dealloc` only reads the
// block it is handed (still owned and valid for `l.size()` bytes until `System.dealloc`)
// before freeing it, and never allocates.
unsafe impl GlobalAlloc for Scan {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // Zero new blocks while armed so recycled glibc tcache chunks from `head()`
        // cannot produce false positives when `dealloc` scans uninitialised spare capacity.
        if ARMED.load(SeqCst) {
            unsafe { System.alloc_zeroed(l) }
        } else {
            unsafe { System.alloc(l) }
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if ARMED.load(SeqCst) {
            // SAFETY: `p` is a live block of `l.size()` bytes (the GlobalAlloc contract)
            // until it is freed below. It may hold uninitialised bytes: it is read as plain
            // bytes, compared, never used otherwise.
            let b = unsafe { core::slice::from_raw_parts(p, l.size()) };
            if needle_matches(b) {
                HITS.fetch_add(1, SeqCst);
            }
        }
        // SAFETY: forwarded with the caller's pointer and layout.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Scan = Scan;

/// One test at a time touches the scanner's state.
static LOCK: Mutex<()> = Mutex::new(());

fn set_needle(n: &[u8]) {
    for (i, b) in n.iter().enumerate() {
        NEEDLE[i].store(*b, SeqCst);
    }
    NEEDLE_LEN.store(n.len(), SeqCst);
}

/// A fake key of `len` bytes whose first (up to) 16 bytes are the needle.
fn key(len: usize) -> Vec<u8> {
    let base = b"KeYnEeDlE0x9z8Q7";
    let k: Vec<u8> = base.iter().copied().cycle().take(len).collect();
    set_needle(&k[..len.min(16)]);
    k
}

/// The head exactly as the agent builds it (`vibe_http::Request::encode` order, then the key
/// header, then the blank line).
fn head(anthropic: bool, beta: bool, body_len: usize, key: &[u8]) -> Vec<u8> {
    let (host, path) = if anthropic {
        ("api.anthropic.com", "/v1/messages")
    } else {
        ("api.deepseek.com", "/chat/completions")
    };
    let mut h = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: vibeos-agent/0.1\r\nAccept: */*\r\nConnection: close\r\nContent-Length: {body_len}\r\nContent-Type: application/json\r\n"
    );
    if anthropic {
        if beta {
            h.push_str("anthropic-beta: server-side-fallback-2026-07-01\r\n");
        }
        h.push_str("anthropic-version: 2026-10-21\r\n");
    }
    let mut v = h.into_bytes();
    v.extend_from_slice(if anthropic {
        b"x-api-key: "
    } else {
        b"authorization: Bearer "
    });
    v.extend_from_slice(key);
    v.extend_from_slice(b"\r\n\r\n");
    v
}

const SECRET: [u8; 32] = [0x42; 32];

/// Writes `data` into an output buffer of length `len` and capacity `cap`; returns how many
/// freed blocks held the needle while the record layer worked (the buffer itself is dropped
/// with the scanner armed too: what its allocation still holds counts).
fn freed_with_needle(data: &[u8], len: usize, cap: usize, seq: u64) -> (usize, bool) {
    let mut out = Vec::with_capacity(cap);
    // Clear any recycled heap bytes in spare capacity before arming the scanner,
    // so Linux glibc tcache reuse from earlier `head()` calls isn't misread as a leak.
    out.resize(cap, 0);
    out.truncate(len);
    out.fill(0xee);
    HITS.store(0, SeqCst);
    ARMED.store(true, SeqCst);
    let (out, r) = push_records(CipherSuite::ChaCha20Poly1305Sha256, &SECRET, seq, out, data);
    let ok = r.is_ok();
    if !ok {
        assert_eq!(out.len(), len, "a failed write leaves the buffer as it was");
    }
    drop(out);
    ARMED.store(false, SeqCst);
    (HITS.load(SeqCst), ok)
}

const KEY_LENS: [usize; 9] = [8, 35, 108, 149, 198, 212, 300, 511, 512];

#[test]
fn the_scanner_sees_a_freed_needle() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let k = key(108);
    ARMED.store(true, SeqCst);
    HITS.store(0, SeqCst);
    drop(k.clone());
    ARMED.store(false, SeqCst);
    assert_eq!(HITS.load(SeqCst), 1, "the scanner works");
}

#[test]
fn request_heads_leave_no_key_in_freed_blocks() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut leaks = Vec::new();
    for (anthropic, beta) in [(true, false), (true, true), (false, false)] {
        for klen in KEY_LENS {
            let k = key(klen);
            for body in [0usize, 1234, 40_000] {
                let mut data = head(anthropic, beta, body, &k);
                data.resize(data.len() + body, b'{');
                // Every capacity an emptied buffer can keep (none, or what earlier flights
                // grew it to), then buffers holding unsent records.
                let mut states: Vec<(usize, usize)> = if body == 0 {
                    (0..=1100).map(|c| (0, c)).collect()
                } else {
                    [0, 8, 256, 512, 1024, 2048, 4096, 16 * 1024 + 22]
                        .iter()
                        .map(|&c| (0, c))
                        .collect()
                };
                states.extend([(5, 8), (100, 128), (300, 512), (1000, 1024), (500, 2048)]);
                for (len, cap) in states {
                    let (hits, ok) = freed_with_needle(&data, len, cap, 0);
                    assert!(ok);
                    if hits > 0 {
                        leaks.push(format!(
                            "anthropic={anthropic} beta={beta} key={klen} body={body} \
                             buffer {len}/{cap}"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        leaks.is_empty(),
        "{} cases left the key in a freed block, e.g. {:?}",
        leaks.len(),
        &leaks[..leaks.len().min(5)]
    );
}

#[test]
fn a_refused_seal_leaves_no_plaintext_behind() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut leaks = Vec::new();
    for klen in KEY_LENS {
        let k = key(klen);
        let data = head(true, false, 10, &k);
        for (len, cap) in [(0, 0), (0, 64), (0, 4096), (100, 128), (300, 8192)] {
            let (hits, ok) = freed_with_needle(&data, len, cap, u64::MAX);
            assert!(!ok, "sealing with an exhausted sequence must fail");
            if hits > 0 {
                leaks.push(format!("key={klen} buffer {len}/{cap}"));
            }
        }
    }
    assert!(leaks.is_empty(), "plaintext left behind: {leaks:?}");
}
