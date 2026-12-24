//! Toolchain-independent hashes for values that cross process boundaries.
//!
//! Position keys (repetition history) and action IDs are exchanged between the
//! CLI referee, the Python extension and saved files, and are compared for exact
//! equality. They used `std`'s `DefaultHasher`, whose algorithm Rust explicitly
//! does not promise to keep, fed by `#[derive(Hash)]` byte streams that are also
//! unspecified. A toolchain bump between two builds would therefore have made
//! every cross-binary history comparison fail.
//!
//! This module fixes both halves: an explicit SipHash-1-3 with zero keys, and
//! explicit byte encodings. The encodings reproduce exactly the stream the old
//! derive-based code produced on rustc 1.92 (little-endian, `usize`/`isize`
//! written as 8 bytes, a length prefix before slices), so existing histories,
//! action IDs, resolver seeds and search trees are unchanged. Golden values in
//! `tests/stable_hash.rs` pin this.

pub struct SipHasher13 {
    v: [u64; 4],
    tail: u64,
    ntail: usize,
    length: usize,
}

impl Default for SipHasher13 {
    fn default() -> Self {
        Self::new()
    }
}

impl SipHasher13 {
    pub const fn new() -> Self {
        Self {
            v: [
                0x736f_6d65_7073_6575,
                0x646f_7261_6e64_6f6d,
                0x6c79_6765_6e65_7261,
                0x7465_6462_7974_6573,
            ],
            tail: 0,
            ntail: 0,
            length: 0,
        }
    }
    #[inline]
    fn round(v: &mut [u64; 4]) {
        v[0] = v[0].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(13) ^ v[0];
        v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(16) ^ v[2];
        v[0] = v[0].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(21) ^ v[0];
        v[2] = v[2].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(17) ^ v[2];
        v[2] = v[2].rotate_left(32);
    }
    #[inline]
    fn block(&mut self, m: u64) {
        self.v[3] ^= m;
        Self::round(&mut self.v);
        self.v[0] ^= m;
    }
    pub fn write(&mut self, bytes: &[u8]) {
        self.length += bytes.len();
        let mut rest = bytes;
        if self.ntail != 0 {
            while self.ntail < 8 && !rest.is_empty() {
                self.tail |= u64::from(rest[0]) << (8 * self.ntail);
                self.ntail += 1;
                rest = &rest[1..];
            }
            if self.ntail < 8 {
                return;
            }
            let m = self.tail;
            self.block(m);
            self.tail = 0;
            self.ntail = 0;
        }
        let mut chunks = rest.chunks_exact(8);
        for chunk in &mut chunks {
            self.block(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        for (i, &b) in chunks.remainder().iter().enumerate() {
            self.tail |= u64::from(b) << (8 * i);
        }
        self.ntail = chunks.remainder().len();
    }
    pub fn write_u8(&mut self, v: u8) {
        self.write(&[v]);
    }
    pub fn write_u64(&mut self, v: u64) {
        self.write(&v.to_le_bytes());
    }
    pub fn write_i64(&mut self, v: i64) {
        self.write(&v.to_le_bytes());
    }
    /// `usize`, `isize`, enum discriminants and slice length prefixes were all
    /// written as 8 little-endian bytes by the derive-based code.
    pub fn write_word(&mut self, v: u64) {
        self.write_u64(v);
    }
    pub fn finish(&self) -> u64 {
        let mut v = self.v;
        let b = ((self.length as u64 & 0xff) << 56) | self.tail;
        v[3] ^= b;
        Self::round(&mut v);
        v[0] ^= b;
        v[2] ^= 0xff;
        for _ in 0..3 {
            Self::round(&mut v);
        }
        v[0] ^ v[1] ^ v[2] ^ v[3]
    }
}

/// Hash of an `i8` slice exactly as `<[i8] as Hash>::hash` fed DefaultHasher:
/// a length prefix, then the raw bytes.
pub fn i8_slice(values: &[i8]) -> u64 {
    let mut h = SipHasher13::new();
    h.write_word(values.len() as u64);
    // The prefix leaves the stream word-aligned. Feed full words directly,
    // without copying every signature through an intermediate byte buffer.
    // Each cast preserves the signed byte's bit pattern (including negatives).
    let (words, rest) = values.as_chunks::<8>();
    h.length += words.len() * 8;
    for word in words {
        h.block(u64::from_le_bytes(word.map(|v| v as u8)));
    }
    let mut tail = [0u8; 8];
    for (b, &v) in tail.iter_mut().zip(rest) {
        *b = v as u8;
    }
    h.write(&tail[..rest.len()]);
    h.finish()
}
