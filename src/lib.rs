//! # `bezcaptcha`
//!
//! Stateless-token, replay-protected path-tracing CAPTCHA library.
//!
//! Dual-licensed under AGPL-3.0-only or commercial terms.
//! See `CONTRIBUTING.md` for contributor licensing details.

pub mod captcha;

use std::{
    collections::{HashMap, HashSet},
    fmt,
    io::Write as _,
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

pub use captcha::{CaptchaChallenge, CaptchaError, Hardness, ParseHardnessError};
use rand::Rng;
use serde::{Deserialize, Serialize};
use shake::{
    Shake256,
    digest::{ExtendableOutput, Update, XofReader},
};
use subtle::ConstantTimeEq;

/// Maximum lifetime of an issued CAPTCHA challenge in seconds (2 minutes).
///
/// Tokens whose expiration timestamp exceeds `now + CHALLENGE_TTL_SECS`
/// or whose expiration timestamp has already passed will be rejected during verification.
pub const CHALLENGE_TTL_SECS: u64 = 120;

/// Output length in bytes of the SHAKE256 message authentication code (MAC).
pub const MAC_OUTPUT_LEN: usize = 32;

/// Default maximum number of spent challenge nonces tracked across all ring-buffer buckets.
///
/// Limits peak memory consumption for spent nonce tracking to approximately 5 MB.
pub const DEFAULT_MAX_SPENT_NONCES: usize = 200_000;

const BUCKET_COUNT: usize = 3;
const BUCKET_DURATION_SECS: u64 = 60;

/// Version prefix prepended as the initial byte in the MAC computation payload.
///
/// Allows breaking format migrations or algorithm upgrades while invalidating older tokens.
pub const CAPTCHA_MAC_VERSION: u8 = 1;

/// Default maximum number of consecutive failed verification attempts allowed per challenge nonce
/// before rejecting further attempts.
pub const DEFAULT_MAX_FAILED_ATTEMPTS: u32 = 5;

/// Minimum cooldown interval in seconds required between verification attempts for the same token nonce.
pub const ATTEMPT_INTERVAL_SECS: u64 = 3;

/// Maximum allowed length in bytes of an answer string before trimming or validation.
pub const MAX_ANSWER_BYTES: usize = 64;

const NONCE_HEX_LEN: usize = 32;
const SIGNATURE_HEX_LEN: usize = MAC_OUTPUT_LEN * 2;
const MAX_TIMESTAMP_LEN: usize = 20; // u64::MAX has 20 decimal digits

/// Maximum permissible byte length of a formatted token string.
///
/// Layout: `nonce (32) + ':' + timestamp (up to 20) + ':' + issue_mac (64) + ':' + answer_mac (64)`.
pub const MAX_TOKEN_LEN: usize =
    NONCE_HEX_LEN + 1 + MAX_TIMESTAMP_LEN + 1 + SIGNATURE_HEX_LEN + 1 + SIGNATURE_HEX_LEN;

const MAX_ISSUE_PAYLOAD_LEN: usize = NONCE_HEX_LEN + 1 + MAX_TIMESTAMP_LEN;
const MAX_PAYLOAD_LEN: usize = NONCE_HEX_LEN + 1 + MAX_TIMESTAMP_LEN + 1 + MAX_ANSWER_BYTES;

const ATTEMPT_PRUNE_INTERVAL_SECS: u64 = 30;

/// Error returned when minting a signed CAPTCHA token fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum TokenError {
    /// The trimmed answer exceeds [`MAX_ANSWER_BYTES`].
    #[error("answer too long")]
    AnswerTooLong,
}

impl TokenError {
    /// Returns a static, lowercase reason string suitable for JSON API responses.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AnswerTooLong => "answer too long",
        }
    }
}

/// Error returned when CAPTCHA token or answer verification fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum VerifyError {
    /// The token failed length, field-count, or nonce hex-decoding checks.
    #[error("malformed token")]
    MalformedToken,
    /// The submitted answer exceeds [`MAX_ANSWER_BYTES`].
    #[error("answer too long")]
    AnswerTooLong,
    /// The expiration timestamp is unparseable or exceeds `now + CHALLENGE_TTL_SECS`.
    #[error("invalid timestamp")]
    InvalidTimestamp,
    /// The challenge expiration timestamp is in the past.
    #[error("challenge expired")]
    Expired,
    /// A hexadecimal MAC field could not be decoded.
    #[error("invalid signature encoding")]
    InvalidSignatureEncoding,
    /// The issuance MAC did not verify against the server secret and hardness level.
    #[error("malformed or forged token")]
    ForgedToken,
    /// The attempt-tracking store lock was poisoned.
    #[error("attempt store unavailable")]
    AttemptStoreUnavailable,
    /// The challenge exceeded the configured maximum number of failed attempts.
    #[error("too many failed attempts")]
    TooManyAttempts,
    /// A verification attempt arrived before [`ATTEMPT_INTERVAL_SECS`] elapsed.
    #[error("attempts are limited to once every 3 seconds")]
    RateLimited,
    /// The bounded attempt store reached its configured capacity.
    #[error("attempt store capacity exceeded")]
    AttemptStoreFull,
    /// The submitted answer did not match the authenticated challenge solution.
    #[error("incorrect answer")]
    IncorrectAnswer,
    /// The spent-nonce store lock was poisoned.
    #[error("nonce store unavailable")]
    NonceStoreUnavailable,
    /// The token nonce was already redeemed by a prior successful verification.
    #[error("token already used")]
    AlreadyUsed,
    /// The bounded spent-nonce store reached its configured capacity.
    #[error("nonce store capacity exceeded")]
    NonceStoreFull,
}

impl VerifyError {
    /// Returns a static, lowercase reason string suitable for JSON API responses.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MalformedToken => "malformed token",
            Self::AnswerTooLong => "answer too long",
            Self::InvalidTimestamp => "invalid timestamp",
            Self::Expired => "challenge expired",
            Self::InvalidSignatureEncoding => "invalid signature encoding",
            Self::ForgedToken => "malformed or forged token",
            Self::AttemptStoreUnavailable => "attempt store unavailable",
            Self::TooManyAttempts => "too many failed attempts",
            Self::RateLimited => "attempts are limited to once every 3 seconds",
            Self::AttemptStoreFull => "attempt store capacity exceeded",
            Self::IncorrectAnswer => "incorrect answer",
            Self::NonceStoreUnavailable => "nonce store unavailable",
            Self::AlreadyUsed => "token already used",
            Self::NonceStoreFull => "nonce store capacity exceeded",
        }
    }
}

#[derive(Debug)]
struct AttemptState {
    failed_attempts: u32,
    last_attempt_unix: u64,
    expires_at_unix: u64,
}

// Bounded and periodically pruned, so attempt tracking cannot grow indefinitely.
#[derive(Debug)]
struct AttemptStore {
    entries: HashMap<[u8; 16], AttemptState>,
    max_entries: usize,
    max_failed_attempts: u32,
    next_prune_unix: u64,
    last_prune_unix: Option<u64>,
}

impl AttemptStore {
    fn new(max_entries: usize, max_failed_attempts: u32) -> Self {
        Self {
            entries: HashMap::new(),
            max_entries,
            max_failed_attempts: max_failed_attempts.max(1),
            next_prune_unix: 0,
            last_prune_unix: None,
        }
    }

    fn prune(&mut self, now_unix: u64) {
        self.entries.retain(|_, attempt| attempt.expires_at_unix >= now_unix);
        self.last_prune_unix = Some(now_unix);
        self.next_prune_unix = now_unix.saturating_add(ATTEMPT_PRUNE_INTERVAL_SECS);
    }

    fn prune_if_needed(&mut self, now_unix: u64) {
        if now_unix >= self.next_prune_unix {
            self.prune(now_unix);
        }
    }

    // Reserves an attempt before any expensive verification work.
    fn begin_attempt(
        &mut self,
        nonce: [u8; 16],
        expires_at_unix: u64,
        now_unix: u64,
    ) -> Result<(), VerifyError> {
        self.prune_if_needed(now_unix);

        if let Some(attempt) = self.entries.get_mut(&nonce) {
            if attempt.failed_attempts >= self.max_failed_attempts {
                return Err(VerifyError::TooManyAttempts);
            }

            let next_allowed = attempt.last_attempt_unix.saturating_add(ATTEMPT_INTERVAL_SECS);

            if now_unix < next_allowed {
                return Err(VerifyError::RateLimited);
            }

            attempt.last_attempt_unix = now_unix;
            attempt.expires_at_unix = attempt.expires_at_unix.max(expires_at_unix);

            return Ok(());
        }

        if self.entries.len() >= self.max_entries {
            if self.last_prune_unix != Some(now_unix) {
                self.prune(now_unix);
            }
            if self.entries.len() >= self.max_entries {
                return Err(VerifyError::AttemptStoreFull);
            }
        }

        self.entries.insert(
            nonce,
            AttemptState { failed_attempts: 0, last_attempt_unix: now_unix, expires_at_unix },
        );

        Ok(())
    }

    fn rollback_unfailed(&mut self, nonce: &[u8; 16]) {
        if self.entries.get(nonce).is_some_and(|attempt| attempt.failed_attempts == 0) {
            self.entries.remove(nonce);
        }
    }

    fn record_failure(&mut self, nonce: &[u8; 16]) {
        if let Some(attempt) = self.entries.get_mut(nonce) {
            attempt.failed_attempts = attempt.failed_attempts.saturating_add(1);
        }
    }

    fn record_success(&mut self, nonce: &[u8; 16]) {
        self.entries.remove(nonce);
    }
}

/// Bounded generational ring-buffer storing spent nonces with O(1) expiry and zero heap keys.
#[derive(Debug)]
pub struct SpentNonceStore {
    current_epoch: u64,
    buckets: [HashSet<[u8; 16]>; BUCKET_COUNT],
    max_nonces: usize,
}

impl SpentNonceStore {
    /// Creates a new [`SpentNonceStore`] capped at `max_nonces` tracked entries.
    #[must_use]
    pub fn new(max_nonces: usize) -> Self {
        Self { current_epoch: 0, buckets: Default::default(), max_nonces }
    }

    /// Returns the total number of spent nonces currently retained across all buckets.
    #[must_use]
    pub fn total_count(&self) -> usize {
        self.buckets.iter().map(HashSet::len).sum()
    }

    fn rotate_if_needed(&mut self, now_unix: u64) {
        let now_epoch = now_unix / BUCKET_DURATION_SECS;
        if self.current_epoch == 0 {
            self.current_epoch = now_epoch;
            return;
        }
        if now_epoch <= self.current_epoch {
            return;
        }

        let elapsed = now_epoch.saturating_sub(self.current_epoch);
        if elapsed >= BUCKET_COUNT as u64 {
            for bucket in &mut self.buckets {
                bucket.clear();
            }
        } else {
            for _ in 0..elapsed {
                self.buckets.rotate_right(1);
                if let Some(newest) = self.buckets.first_mut() {
                    newest.clear();
                }
            }
        }
        self.current_epoch = now_epoch;
    }

    fn is_spent(&mut self, nonce: &[u8; 16], now_unix: u64) -> bool {
        self.rotate_if_needed(now_unix);
        self.buckets.iter().any(|bucket| bucket.contains(nonce))
    }

    /// Rejects previously seen nonces and records `nonce` in the active generation bucket.
    ///
    /// # Errors
    ///
    /// Returns [`VerifyError::AlreadyUsed`] if `nonce` is already present in any active bucket, or
    /// [`VerifyError::NonceStoreFull`] if the store has reached its configured capacity.
    pub fn check_and_insert(&mut self, nonce: [u8; 16], now_unix: u64) -> Result<(), VerifyError> {
        self.rotate_if_needed(now_unix);

        if self.buckets.iter().any(|bucket| bucket.contains(&nonce)) {
            return Err(VerifyError::AlreadyUsed);
        }

        if self.total_count() >= self.max_nonces {
            return Err(VerifyError::NonceStoreFull);
        }

        if let Some(newest) = self.buckets.first_mut() {
            newest.insert(nonce);
        }
        Ok(())
    }
}

/// Shared server application state managing secrets, challenge configuration, and anti-replay stores.
///
/// Tracks spent nonces and rate-limited verification attempts behind thread-safe locks.
pub struct AppState {
    /// 256-bit symmetric key used to sign and authenticate challenge tokens.
    pub mac_secret: [u8; 32],
    /// Default challenge difficulty level used when issuing or verifying tokens.
    pub hardness: Hardness,
    /// Synchronized ring-buffer tracking redeemed nonces to prevent token replay.
    pub spent_nonces: Mutex<SpentNonceStore>,
    attempts: Mutex<AttemptStore>,
}

impl fmt::Debug for AppState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppState")
            .field("mac_secret", &"[REDACTED]")
            .field("hardness", &self.hardness)
            .field("spent_nonces", &self.spent_nonces)
            .field("attempts", &self.attempts)
            .finish()
    }
}

impl AppState {
    /// Constructs a new [`AppState`] with a custom spent nonce capacity and hardness level.
    ///
    /// Sets the maximum failed attempts to [`DEFAULT_MAX_FAILED_ATTEMPTS`].
    #[must_use]
    pub fn with_capacity_and_hardness(
        mac_secret: [u8; 32],
        max_spent_nonces: usize,
        hardness: Hardness,
    ) -> Self {
        Self::with_config(mac_secret, max_spent_nonces, hardness, DEFAULT_MAX_FAILED_ATTEMPTS)
    }

    /// Constructs a new [`AppState`] with explicit capacity, hardness, and retry limits.
    #[must_use]
    pub fn with_config(
        mac_secret: [u8; 32],
        max_spent_nonces: usize,
        hardness: Hardness,
        max_failed_attempts: u32,
    ) -> Self {
        Self {
            mac_secret,
            hardness,
            spent_nonces: Mutex::new(SpentNonceStore::new(max_spent_nonces)),
            attempts: Mutex::new(AttemptStore::new(max_spent_nonces, max_failed_attempts)),
        }
    }
}

/// Outgoing challenge payload sent to the client.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ChallengeResponse {
    /// Human-readable prompt or instructions for the CAPTCHA challenge.
    pub prompt: String,
    /// Data URL encoding the visual CAPTCHA image (e.g., `data:image/webp;base64,...`).
    pub image_data_url: String,
    /// Signed state token containing the nonce, expiration, and authentication MACs.
    pub token: String,
    /// Duration in seconds for which this challenge remains valid.
    pub expires_in_secs: u64,
}

/// Incoming client request payload containing the solution attempt.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct VerifyRequest {
    /// Signed state token originally issued with the challenge.
    pub token: String,
    /// Plaintext answer submitted by the user.
    pub answer: String,
}

/// Result payload returned following a verification attempt.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct VerifyResponse {
    /// Indicates whether the challenge was successfully solved.
    pub valid: bool,
    /// Status description or error explanation (e.g., `"verified"`, `"incorrect answer"`).
    pub reason: &'static str,
}

/// Returns the current UNIX timestamp in whole seconds.
#[must_use]
pub fn current_unix_time() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Copies byte slices sequentially into `buf`, returning the total byte length on success.
fn copy_fields_into(buf: &mut [u8], fields: &[&[u8]]) -> Option<usize> {
    let mut len = 0usize;
    for field in fields {
        let end = len.checked_add(field.len())?;
        let dest = buf.get_mut(len..end)?;
        dest.copy_from_slice(field);
        len = end;
    }
    Some(len)
}

/// Computes a fixed-size SHAKE256 message authentication code (MAC).
///
/// Prepends [`CAPTCHA_MAC_VERSION`], length-prefixed domain tags, length-prefixed secret bytes,
/// and an explicit hardness tag before absorbing the payload to prevent domain confusion and
/// length extension.
#[must_use]
pub fn compute_shake256_mac(
    secret: &[u8],
    hardness: Hardness,
    domain: &[u8],
    payload: &[u8],
) -> [u8; MAC_OUTPUT_LEN] {
    // Explicit tags avoid depending on enum discriminant or display ordering.
    let hardness_tag: u8 = match hardness {
        Hardness::Easy => 0,
        Hardness::Medium => 1,
        Hardness::Hard => 2,
    };

    let mut hasher = Shake256::default();

    // Version is deliberately the first byte of the MAC input.
    hasher.update(&[CAPTCHA_MAC_VERSION]);
    hasher.update(b"captcha");
    // Domain separation distinguishes issuance tags from answer tags.
    hasher.update(&(domain.len() as u64).to_be_bytes());
    hasher.update(domain);
    hasher.update(&(secret.len() as u64).to_be_bytes());
    hasher.update(secret);
    hasher.update(&[hardness_tag]);
    hasher.update(payload);

    let mut reader = hasher.finalize_xof();
    let mut output = [0u8; MAC_OUTPUT_LEN];
    reader.read(&mut output);
    output
}

/// Generates a signed CAPTCHA token containing challenge state and verification tags.
///
/// Generates a cryptographically random 16-byte nonce, normalizes the answer (trimmed and
/// uppercased), and produces a colon-delimited hex token of the form:
/// `<nonce_hex>:<expires_at_unix>:<issue_mac_hex>:<answer_mac_hex>`.
///
/// # Errors
///
/// Returns [`TokenError::AnswerTooLong`] if `answer.trim()` exceeds [`MAX_ANSWER_BYTES`].
pub fn create_captcha_token(
    answer: &str,
    expires_at_unix: u64,
    secret: &[u8],
    hardness: Hardness,
) -> Result<String, TokenError> {
    let trimmed = answer.trim();
    if trimmed.len() > MAX_ANSWER_BYTES {
        return Err(TokenError::AnswerTooLong);
    }

    let mut nonce_bytes = [0u8; 16];
    rand::rng().fill_bytes(&mut nonce_bytes);

    let mut nonce_hex_buf = [0u8; NONCE_HEX_LEN];
    // NONCE_HEX_LEN == 16 * 2, so encoding always succeeds.
    let _ = hex::encode_to_slice(nonce_bytes, &mut nonce_hex_buf);
    let nonce_str = std::str::from_utf8(&nonce_hex_buf).unwrap_or_default();

    // Format `expires_at_unix` on the stack without allocating (u64::MAX is 20 ASCII digits).
    let mut ts_buf = [0u8; MAX_TIMESTAMP_LEN];
    let ts_len = {
        let mut cursor: &mut [u8] = &mut ts_buf;
        let _ = write!(cursor, "{expires_at_unix}");
        MAX_TIMESTAMP_LEN - cursor.len()
    };
    let ts_bytes = ts_buf.get(..ts_len).unwrap_or_default();
    let ts_str = std::str::from_utf8(ts_bytes).unwrap_or_default();

    // 1. MAC proving this challenge was genuinely issued by the server.
    let mut issue_payload = [0u8; MAX_ISSUE_PAYLOAD_LEN];
    let issue_len =
        copy_fields_into(&mut issue_payload, &[&nonce_hex_buf, b":", ts_bytes]).unwrap_or_default();
    let issue_slice = issue_payload.get(..issue_len).unwrap_or_default();
    let issue_mac = compute_shake256_mac(secret, hardness, b"issue", issue_slice);

    // 2. MAC binding the valid answer to the nonce and expiry.
    let mut norm_buf = [0u8; MAX_ANSWER_BYTES];
    let norm_slice = norm_buf.get_mut(..trimmed.len()).ok_or(TokenError::AnswerTooLong)?;
    norm_slice.copy_from_slice(trimmed.as_bytes());
    norm_slice.make_ascii_uppercase();

    let mut answer_payload = [0u8; MAX_PAYLOAD_LEN];
    let answer_len =
        copy_fields_into(&mut answer_payload, &[&nonce_hex_buf, b":", ts_bytes, b":", norm_slice])
            .unwrap_or_default();
    let answer_slice = answer_payload.get(..answer_len).unwrap_or_default();
    let answer_mac = compute_shake256_mac(secret, hardness, b"answer", answer_slice);

    let mut issue_mac_hex = [0u8; SIGNATURE_HEX_LEN];
    let mut answer_mac_hex = [0u8; SIGNATURE_HEX_LEN];
    // SIGNATURE_HEX_LEN == MAC_OUTPUT_LEN * 2, so encoding always succeeds.
    let _ = hex::encode_to_slice(issue_mac, &mut issue_mac_hex);
    let _ = hex::encode_to_slice(answer_mac, &mut answer_mac_hex);

    let mut token = String::with_capacity(
        NONCE_HEX_LEN + 1 + ts_len + 1 + SIGNATURE_HEX_LEN + 1 + SIGNATURE_HEX_LEN,
    );
    token.push_str(nonce_str);
    token.push(':');
    token.push_str(ts_str);
    token.push(':');
    token.push_str(std::str::from_utf8(&issue_mac_hex).unwrap_or_default());
    token.push(':');
    token.push_str(std::str::from_utf8(&answer_mac_hex).unwrap_or_default());
    Ok(token)
}

/// Verifies a submitted CAPTCHA token and user answer against a specified [`Hardness`] level.
///
/// Evaluates validity through the following defense pipeline:
/// 1. Bounds-checks raw input lengths against [`MAX_TOKEN_LEN`] and [`MAX_ANSWER_BYTES`].
/// 2. Validates timestamp freshness within `[now_unix, now_unix + CHALLENGE_TTL_SECS]`.
/// 3. Validates the issuance MAC before accessing state to prevent forged-token store exhaustion.
/// 4. Rejects already-redeemed nonces via [`SpentNonceStore`] before reserving attempt state.
/// 5. Checks attempt cooldown ([`ATTEMPT_INTERVAL_SECS`]) and limits via the internal attempt store.
/// 6. Validates the answer MAC against normalized user input in constant time.
/// 7. Marks the nonce as spent in [`SpentNonceStore`] and clears attempt state to prevent replay attacks.
///
/// # Errors
///
/// Returns a [`VerifyError`] variant describing why verification failed:
/// - [`VerifyError::MalformedToken`] or [`VerifyError::InvalidSignatureEncoding`] for invalid syntax
/// - [`VerifyError::AnswerTooLong`] if `user_input` exceeds [`MAX_ANSWER_BYTES`]
/// - [`VerifyError::InvalidTimestamp`] or [`VerifyError::Expired`] for out-of-window timestamps
/// - [`VerifyError::ForgedToken`] if the issuance MAC is invalid
/// - [`VerifyError::RateLimited`], [`VerifyError::TooManyAttempts`], or [`VerifyError::AttemptStoreFull`]
/// - [`VerifyError::IncorrectAnswer`] if the answer MAC does not match
/// - [`VerifyError::AlreadyUsed`] or [`VerifyError::NonceStoreFull`] on replay or nonce-store exhaustion
/// - [`VerifyError::AttemptStoreUnavailable`] or [`VerifyError::NonceStoreUnavailable`] if a mutex is poisoned
pub fn verify_captcha_token_with_hardness(
    user_input: &str,
    token: &str,
    state: &AppState,
    hardness: Hardness,
    now_unix: u64,
) -> Result<(), VerifyError> {
    // Check raw input lengths before trim(), parsing, or normalization.
    if token.len() > MAX_TOKEN_LEN {
        return Err(VerifyError::MalformedToken);
    }
    if user_input.len() > MAX_ANSWER_BYTES {
        return Err(VerifyError::AnswerTooLong);
    }

    // Iterator parsing: no Vec and no input-proportional allocation.
    let mut parts = token.split(':');

    let nonce = parts.next().ok_or(VerifyError::MalformedToken)?;
    let expires_at_str = parts.next().ok_or(VerifyError::MalformedToken)?;
    let issue_mac_hex = parts.next().ok_or(VerifyError::MalformedToken)?;
    let answer_mac_hex = parts.next().ok_or(VerifyError::MalformedToken)?;

    if parts.next().is_some()
        || nonce.len() != NONCE_HEX_LEN
        || expires_at_str.is_empty()
        || expires_at_str.len() > MAX_TIMESTAMP_LEN
        || issue_mac_hex.len() != SIGNATURE_HEX_LEN
        || answer_mac_hex.len() != SIGNATURE_HEX_LEN
    {
        return Err(VerifyError::MalformedToken);
    }

    let expires_at: u64 = expires_at_str.parse().map_err(|_| VerifyError::InvalidTimestamp)?;

    if now_unix > expires_at {
        return Err(VerifyError::Expired);
    }

    if expires_at > now_unix.saturating_add(CHALLENGE_TTL_SECS) {
        return Err(VerifyError::InvalidTimestamp);
    }

    // Decode directly into fixed-size stack arrays.
    let mut nonce_bytes = [0u8; 16];
    hex::decode_to_slice(nonce, &mut nonce_bytes).map_err(|_| VerifyError::MalformedToken)?;

    let mut issue_signature_bytes = [0u8; MAC_OUTPUT_LEN];
    hex::decode_to_slice(issue_mac_hex, &mut issue_signature_bytes)
        .map_err(|_| VerifyError::InvalidSignatureEncoding)?;

    // Construct nonce:expires_at on the stack to verify issuance authenticity before touching state.
    let mut issue_payload = [0u8; MAX_ISSUE_PAYLOAD_LEN];
    let issue_payload_len =
        copy_fields_into(&mut issue_payload, &[nonce.as_bytes(), b":", expires_at_str.as_bytes()])
            .ok_or(VerifyError::MalformedToken)?;

    let issue_payload_slice =
        issue_payload.get(..issue_payload_len).ok_or(VerifyError::MalformedToken)?;
    let expected_issue_mac =
        compute_shake256_mac(&state.mac_secret, hardness, b"issue", issue_payload_slice);

    // Reject forged tokens here. No locks are held and AttemptStore is completely untouched.
    if expected_issue_mac.ct_eq(&issue_signature_bytes).unwrap_u8() != 1 {
        return Err(VerifyError::ForgedToken);
    }

    let mut answer_signature_bytes = [0u8; MAC_OUTPUT_LEN];
    hex::decode_to_slice(answer_mac_hex, &mut answer_signature_bytes)
        .map_err(|_| VerifyError::InvalidSignatureEncoding)?;

    // Reject already-redeemed tokens before touching AttemptStore so replays leave zero attempt state.
    {
        let mut spent =
            state.spent_nonces.lock().map_err(|_| VerifyError::NonceStoreUnavailable)?;

        if spent.is_spent(&nonce_bytes, now_unix) {
            return Err(VerifyError::AlreadyUsed);
        }
    }

    // Reserve attempt only after authentic issuance is proven, preventing forged-token bucket exhaustion.
    {
        let mut attempts =
            state.attempts.lock().map_err(|_| VerifyError::AttemptStoreUnavailable)?;

        attempts.begin_attempt(nonce_bytes, expires_at, now_unix)?;
    }

    let answer = user_input.trim();
    let answer_len = answer.len(); // Guaranteed <= MAX_ANSWER_BYTES above.

    let mut normalized_answer = [0u8; MAX_ANSWER_BYTES];
    let norm_slice = normalized_answer.get_mut(..answer_len).ok_or(VerifyError::AnswerTooLong)?;
    norm_slice.copy_from_slice(answer.as_bytes());
    norm_slice.make_ascii_uppercase();

    let mut payload = [0u8; MAX_PAYLOAD_LEN];
    let payload_len = copy_fields_into(
        &mut payload,
        &[nonce.as_bytes(), b":", expires_at_str.as_bytes(), b":", norm_slice],
    )
    .ok_or(VerifyError::MalformedToken)?;

    let payload_slice = payload.get(..payload_len).ok_or(VerifyError::MalformedToken)?;
    let expected_answer_mac =
        compute_shake256_mac(&state.mac_secret, hardness, b"answer", payload_slice);

    if expected_answer_mac.ct_eq(&answer_signature_bytes).unwrap_u8() != 1 {
        let mut attempts =
            state.attempts.lock().map_err(|_| VerifyError::AttemptStoreUnavailable)?;

        attempts.record_failure(&nonce_bytes);

        return Err(VerifyError::IncorrectAnswer);
    }

    // The nonce is marked spent before the successful result is returned.
    {
        let mut spent =
            state.spent_nonces.lock().map_err(|_| VerifyError::NonceStoreUnavailable)?;

        if let Err(err) = spent.check_and_insert(nonce_bytes, now_unix) {
            drop(spent);
            if let Ok(mut attempts) = state.attempts.lock() {
                match err {
                    VerifyError::AlreadyUsed => attempts.record_success(&nonce_bytes),
                    VerifyError::NonceStoreFull => attempts.rollback_unfailed(&nonce_bytes),
                    _ => {}
                }
            }
            return Err(err);
        }
    }

    let mut attempts = state.attempts.lock().map_err(|_| VerifyError::AttemptStoreUnavailable)?;

    attempts.record_success(&nonce_bytes);

    Ok(())
}

/// Verifies a submitted CAPTCHA token using the default hardness level configured in [`AppState`].
///
/// Convenience wrapper around [`verify_captcha_token_with_hardness`].
///
/// # Errors
///
/// Returns [`VerifyError`] under the same conditions as [`verify_captcha_token_with_hardness`].
pub fn verify_captcha_token(
    user_input: &str,
    token: &str,
    state: &AppState,
    now_unix: u64,
) -> Result<(), VerifyError> {
    verify_captcha_token_with_hardness(user_input, token, state, state.hardness, now_unix)
}

// Compile-time guards ensuring all public API types remain thread-safe (`Send + Sync`).
const fn assert_send_sync<T: Send + Sync>() {}
const _: () = {
    assert_send_sync::<AppState>();
    assert_send_sync::<SpentNonceStore>();
    assert_send_sync::<ChallengeResponse>();
    assert_send_sync::<VerifyRequest>();
    assert_send_sync::<VerifyResponse>();
    assert_send_sync::<TokenError>();
    assert_send_sync::<VerifyError>();
    assert_send_sync::<Hardness>();
    assert_send_sync::<CaptchaChallenge>();
    assert_send_sync::<CaptchaError>();
    assert_send_sync::<ParseHardnessError>();
};

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "test assertions panic on unexpected lock poisoning or missing entries"
)]
mod tests {
    use super::*;

    #[test]
    fn test_forged_issuance_mac_does_not_leak_into_attempt_store() {
        let secret = [0x11u8; 32];
        let state = AppState::with_capacity_and_hardness(secret, 10, Hardness::Easy);
        let now = 1_000_000;
        let expires_at = now + 60;

        // Craft a forged token with arbitrary nonces and bogus MACs.
        let bogus_issue_mac = "a".repeat(SIGNATURE_HEX_LEN);
        let bogus_answer_mac = "b".repeat(SIGNATURE_HEX_LEN);
        let forged_token =
            format!("{:032x}:{expires_at}:{bogus_issue_mac}:{bogus_answer_mac}", 0xdeadbeef_u64);

        let res =
            verify_captcha_token_with_hardness("ANS1", &forged_token, &state, Hardness::Easy, now);
        assert_eq!(res, Err(VerifyError::ForgedToken));

        // Verify AttemptStore contains zero entries and was never inserted into.
        let attempts = state.attempts.lock().unwrap();
        assert_eq!(attempts.entries.len(), 0);
    }

    #[test]
    fn test_forged_tokens_cannot_exhaust_attempt_store_capacity() {
        let secret = [0x22u8; 32];
        // Constrain capacity to 3 entries to test DoS resilience.
        let state = AppState::with_capacity_and_hardness(secret, 3, Hardness::Easy);
        let now = 1_000_000;
        let expires_at = now + 60;

        // Flood 20 distinct forged tokens, far exceeding the capacity limit of 3.
        for i in 0..20 {
            let forged_token =
                format!("{i:032x}:{expires_at}:{:064x}:{:064x}", 0x1234_u64, 0x5678_u64);
            let res = verify_captcha_token_with_hardness(
                "ANS",
                &forged_token,
                &state,
                Hardness::Easy,
                now,
            );
            // Must fail issuance validation rather than triggering AttemptStoreFull.
            assert_eq!(res, Err(VerifyError::ForgedToken));
        }

        // Verify AttemptStore remained completely unpolluted.
        let attempts = state.attempts.lock().unwrap();
        assert_eq!(attempts.entries.len(), 0);
    }

    #[test]
    fn test_valid_token_wrong_answer_records_attempt() {
        let secret = [0x33u8; 32];
        let state = AppState::with_capacity_and_hardness(secret, 10, Hardness::Easy);
        let now = 1_000_000;
        let expires_at = now + 60;

        let token =
            create_captcha_token("REAL_ANSWER", expires_at, &secret, Hardness::Easy).unwrap();

        let res =
            verify_captcha_token_with_hardness("WRONG_ANSWER", &token, &state, Hardness::Easy, now);
        assert_eq!(res, Err(VerifyError::IncorrectAnswer));

        // Authentic challenge issuance passes, so the failed attempt is recorded.
        let attempts = state.attempts.lock().unwrap();
        assert_eq!(attempts.entries.len(), 1);
        let attempt_state = attempts.entries.values().next().unwrap();
        assert_eq!(attempt_state.failed_attempts, 1);
    }

    #[test]
    fn test_valid_token_success_flow_clears_attempt_and_spends_nonce() {
        let secret = [0x44u8; 32];
        let state = AppState::with_capacity_and_hardness(secret, 10, Hardness::Easy);
        let now = 1_000_000;
        let expires_at = now + 60;

        let token = create_captcha_token("CORRECT", expires_at, &secret, Hardness::Easy).unwrap();

        let res =
            verify_captcha_token_with_hardness("correct", &token, &state, Hardness::Easy, now);
        assert_eq!(res, Ok(()));

        // Attempt entry is removed upon success.
        let attempts = state.attempts.lock().unwrap();
        assert_eq!(attempts.entries.len(), 0);

        // Nonce is tracked as spent in SpentNonceStore.
        let spent = state.spent_nonces.lock().unwrap();
        assert_eq!(spent.total_count(), 1);
    }

    #[test]
    fn test_app_state_debug_redacts_secret() {
        let secret = [0xABu8; 32];
        let state = AppState::with_capacity_and_hardness(secret, 10, Hardness::Medium);
        let dbg = format!("{state:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains("171"));
    }

    #[test]
    fn test_verify_error_display_matches_as_str() {
        let variants = [
            VerifyError::MalformedToken,
            VerifyError::AnswerTooLong,
            VerifyError::InvalidTimestamp,
            VerifyError::Expired,
            VerifyError::InvalidSignatureEncoding,
            VerifyError::ForgedToken,
            VerifyError::AttemptStoreUnavailable,
            VerifyError::TooManyAttempts,
            VerifyError::RateLimited,
            VerifyError::AttemptStoreFull,
            VerifyError::IncorrectAnswer,
            VerifyError::NonceStoreUnavailable,
            VerifyError::AlreadyUsed,
            VerifyError::NonceStoreFull,
        ];
        for err in variants {
            assert_eq!(err.to_string(), err.as_str());
        }
    }

    #[test]
    fn test_token_error_display_matches_as_str() {
        let err = TokenError::AnswerTooLong;
        assert_eq!(err.to_string(), err.as_str());
    }

    #[test]
    fn test_create_captcha_token_enforces_max_trimmed_answer_bytes() {
        let secret = [0x55u8; 32];
        let state = AppState::with_capacity_and_hardness(secret, 10, Hardness::Easy);
        let now = 1_000_000;
        let expires_at = now + 60;

        let too_long = "A".repeat(MAX_ANSWER_BYTES + 1);
        assert_eq!(
            create_captcha_token(&too_long, expires_at, &secret, Hardness::Easy),
            Err(TokenError::AnswerTooLong),
        );

        // Surrounding whitespace beyond MAX_ANSWER_BYTES trims down to the exact boundary.
        let exact_core = "a".repeat(MAX_ANSWER_BYTES);
        let padded = format!("   {exact_core}   ");
        let token = create_captcha_token(&padded, expires_at, &secret, Hardness::Easy).unwrap();
        let res = verify_captcha_token_with_hardness(
            &exact_core.to_ascii_uppercase(),
            &token,
            &state,
            Hardness::Easy,
            now,
        );
        assert_eq!(res, Ok(()));
    }

    #[test]
    fn test_attempt_store_prunes_expired_entries_on_capacity() {
        let secret = [0x66u8; 32];
        let state = AppState::with_capacity_and_hardness(secret, 2, Hardness::Easy);
        let now = 1_000_000;
        let short_expiry = now + 5;

        let t1 = create_captcha_token("ANS1", short_expiry, &secret, Hardness::Easy).unwrap();
        let t2 = create_captcha_token("ANS2", short_expiry, &secret, Hardness::Easy).unwrap();
        let t3 = create_captcha_token("ANS3", now + 60, &secret, Hardness::Easy).unwrap();

        assert_eq!(
            verify_captcha_token_with_hardness("WRONG", &t1, &state, Hardness::Easy, now),
            Err(VerifyError::IncorrectAnswer),
        );
        assert_eq!(
            verify_captcha_token_with_hardness("WRONG", &t2, &state, Hardness::Easy, now),
            Err(VerifyError::IncorrectAnswer),
        );

        // Both slots hold live entries at now + 2.
        assert_eq!(
            verify_captcha_token_with_hardness("ANS3", &t3, &state, Hardness::Easy, now + 2),
            Err(VerifyError::AttemptStoreFull),
        );

        // At now + 6 (inside the 30-second periodic prune interval), t1 and t2 are expired
        // and evicted on demand so t3 verifies cleanly.
        assert_eq!(
            verify_captcha_token_with_hardness("ANS3", &t3, &state, Hardness::Easy, now + 6),
            Ok(()),
        );
    }

    #[test]
    fn test_replaying_redeemed_token_keeps_attempt_store_empty() {
        let secret = [0x77u8; 32];
        let state = AppState::with_capacity_and_hardness(secret, 2, Hardness::Easy);
        let now = 1_000_000;
        let expires_at = now + 60;

        let token = create_captcha_token("SOLVED", expires_at, &secret, Hardness::Easy).unwrap();
        assert_eq!(
            verify_captcha_token_with_hardness("SOLVED", &token, &state, Hardness::Easy, now),
            Ok(()),
        );

        // Immediate replay, replay inside the 3-second cooldown window, and wrong-answer replay
        // all return AlreadyUsed and insert zero entries into AttemptStore.
        assert_eq!(
            verify_captcha_token_with_hardness("SOLVED", &token, &state, Hardness::Easy, now),
            Err(VerifyError::AlreadyUsed),
        );
        assert_eq!(
            verify_captcha_token_with_hardness("SOLVED", &token, &state, Hardness::Easy, now + 1),
            Err(VerifyError::AlreadyUsed),
        );
        assert_eq!(
            verify_captcha_token_with_hardness("WRONG", &token, &state, Hardness::Easy, now + 2),
            Err(VerifyError::AlreadyUsed),
        );

        let attempts = state.attempts.lock().unwrap();
        assert_eq!(attempts.entries.len(), 0);
    }

    #[test]
    fn test_nonce_store_full_rolls_back_fresh_attempt_reservation() {
        let secret = [0x88u8; 32];
        let state = AppState::with_capacity_and_hardness(secret, 1, Hardness::Easy);
        let now = 1_000_000;
        let expires_at = now + 60;

        let t1 = create_captcha_token("FIRST", expires_at, &secret, Hardness::Easy).unwrap();
        let t2 = create_captcha_token("SECOND", expires_at, &secret, Hardness::Easy).unwrap();

        assert_eq!(
            verify_captcha_token_with_hardness("FIRST", &t1, &state, Hardness::Easy, now),
            Ok(()),
        );
        assert_eq!(
            verify_captcha_token_with_hardness("SECOND", &t2, &state, Hardness::Easy, now),
            Err(VerifyError::NonceStoreFull),
        );

        let attempts = state.attempts.lock().unwrap();
        assert_eq!(attempts.entries.len(), 0);
    }
}
