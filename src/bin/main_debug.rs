//! Debug HTTP server exposing ground-truth CAPTCHA answers and optional debug overlays.

use std::{env, error::Error, sync::Arc};

use axum::{
    Json, Router,
    extract::{Query, State},
    http::StatusCode,
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use bezcaptcha::{
    AppState, CHALLENGE_TTL_SECS, DEFAULT_MAX_FAILED_ATTEMPTS, DEFAULT_MAX_SPENT_NONCES,
    VerifyRequest, VerifyResponse,
    captcha::{Hardness, generate_path_captcha_impl},
    create_captcha_token, current_unix_time, verify_captcha_token,
};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Default)]
struct ChallengeQuery {
    hardness: Option<Hardness>,
    debug_overlay: Option<bool>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
struct DebugChallengeResponse {
    prompt: String,
    image_data_url: String,
    token: String,
    expires_in_secs: u64,
    // Provided strictly for debug inspection / benchmarking ground-truth.
    debug_correct_answer: String,
}

// GET /api/captcha/challenge (supports ?hardness=easy|medium|hard and ?debug_overlay=true)
async fn get_challenge_handler(
    State(state): State<Arc<AppState>>,
    Query(query): Query<ChallengeQuery>,
) -> Result<Json<DebugChallengeResponse>, StatusCode> {
    let hardness = query.hardness.unwrap_or(state.hardness);
    let debug_overlay = query.debug_overlay.unwrap_or(false);

    let (challenge, debug_challenge) =
        tokio::task::spawn_blocking(move || generate_path_captcha_impl(hardness, debug_overlay))
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let active_challenge = match (debug_overlay, debug_challenge) {
        (true, Some(dbg)) => dbg,
        _ => challenge,
    };

    let now = current_unix_time();
    let expires_at = now.saturating_add(CHALLENGE_TTL_SECS);
    let token = create_captcha_token(
        &active_challenge.correct_answer,
        expires_at,
        &state.mac_secret,
        hardness,
    )
    .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let base64_webp = BASE64.encode(&active_challenge.webp_bytes);
    let image_data_url = format!("data:image/webp;base64,{base64_webp}");

    Ok(Json(DebugChallengeResponse {
        prompt: active_challenge.prompt,
        image_data_url,
        token,
        expires_in_secs: CHALLENGE_TTL_SECS,
        debug_correct_answer: active_challenge.correct_answer,
    }))
}

// POST /api/captcha/verify
async fn verify_challenge_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<VerifyRequest>,
) -> (StatusCode, Json<VerifyResponse>) {
    let now = current_unix_time();

    match verify_captcha_token(&req.answer, &req.token, &state, now) {
        Ok(()) => (StatusCode::OK, Json(VerifyResponse { valid: true, reason: "verified" })),
        Err(err) => {
            (StatusCode::BAD_REQUEST, Json(VerifyResponse { valid: false, reason: err.as_str() }))
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut secret = [0u8; 32];
    rand::rng().fill_bytes(&mut secret);

    let hardness = match env::args().nth(1).or_else(|| env::var("CAPTCHA_HARDNESS").ok()) {
        Some(val) => val.parse::<Hardness>()?,
        None => Hardness::default(),
    };

    let state = AppState::with_config(
        secret,
        DEFAULT_MAX_SPENT_NONCES,
        hardness,
        DEFAULT_MAX_FAILED_ATTEMPTS,
    );

    let app = Router::new()
        .route("/api/captcha/challenge", get(get_challenge_handler))
        .route("/api/captcha/verify", post(verify_challenge_handler))
        .with_state(state.into());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:3000").await?;

    println!(
        "DEBUG CAPTCHA server listening on http://127.0.0.1:3000 (default hardness: {hardness})"
    );
    axum::serve(listener, app).await?;
    Ok(())
}
