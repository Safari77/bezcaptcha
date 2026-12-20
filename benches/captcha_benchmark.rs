//! Criterion benchmarks for CAPTCHA image generation and token operations.

#![expect(
    clippy::unwrap_used,
    reason = "benchmarks abort immediately if CAPTCHA generation or verification fails"
)]

use std::cell::Cell;

use bezcaptcha::{
    AppState, DEFAULT_MAX_SPENT_NONCES, Hardness, captcha::generate_path_captcha,
    create_captcha_token, verify_captcha_token,
};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};

fn bench_image_generation(c: &mut Criterion) {
    let mut group = c.benchmark_group("image_generation");
    group.sample_size(10);

    group.bench_function("generate_path_captcha", |b| {
        b.iter(|| {
            std::hint::black_box(generate_path_captcha(Hardness::Medium).unwrap());
        });
    });

    group.finish();
}

fn bench_token_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("token_operations");
    let secret = [0x5au8; 32];
    let hardness = Hardness::default();
    let state = AppState::with_capacity_and_hardness(secret, DEFAULT_MAX_SPENT_NONCES, hardness);
    let now_unix = 1_700_000_000;
    let expires_at_unix = now_unix + 60;

    group.bench_function("create_captcha_token", |b| {
        b.iter(|| {
            std::hint::black_box(
                create_captcha_token("73B49E", expires_at_unix, &secret, hardness).unwrap(),
            );
        });
    });

    // Profile fast rejection of forged tokens (proves early rejection without mutex locks or heap allocation).
    let forged_token = format!(
        "{:032x}:{expires_at_unix}:{:064x}:{:064x}",
        0xdeadbeef_u64, 0x1111_2222_u64, 0x3333_4444_u64
    );

    group.bench_function("verify_forged_token_rejection", |b| {
        b.iter(|| {
            let _ = std::hint::black_box(verify_captcha_token(
                "73B49E",
                &forged_token,
                &state,
                now_unix,
            ));
        });
    });

    // Profile valid token verification across monotonic timestamps (500 redemptions/sec -> 30k/bucket,
    // max 90k active across 3 buckets) so SpentNonceStore rotates cleanly and every iteration succeeds.
    let issued_seq = Cell::new(0u64);
    group.bench_function("verify_valid_token_success", |b| {
        b.iter_batched(
            || {
                let seq = issued_seq.get();
                issued_seq.set(seq + 1);
                let sample_now = now_unix + (seq / 500);
                let token =
                    create_captcha_token("73B49E", sample_now + 60, &secret, hardness).unwrap();
                (token, sample_now)
            },
            |(token, sample_now)| {
                std::hint::black_box(verify_captcha_token("73B49E", &token, &state, sample_now))
                    .unwrap();
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

criterion_group!(benches, bench_image_generation, bench_token_operations);
criterion_main!(benches);
