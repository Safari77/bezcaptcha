//! Path-tracing CAPTCHA generation using arc-length resampled cubic Bézier curves,
//! harmonic Fourier jitter, 3D bridge weaves, and `skrifa`-backed glyph rendering.

use std::{f32::consts::PI, fmt, str::FromStr};

use ab_glyph_rasterizer::{Point, Rasterizer, point};
use image::{ExtendedColorType, Rgb, RgbImage, codecs::webp::WebPEncoder};
use imageproc::{drawing::draw_antialiased_line_segment_mut, pixelops::interpolate};
use rand::{Rng, RngExt, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use skrifa::{
    FontRef, MetadataProvider,
    instance::{LocationRef, Size},
    outline::{DrawSettings, OutlinePen},
};

// === Configurable tuning constants for Hardness::Hard ===
// Adjusting these constants automatically tunes vertical port padding, decoy wire count,
// longitudinal badge zones, decoy arc numbers, prompt phrasing, and answer length.

/// Number of genuine left-side origin ports generated for [`Hardness::Hard`].
///
/// Supported range: `4..=6` (with remaining capacity up to 8 used for decoy ports).
pub const HARD_LEFT_PORTS: usize = 4;

/// Number of right-side destination ports generated for [`Hardness::Hard`].
///
/// Supported range: `6..=8`.
pub const HARD_RIGHT_PORTS: usize = 6;

/// Number of sequential alphanumeric badges placed along each traced wire for [`Hardness::Hard`].
///
/// Supported range: `1..=3`.
pub const HARD_BADGES_PER_WIRE: usize = 3;

/// Number of wires the user is prompted to trace for [`Hardness::Hard`].
///
/// Supported range: `2..=3` (must not exceed [`HARD_LEFT_PORTS`]).
pub const HARD_QUERIED_WIRES: usize = 2;

/// Base number of background decoy micro-strokes rendered for [`Hardness::Easy`].
///
/// A random jitter of `0..=10` is added at runtime.
pub const EASY_BG_MICRO_STROKES: usize = 24;

/// Base number of background decoy micro-strokes rendered for [`Hardness::Medium`].
///
/// A random jitter of `0..=10` is added at runtime.
pub const MEDIUM_BG_MICRO_STROKES: usize = 40;

/// Base number of background decoy micro-strokes rendered for [`Hardness::Hard`].
///
/// A random jitter of `0..=10` is added at runtime.
pub const HARD_BG_MICRO_STROKES: usize = 70;

// === Configurable tuning constants for underpass swerves & background micro-strokes (decoys) ===
const MAX_SWERVE_AMP: f32 = 10.0; // Peak dipole scale (actual px shift is ~0.46 * MAX_SWERVE_AMP)
const BG_MICRO_STROKE_LEN_SCALE: f32 = 1.25; // Scales stroke step lengths (e.g. 0.5..=2.5)

// Base32 (geohash) alphabet: 0-9 and b..z minus a/i/l/o.
// Case is chosen per character for maximum human legibility under affine shear and rotation:
// - Uppercase for characters with clearer cap-height geometry or open counters (B, C, F, G, J, K, P, S, V, W, X, Z)
// - Lowercase for characters whose ascenders/descenders prevent digit/letter confusion (d, e, h, m, n, q, r, t, u, y)
const BASE32_ALPHABET: [&str; 32] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "B", "C", "d", "e", "F", "G", "h", "J", "K",
    "m", "n", "P", "q", "r", "S", "t", "u", "V", "W", "X", "y", "Z",
];
const BASE32_ALPHABET_STR: &str = "0123456789BCdeFGhJKmnPqrStuVWXyZ";

const LEFT_PORT_LABELS: [&str; 8] = ["1", "2", "3", "4", "5", "6", "7", "8"];

const EMBEDDED_FONT_DATA: &[u8] =
    include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/minimal.ttf"));

const _: () = assert!(HARD_LEFT_PORTS >= 3 && HARD_LEFT_PORTS <= 6);
const _: () = assert!(HARD_RIGHT_PORTS >= 4 && HARD_RIGHT_PORTS <= 8);
const _: () = assert!(HARD_LEFT_PORTS <= HARD_RIGHT_PORTS);
const _: () = assert!(HARD_BADGES_PER_WIRE >= 1 && HARD_BADGES_PER_WIRE <= 3);
const _: () = assert!(HARD_QUERIED_WIRES >= 2 && HARD_QUERIED_WIRES <= 3);
const _: () = assert!(HARD_QUERIED_WIRES <= HARD_LEFT_PORTS);
const _: () = assert!(BASE32_ALPHABET_STR.len() == BASE32_ALPHABET.len());

/// Error returned when parsing a [`Hardness`] value from a string fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
#[error("invalid hardness level (expected: easy/1, medium/2, or hard/3)")]
pub struct ParseHardnessError;

/// Error returned when CAPTCHA generation or image encoding fails.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CaptchaError {
    /// The embedded TrueType font could not be parsed.
    #[error("failed to load embedded font")]
    FontLoad(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// Encoding the rendered CAPTCHA image to WebP failed.
    #[error("failed to encode WebP image")]
    WebpEncode(#[source] Box<dyn std::error::Error + Send + Sync>),
}

/// Configurable difficulty levels for the path-tracing CAPTCHA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Hardness {
    /// Easiest level: 4 real wires (0 decoys) connecting into 4 right ports, 1 dead-end wire,
    /// 1 badge per wire, and 2 queried wires.
    Easy,
    /// Intermediate level: 3 real wires and 3 decoy wires connecting into 6 right ports,
    /// 2 dead-end wires, 2 badges per wire, and 2 queried wires.
    Medium,
    /// Hardest level: configured via `HARD_*` tuning constants ([`HARD_LEFT_PORTS`],
    /// [`HARD_RIGHT_PORTS`], [`HARD_BADGES_PER_WIRE`], and [`HARD_QUERIED_WIRES`]).
    #[default]
    Hard,
}

impl Hardness {
    /// Returns `(real_wires, decoy_wires, total_right_ports)` for this hardness level.
    #[must_use]
    pub const fn params(self) -> (usize, usize, usize) {
        match self {
            Self::Easy => (4, 0, 4),
            Self::Medium => (3, 3, 6),
            Self::Hard => {
                let decoys = if HARD_RIGHT_PORTS > HARD_LEFT_PORTS {
                    HARD_RIGHT_PORTS - HARD_LEFT_PORTS
                } else {
                    2
                };
                (HARD_LEFT_PORTS, decoys, HARD_RIGHT_PORTS)
            }
        }
    }

    /// Returns the number of dead-end wires originating from left ports that terminate mid-canvas.
    #[must_use]
    pub const fn dead_end_wires(self) -> usize {
        match self {
            Self::Easy => 1,
            Self::Medium | Self::Hard => 2,
        }
    }

    /// Returns the base number of background curved micro-strokes for this hardness level.
    #[must_use]
    pub const fn bg_micro_strokes(self) -> usize {
        match self {
            Self::Easy => EASY_BG_MICRO_STROKES,
            Self::Medium => MEDIUM_BG_MICRO_STROKES,
            Self::Hard => HARD_BG_MICRO_STROKES,
        }
    }

    /// Returns `(queried_wires_count, badges_per_wire, extra_arc_decoy_badges)`.
    #[must_use]
    pub const fn query_config(self) -> (usize, usize, usize) {
        match self {
            Self::Easy => (2, 1, 5),
            Self::Medium => (2, 2, 8),
            Self::Hard => {
                let (real, decoys, _) = self.params();
                let on_wire_badges = (real + decoys) * HARD_BADGES_PER_WIRE;
                // Auto-tune extra decoy numbers on random arcs so the field stays rich without crowding.
                let extra = if on_wire_badges <= 8 {
                    12
                } else if on_wire_badges <= 12 {
                    10
                } else {
                    8
                };
                (HARD_QUERIED_WIRES, HARD_BADGES_PER_WIRE, extra)
            }
        }
    }

    /// Returns the canonical lowercase name of this hardness level.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Easy => "easy",
            Self::Medium => "medium",
            Self::Hard => "hard",
        }
    }
}

impl fmt::Display for Hardness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Easy => write!(f, "easy (4 wires into 4 right ports, 0 decoys)"),
            Self::Medium => {
                write!(f, "medium (3 wires into 6 right ports, 3 decoys, 2 badges/wire)")
            }
            Self::Hard => {
                let (real, decoys, right) = self.params();
                let (queried, badges_per_wire, _) = self.query_config();
                write!(
                    f,
                    "hard ({real} wires into {right} right ports, {decoys} decoys, {queried} queried, {badges_per_wire} badges/wire)",
                )
            }
        }
    }
}

impl FromStr for Hardness {
    type Err = ParseHardnessError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "easy" | "1" | "e" | "low" => Ok(Self::Easy),
            "medium" | "med" | "2" | "m" | "normal" => Ok(Self::Medium),
            "hard" | "3" | "h" | "high" => Ok(Self::Hard),
            _ => Err(ParseHardnessError),
        }
    }
}

/// Generated CAPTCHA challenge image, user prompt, and expected solution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptchaChallenge {
    /// Lossless WebP-encoded challenge image bytes.
    pub webp_bytes: Vec<u8>,
    /// Human-readable instructions identifying which wires to trace.
    pub prompt: String,
    /// Expected answer string (waypoint characters followed by right-port label per queried wire).
    pub correct_answer: String,
}

#[derive(Clone, Copy)]
struct SamplePoint {
    x: f32,
    y: f32,
    nx: f32, // Unit normal X component (-dy/ds)
    ny: f32, // Unit normal Y component ( dx/ds)
    arc_len: f32,
}

// Lightweight stack-allocated coarse sample for fast O(1)-allocation rejection sampling.
const COARSE_STEPS: usize = 48;

#[derive(Clone, Copy, Default)]
struct CoarsePoint {
    x: f32,
    y: f32,
    tx: f32, // Unit tangent X
    ty: f32, // Unit tangent Y
}

#[derive(Clone, Copy)]
struct CubicBezier {
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
}

impl CubicBezier {
    #[inline]
    fn eval(self, t: f32) -> (f32, f32) {
        let u = 1.0 - t;
        let tt = t * t;
        let uu = u * u;
        let uuu = uu * u;
        let ttt = tt * t;

        let x =
            uuu * self.p0.0 + 3.0 * uu * t * self.p1.0 + 3.0 * u * tt * self.p2.0 + ttt * self.p3.0;
        let y =
            uuu * self.p0.1 + 3.0 * uu * t * self.p1.1 + 3.0 * u * tt * self.p2.1 + ttt * self.p3.1;
        (x, y)
    }

    #[inline]
    fn derivative(self, t: f32) -> (f32, f32) {
        let u = 1.0 - t;
        let dx = 3.0 * u * u * (self.p1.0 - self.p0.0)
            + 6.0 * u * t * (self.p2.0 - self.p1.0)
            + 3.0 * t * t * (self.p3.0 - self.p2.0);
        let dy = 3.0 * u * u * (self.p1.1 - self.p0.1)
            + 6.0 * u * t * (self.p2.1 - self.p1.1)
            + 3.0 * t * t * (self.p3.1 - self.p2.1);
        (dx, dy)
    }

    // Evaluates 49 coarse points and unit tangents on the stack (no trig, no heap allocation).
    fn eval_coarse(self) -> [CoarsePoint; COARSE_STEPS + 1] {
        let inv = 1.0 / (COARSE_STEPS as f32);
        std::array::from_fn(|i| {
            let t = (i as f32) * inv;
            let (x, y) = self.eval(t);
            let (dx, dy) = self.derivative(t);
            let inv_len = 1.0 / fast_len(dx, dy).max(1e-5);
            CoarsePoint { x, y, tx: dx * inv_len, ty: dy * inv_len }
        })
    }

    // Resamples this curve into equidistant points along true pixel arc length and applies
    // harmonic normal-vector orientation jitter.
    fn sample_by_arc_length<R: Rng>(self, step_px: f32, rng: &mut R) -> Vec<SamplePoint> {
        const FINE_STEPS: usize = 2000;
        let mut samples = Vec::with_capacity(600);
        let mut prev = self.p0;
        let mut total_len = 0.0;
        let mut next_emit = 0.0;

        let (dx0, dy0) = self.derivative(0.0);
        let norm0 = fast_len(dx0, dy0).max(1e-5);
        samples.push(SamplePoint {
            x: self.p0.0,
            y: self.p0.1,
            nx: -dy0 / norm0,
            ny: dx0 / norm0,
            arc_len: 0.0,
        });

        for i in 1..=FINE_STEPS {
            let t = i as f32 / FINE_STEPS as f32;
            let curr = self.eval(t);
            let seg_len = fast_len(curr.0 - prev.0, curr.1 - prev.1);
            total_len += seg_len;

            if total_len >= next_emit {
                let (dx, dy) = self.derivative(t);
                let norm = fast_len(dx, dy).max(1e-5);
                samples.push(SamplePoint {
                    x: curr.0,
                    y: curr.1,
                    nx: -dy / norm,
                    ny: dx / norm,
                    arc_len: total_len,
                });
                next_emit += step_px;
            }
            prev = curr;
        }

        // Apply continuous multi-frequency normal perturbation.
        let jitter = HarmonicJitter::random(rng);
        for pt in &mut samples {
            let offset = jitter.eval(pt.arc_len, total_len);
            pt.x += pt.nx * offset;
            pt.y += pt.ny * offset;
        }

        recompute_arc_lengths(&mut samples);
        samples
    }
}

#[derive(Clone, Copy)]
struct BadgePlacement {
    x: i32,
    y: i32,
    tx: f32,                 // Local wire unit tangent X component (dy/ds = ny)
    ty: f32,                 // Local wire unit tangent Y component (-dx/ds = -nx)
    wire_idx: Option<usize>, // Some(i) for wire badges, None for decoy arc badges
    digit: &'static str,
}

#[derive(Clone, Copy)]
struct CanvasBounds {
    width: u32,
    height: u32,
    padding: f32,
}

#[derive(Clone, Copy)]
struct PortLayout {
    count: usize,
    height: f32,
    v_pad: f32,
    base_x: f32,
    x_jitter: f32,
}

#[derive(Clone, Copy)]
struct GlyphSpec<'a> {
    text: &'a str,
    center: (i32, i32),
    base_px_scale: f32,
    tangent_angle: f32,
    fg_color: Rgb<u8>,
}

struct SymbolPool<'a> {
    symbols: &'a [&'static str],
    cursor: usize,
}

impl<'a> SymbolPool<'a> {
    const fn new(symbols: &'a [&'static str]) -> Self {
        Self { symbols, cursor: 0 }
    }

    // Picks a character from the shuffled pool, consuming each unique character once before wrapping.
    // Because `BASE32_ALPHABET` has 32 unique characters and right ports + wire badges <= 32,
    // every character in the correct answer is guaranteed to be unique.
    fn pick_non_clashing<R: Rng>(
        &mut self,
        x: f32,
        y: f32,
        existing: &[BadgePlacement],
        rng: &mut R,
    ) -> &'static str {
        const MIN_SAME_DIGIT_DIST_SQ: f32 = 52.0 * 52.0;
        let pool_len = self.symbols.len();
        if pool_len == 0 {
            return "0";
        }
        if let Some(&unique_char) = self.symbols.get(self.cursor) {
            self.cursor += 1;
            return unique_char;
        }
        for attempt in 0..pool_len {
            let Some(&candidate) = self.symbols.get((self.cursor + attempt) % pool_len) else {
                continue;
            };
            let clash = existing.iter().any(|b| {
                b.digit == candidate
                    && dist_sq(x, y, b.x as f32, b.y as f32) < MIN_SAME_DIGIT_DIST_SQ
            });
            if !clash {
                self.cursor += attempt + 1;
                return candidate;
            }
        }
        let fallback = self.symbols.get(rng.random_range(0..pool_len)).copied().unwrap_or("0");
        self.cursor += 1;
        fallback
    }
}

#[inline]
fn dist_sq(x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    let dx = x1 - x2;
    let dy = y1 - y2;
    dx * dx + dy * dy
}

#[inline]
fn fast_len(dx: f32, dy: f32) -> f32 {
    (dx * dx + dy * dy).sqrt()
}

// Continuous stroke weight modulation parameters along a curve's arc length.
#[derive(Clone, Copy)]
struct StrokeModulation {
    base_radius: f32,
    amp1: f32,
    freq1: f32,
    phase1: f32,
    amp2: f32,
    freq2: f32,
    phase2: f32,
}

impl StrokeModulation {
    fn random<R: Rng>(rng: &mut R) -> Self {
        Self {
            base_radius: rng.random_range(0.95..1.25),
            amp1: rng.random_range(0.30..0.48),
            freq1: rng.random_range(0.045..0.085),
            phase1: rng.random_range(0.0..2.0 * PI),
            amp2: rng.random_range(0.15..0.28),
            freq2: rng.random_range(0.13..0.22),
            phase2: rng.random_range(0.0..2.0 * PI),
        }
    }

    #[inline]
    fn radius_at(&self, s: f32) -> f32 {
        let w1 = self.amp1 * (self.freq1 * s + self.phase1).sin();
        let w2 = self.amp2 * (self.freq2 * s + self.phase2).cos();
        (self.base_radius + w1 + w2).clamp(0.45, 1.85)
    }
}

// Draws a variable-thickness antialiased segment using normal-offset sub-strokes
// so stroke weight modulates smoothly along the curve instead of fixed 1px/3x3 segments.
fn draw_modulated_segment_mut(
    img: &mut RgbImage,
    p0: (f32, f32),
    p1: (f32, f32),
    normal: (f32, f32),
    radius: f32,
    color: Rgb<u8>,
) {
    let (nx, ny) = normal;
    let r = radius.clamp(0.4, 2.0);
    // Center core stroke.
    draw_antialiased_line_segment_mut(
        img,
        (p0.0.round() as i32, p0.1.round() as i32),
        (p1.0.round() as i32, p1.1.round() as i32),
        color,
        interpolate,
    );

    // Continually modulate lateral offsets along the local normal vector.
    let steps = (r * 2.0).ceil() as i32;
    let inv_steps = 1.0 / (steps as f32).max(1.0);
    for k in 1..=steps {
        let offset = r * (k as f32) * inv_steps;
        for sign in [-1.0_f32, 1.0_f32] {
            let ox = nx * offset * sign;
            let oy = ny * offset * sign;
            draw_antialiased_line_segment_mut(
                img,
                ((p0.0 + ox).round() as i32, (p0.1 + oy).round() as i32),
                ((p1.0 + ox).round() as i32, (p1.1 + oy).round() as i32),
                color,
                interpolate,
            );
        }
    }
}

#[derive(Clone, Copy)]
enum OutlineSegment {
    Line(Point, Point),
    Quad(Point, Point, Point),
    Cubic(Point, Point, Point, Point),
}

// Collects skrifa outline commands in Y-down image space while tracking tight control-point bounds.
#[derive(Default)]
struct OutlineCollector {
    curves: Vec<OutlineSegment>,
    last: Point,
    last_move: Option<Point>,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    has_points: bool,
}

impl OutlineCollector {
    fn reset(&mut self) {
        self.curves.clear();
        self.last = point(0.0, 0.0);
        self.last_move = None;
        self.min_x = f32::INFINITY;
        self.min_y = f32::INFINITY;
        self.max_x = f32::NEG_INFINITY;
        self.max_y = f32::NEG_INFINITY;
        self.has_points = false;
    }

    #[inline]
    fn include_point(&mut self, p: Point) {
        self.min_x = self.min_x.min(p.x);
        self.min_y = self.min_y.min(p.y);
        self.max_x = self.max_x.max(p.x);
        self.max_y = self.max_y.max(p.y);
        self.has_points = true;
    }

    fn finish(&mut self) {
        // Close any contour that ended without an explicit `close` command.
        self.close();
    }
}

impl OutlinePen for OutlineCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        if self.last_move.is_some() {
            self.close();
        }
        // Flip Y from font coordinates (Y-up) into image coordinates (Y-down).
        let p = point(x, -y);
        self.include_point(p);
        self.last = p;
        self.last_move = Some(p);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let p1 = point(x, -y);
        self.include_point(p1);
        self.curves.push(OutlineSegment::Line(self.last, p1));
        self.last = p1;
    }

    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        let p1 = point(cx0, -cy0);
        let p2 = point(x, -y);
        self.include_point(p1);
        self.include_point(p2);
        self.curves.push(OutlineSegment::Quad(self.last, p1, p2));
        self.last = p2;
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        let p1 = point(cx0, -cy0);
        let p2 = point(cx1, -cy1);
        let p3 = point(x, -y);
        self.include_point(p1);
        self.include_point(p2);
        self.include_point(p3);
        self.curves.push(OutlineSegment::Cubic(self.last, p1, p2, p3));
        self.last = p3;
    }

    fn close(&mut self) {
        if let Some(start) = self.last_move.take() {
            self.curves.push(OutlineSegment::Line(self.last, start));
            self.last = start;
        }
    }
}

// Reusable skrifa + ab_glyph_rasterizer renderer that avoids per-glyph heap allocations.
struct GlyphRenderer<'a> {
    font: FontRef<'a>,
    // Converts full font height (ascent - descent) in pixels into skrifa ppem (units_per_em).
    px_height_to_ppem: f32,
    collector: OutlineCollector,
    rasterizer: Rasterizer,
    alpha_buf: Vec<f32>,
}

#[inline]
fn sample_alpha_bilinear(alpha_buf: &[f32], dims: (usize, usize), sx: f32, sy: f32) -> Option<f32> {
    let (gw_usize, gh_usize) = dims;
    let (gw, gh) = (gw_usize as i32, gh_usize as i32);

    if sx <= -1.0 || sx >= gw as f32 || sy <= -1.0 || sy >= gh as f32 {
        return None;
    }

    let x0 = sx.floor() as i32;
    let y0 = sy.floor() as i32;
    let fx = sx - (x0 as f32);
    let fy = sy - (y0 as f32);

    let (c00, c10, c01, c11) = if x0 >= 0 && x0 + 1 < gw && y0 >= 0 && y0 + 1 < gh {
        let row0 = (y0 as usize) * gw_usize + (x0 as usize);
        let row1 = row0 + gw_usize;
        (
            alpha_buf.get(row0).copied().unwrap_or(0.0),
            alpha_buf.get(row0 + 1).copied().unwrap_or(0.0),
            alpha_buf.get(row1).copied().unwrap_or(0.0),
            alpha_buf.get(row1 + 1).copied().unwrap_or(0.0),
        )
    } else {
        let fetch = |x: i32, y: i32| -> f32 {
            if x < 0 || x >= gw || y < 0 || y >= gh {
                0.0
            } else {
                let idx = (y as usize) * gw_usize + (x as usize);
                alpha_buf.get(idx).copied().unwrap_or(0.0)
            }
        };
        (fetch(x0, y0), fetch(x0 + 1, y0), fetch(x0, y0 + 1), fetch(x0 + 1, y0 + 1))
    };

    let c0 = c00 + fx * (c10 - c00);
    let c1 = c01 + fx * (c11 - c01);
    Some((c0 + fy * (c1 - c0)).clamp(0.0, 1.0))
}

impl<'a> GlyphRenderer<'a> {
    fn new(font_data: &'a [u8]) -> Result<Self, CaptchaError> {
        let font = FontRef::new(font_data).map_err(|err| CaptchaError::FontLoad(Box::new(err)))?;
        let metrics = font.metrics(Size::unscaled(), LocationRef::default());
        let height_unscaled = metrics.ascent - metrics.descent;
        let px_height_to_ppem = if height_unscaled > 0.0 && metrics.units_per_em > 0 {
            f32::from(metrics.units_per_em) / height_unscaled
        } else {
            1.0
        };

        Ok(Self {
            font,
            px_height_to_ppem,
            collector: OutlineCollector::default(),
            rasterizer: Rasterizer::new(1, 1),
            alpha_buf: Vec::with_capacity(32 * 32),
        })
    }

    // Rasterizes a single glyph into `self.alpha_buf` and returns its `(width, height)` in pixels.
    fn rasterize_char(&mut self, ch: char, px_height: f32) -> Option<(usize, usize)> {
        let glyph_id = self.font.charmap().map(ch)?;
        let outline_glyph = self.font.outline_glyphs().get(glyph_id)?;

        self.collector.reset();
        let ppem = px_height * self.px_height_to_ppem;
        let settings = DrawSettings::unhinted(Size::new(ppem), LocationRef::default());
        outline_glyph.draw(settings, &mut self.collector).ok()?;
        self.collector.finish();

        if !self.collector.has_points {
            return None;
        }

        let min_x = self.collector.min_x.floor();
        let min_y = self.collector.min_y.floor();
        let max_x = self.collector.max_x.ceil();
        let max_y = self.collector.max_y.ceil();

        let gw = ((max_x - min_x).max(1.0)) as usize;
        let gh = ((max_y - min_y).max(1.0)) as usize;

        self.rasterizer.reset(gw, gh);
        let shift = |p: Point| point(p.x - min_x, p.y - min_y);
        for &seg in &self.collector.curves {
            match seg {
                OutlineSegment::Line(p0, p1) => {
                    self.rasterizer.draw_line(shift(p0), shift(p1));
                }
                OutlineSegment::Quad(p0, p1, p2) => {
                    self.rasterizer.draw_quad(shift(p0), shift(p1), shift(p2));
                }
                OutlineSegment::Cubic(p0, p1, p2, p3) => {
                    self.rasterizer.draw_cubic(shift(p0), shift(p1), shift(p2), shift(p3));
                }
            }
        }

        let pixel_count = gw.checked_mul(gh)?;
        self.alpha_buf.clear();
        self.alpha_buf.resize(pixel_count, 0.0);
        self.rasterizer.for_each_pixel(|idx, cov| {
            if let Some(slot) = self.alpha_buf.get_mut(idx) {
                *slot = cov.clamp(0.0, 1.0);
            }
        });

        Some((gw, gh))
    }

    // Renders a single glyph with anisotropic aspect scaling, affine shear, subtle rotation,
    // and smooth nonlinear wave/keystone warping using inverse-mapped bilinear sampling.
    fn draw_distorted_glyph_mut<R: Rng>(
        &mut self,
        img: &mut RgbImage,
        spec: GlyphSpec<'_>,
        rng: &mut R,
    ) {
        let Some(ch) = spec.text.chars().next() else {
            return;
        };

        // Keep vertical scale crisp for lowercase glyphs while varying horizontal aspect ratio independently.
        let scale_jitter = rng.random_range(0.94..1.13);
        let aspect_x = rng.random_range(0.80_f32..1.22_f32);
        let Some((gw_usize, gh_usize)) = self.rasterize_char(ch, spec.base_px_scale * scale_jitter)
        else {
            return;
        };
        let (Ok(gw), Ok(gh)) = (i32::try_from(gw_usize), i32::try_from(gh_usize)) else {
            return;
        };

        // Keep text upright for human readability while gently hinting the wire tangent.
        let mut base_ang = spec.tangent_angle;
        if base_ang > PI * 0.5 {
            base_ang -= PI;
        } else if base_ang < -PI * 0.5 {
            base_ang += PI;
        }

        // Apply mild random rotation (+/- 12 deg) and heavily damped tangent influence.
        let rot_deg = rng.random_range(-12.0_f32..=12.0_f32);
        let theta = (base_ang * 0.24).clamp(-0.20, 0.20) + rot_deg.to_radians();
        let (sin_t, cos_t) = theta.sin_cos();

        // Apply random glyph shearing (+/- 16 deg horizontal affine shear, +/- 6 deg vertical shear).
        let shear_x = rng.random_range(-16.0_f32..=16.0_f32).to_radians().tan();
        let shear_y = rng.random_range(-6.0_f32..=6.0_f32).to_radians().tan();

        // Forward affine matrix M = R(theta) * Shear(shx, shy) * Diag(aspect_x, 1.0)
        let m00 = (cos_t - sin_t * shear_y) * aspect_x;
        let m01 = cos_t * shear_x - sin_t;
        let m10 = (sin_t + cos_t * shear_y) * aspect_x;
        let m11 = sin_t * shear_x + cos_t;

        let det = m00 * m11 - m01 * m10;
        if det.abs() < 1e-4 {
            return;
        }
        let inv_det = 1.0 / det;
        let inv00 = m11 * inv_det;
        let inv01 = -m01 * inv_det;
        let inv10 = -m10 * inv_det;
        let inv11 = m00 * inv_det;

        // Smooth C-infinity elastic wave + keystone taper parameters (strictly diffeomorphic, |amp * freq| < 0.30).
        let sign_x = if rng.random_bool(0.5) { 1.0_f32 } else { -1.0_f32 };
        let sign_y = if rng.random_bool(0.5) { 1.0_f32 } else { -1.0_f32 };
        let amp_x = sign_x * rng.random_range(0.55_f32..0.98_f32);
        let amp_y = sign_y * rng.random_range(0.42_f32..0.82_f32);
        let freq_x = rng.random_range(0.20_f32..0.30_f32);
        let freq_y = rng.random_range(0.18_f32..0.28_f32);
        let phase_x = rng.random_range(0.0..(2.0 * PI));
        let phase_y = rng.random_range(0.0..(2.0 * PI));
        let keystone_x = rng.random_range(-0.018_f32..0.018_f32);
        let keystone_y = rng.random_range(-0.014_f32..0.014_f32);
        let sub_x = rng.random_range(-0.55_f32..0.55_f32);
        let sub_y = rng.random_range(-0.55_f32..0.55_f32);

        let half_w = 0.5 * (gw as f32);
        let half_h = 0.5 * (gh as f32);
        let pad = ((half_w.max(half_h) * 1.85).ceil() as i32 + 3).min(28);
        let (img_w, img_h) = (img.width() as i32, img.height() as i32);
        let (center_x, center_y) = spec.center;

        let mut wave_y_lut = [0.0_f32; 64];
        for (idx, slot) in wave_y_lut.iter_mut().enumerate() {
            let dx = (idx as i32) - pad;
            if dx > pad {
                break;
            }
            let rx0 = (dx as f32) + sub_x;
            *slot = amp_y * (rx0 * freq_x + phase_y).sin();
        }

        let [fg_r, ..] = spec.fg_color.0;
        let is_light_fg = fg_r > 128;

        for dy in -pad..=pad {
            let py = center_y + dy;
            if py < 0 || py >= img_h {
                continue;
            }
            let ry0 = (dy as f32) + sub_y;
            let wave_x = amp_x * (ry0 * freq_y + phase_x).sin();

            for dx in -pad..=pad {
                let px = center_x + dx;
                if px < 0 || px >= img_w {
                    continue;
                }

                let rx0 = (dx as f32) + sub_x;
                let cross = rx0 * ry0;
                let lut_idx = usize::try_from(dx + pad).unwrap_or(0);
                let wave_y = wave_y_lut.get(lut_idx).copied().unwrap_or(0.0);
                let rx = rx0 + wave_x + keystone_x * cross;
                let ry = ry0 + wave_y + keystone_y * cross;

                let sx = inv00 * rx + inv01 * ry + half_w - 0.5;
                let sy = inv10 * rx + inv11 * ry + half_h - 0.5;

                let Some(raw_cov) =
                    sample_alpha_bilinear(&self.alpha_buf, (gw_usize, gh_usize), sx, sy)
                else {
                    continue;
                };

                let coverage = if is_light_fg {
                    (raw_cov.powf(0.62) * 1.25).clamp(0.0, 1.0)
                } else {
                    (raw_cov.powf(0.82) * 1.10).clamp(0.0, 1.0)
                };

                if coverage > 0.02 {
                    let dst = *img.get_pixel(px as u32, py as u32);
                    let blended = interpolate(spec.fg_color, dst, coverage);
                    img.put_pixel(px as u32, py as u32, blended);
                }
            }
        }
    }
}

// Multi-frequency Fourier parameters for continuous normal-vector orientation jitter.
struct HarmonicJitter {
    amps: [f32; 3],
    freqs: [f32; 3],
    phases: [f32; 3],
}

impl HarmonicJitter {
    fn random<R: Rng>(rng: &mut R) -> Self {
        Self {
            // Amplitudes kept small (1.0px to 2.8px) so macroscopic shape stays readable.
            amps: [
                rng.random_range(2.0..2.8),
                rng.random_range(1.4..2.1),
                rng.random_range(1.0..1.6),
            ],
            // Incommensurate spatial frequencies (wavelengths ~75px, ~38px, and ~22px).
            freqs: [
                rng.random_range(0.075..0.095),
                rng.random_range(0.155..0.185),
                rng.random_range(0.265..0.310),
            ],
            phases: [
                rng.random_range(0.0..2.0 * PI),
                rng.random_range(0.0..2.0 * PI),
                rng.random_range(0.0..2.0 * PI),
            ],
        }
    }

    // Evaluates normal displacement at arc length s along a wire of total length total_len.
    fn eval(&self, s: f32, total_len: f32) -> f32 {
        if total_len <= 1.0 {
            return 0.0;
        }
        // Smooth sin^2 window pins jitter to 0.0 at both port endpoints (s = 0 and s = total_len).
        let envelope = (PI * (s / total_len).clamp(0.0, 1.0)).sin().powi(2);
        let [a0, a1, a2] = self.amps;
        let [f0, f1, f2] = self.freqs;
        let [p0, p1, p2] = self.phases;
        let wave = a0 * (f0 * s + p0).sin() + a1 * (f1 * s + p1).sin() + a2 * (f2 * s + p2).sin();
        envelope * wave
    }
}

// Generates randomized, non-overlapping port coordinates in top-to-bottom order.
// Varies both the vertical gaps between adjacent ports and the horizontal X alignment
// so a solver cannot rely on fixed grid coordinates or uniform inter-port spacing.
fn random_port_coords<R: Rng>(layout: PortLayout, rng: &mut R) -> Vec<(f32, f32)> {
    if layout.count == 0 {
        return Vec::new();
    }
    if layout.count == 1 {
        let x = layout.base_x + rng.random_range(-layout.x_jitter..=layout.x_jitter);
        let y = layout.height * 0.5 + rng.random_range(-25.0..=25.0);
        return vec![(x, y)];
    }

    let avail_h = (layout.height - 2.0 * layout.v_pad).max(120.0);
    // Guarantee enough vertical clearance that 20px font glyphs never collide.
    let min_gap = (avail_h / (layout.count as f32 + 1.15)).clamp(20.0, 30.0);
    let slack = (avail_h - min_gap * (layout.count as f32 - 1.0)).max(4.0);

    // Distribute slack across top margin, (count - 1) inter-port gaps, and bottom margin.
    let mut weights: Vec<f32> = (0..=layout.count).map(|_| rng.random_range(0.12..1.0)).collect();
    // Give one random inter-port gap extra weight to create asymmetric spacing.
    let wide_slot = rng.random_range(0..=layout.count);
    if let Some(w) = weights.get_mut(wide_slot) {
        *w += rng.random_range(0.8..1.8);
    }

    let weight_sum: f32 = weights.iter().sum::<f32>().max(1e-5);
    let mut coords = Vec::with_capacity(layout.count);
    let first_weight = weights.first().copied().unwrap_or(0.5);
    let mut curr_y = layout.v_pad + slack * (first_weight / weight_sum);

    for (i, &weight) in weights.iter().enumerate().take(layout.count) {
        if i > 0 {
            curr_y += min_gap + slack * (weight / weight_sum);
        }
        let x = layout.base_x + rng.random_range(-layout.x_jitter..=layout.x_jitter);
        coords.push((x, curr_y));
    }

    coords
}

#[derive(Clone, Copy)]
struct WirePorts {
    origin: usize,
    dest: Option<usize>,
}

// Ultra-fast O(1)-allocation clarity check on coarse Bézier curves BEFORE expensive 2000-step sampling.
// Returns (is_acceptable, penalty_score).
// Rejects curves that:
// 1. Cross or graze another wire (< 7.5px) at a shallow angle (|cos(theta)| > 0.86, ~30 deg)
// 2. Overlap or run nearly parallel within 10.5px of another wire for >= 3 coarse steps
fn check_coarse_clarity(
    cand: &[CoarsePoint; COARSE_STEPS + 1],
    existing: &[[CoarsePoint; COARSE_STEPS + 1]],
    cand_ports: WirePorts,
    existing_ports: &[WirePorts],
) -> (bool, f32) {
    const CROSS_DIST_SQ: f32 = 7.5 * 7.5;
    const OVERLAP_DIST_SQ: f32 = 10.5 * 10.5;
    const MAX_SHALLOW_COS: f32 = 0.86; // ~30.6 degrees minimum crossing angle
    const SHARED_PORT_RADIUS_SQ: f32 = 34.0 * 34.0;

    let (Some(&origin_pt), Some(&dest_pt)) = (cand.first(), cand.last()) else {
        return (true, 0.0);
    };

    let mut penalty = 0.0_f32;
    let mut hard_reject = false;

    for (other, other_ports) in existing.iter().zip(existing_ports.iter()) {
        let shares_origin = cand_ports.origin == other_ports.origin;
        let shares_dest = cand_ports.dest.is_some() && cand_ports.dest == other_ports.dest;

        let mut overlap_run = 0usize;

        for &cpt in cand.iter().skip(1) {
            if shares_origin
                && dist_sq(cpt.x, cpt.y, origin_pt.x, origin_pt.y) < SHARED_PORT_RADIUS_SQ
            {
                continue;
            }
            if shares_dest && dist_sq(cpt.x, cpt.y, dest_pt.x, dest_pt.y) < SHARED_PORT_RADIUS_SQ {
                continue;
            }

            let mut step_close = false;
            for &opt in other.iter().skip(1) {
                if (cpt.x - opt.x).abs() > 11.0 || (cpt.y - opt.y).abs() > 11.0 {
                    continue;
                }
                if shares_origin
                    && dist_sq(opt.x, opt.y, origin_pt.x, origin_pt.y) < SHARED_PORT_RADIUS_SQ
                {
                    continue;
                }
                if shares_dest
                    && dist_sq(opt.x, opt.y, dest_pt.x, dest_pt.y) < SHARED_PORT_RADIUS_SQ
                {
                    continue;
                }

                let d2 = dist_sq(cpt.x, cpt.y, opt.x, opt.y);
                if d2 < OVERLAP_DIST_SQ {
                    step_close = true;
                    let cos_ang = (cpt.tx * opt.tx + cpt.ty * opt.ty).abs();
                    if d2 < CROSS_DIST_SQ {
                        if cos_ang > MAX_SHALLOW_COS {
                            hard_reject = true;
                            penalty += 25.0 * MAX_SHALLOW_COS
                                + 200.0
                                + 400.0 * (cos_ang - MAX_SHALLOW_COS);
                        } else if cos_ang > 0.72 {
                            penalty += 25.0 * cos_ang;
                        }
                    } else if cos_ang > 0.88 {
                        penalty += 15.0 * cos_ang;
                    }
                }
            }

            if step_close {
                overlap_run += 1;
                if overlap_run >= 3 {
                    hard_reject = true;
                    penalty += 200.0;
                }
            } else {
                overlap_run = 0;
            }
        }
    }

    (!hard_reject, penalty)
}

// Rejection-samples control points for a full-span wire between `p0` and `p3`.
fn sample_best_full_span_wire<R: Rng>(
    p0: (f32, f32),
    p3: (f32, f32),
    cand_ports: WirePorts,
    bounds: CanvasBounds,
    accepted_coarse: &[[CoarsePoint; COARSE_STEPS + 1]],
    existing_ports: &[WirePorts],
    rng: &mut R,
) -> (CubicBezier, [CoarsePoint; COARSE_STEPS + 1]) {
    const MAX_COARSE_ATTEMPTS: usize = 24;

    let mut best_curve = CubicBezier { p0, p1: p0, p2: p3, p3 };
    let mut best_coarse = [CoarsePoint::default(); COARSE_STEPS + 1];
    let mut best_ok = false;
    let mut best_penalty = f32::INFINITY;
    let y_span = bounds.height as f32 - 2.0 * bounds.padding;

    for _ in 0..MAX_COARSE_ATTEMPTS {
        let p1 = (
            bounds.padding + rng.random_range(68.0..165.0),
            bounds.padding + rng.random_range(0.0..y_span),
        );
        let p2 = (
            bounds.width as f32 - bounds.padding - rng.random_range(68.0..165.0),
            bounds.padding + rng.random_range(0.0..y_span),
        );

        let curve = CubicBezier { p0, p1, p2, p3 };
        let coarse = curve.eval_coarse();
        let (ok, penalty) =
            check_coarse_clarity(&coarse, accepted_coarse, cand_ports, existing_ports);

        let is_better = match (best_ok, ok) {
            (false, true) => true,
            (true, false) => false,
            _ => penalty < best_penalty,
        };
        if is_better {
            best_ok = ok;
            best_penalty = penalty;
            best_curve = curve;
            best_coarse = coarse;
        }
        if ok && penalty < 20.0 {
            break;
        }
    }

    (best_curve, best_coarse)
}

// Recomputes cumulative Euclidean arc length and finite-difference unit normals after displacements.
fn recompute_arc_lengths(samples: &mut [SamplePoint]) {
    let Some((first, rest)) = samples.split_first_mut() else {
        return;
    };
    first.arc_len = 0.0;
    let mut prev_x = first.x;
    let mut prev_y = first.y;
    let mut acc = 0.0;

    for pt in rest.iter_mut() {
        let dx = pt.x - prev_x;
        let dy = pt.y - prev_y;
        let seg = fast_len(dx, dy);
        acc += seg;
        pt.arc_len = acc;
        if seg > 1e-4 {
            pt.nx = -dy / seg;
            pt.ny = dx / seg;
        }
        prev_x = pt.x;
        prev_y = pt.y;
    }

    if let Some(second) = rest.first() {
        first.nx = second.nx;
        first.ny = second.ny;
    }
}

#[derive(Clone, Copy)]
struct PairPortExemption {
    // Maximum arc_len along wire `i` inside a shared origin fork with wire `j` (-1.0 when distinct).
    origin_max_s: f32,
    // Minimum arc_len along wire `i` inside a shared destination funnel with wire `j` (INFINITY when distinct).
    dest_min_s: f32,
}

impl Default for PairPortExemption {
    fn default() -> Self {
        Self { origin_max_s: -1.0, dest_min_s: f32::INFINITY }
    }
}

impl PairPortExemption {
    #[inline]
    fn contains(self, arc_len: f32) -> bool {
        arc_len <= self.origin_max_s || arc_len >= self.dest_min_s
    }
}

const PORT_FORK_CLEAR_RADIUS: f32 = 10.5;

// Measures the initial divergence and terminal convergence arc-length spans for wire pairs sharing
// an origin or destination port so shared-port forks stay uncut and unswerved.
fn compute_shared_port_exemptions(
    all_wires: &[Vec<SamplePoint>],
    wire_ports: &[WirePorts],
    clear_radius: f32,
) -> Vec<PairPortExemption> {
    let n = all_wires.len();
    let clear_radius_sq = clear_radius * clear_radius;
    let mut table = vec![PairPortExemption::default(); n * n];

    for (i, (wire_i, ports_i)) in all_wires.iter().zip(wire_ports.iter()).enumerate() {
        for (j, (wire_j, ports_j)) in all_wires.iter().zip(wire_ports.iter()).enumerate() {
            if i == j {
                continue;
            }

            let mut entry = PairPortExemption::default();

            if ports_i.origin == ports_j.origin {
                for pt in wire_i {
                    let near_other = wire_j.iter().any(|other_pt| {
                        (pt.x - other_pt.x).abs() < clear_radius
                            && (pt.y - other_pt.y).abs() < clear_radius
                            && dist_sq(pt.x, pt.y, other_pt.x, other_pt.y) < clear_radius_sq
                    });
                    if near_other {
                        entry.origin_max_s = pt.arc_len;
                    } else {
                        break;
                    }
                }
            }

            if ports_i.dest.is_some() && ports_i.dest == ports_j.dest {
                for pt in wire_i.iter().rev() {
                    let near_other = wire_j.iter().rev().any(|other_pt| {
                        (pt.x - other_pt.x).abs() < clear_radius
                            && (pt.y - other_pt.y).abs() < clear_radius
                            && dist_sq(pt.x, pt.y, other_pt.x, other_pt.y) < clear_radius_sq
                    });
                    if near_other {
                        entry.dest_min_s = pt.arc_len;
                    } else {
                        break;
                    }
                }
            }

            if let Some(slot) = table.get_mut(i * n + j) {
                *slot = entry;
            }
        }
    }

    table
}

#[derive(Clone, Copy)]
struct WireWave {
    freq: f32,
    phase: f32,
    swerve_flip: bool,
}

impl WireWave {
    #[inline]
    fn elevation_at(self, x: f32) -> f32 {
        (x * self.freq + self.phase).sin()
    }
}

// Generates per-challenge randomized 3D elevation waves with stratified, shuffled phases
// so over/under bridge polarity leaks zero wire-index information while avoiding phase ties.
fn sample_wire_waves<R: Rng>(count: usize, rng: &mut R) -> Vec<WireWave> {
    let denom = (count.max(1)) as f32;
    let base_phase = rng.random_range(0.0..(2.0 * PI));
    let freq = rng.random_range(0.033_f32..0.044_f32);
    let mut phases: Vec<f32> = (0..count)
        .map(|slot| {
            let jitter = rng.random_range(-0.22_f32..0.22_f32);
            (base_phase + ((slot as f32) + jitter) * (2.0 * PI / denom)).rem_euclid(2.0 * PI)
        })
        .collect();
    phases.shuffle(rng);

    phases
        .into_iter()
        .map(|phase| WireWave { freq, phase, swerve_flip: rng.random_bool(0.5) })
        .collect()
}

#[derive(Clone, Copy)]
struct BridgeRadii {
    cut_sq: f32,
    overpass: f32,
}

#[inline]
fn wire_elevation_at(wire_waves: &[WireWave], wire_idx: usize, x: f32) -> f32 {
    wire_waves
        .get(wire_idx)
        .copied()
        .map_or_else(|| (x * 0.038 + (wire_idx as f32) * 1.73).sin(), |w| w.elevation_at(x))
}

#[cfg(test)]
#[inline]
fn classify_wire_bridge(
    all_wires: &[Vec<SamplePoint>],
    port_exemptions: &[PairPortExemption],
    wire_waves: &[WireWave],
    wire_idx: usize,
    pt: SamplePoint,
    radii: BridgeRadii,
) -> (bool, bool) {
    classify_wire_bridge_with_bboxes(
        all_wires,
        None,
        port_exemptions,
        wire_waves,
        wire_idx,
        pt,
        radii,
    )
}

#[inline]
fn classify_wire_bridge_with_bboxes(
    all_wires: &[Vec<SamplePoint>],
    wire_bboxes: Option<&[(f32, f32, f32, f32)]>,
    port_exemptions: &[PairPortExemption],
    wire_waves: &[WireWave],
    wire_idx: usize,
    pt: SamplePoint,
    radii: BridgeRadii,
) -> (bool, bool) {
    let n = all_wires.len();
    let overpass_radius_sq = radii.overpass * radii.overpass;
    let mut is_underpass_cut = false;
    let mut is_overpass_lock = false;

    for (j, other_wire) in all_wires.iter().enumerate() {
        if wire_idx == j {
            continue;
        }
        if let Some(bboxes) = wire_bboxes
            && let Some(&(min_x, max_x, min_y, max_y)) = bboxes.get(j)
            && (pt.x < min_x || pt.x > max_x || pt.y < min_y || pt.y > max_y)
        {
            continue;
        }
        let pair_ij = port_exemptions.get(wire_idx * n + j).copied().unwrap_or_default();
        if pair_ij.contains(pt.arc_len) {
            continue;
        }
        let pair_ji = port_exemptions.get(j * n + wire_idx).copied().unwrap_or_default();

        // Step by 2 along 1px-sampled other_wire (max error 0.5px, cuts inner loop work in half).
        for other_pt in other_wire.iter().step_by(2) {
            if (pt.x - other_pt.x).abs() >= radii.overpass
                || (pt.y - other_pt.y).abs() >= radii.overpass
                || pair_ji.contains(other_pt.arc_len)
            {
                continue;
            }
            let d2 = dist_sq(pt.x, pt.y, other_pt.x, other_pt.y);
            if d2 < overpass_radius_sq {
                let mid_x = 0.5 * (pt.x + other_pt.x);
                let z_self = wire_elevation_at(wire_waves, wire_idx, mid_x);
                let z_other = wire_elevation_at(wire_waves, j, mid_x);

                if z_self < z_other && d2 < radii.cut_sq {
                    is_underpass_cut = true;
                    break;
                } else if z_self >= z_other {
                    is_overpass_lock = true;
                }
            }
        }
        if is_underpass_cut {
            break;
        }
    }

    (is_underpass_cut, is_overpass_lock)
}

// Injects an antisymmetric S-wave deflection centered on each underpass cut so pre-cut tangents miss the exit,
// scaled by crossing angle sin^2(theta) so shallow crossings are never shifted into ambiguous alignment.
fn apply_underpass_swerves(
    all_wires: &mut [Vec<SamplePoint>],
    wire_ports: &[WirePorts],
    wire_waves: &[WireWave],
    cut_radius: f32,
) {
    // Scale spatial spread with amplitude so high MAX_SWERVE_AMP never folds/cusps the wire.
    let swerve_sigma: f32 = (7.0_f32).max(MAX_SWERVE_AMP * 0.85);
    let cut_radius_sq = cut_radius * cut_radius;
    let min_swerve_sep = (swerve_sigma * 3.2).max(26.0);
    let clear_radius = (cut_radius + 4.0).max(PORT_FORK_CLEAR_RADIUS);
    let port_exemptions = compute_shared_port_exemptions(all_wires, wire_ports, clear_radius);
    let n = all_wires.len();

    let wire_bboxes: Vec<(f32, f32, f32, f32)> = all_wires
        .iter()
        .map(|w| {
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for pt in w {
                min_x = min_x.min(pt.x);
                max_x = max_x.max(pt.x);
                min_y = min_y.min(pt.y);
                max_y = max_y.max(pt.y);
            }
            (min_x - cut_radius, max_x + cut_radius, min_y - cut_radius, max_y + cut_radius)
        })
        .collect();

    let mut swerve_centers: Vec<(usize, f32, f32)> = Vec::new();
    let mut wire_candidates: Vec<(f32, f32)> = Vec::with_capacity(8);

    for (i, wire) in all_wires.iter().enumerate() {
        wire_candidates.clear();

        for (j, other_wire) in all_wires.iter().enumerate() {
            if i == j || other_wire.is_empty() {
                continue;
            }
            let &(other_min_x, other_max_x, other_min_y, other_max_y) = wire_bboxes
                .get(j)
                .unwrap_or(&(f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY));
            let pair_ij = port_exemptions.get(i * n + j).copied().unwrap_or_default();
            let pair_ji = port_exemptions.get(j * n + i).copied().unwrap_or_default();

            // Track closest approach (min_d2, best_s, best_signed_amp) across each contiguous cut disk.
            let mut active_segment: Option<(f32, f32, f32)> = None;

            for pt in wire {
                if pair_ij.contains(pt.arc_len)
                    || pt.x < other_min_x
                    || pt.x > other_max_x
                    || pt.y < other_min_y
                    || pt.y > other_max_y
                {
                    if let Some((_, best_s, best_amp)) = active_segment.take()
                        && best_amp.abs() > 0.0
                    {
                        wire_candidates.push((best_s, best_amp));
                    }
                    continue;
                }

                let mut closest: Option<(f32, &SamplePoint)> = None;
                for other_pt in other_wire {
                    if (pt.x - other_pt.x).abs() >= cut_radius
                        || (pt.y - other_pt.y).abs() >= cut_radius
                        || pair_ji.contains(other_pt.arc_len)
                    {
                        continue;
                    }
                    let d2 = dist_sq(pt.x, pt.y, other_pt.x, other_pt.y);
                    if d2 < cut_radius_sq && closest.is_none_or(|(best_d2, _)| d2 < best_d2) {
                        closest = Some((d2, other_pt));
                    }
                }

                if let Some((d2, other_pt)) = closest {
                    let mid_x = 0.5 * (pt.x + other_pt.x);
                    if wire_elevation_at(wire_waves, i, mid_x)
                        < wire_elevation_at(wire_waves, j, mid_x)
                    {
                        let cos_ang = (pt.nx * other_pt.nx + pt.ny * other_pt.ny).abs();
                        let sin_sq = (1.0 - cos_ang * cos_ang).clamp(0.0, 1.0);
                        let signed_amp = if sin_sq > 0.25 {
                            let flip_i = wire_waves.get(i).is_some_and(|w| w.swerve_flip);
                            let flip_j = wire_waves.get(j).is_some_and(|w| w.swerve_flip);
                            let parity = (i + j).is_multiple_of(2) ^ flip_i ^ flip_j;
                            let sign = if parity { 1.0 } else { -1.0 };
                            sign * MAX_SWERVE_AMP * sin_sq
                        } else {
                            0.0
                        };
                        if active_segment.is_none_or(|(min_d2, _, _)| d2 < min_d2) {
                            active_segment = Some((d2, pt.arc_len, signed_amp));
                        }
                        continue;
                    }
                }

                if let Some((_, best_s, best_amp)) = active_segment.take()
                    && best_amp.abs() > 0.0
                {
                    wire_candidates.push((best_s, best_amp));
                }
            }

            if let Some((_, best_s, best_amp)) = active_segment.take()
                && best_amp.abs() > 0.0
            {
                wire_candidates.push((best_s, best_amp));
            }
        }

        wire_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut last_recorded_s = -1000.0_f32;
        for (s_center, signed_amp) in wire_candidates.drain(..) {
            if s_center - last_recorded_s >= min_swerve_sep {
                swerve_centers.push((i, s_center, signed_amp));
                last_recorded_s = s_center;
            }
        }
    }

    // Apply all swerves for a wire in a single pass so s_center indices and normals stay coherent.
    for (wire_idx, wire) in all_wires.iter_mut().enumerate() {
        let total_len = wire.last().map_or(1.0, |p| p.arc_len);
        let mut modified = false;

        for pt in wire.iter_mut() {
            let mut total_delta = 0.0_f32;
            for &(w_idx, s_center, signed_amp) in &swerve_centers {
                if w_idx != wire_idx {
                    continue;
                }
                let ds = pt.arc_len - s_center;
                if ds.abs() < swerve_sigma * 3.2 {
                    let u = ds / swerve_sigma;
                    // Fast algebraic approximation to u * exp(-0.5 * u^2): u / (1 + 0.5 * u^2)^2.
                    let denom = 1.0 + 0.5 * u * u;
                    let dipole = signed_amp * u / (denom * denom);
                    let endpoint_guard = (PI * (pt.arc_len / total_len).clamp(0.0, 1.0)).sin();
                    total_delta += dipole * endpoint_guard;
                }
            }
            if total_delta.abs() > 1e-5 {
                pt.x += pt.nx * total_delta;
                pt.y += pt.ny * total_delta;
                modified = true;
            }
        }

        if modified {
            recompute_arc_lengths(wire);
        }
    }
}

// Asymmetric dash-dot-dash cadence (period = 34px) with spatial chirp modulation to defeat
// fixed-stride Hough/Radon transforms and short-horizon gap extrapolation.
#[inline]
fn is_dash_on(arc_len: f32, phase_offset: f32) -> bool {
    let warped_s = arc_len + 9.5 * (arc_len * 0.021 + phase_offset * 0.18).sin();
    let pos = (warped_s + phase_offset).rem_euclid(34.0);
    (pos < 14.0) || (18.5..24.0).contains(&pos)
}

#[inline]
fn decoy_arc_step_visible(
    d2_self: f32,
    halo_radius_sq: f32,
    solid_lock_radius_sq: f32,
    arc_s: f32,
    dash_phase: f32,
) -> bool {
    d2_self > halo_radius_sq && (d2_self <= solid_lock_radius_sq || is_dash_on(arc_s, dash_phase))
}

// A decoy badge must not touch another wire. Besides making ownership ambiguous,
// its halo would otherwise cut a gap in that wire as well.
fn decoy_site_is_clear(
    all_wires: &[Vec<SamplePoint>],
    own_wire_idx: usize,
    pt: &SamplePoint,
) -> bool {
    // Slightly more than the 17.5px clearance used for arc decoys.
    const MIN_FOREIGN_WIRE_D2: f32 = 18.0 * 18.0;

    all_wires.iter().enumerate().all(|(other_idx, other_wire)| {
        other_idx == own_wire_idx
            || other_wire
                .iter()
                .step_by(3)
                .all(|other_pt| dist_sq(pt.x, pt.y, other_pt.x, other_pt.y) >= MIN_FOREIGN_WIRE_D2)
    })
}

// Places `badges_per_wire` sequential waypoint digits along each active wire across longitudinal bands.
// Randomizes horizontal positions within each band so queried wire badges are never biased
// toward the leftmost slots, and centers all wire badges directly on their wire.
fn select_wire_badges<R: Rng>(
    all_wires: &[Vec<SamplePoint>],
    badged_wire_count: usize,
    queried_wires: &[usize],
    badges_per_wire: usize,
    pool: &mut SymbolPool<'_>,
    rng: &mut R,
) -> (Vec<Vec<BadgePlacement>>, Vec<BadgePlacement>) {
    let total_wires = badged_wire_count.min(all_wires.len());
    let mut per_wire: Vec<Vec<BadgePlacement>> =
        vec![Vec::with_capacity(badges_per_wire); all_wires.len()];
    let mut all_placed: Vec<BadgePlacement> = Vec::with_capacity(total_wires * badges_per_wire);

    // Prioritize queried wires for clean spacing, but randomize their longitudinal target frac.
    let mut order = Vec::with_capacity(total_wires);
    order.extend_from_slice(queried_wires);
    for idx in 0..total_wires {
        if !queried_wires.contains(&idx) {
            order.push(idx);
        }
    }

    let band_span = 0.68 / (badges_per_wire as f32);
    let mut fracs: Vec<f32> = Vec::with_capacity(total_wires);

    for band in 0..badges_per_wire {
        let band_min = 0.16 + (band as f32) * band_span;
        let band_max = band_min + band_span;

        // Shuffle horizontal target fractions inside this band so queried wires don't always sit left.
        fracs.clear();
        fracs.extend((0..total_wires).map(|slot| {
            let t = (slot as f32 + rng.random_range(0.15..0.85)) / (total_wires as f32);
            band_min + 0.03 + t * (band_span - 0.06)
        }));
        fracs.shuffle(rng);

        for (&idx, &raw_frac) in order.iter().zip(fracs.iter()) {
            let Some(wire) = all_wires.get(idx) else {
                continue;
            };
            if wire.is_empty() {
                continue;
            }
            let is_queried = queried_wires.contains(&idx);
            let frac = raw_frac.clamp(band_min + 0.02, band_max - 0.02);

            let last_idx = wire.len().saturating_sub(1);
            let min_idx = ((wire.len() as f32 * band_min) as usize).max(32).min(last_idx);
            let max_idx = ((wire.len() as f32 * band_max) as usize)
                .min(wire.len().saturating_sub(32))
                .max(min_idx)
                .min(last_idx);
            let center_idx = ((wire.len() as f32 * frac) as usize).clamp(min_idx, max_idx);
            let (start_idx, end_idx, cand_step) = if is_queried {
                (min_idx, max_idx, 3)
            } else {
                let search_radius = (58 / badges_per_wire).max(24);
                (
                    center_idx.saturating_sub(search_radius).max(min_idx),
                    (center_idx + search_radius).min(max_idx),
                    6,
                )
            };

            let mut best_pt: Option<SamplePoint> = None;
            let mut best_score = f32::NEG_INFINITY;

            for (cand_idx, &pt) in
                wire.iter().enumerate().take(end_idx + 1).skip(start_idx).step_by(cand_step)
            {
                // Optional decoy badges require strict foreign-wire clearance.
                if !is_queried && !decoy_site_is_clear(all_wires, idx, &pt) {
                    continue;
                }
                let mut min_wire_d2 = f32::INFINITY;
                let mut min_queried_d2 = f32::INFINITY;

                for (other_idx, other_wire) in all_wires.iter().enumerate() {
                    if idx == other_idx {
                        continue;
                    }
                    let is_other_queried = queried_wires.contains(&other_idx);
                    for other_pt in other_wire.iter().step_by(3) {
                        if (pt.x - other_pt.x).abs() >= 35.0 || (pt.y - other_pt.y).abs() >= 35.0 {
                            continue;
                        }
                        let d2 = dist_sq(pt.x, pt.y, other_pt.x, other_pt.y);
                        if d2 < min_wire_d2 {
                            min_wire_d2 = d2;
                        }
                        if is_other_queried && d2 < min_queried_d2 {
                            min_queried_d2 = d2;
                        }
                    }
                }

                let mut min_badge_d2 = f32::INFINITY;
                for b in &all_placed {
                    let d2 = dist_sq(pt.x, pt.y, b.x as f32, b.y as f32);
                    if d2 < min_badge_d2 {
                        min_badge_d2 = d2;
                    }
                }

                // Enforce cliff penalties below 18px foreign-wire clearance (18^2 = 324; halo-cut zone < 14^2 = 196)
                // and below 24px inter-badge spacing (24^2 = 576) so clear wire segments always beat crossings.
                let wire_term = if min_wire_d2 < 196.0 {
                    min_wire_d2 * 16.0 - 8500.0
                } else if min_wire_d2 < 324.0 {
                    min_wire_d2 * 8.0 - 5000.0
                } else {
                    min_wire_d2.min(900.0) * 1.5
                };

                let badge_term = if min_badge_d2 < 576.0 {
                    min_badge_d2 * 8.0 - 7500.0
                } else {
                    min_badge_d2.min(1600.0) * 1.5
                };

                let mut score = wire_term + badge_term;
                if !is_queried {
                    score += min_queried_d2.min(1225.0) * 1.6;
                }
                score -= (cand_idx as f32 - center_idx as f32).abs() * 1.2;

                if score > best_score {
                    best_score = score;
                    best_pt = Some(pt);
                }
            }

            let best_pt = match best_pt {
                Some(pt) => pt,
                // Decoys are optional: skip placement if no candidate has sufficient wire clearance.
                None if !is_queried => continue,
                // Mandatory answer badges fall back to the band center so answer length stays exact.
                None => {
                    let Some(&fallback_pt) = wire.get(center_idx).or_else(|| wire.first()) else {
                        continue;
                    };
                    fallback_pt
                }
            };

            let bx = best_pt.x.round() as i32;
            let by = best_pt.y.round() as i32;
            let digit = pool.pick_non_clashing(bx as f32, by as f32, &all_placed, rng);
            // Unit tangent vector t(s) from unit normal (-dy/ds, dx/ds) -> (dx/ds, dy/ds) = (ny, -nx).
            let placement = BadgePlacement {
                x: bx,
                y: by,
                tx: best_pt.ny,
                ty: -best_pt.nx,
                wire_idx: Some(idx),
                digit,
            };
            if let Some(wire_badges) = per_wire.get_mut(idx) {
                wire_badges.push(placement);
            }
            all_placed.push(placement);
        }
    }

    // Ensure badges on each wire are strictly ordered left-to-right by X coordinate.
    for wire_badges in &mut per_wire {
        wire_badges.sort_by_key(|b| b.x);
    }

    (per_wire, all_placed)
}

// Places extra decoy numbers in open pockets (especially near the left ports and between wires)
// so a bot cannot simply pick the closest number to port 1 or 2. Each decoy number is paired
// with a curved dashed micro-stroke passing directly through its halo.
fn select_decoy_arc_badges<R: Rng>(
    all_wires: &[Vec<SamplePoint>],
    all_placed: &mut Vec<BadgePlacement>,
    extra_count: usize,
    bounds: CanvasBounds,
    pool: &mut SymbolPool<'_>,
    rng: &mut R,
) -> Vec<BadgePlacement> {
    const MIN_WIRE_CLEARANCE_SQ: f32 = 16.0 * 16.0;
    const MIN_BADGE_CLEARANCE_SQ: f32 = 22.5 * 22.5;

    let mut decoy_badges = Vec::with_capacity(extra_count);
    let min_x = bounds.padding + 22.0;
    let max_x = (bounds.width as f32) - bounds.padding - 26.0;
    let min_y = 20.0_f32;
    let max_y = (bounds.height as f32) - 20.0;

    for slot in 0..extra_count {
        // Bias the first half of decoy numbers toward the left half of the canvas
        // to trap nearest-neighbor / port-proximity heuristics.
        let x_upper = if slot * 2 < extra_count {
            bounds.padding + (bounds.width as f32 - 2.0 * bounds.padding) * 0.55
        } else {
            max_x
        };

        let mut best_cand: Option<(f32, f32, f32)> = None;
        for _ in 0..45 {
            let cx = rng.random_range(min_x..x_upper.max(min_x + 20.0));
            let cy = rng.random_range(min_y..max_y);

            let badge_ok = all_placed
                .iter()
                .all(|b| dist_sq(cx, cy, b.x as f32, b.y as f32) >= MIN_BADGE_CLEARANCE_SQ);
            if !badge_ok {
                continue;
            }

            let mut min_w_d2 = f32::INFINITY;
            for wire in all_wires {
                for wpt in wire.iter().step_by(5) {
                    let d2 = dist_sq(cx, cy, wpt.x, wpt.y);
                    if d2 < min_w_d2 {
                        min_w_d2 = d2;
                    }
                }
            }

            if min_w_d2 >= MIN_WIRE_CLEARANCE_SQ {
                let score = min_w_d2.min(1600.0);
                if best_cand.is_none_or(|(_, _, s)| score > s) {
                    best_cand = Some((cx, cy, score));
                }
            }
        }

        if let Some((cx, cy, _)) = best_cand {
            let bx = cx.round() as i32;
            let by = cy.round() as i32;
            let digit = pool.pick_non_clashing(bx as f32, by as f32, all_placed, rng);
            let theta0 = rng.random_range(-0.65_f32..0.65_f32);
            let placement = BadgePlacement {
                x: bx,
                y: by,
                tx: theta0.cos(),
                ty: theta0.sin(),
                wire_idx: None,
                digit,
            };
            all_placed.push(placement);
            decoy_badges.push(placement);
        }
    }

    decoy_badges
}

#[derive(Clone, Copy)]
struct PortStyle {
    px_scale: f32,
    stroke_color: Rgb<u8>,
    bg_color: Rgb<u8>,
}

// Draws an organic elliptical/harmonic-wobbled filled pebble halo using Chebyshev angle polynomials
// so inverted badges and ports vary continuously in shape and radius without rigid r=10 rings.
fn draw_organic_halo_mut<R: Rng>(
    img: &mut RgbImage,
    center: (i32, i32),
    base_radius: f32,
    fill_color: Rgb<u8>,
    rng: &mut R,
) {
    let r0 = base_radius * rng.random_range(0.98_f32..1.14_f32);
    let inv_sx = 1.0 / rng.random_range(0.92_f32..1.18_f32);
    let inv_sy = 1.0 / rng.random_range(0.95_f32..1.16_f32);
    let rot = rng.random_range(0.0..(2.0 * PI));
    let (sin_r, cos_r) = rot.sin_cos();
    let a2 = rng.random_range(-0.09_f32..0.09_f32);
    let b2 = rng.random_range(-0.09_f32..0.09_f32);
    let a3 = rng.random_range(-0.06_f32..0.06_f32);

    let bound = (r0 * 1.38).ceil() as i32 + 1;
    let (img_w, img_h) = (img.width() as i32, img.height() as i32);
    let (cx, cy) = center;

    for dy in -bound..=bound {
        let py = cy + dy;
        if py < 0 || py >= img_h {
            continue;
        }
        let fy = dy as f32;
        for dx in -bound..=bound {
            let px = cx + dx;
            if px < 0 || px >= img_w {
                continue;
            }
            let fx = dx as f32;
            let ex = (fx * cos_r + fy * sin_r) * inv_sx;
            let ey = (-fx * sin_r + fy * cos_r) * inv_sy;
            let r = fast_len(ex, ey);

            let r_bound = if r < 1e-4 {
                r0
            } else {
                let ux = ex / r;
                let uy = ey / r;
                let ux2 = ux * ux;
                let uy2 = uy * uy;
                let cos2 = ux2 - uy2;
                let sin2 = 2.0 * ux * uy;
                let sin3 = uy * (3.0 * ux2 - uy2);
                r0 * (1.0 + a2 * cos2 + b2 * sin2 + a3 * sin3)
            };

            let cov = (r_bound - r + 0.5).clamp(0.0, 1.0);
            if cov >= 0.995 {
                img.put_pixel(px as u32, py as u32, fill_color);
            } else if cov > 0.02 {
                let dst = *img.get_pixel(px as u32, py as u32);
                img.put_pixel(px as u32, py as u32, interpolate(fill_color, dst, cov));
            }
        }
    }
}

// Frames normal-contrast badges with thin curved lateral bracket arcs perpendicular to the wire
// so humans spot waypoint badges immediately while connected-component halo filters see multi-part ink.
fn draw_badge_brackets_mut<R: Rng>(
    img: &mut RgbImage,
    center: (i32, i32),
    tangent_angle: f32,
    stroke_color: Rgb<u8>,
    rng: &mut R,
) {
    let ring_r = rng.random_range(8.8_f32..9.6_f32);
    let half_thickness = rng.random_range(0.55_f32..0.78_f32);
    let half_span_cos = rng.random_range(0.52_f32..0.68_f32).cos();
    let norm_angle = tangent_angle + PI * 0.5 + rng.random_range(-0.18_f32..0.18_f32);
    let (ny, nx) = norm_angle.sin_cos();

    let bound = (ring_r + half_thickness + 1.5).ceil() as i32;
    let (img_w, img_h) = (img.width() as i32, img.height() as i32);
    let (cx, cy) = center;

    for dy in -bound..=bound {
        let py = cy + dy;
        if py < 0 || py >= img_h {
            continue;
        }
        let fy = dy as f32;
        for dx in -bound..=bound {
            let px = cx + dx;
            if px < 0 || px >= img_w {
                continue;
            }
            let fx = dx as f32;
            let r = fast_len(fx, fy);
            if r < 5.0 {
                continue;
            }
            let radial_dist = (r - ring_r).abs();
            if radial_dist > half_thickness + 0.6 {
                continue;
            }
            let align = ((fx * nx + fy * ny) / r).abs();
            if align < half_span_cos {
                continue;
            }
            let ang_fade = ((align - half_span_cos) * 14.0).clamp(0.0, 1.0);
            let rad_cov = (half_thickness + 0.5 - radial_dist).clamp(0.0, 1.0);
            let cov = rad_cov * ang_fade * 0.90;
            if cov > 0.03 {
                let dst = *img.get_pixel(px as u32, py as u32);
                img.put_pixel(px as u32, py as u32, interpolate(stroke_color, dst, cov));
            }
        }
    }
}

fn draw_port_labels<R: Rng>(
    img: &mut RgbImage,
    renderer: &mut GlyphRenderer<'_>,
    coords: &[(f32, f32)],
    labels: &[&str],
    style: PortStyle,
    rng: &mut R,
) {
    for (&(px, py), &label) in coords.iter().zip(labels.iter()) {
        let cx = (px + 5.0).round() as i32;
        let cy = py.round() as i32;
        let fg_color = if rng.random_bool(0.45) {
            draw_organic_halo_mut(img, (cx, cy), 10.6, style.stroke_color, rng);
            style.bg_color
        } else {
            style.stroke_color
        };
        renderer.draw_distorted_glyph_mut(
            img,
            GlyphSpec {
                text: label,
                center: (cx, cy),
                base_px_scale: style.px_scale,
                tangent_angle: 0.0,
                fg_color,
            },
            rng,
        );
    }
}

// Draws the pristine cubic Béziers for the correct answer wires (before harmonic jitter
// and underpass swerves), and outlines their answer badges.
fn draw_debug_overlay(
    img: &mut RgbImage,
    clear_beziers: &[CubicBezier],
    per_wire_badges: &[Vec<BadgePlacement>],
    queried_wires: &[usize],
) {
    const CURVE_STEPS: usize = 512;
    let red = Rgb([255, 0, 0]);

    // Draw only the Bézier curves belonging to the correct answer wires.
    for &wire_idx in queried_wires {
        let Some(&curve) = clear_beziers.get(wire_idx) else {
            continue;
        };
        let mut previous = curve.p0;

        for step in 1..=CURVE_STEPS {
            let t = step as f32 / CURVE_STEPS as f32;
            let current = curve.eval(t);

            draw_antialiased_line_segment_mut(
                img,
                (previous.0.round() as i32, previous.1.round() as i32),
                (current.0.round() as i32, current.1.round() as i32),
                red,
                interpolate,
            );

            previous = current;
        }
    }

    // Highlight the badges on the queried wires that form the correct answer.
    let (img_w, img_h) = (img.width() as i32, img.height() as i32);
    for &wire_idx in queried_wires {
        let Some(badges) = per_wire_badges.get(wire_idx) else {
            continue;
        };
        for badge in badges {
            // Draw a solid, gap-free 2px ring covering radius 11 to 12 (10.5 <= r <= 12.5).
            for dy in -13..=13 {
                for dx in -13..=13 {
                    let d2 = dx * dx + dy * dy;
                    // 10.5^2 = 110.25, 12.5^2 = 156.25.
                    if (111..=156).contains(&d2) {
                        let px = badge.x + dx;
                        let py = badge.y + dy;
                        if px >= 0 && px < img_w && py >= 0 && py < img_h {
                            img.put_pixel(px as u32, py as u32, red);
                        }
                    }
                }
            }
        }
    }
}

/// Generates a single path-tracing CAPTCHA challenge at the requested [`Hardness`].
///
/// # Errors
///
/// Returns [`CaptchaError::FontLoad`] if the embedded font cannot be parsed, or
/// [`CaptchaError::WebpEncode`] if lossless WebP encoding fails.
pub fn generate_path_captcha(hardness: Hardness) -> Result<CaptchaChallenge, CaptchaError> {
    generate_path_captcha_impl(hardness, false).map(|(challenge, _)| challenge)
}

/// Generates a CAPTCHA challenge along with a debug-overlay copy highlighting the solution.
///
/// Returns `(original_challenge, debug_overlay_challenge)` with pristine red Bézier curves and
/// circled answer badges drawn on the debug image. Do not serve the debug variant to end users.
///
/// # Errors
///
/// Returns [`CaptchaError::FontLoad`] if the embedded font cannot be parsed, or
/// [`CaptchaError::WebpEncode`] if lossless WebP encoding fails.
pub fn generate_path_captcha_with_debug_overlay(
    hardness: Hardness,
) -> Result<(CaptchaChallenge, CaptchaChallenge), CaptchaError> {
    let (challenge, debug_challenge) = generate_path_captcha_impl(hardness, true)?;
    let debug_challenge = debug_challenge.unwrap_or_else(|| challenge.clone());
    Ok((challenge, debug_challenge))
}

/// Generates a CAPTCHA challenge and optionally renders a debug-overlay variant.
///
/// # Errors
///
/// Returns [`CaptchaError::FontLoad`] if the embedded font cannot be parsed, or
/// [`CaptchaError::WebpEncode`] if lossless WebP encoding fails.
pub fn generate_path_captcha_impl(
    hardness: Hardness,
    debug_overlay: bool,
) -> Result<(CaptchaChallenge, Option<CaptchaChallenge>), CaptchaError> {
    const WIDTH: u32 = 460;
    const HEIGHT: u32 = 270;
    const PADDING: f32 = 36.0;
    const MAX_COARSE_ATTEMPTS: usize = 24;
    const CANVAS: CanvasBounds = CanvasBounds { width: WIDTH, height: HEIGHT, padding: PADDING };

    let (real_wires, decoy_wires, base_right_ports) = hardness.params();
    let dead_end_wires = hardness.dead_end_wires();
    let right_dead_end_wires: usize = if matches!(hardness, Hardness::Easy) { 2 } else { 1 };
    let extra_decoy_right_ports = usize::from(matches!(hardness, Hardness::Easy));
    let total_right_ports = (base_right_ports + extra_decoy_right_ports).min(8);
    let (queried_count, badges_per_wire, extra_decoy_badges) = hardness.query_config();
    let mut bg_micro_stroke_count = hardness.bg_micro_strokes();

    // Render decoy left ports (e.g. 5..=8) alongside real ports (1..=real_wires)
    // so all full-span decoy wires originate from realistic left ports at x ~ 14.
    let decoy_left_ports = decoy_wires.max(1).min(LEFT_PORT_LABELS.len() - real_wires);
    let total_left_ports = (real_wires + decoy_left_ports).min(LEFT_PORT_LABELS.len());
    let full_span_wires = real_wires + decoy_wires;
    let total_wires = full_span_wires + dead_end_wires + right_dead_end_wires;

    const UNDERPASS_CUT_RADIUS: f32 = 6.5;
    const UNDERPASS_CUT_RADIUS_SQ: f32 = UNDERPASS_CUT_RADIUS * UNDERPASS_CUT_RADIUS;
    const OVERPASS_SOLID_RADIUS: f32 = 9.0;

    // Empty halo radius around each number and solid-wire entry/exit lock.
    const BADGE_HALO_RADIUS: f32 = 11.4;
    const BADGE_HALO_RADIUS_SQ: f32 = BADGE_HALO_RADIUS * BADGE_HALO_RADIUS;
    const BADGE_SOLID_LOCK_RADIUS_SQ: f32 = 16.8 * 16.8;

    let bg_color = Rgb([248, 249, 250]);
    let stroke_color = Rgb([35, 35, 40]);
    let mut img = RgbImage::from_pixel(WIDTH, HEIGHT, bg_color);
    let mut rng = rand::rng();

    // Left ports include both real ports (1..=real_wires) and decoy ports (real_wires+1..=total_left_ports).
    let left_labels = LEFT_PORT_LABELS.get(..total_left_ports).unwrap_or(&LEFT_PORT_LABELS);

    // Shuffle all 32 Base32 characters; allocate right port labels first, then badges from the remaining pool
    // so right ports and wire badges never share characters and every character in correct_answer is unique.
    let mut symbol_pool: Vec<&'static str> = BASE32_ALPHABET.to_vec();
    symbol_pool.shuffle(&mut rng);

    let right_port_count = total_right_ports.min(symbol_pool.len());
    let (right_labels, waypoint_symbols) = symbol_pool.split_at(right_port_count);
    let mut waypoint_pool = SymbolPool::new(waypoint_symbols);

    // Shuffle right-hand destinations: indices 0..real_wires are real wires,
    // indices real_wires..full_span_wires are full-span decoy wires from decoy left ports.
    let mut dest_indices: Vec<usize> = (0..right_port_count).collect();
    dest_indices.shuffle(&mut rng);
    while dest_indices.len() < full_span_wires {
        dest_indices.push(rng.random_range(0..right_port_count.max(1)));
    }

    // Auto-tune vertical padding when port count increases and randomize port coords.
    // Shuffle the vertical slot assignment of left ports so decoy ports (e.g. 5..8) are
    // interspersed vertically with real ports (1..4) rather than always sitting at the bottom.
    let left_v_pad = if total_left_ports >= 6 { 22.0 } else { 32.0 };
    let right_v_pad = if right_port_count >= 7 { 22.0 } else { 32.0 };
    let mut left_port_coords = random_port_coords(
        PortLayout {
            count: total_left_ports,
            height: HEIGHT as f32,
            v_pad: left_v_pad,
            base_x: 14.0,
            x_jitter: 4.0,
        },
        &mut rng,
    );
    left_port_coords.shuffle(&mut rng);

    let right_port_coords = random_port_coords(
        PortLayout {
            count: right_port_count,
            height: HEIGHT as f32,
            v_pad: right_v_pad,
            base_x: (WIDTH - 24) as f32,
            x_jitter: 4.0,
        },
        &mut rng,
    );

    // Pick `queried_count` distinct real wires and sort them in ascending order.
    let mut query_indices: Vec<usize> = (0..real_wires).collect();
    query_indices.shuffle(&mut rng);
    query_indices.truncate(queried_count);
    query_indices.sort_unstable();

    let mut all_wires: Vec<Vec<SamplePoint>> = Vec::with_capacity(total_wires);
    let mut accepted_coarse: Vec<[CoarsePoint; COARSE_STEPS + 1]> = Vec::with_capacity(total_wires);
    let mut dash_phases: Vec<f32> = Vec::with_capacity(total_wires);
    let mut wire_modulations: Vec<StrokeModulation> = Vec::with_capacity(total_wires);
    let mut clear_beziers: Vec<CubicBezier> = Vec::with_capacity(total_wires);
    let mut wire_ports: Vec<WirePorts> = Vec::with_capacity(total_wires);

    // 1. Sample the real wires (originating from left ports 0..real_wires).
    for (port_idx, (&(lx, ly), &dest_idx)) in
        left_port_coords.iter().zip(dest_indices.iter()).take(real_wires).enumerate()
    {
        let &(rx, ry) = right_port_coords.get(dest_idx).unwrap_or(&(WIDTH as f32 - 24.0, ly));
        let p0 = (lx + 18.0, ly);
        let p3 = (rx - 8.0, ry);
        let ports = WirePorts { origin: port_idx, dest: Some(dest_idx) };

        let (best_curve, best_coarse) = sample_best_full_span_wire(
            p0,
            p3,
            ports,
            CANVAS,
            &accepted_coarse,
            &wire_ports,
            &mut rng,
        );

        accepted_coarse.push(best_coarse);
        clear_beziers.push(best_curve);
        wire_ports.push(ports);
        all_wires.push(best_curve.sample_by_arc_length(1.0, &mut rng));
        dash_phases.push(rng.random_range(0.0..34.0));
        wire_modulations.push(StrokeModulation::random(&mut rng));
    }

    // 2. Sample full-span decoy wires originating from decoy left ports (real_wires+1..=total_left_ports)
    // and traveling all the way across the canvas into right ports.
    for (decoy_slot, &dest_idx) in
        dest_indices.iter().take(full_span_wires).skip(real_wires).enumerate()
    {
        let port_idx = real_wires + (decoy_slot % decoy_left_ports.max(1));
        let &(lx, ly) = left_port_coords.get(port_idx).unwrap_or(&(14.0, HEIGHT as f32 * 0.5));
        let &(rx, ry) =
            right_port_coords.get(dest_idx).unwrap_or(&(WIDTH as f32 - 24.0, HEIGHT as f32 * 0.5));
        let p0 = (lx + 18.0, ly);
        let p3 = (rx - 8.0, ry);
        let ports = WirePorts { origin: port_idx, dest: Some(dest_idx) };

        let (best_curve, best_coarse) = sample_best_full_span_wire(
            p0,
            p3,
            ports,
            CANVAS,
            &accepted_coarse,
            &wire_ports,
            &mut rng,
        );

        accepted_coarse.push(best_coarse);
        clear_beziers.push(best_curve);
        wire_ports.push(ports);
        all_wires.push(best_curve.sample_by_arc_length(1.0, &mut rng));
        dash_phases.push(rng.random_range(0.0..34.0));
        wire_modulations.push(StrokeModulation::random(&mut rng));
    }

    // 3. Sample unconnected "dead-end" wires originating from valid or decoy left ports that terminate mid-canvas.
    for _dead_idx in 0..dead_end_wires {
        let port_idx = rng.random_range(0..total_left_ports.max(1));
        let &(lx, ly) = left_port_coords.get(port_idx).unwrap_or(&(14.0, HEIGHT as f32 * 0.5));
        let p0 = (lx + 18.0, ly);
        let ports = WirePorts { origin: port_idx, dest: None };

        let mut best_curve = CubicBezier { p0, p1: p0, p2: p0, p3: p0 };
        let mut best_coarse = [CoarsePoint::default(); COARSE_STEPS + 1];
        let mut best_ok = false;
        let mut best_penalty = f32::INFINITY;

        for _ in 0..MAX_COARSE_ATTEMPTS {
            let end_x = WIDTH as f32 * rng.random_range(0.42..0.76);
            let end_y = rng.random_range((PADDING + 12.0)..(HEIGHT as f32 - PADDING - 12.0));
            let p3 = (end_x, end_y);
            let span_x = (end_x - p0.0).max(60.0);

            let p1 = (
                p0.0 + span_x * rng.random_range(0.28..0.45),
                PADDING + rng.random_range(0.0..(HEIGHT as f32 - 2.0 * PADDING)),
            );
            let p2 = (
                p0.0 + span_x * rng.random_range(0.62..0.82),
                PADDING + rng.random_range(0.0..(HEIGHT as f32 - 2.0 * PADDING)),
            );

            let curve = CubicBezier { p0, p1, p2, p3 };
            let coarse = curve.eval_coarse();
            let (ok, penalty) = check_coarse_clarity(&coarse, &accepted_coarse, ports, &wire_ports);

            let is_better = match (best_ok, ok) {
                (false, true) => true,
                (true, false) => false,
                _ => penalty < best_penalty,
            };
            if is_better {
                best_ok = ok;
                best_penalty = penalty;
                best_curve = curve;
                best_coarse = coarse;
            }
            if ok && penalty < 25.0 {
                break;
            }
        }

        accepted_coarse.push(best_coarse);
        clear_beziers.push(best_curve);
        wire_ports.push(ports);
        all_wires.push(best_curve.sample_by_arc_length(1.0, &mut rng));
        dash_phases.push(rng.random_range(0.0..34.0));
        wire_modulations.push(StrokeModulation::random(&mut rng));
    }

    // 4. Sample right-anchored dead-end branches converging into decoy or destination right ports
    // so right ports do not expose degree-1 backward traces or 1-to-1 port bijections.
    for r_dead_idx in 0..right_dead_end_wires {
        let dest_idx = if r_dead_idx == 0 && extra_decoy_right_ports > 0 {
            dest_indices.get(full_span_wires).copied().unwrap_or(0)
        } else {
            rng.random_range(0..right_port_count.max(1))
        };
        let &(rx, ry) =
            right_port_coords.get(dest_idx).unwrap_or(&(WIDTH as f32 - 24.0, HEIGHT as f32 * 0.5));
        let p3 = (rx - 8.0, ry);
        let ports = WirePorts { origin: total_left_ports + 16 + r_dead_idx, dest: Some(dest_idx) };

        let mut best_curve = CubicBezier { p0: p3, p1: p3, p2: p3, p3 };
        let mut best_coarse = [CoarsePoint::default(); COARSE_STEPS + 1];
        let mut best_ok = false;
        let mut best_penalty = f32::INFINITY;

        for _ in 0..MAX_COARSE_ATTEMPTS {
            let start_x = WIDTH as f32 * rng.random_range(0.24..0.58);
            let start_y = rng.random_range((PADDING + 12.0)..(HEIGHT as f32 - PADDING - 12.0));
            let p0 = (start_x, start_y);
            let span_x = (p3.0 - p0.0).max(60.0);

            let p1 = (
                p0.0 + span_x * rng.random_range(0.18..0.38),
                PADDING + rng.random_range(0.0..(HEIGHT as f32 - 2.0 * PADDING)),
            );
            let p2 = (
                p0.0 + span_x * rng.random_range(0.55..0.74),
                PADDING + rng.random_range(0.0..(HEIGHT as f32 - 2.0 * PADDING)),
            );

            let curve = CubicBezier { p0, p1, p2, p3 };
            let coarse = curve.eval_coarse();
            let (ok, penalty) = check_coarse_clarity(&coarse, &accepted_coarse, ports, &wire_ports);

            let is_better = match (best_ok, ok) {
                (false, true) => true,
                (true, false) => false,
                _ => penalty < best_penalty,
            };
            if is_better {
                best_ok = ok;
                best_penalty = penalty;
                best_curve = curve;
                best_coarse = coarse;
            }
            if ok && penalty < 25.0 {
                break;
            }
        }

        accepted_coarse.push(best_coarse);
        clear_beziers.push(best_curve);
        wire_ports.push(ports);
        all_wires.push(best_curve.sample_by_arc_length(1.0, &mut rng));
        dash_phases.push(rng.random_range(0.0..34.0));
        wire_modulations.push(StrokeModulation::random(&mut rng));
    }

    let wire_waves = sample_wire_waves(all_wires.len(), &mut rng);
    apply_underpass_swerves(&mut all_wires, &wire_ports, &wire_waves, UNDERPASS_CUT_RADIUS);

    // Place sequential badges along each full-span wire + extra decoy badges around random arcs.
    let (per_wire_badges, mut all_badges) = select_wire_badges(
        &all_wires,
        full_span_wires,
        &query_indices,
        badges_per_wire,
        &mut waypoint_pool,
        &mut rng,
    );
    let mut decoy_arc_badges = select_decoy_arc_badges(
        &all_wires,
        &mut all_badges,
        extra_decoy_badges,
        CANVAS,
        &mut waypoint_pool,
        &mut rng,
    );

    // Allow distant decoy-arc badges (>= 95 px away) to reuse right-port symbols so global
    // canvas-wide 1-to-1 symbol elimination and right-port exclusion heuristics cannot prune badges.
    let decoy_start = all_badges.len().saturating_sub(decoy_arc_badges.len());
    let r_len = right_labels.len();
    if r_len > 0 {
        for (offset, decoy_b) in decoy_arc_badges.iter_mut().enumerate() {
            if offset % 2 == 0 {
                for step in 0..r_len {
                    let r_idx = (offset / 2 + step) % r_len;
                    let Some(&r_sym) = right_labels.get(r_idx) else {
                        continue;
                    };
                    let &(rx, ry) = right_port_coords.get(r_idx).unwrap_or(&(WIDTH as f32, 0.0));
                    let far_from_port =
                        dist_sq(decoy_b.x as f32, decoy_b.y as f32, rx, ry) >= 9025.0;
                    let not_yet_reused = !all_badges.iter().any(|b| b.digit == r_sym);
                    if far_from_port && not_yet_reused {
                        decoy_b.digit = r_sym;
                        if let Some(slot) = all_badges.get_mut(decoy_start + offset) {
                            slot.digit = r_sym;
                        }
                        break;
                    }
                }
            }
        }
    }

    // Build the correct answer and dynamic prompt matching the active configuration.
    let mut correct_answer = String::with_capacity(queried_count * (badges_per_wire + 1));
    for &w_idx in &query_indices {
        if let Some(badges) = per_wire_badges.get(w_idx) {
            for badge in badges {
                correct_answer.push_str(badge.digit);
            }
        }
        if let Some(&dest_idx) = dest_indices.get(w_idx)
            && let Some(&label) = right_labels.get(dest_idx)
        {
            correct_answer.push_str(label);
        }
    }

    let wires_list_str = if let &[q0, q1] = query_indices.as_slice() {
        let l0 = left_labels.get(q0).copied().unwrap_or("1");
        let l1 = left_labels.get(q1).copied().unwrap_or("2");
        format!("{l0} and {l1}")
    } else {
        let mut s = String::new();
        for (pos, &w_idx) in query_indices.iter().enumerate() {
            if pos > 0 {
                if pos + 1 == query_indices.len() {
                    s.push_str(" and ");
                } else {
                    s.push_str(", ");
                }
            }
            if let Some(&label) = left_labels.get(w_idx) {
                s.push_str(label);
            }
        }
        s
    };

    let expected_chars = queried_count * (badges_per_wire + 1);
    let sample_code = match (queried_count, badges_per_wire) {
        (2, 1) => "7B4e",
        (2, 2) => "73B49e",
        (2, 3) => "735B492e",
        (3, 1) => "7B4e2C",
        (3, 2) => "73B49e26C",
        _ => "735B492e864C",
    };
    let prompt = if badges_per_wire == 1 {
        format!(
            "Trace wires {wires_list_str}: enter each wire's waypoint character followed by its right-end character ({expected_chars} chars, e.g. {sample_code}, base32 chars {BASE32_ALPHABET_STR:?}, the answer can be in either upper- or lowercase)",
        )
    } else {
        format!(
            "Trace wires {wires_list_str}: enter each wire's {badges_per_wire} characters from left to right followed by its right-end character ({expected_chars} chars, e.g. {sample_code}, base32 chars {BASE32_ALPHABET_STR:?}, the answer can be in either upper- or lowercase)",
        )
    };

    let pt_clear_of_badges_and_wires = |x: f32, y: f32| {
        if all_badges.iter().any(|b| dist_sq(x, y, b.x as f32, b.y as f32) <= BADGE_HALO_RADIUS_SQ)
        {
            return false;
        }
        // Stop micro-strokes at UNDERPASS_CUT_RADIUS from real wires so they look like genuine
        // underpassing wire fragments without muddying the foreground trajectories.
        !all_wires.iter().any(|wire| {
            wire.iter().step_by(3).any(|wpt| {
                (x - wpt.x).abs() < UNDERPASS_CUT_RADIUS
                    && (y - wpt.y).abs() < UNDERPASS_CUT_RADIUS
                    && dist_sq(x, y, wpt.x, wpt.y) < UNDERPASS_CUT_RADIUS_SQ
            })
        })
    };

    let grid_min_x = PADDING + 10.0;
    let grid_max_x = (WIDTH as f32) - PADDING - 10.0;
    let grid_min_y = 14.0_f32;
    let grid_max_y = (HEIGHT as f32) - 14.0;

    // 1. Draw curved decoy arcs passing directly through each decoy badge's halo so
    // decoy numbers have realistic stroke entry/exit tangents, random dash phases, and modulated stroke weights.
    for decoy_badge in &decoy_arc_badges {
        let bx = decoy_badge.x as f32;
        let by = decoy_badge.y as f32;
        let theta0 = decoy_badge.ty.atan2(decoy_badge.tx);
        let curvature = rng.random_range(-0.025_f32..0.025_f32);
        let neg_len: i32 = rng.random_range(26..=42);
        let pos_len: i32 = rng.random_range(26..=42);
        let arc_dash_phase = rng.random_range(0.0..34.0);
        let modulation = StrokeModulation::random(&mut rng);

        let mut prev_pt: Option<(f32, f32)> = None;
        for step in -neg_len..=pos_len {
            let s = step as f32;
            let ang = theta0 + curvature * s;
            let (sin_a, cos_a) = ang.sin_cos();
            let x = bx + s * cos_a;
            let y = by + s * sin_a;

            if !(grid_min_x..=grid_max_x).contains(&x) || !(grid_min_y..=grid_max_y).contains(&y) {
                prev_pt = None;
                continue;
            }

            let arc_s = (step + neg_len) as f32;
            let d2_self = dist_sq(x, y, bx, by);
            let visible = decoy_arc_step_visible(
                d2_self,
                BADGE_HALO_RADIUS_SQ,
                BADGE_SOLID_LOCK_RADIUS_SQ,
                arc_s,
                arc_dash_phase,
            ) && pt_clear_of_badges_and_wires(x, y);

            if visible {
                if let Some((px, py)) = prev_pt {
                    let dx = x - px;
                    let dy = y - py;
                    let seg_len = fast_len(dx, dy);
                    let normal = if seg_len > 1e-4 {
                        (-dy / seg_len, dx / seg_len)
                    } else {
                        (-sin_a, cos_a)
                    };
                    let radius = modulation.radius_at(arc_s);
                    draw_modulated_segment_mut(
                        &mut img,
                        (px, py),
                        (x, y),
                        normal,
                        radius,
                        stroke_color,
                    );
                }
                prev_pt = Some((x, y));
            } else {
                prev_pt = None;
            }
        }
    }

    // 2. Draw multi-scale curved micro-strokes across the background using stratified grid cells
    // with dynamic stroke weight modulation.
    if bg_micro_stroke_count > 0 {
        bg_micro_stroke_count += rng.random_range(0..=10);
        let span_x = (grid_max_x - grid_min_x).max(1.0);
        let span_y = (grid_max_y - grid_min_y).max(1.0);
        let aspect = span_x / span_y;

        // Compute stratified grid dimensions (cols x rows >= bg_micro_stroke_count).
        let cols = ((bg_micro_stroke_count as f32 * aspect).sqrt().ceil() as usize).max(1);
        let rows = bg_micro_stroke_count.div_ceil(cols).max(1);
        let cell_w = span_x / (cols as f32);
        let cell_h = span_y / (rows as f32);

        let scale = BG_MICRO_STROKE_LEN_SCALE.clamp(0.25, 4.0);

        for idx in 0..bg_micro_stroke_count {
            // Map idx to a stratified cell so all regions of the screen receive strokes.
            let cell_idx = (idx * cols * rows) / bg_micro_stroke_count;
            let col = cell_idx % cols;
            let row = cell_idx / cols;
            let cell_x0 = grid_min_x + (col as f32) * cell_w;
            let cell_y0 = grid_min_y + (row as f32) * cell_h;

            // Try up to 6 candidates inside this cell to start in an open pocket clear of wires/badges.
            let mut x = cell_x0 + 0.5 * cell_w;
            let mut y = cell_y0 + 0.5 * cell_h;
            for _ in 0..6 {
                let cand_x = cell_x0 + rng.random_range(0.08..0.92) * cell_w;
                let cand_y = cell_y0 + rng.random_range(0.08..0.92) * cell_h;
                x = cand_x;
                y = cand_y;
                if pt_clear_of_badges_and_wires(cand_x, cand_y) {
                    break;
                }
            }

            let mut theta = rng.random_range(-PI..PI);
            let curvature = rng.random_range(-0.065_f32..0.065_f32);
            let wave_freq = rng.random_range(0.18_f32..0.32_f32);
            let wave_phase = rng.random_range(0.0..2.0 * PI);
            let modulation = StrokeModulation::random(&mut rng);

            let (steps, gap_range) = match idx % 3 {
                0 => {
                    let s = ((rng.random_range(6..=10) as f32) * scale).round() as i32;
                    (s.max(3), -1..-1)
                }
                1 => {
                    let s = ((rng.random_range(12..=18) as f32) * scale).round() as i32;
                    (s.max(5), -1..-1)
                }
                _ => {
                    let total = ((rng.random_range(22..=30) as f32) * scale).round() as i32;
                    let total = total.max(10);
                    let gap_len = (5.0 * scale).round().clamp(3.0, (total / 3) as f32) as i32;
                    let gap_start =
                        rng.random_range((total / 4)..=(total - gap_len - 2).max(total / 4));
                    (total, gap_start..(gap_start + gap_len))
                }
            };

            let mut prev_pt: Option<(f32, f32)> = None;
            for step in 0..steps {
                // Reflect smoothly off canvas bounds instead of breaking early.
                if x < grid_min_x || x > grid_max_x {
                    x = x.clamp(grid_min_x, grid_max_x);
                    theta = PI - theta;
                    prev_pt = None;
                }
                if y < grid_min_y || y > grid_max_y {
                    y = y.clamp(grid_min_y, grid_max_y);
                    theta = -theta;
                    prev_pt = None;
                }

                let visible = !gap_range.contains(&step) && pt_clear_of_badges_and_wires(x, y);
                if visible {
                    if let Some((px, py)) = prev_pt {
                        let (sin_t, cos_t) = theta.sin_cos();
                        let radius = modulation.radius_at(step as f32);
                        draw_modulated_segment_mut(
                            &mut img,
                            (px, py),
                            (x, y),
                            (-sin_t, cos_t),
                            radius,
                            stroke_color,
                        );
                    }
                    prev_pt = Some((x, y));
                } else {
                    prev_pt = None;
                }

                theta += curvature + 0.04 * (step as f32 * wave_freq + wave_phase).sin();
                let (sin_t, cos_t) = theta.sin_cos();
                x += cos_t;
                y += sin_t;
            }
        }
    }

    // 3. Render intertwined wires with over/under bridge cuts, empty number halos, and dynamic stroke weights.
    let port_exemptions =
        compute_shared_port_exemptions(&all_wires, &wire_ports, PORT_FORK_CLEAR_RADIUS);
    let bridge_bboxes: Vec<(f32, f32, f32, f32)> = all_wires
        .iter()
        .map(|w| {
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for p in w {
                min_x = min_x.min(p.x);
                max_x = max_x.max(p.x);
                min_y = min_y.min(p.y);
                max_y = max_y.max(p.y);
            }
            (
                min_x - OVERPASS_SOLID_RADIUS,
                max_x + OVERPASS_SOLID_RADIUS,
                min_y - OVERPASS_SOLID_RADIUS,
                max_y + OVERPASS_SOLID_RADIUS,
            )
        })
        .collect();

    for (i, ((wire, &dash_phase), modulation)) in
        all_wires.iter().zip(dash_phases.iter()).zip(wire_modulations.iter()).enumerate()
    {
        let mut prev_visible: Option<SamplePoint> = None;

        for pt in wire {
            // Cut a clean empty halo around any badge; lock wire dashes solid right outside its own badges.
            let mut in_badge_halo = false;
            let mut near_own_badge = false;
            for b in &all_badges {
                let d2 = dist_sq(pt.x, pt.y, b.x as f32, b.y as f32);
                if d2 <= BADGE_HALO_RADIUS_SQ {
                    in_badge_halo = true;
                    break;
                }
                if b.wire_idx == Some(i) && d2 <= BADGE_SOLID_LOCK_RADIUS_SQ {
                    near_own_badge = true;
                }
            }

            if in_badge_halo {
                prev_visible = None;
                continue;
            }

            let (is_underpass_cut, bridge_overpass_lock) = classify_wire_bridge_with_bboxes(
                &all_wires,
                Some(&bridge_bboxes),
                &port_exemptions,
                &wire_waves,
                i,
                *pt,
                BridgeRadii { cut_sq: UNDERPASS_CUT_RADIUS_SQ, overpass: OVERPASS_SOLID_RADIUS },
            );
            let is_overpass_lock = near_own_badge || bridge_overpass_lock;

            let visible = if is_underpass_cut {
                false
            } else if is_overpass_lock {
                true
            } else {
                is_dash_on(pt.arc_len, dash_phase)
            };

            if visible {
                if let Some(prev) = prev_visible {
                    let radius = modulation.radius_at(pt.arc_len);
                    draw_modulated_segment_mut(
                        &mut img,
                        (prev.x, prev.y),
                        (pt.x, pt.y),
                        (pt.nx, pt.ny),
                        radius,
                        stroke_color,
                    );
                }
                prev_visible = Some(*pt);
            } else {
                prev_visible = None;
            }
        }
    }

    let mut glyph_renderer = GlyphRenderer::new(EMBEDDED_FONT_DATA)?;
    let port_px_scale = 20.0_f32;
    let badge_px_scale = 19.5_f32;

    // Render mid-wire and decoy numbers with randomized contrast polarity (inverted vs normal),
    // organic halos, lateral bracket arcs, and diffeomorphic glyph warps.
    for badge in &all_badges {
        let inverted_contrast = rng.random_bool(0.5);
        let tangent_angle = badge.ty.atan2(badge.tx);
        let (halo_fill, glyph_fg) =
            if inverted_contrast { (stroke_color, bg_color) } else { (bg_color, stroke_color) };
        draw_organic_halo_mut(&mut img, (badge.x, badge.y), 10.6, halo_fill, &mut rng);
        if !inverted_contrast {
            draw_badge_brackets_mut(
                &mut img,
                (badge.x, badge.y),
                tangent_angle,
                stroke_color,
                &mut rng,
            );
        }

        glyph_renderer.draw_distorted_glyph_mut(
            &mut img,
            GlyphSpec {
                text: badge.digit,
                center: (badge.x, badge.y),
                base_px_scale: badge_px_scale,
                tangent_angle,
                fg_color: glyph_fg,
            },
            &mut rng,
        );
    }

    // Draw randomized left and right port labels.
    let port_style = PortStyle { px_scale: port_px_scale, stroke_color, bg_color };
    draw_port_labels(
        &mut img,
        &mut glyph_renderer,
        &left_port_coords,
        left_labels,
        port_style,
        &mut rng,
    );
    draw_port_labels(
        &mut img,
        &mut glyph_renderer,
        &right_port_coords,
        right_labels,
        port_style,
        &mut rng,
    );

    let webp_bytes = encode_webp(&img)?;

    if debug_overlay {
        draw_debug_overlay(&mut img, &clear_beziers, &per_wire_badges, &query_indices);
        let debug_webp_bytes = encode_webp(&img)?;
        let challenge = CaptchaChallenge {
            webp_bytes,
            prompt: prompt.clone(),
            correct_answer: correct_answer.clone(),
        };
        let debug_challenge =
            CaptchaChallenge { webp_bytes: debug_webp_bytes, prompt, correct_answer };
        Ok((challenge, Some(debug_challenge)))
    } else {
        let challenge = CaptchaChallenge { webp_bytes, prompt, correct_answer };
        Ok((challenge, None))
    }
}

fn encode_webp(img: &RgbImage) -> Result<Vec<u8>, CaptchaError> {
    let mut webp_bytes = Vec::with_capacity(16 * 1024);
    WebPEncoder::new_lossless(&mut webp_bytes)
        .encode(img.as_raw(), img.width(), img.height(), ExtendedColorType::Rgb8)
        .map_err(|err| CaptchaError::WebpEncode(Box::new(err)))?;
    Ok(webp_bytes)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests panic immediately on unexpected failures")]
mod tests {
    use super::*;

    #[test]
    fn base32_alphabet_constant_matches_array() {
        assert_eq!(BASE32_ALPHABET.concat(), BASE32_ALPHABET_STR);
    }

    #[test]
    fn embedded_font_rasterizes_all_captcha_glyphs() {
        let mut renderer = GlyphRenderer::new(EMBEDDED_FONT_DATA).unwrap();
        for symbol in BASE32_ALPHABET.iter().chain(LEFT_PORT_LABELS.iter()) {
            let ch = symbol.chars().next().unwrap();
            let (gw, gh) = renderer
                .rasterize_char(ch, 20.0)
                .unwrap_or_else(|| unreachable!("missing glyph for {ch:?}"));
            assert!(gw >= 3 && gh >= 6, "glyph {ch:?} bounds too small: {gw}x{gh}");
            let max_cov = renderer.alpha_buf.iter().copied().fold(0.0_f32, f32::max);
            assert!(max_cov > 0.5, "glyph {ch:?} rendered empty coverage ({max_cov})");
        }
    }

    #[test]
    fn hardness_from_str_parses_aliases_and_rejects_invalid() {
        assert_eq!("easy".parse::<Hardness>(), Ok(Hardness::Easy));
        assert_eq!("MED".parse::<Hardness>(), Ok(Hardness::Medium));
        assert_eq!(" 3 ".parse::<Hardness>(), Ok(Hardness::Hard));
        assert_eq!("extreme".parse::<Hardness>(), Err(ParseHardnessError));
    }

    #[test]
    fn generate_path_captcha_all_hardness_levels() {
        for level in [Hardness::Easy, Hardness::Medium, Hardness::Hard] {
            let challenge = generate_path_captcha(level).unwrap();
            let decoded = image::load_from_memory_with_format(
                &challenge.webp_bytes,
                image::ImageFormat::WebP,
            )
            .unwrap();
            assert_eq!((decoded.width(), decoded.height()), (460, 270));
            let (queried, badges_per_wire, _) = level.query_config();
            assert_eq!(challenge.correct_answer.len(), queried * (badges_per_wire + 1));
            assert!(challenge.prompt.starts_with("Trace wires "));
        }
    }

    #[test]
    fn generate_path_captcha_with_debug_overlay_produces_distinct_images() {
        let (clean, debug) = generate_path_captcha_with_debug_overlay(Hardness::Easy).unwrap();
        assert_eq!(clean.prompt, debug.prompt);
        assert_eq!(clean.correct_answer, debug.correct_answer);
        assert_ne!(clean.webp_bytes, debug.webp_bytes);
    }

    fn sample_pristine_bezier(curve: CubicBezier) -> Vec<SamplePoint> {
        const STEPS: usize = 500;
        let mut pts = Vec::with_capacity(STEPS + 1);
        for step in 0..=STEPS {
            let t = step as f32 / STEPS as f32;
            let (x, y) = curve.eval(t);
            let (dx, dy) = curve.derivative(t);
            let norm = fast_len(dx, dy).max(1e-5);
            pts.push(SamplePoint { x, y, nx: -dy / norm, ny: dx / norm, arc_len: 0.0 });
        }
        recompute_arc_lengths(&mut pts);
        pts
    }

    #[test]
    fn shared_port_forks_preserve_endpoints_and_keep_mid_canvas_bridges() {
        // Indices 2 and 7 satisfy wire_elevation(2, x) < wire_elevation(7, x) at x ~ 32 and x ~ 200.
        let mut wires: Vec<Vec<SamplePoint>> = vec![Vec::new(); 8];
        let mut ports: Vec<WirePorts> =
            (0..8).map(|i| WirePorts { origin: i, dest: None }).collect();

        let p0 = (32.0, 130.0);
        let real_curve =
            CubicBezier { p0, p1: (110.0, 45.0), p2: (260.0, 225.0), p3: (428.0, 175.0) };
        let dead_curve =
            CubicBezier { p0, p1: (110.0, 215.0), p2: (230.0, 55.0), p3: (310.0, 85.0) };

        if let Some(slot) = wires.get_mut(2) {
            *slot = sample_pristine_bezier(real_curve);
        }
        if let Some(slot) = wires.get_mut(7) {
            *slot = sample_pristine_bezier(dead_curve);
        }
        if let Some(slot) = ports.get_mut(2) {
            *slot = WirePorts { origin: 2, dest: Some(0) };
        }
        if let Some(slot) = ports.get_mut(7) {
            *slot = WirePorts { origin: 2, dest: None };
        }

        let test_waves: Vec<WireWave> = (0..8)
            .map(|idx| WireWave { freq: 0.038, phase: (idx as f32) * 1.73, swerve_flip: false })
            .collect();
        let radii = BridgeRadii { cut_sq: 6.5 * 6.5, overpass: 9.0 };

        let before_wire_2 = wires.get(2).cloned().unwrap();
        apply_underpass_swerves(&mut wires, &ports, &test_waves, 6.5);
        let after_wire_2 = wires.get(2).unwrap();

        // Points right at the shared origin fork remain unswerved.
        for (orig, swerved) in before_wire_2.iter().zip(after_wire_2.iter()).take(10) {
            assert!(
                dist_sq(orig.x, orig.y, swerved.x, swerved.y) < 1e-4,
                "unexpected swerve near shared origin port at s={}",
                orig.arc_len,
            );
        }

        let exemptions = compute_shared_port_exemptions(&wires, &ports, PORT_FORK_CLEAR_RADIUS);
        let wire_2 = wires.get(2).unwrap();

        // No underpass cut occurs anywhere in the initial shared-port fork (s <= 35px).
        let fork_cut = wire_2.iter().filter(|pt| pt.arc_len <= 35.0).any(|pt| {
            let (cut, _) = classify_wire_bridge(&wires, &exemptions, &test_waves, 2, *pt, radii);
            cut
        });
        assert!(!fork_cut, "real wire severed inside shared origin port fork");

        // The genuine mid-canvas crossing between the same two wires still receives its underpass cut.
        let mid_cut = wire_2.iter().filter(|pt| pt.arc_len > 60.0).any(|pt| {
            let (cut, _) = classify_wire_bridge(&wires, &exemptions, &test_waves, 2, *pt, radii);
            cut
        });
        assert!(mid_cut, "mid-canvas crossing between shared-port wires lost its bridge cut");

        // Verify shared destination ports also remain uncut inside the terminal convergence funnel.
        let p3 = (428.0, 140.0);
        let mut dest_wires = vec![
            sample_pristine_bezier(CubicBezier {
                p0: (32.0, 60.0),
                p1: (160.0, 60.0),
                p2: (330.0, 90.0),
                p3,
            }),
            sample_pristine_bezier(CubicBezier {
                p0: (32.0, 220.0),
                p1: (160.0, 220.0),
                p2: (330.0, 190.0),
                p3,
            }),
        ];
        let dest_ports =
            [WirePorts { origin: 0, dest: Some(3) }, WirePorts { origin: 1, dest: Some(3) }];
        let dest_waves = [
            WireWave { freq: 0.038, phase: 0.0, swerve_flip: false },
            WireWave { freq: 0.038, phase: 1.73, swerve_flip: false },
        ];
        apply_underpass_swerves(&mut dest_wires, &dest_ports, &dest_waves, 6.5);
        let dest_exempt =
            compute_shared_port_exemptions(&dest_wires, &dest_ports, PORT_FORK_CLEAR_RADIUS);
        for (idx, w) in dest_wires.iter().enumerate() {
            let total = w.last().map_or(0.0, |p| p.arc_len);
            let funnel_cut = w.iter().filter(|pt| total - pt.arc_len <= 35.0).any(|pt| {
                let (cut, _) =
                    classify_wire_bridge(&dest_wires, &dest_exempt, &dest_waves, idx, *pt, radii);
                cut
            });
            assert!(!funnel_cut, "wire {idx} severed inside shared destination port funnel");
        }
    }

    #[test]
    fn sample_alpha_bilinear_preserves_bottom_row_and_right_column_mass() {
        // 4x4 buffer with ink isolated strictly in bottom row y = 3.
        let mut bottom_only = [0.0_f32; 16];
        for slot in bottom_only.iter_mut().skip(12) {
            *slot = 1.0;
        }
        let mut row_mass = 0.0_f32;
        for dy in -4..=4 {
            let sy = (dy as f32) + 2.0 - 0.5;
            if let Some(cov) = sample_alpha_bilinear(&bottom_only, (4, 4), 1.5, sy) {
                row_mass += cov;
            }
        }
        assert!((row_mass - 1.0).abs() < 1e-5, "bottom row lost coverage mass: {row_mass}");

        // 4x4 buffer with ink isolated strictly in right column x = 3.
        let mut right_only = [0.0_f32; 16];
        for slot in right_only.iter_mut().skip(3).step_by(4) {
            *slot = 1.0;
        }
        let mut col_mass = 0.0_f32;
        for dx in -4..=4 {
            let sx = (dx as f32) + 2.0 - 0.5;
            if let Some(cov) = sample_alpha_bilinear(&right_only, (4, 4), sx, 1.5) {
                col_mass += cov;
            }
        }
        assert!((col_mass - 1.0).abs() < 1e-5, "right column lost coverage mass: {col_mass}");

        // Flat-baseline glyph '2' retains full bottom-bar coverage at sy == (gh - 1) as f32.
        let mut renderer = GlyphRenderer::new(EMBEDDED_FONT_DATA).unwrap();
        let (gw, gh) = renderer.rasterize_char('2', 19.5).unwrap();
        let max_bottom = (0..gw)
            .filter_map(|x| {
                sample_alpha_bilinear(&renderer.alpha_buf, (gw, gh), x as f32, (gh - 1) as f32)
            })
            .fold(0.0_f32, f32::max);
        assert!(max_bottom > 0.5, "bottom row of '2' lost coverage ({max_bottom})");
    }

    #[test]
    fn queried_wire_badges_avoid_wire_intersections() {
        // Wire 0 runs straight along y = 80; Wire 1 diverges from y = 105 (25px from Wire 0, clear of
        // foreign wires) toward y = 130 where Wire 2 crosses right across Wire 1 around x = 250..320.
        let wire0 = sample_pristine_bezier(CubicBezier {
            p0: (32.0, 80.0),
            p1: (160.0, 80.0),
            p2: (300.0, 80.0),
            p3: (428.0, 80.0),
        });
        let wire1 = sample_pristine_bezier(CubicBezier {
            p0: (32.0, 106.0),
            p1: (160.0, 106.0),
            p2: (300.0, 130.0),
            p3: (428.0, 135.0),
        });
        let wire2 = sample_pristine_bezier(CubicBezier {
            p0: (32.0, 210.0),
            p1: (190.0, 185.0),
            p2: (265.0, 120.0),
            p3: (428.0, 40.0),
        });
        let all_wires = vec![wire0, wire1, wire2];
        let mut rng = rand::rng();

        for _ in 0..25 {
            let mut pool = SymbolPool::new(&BASE32_ALPHABET);
            let (per_wire, _) = select_wire_badges(&all_wires, 3, &[0, 1], 1, &mut pool, &mut rng);

            for &q_idx in &[0usize, 1usize] {
                let badges = per_wire.get(q_idx).unwrap();
                assert_eq!(badges.len(), 1);
                let b = badges.first().unwrap();
                for (other_idx, other_wire) in all_wires.iter().enumerate() {
                    if other_idx == q_idx {
                        continue;
                    }
                    let min_d2 = other_wire
                        .iter()
                        .map(|pt| dist_sq(b.x as f32, b.y as f32, pt.x, pt.y))
                        .fold(f32::INFINITY, f32::min);
                    assert!(
                        min_d2 >= 18.0 * 18.0,
                        "queried wire {q_idx} badge placed too close to wire {other_idx}: d={:.2}px",
                        min_d2.sqrt(),
                    );
                }
            }
        }
    }

    #[test]
    fn check_coarse_clarity_penalty_is_monotonic_across_shallow_threshold() {
        let existing_curve = CubicBezier {
            p0: (32.0, 135.0),
            p1: (160.0, 135.0),
            p2: (300.0, 135.0),
            p3: (428.0, 135.0),
        }
        .eval_coarse();
        let existing = [existing_curve];
        let existing_ports = [WirePorts { origin: 0, dest: Some(0) }];
        let cand_ports = WirePorts { origin: 1, dest: Some(1) };

        let make_crossing = |cos_target: f32| -> [CoarsePoint; COARSE_STEPS + 1] {
            let sin_t = (1.0 - cos_target * cos_target).max(0.0).sqrt();
            let mut arr = [CoarsePoint::default(); COARSE_STEPS + 1];
            for (idx, slot) in arr.iter_mut().enumerate() {
                let offset = (idx as f32 - 24.0) * 25.0;
                *slot = CoarsePoint {
                    x: 230.0 + offset * cos_target,
                    y: 135.0 + offset * sin_t,
                    tx: cos_target,
                    ty: sin_t,
                };
            }
            arr
        };

        let cosines = [0.50_f32, 0.75, 0.859, 0.861, 0.92, 0.99];
        let mut prev_penalty = -1.0_f32;
        for &c in &cosines {
            let cand = make_crossing(c);
            let (ok, penalty) = check_coarse_clarity(&cand, &existing, cand_ports, &existing_ports);
            if c <= 0.86 {
                assert!(ok, "expected ok for cos={c}, got rejected (penalty={penalty})");
            } else {
                assert!(!ok, "expected hard_reject for cos={c}, got ok (penalty={penalty})");
            }
            assert!(
                penalty >= prev_penalty,
                "penalty dropped across cos={c}: {penalty} < {prev_penalty}",
            );
            prev_penalty = penalty;
        }
    }

    #[test]
    fn check_coarse_clarity_catches_dead_end_splices_and_exempts_three_way_ports() {
        // 1. Short dead-end wire (ending at x = 193) splicing tangentially onto a full-span wire at y = 120.
        let full_span = CubicBezier {
            p0: (32.0, 120.0),
            p1: (160.0, 120.0),
            p2: (300.0, 120.0),
            p3: (428.0, 120.0),
        }
        .eval_coarse();
        let splicing_dead_end = CubicBezier {
            p0: (32.0, 175.0),
            p1: (90.0, 130.0),
            p2: (145.0, 120.0),
            p3: (193.0, 120.0),
        }
        .eval_coarse();
        let (ok_splice, _) = check_coarse_clarity(
            &splicing_dead_end,
            &[full_span],
            WirePorts { origin: 2, dest: None },
            &[WirePorts { origin: 0, dest: Some(0) }],
        );
        assert!(!ok_splice, "tangential dead-end splice onto full-span wire must be rejected");

        // 2. Three wires diverging cleanly from the same shared origin port (32, 135).
        let p0 = (32.0, 135.0);
        let shared_full =
            CubicBezier { p0, p1: (140.0, 40.0), p2: (290.0, 40.0), p3: (428.0, 50.0) }
                .eval_coarse();
        let shared_dead1 =
            CubicBezier { p0, p1: (110.0, 135.0), p2: (180.0, 135.0), p3: (240.0, 135.0) }
                .eval_coarse();
        let shared_dead2 =
            CubicBezier { p0, p1: (110.0, 230.0), p2: (180.0, 230.0), p3: (250.0, 230.0) }
                .eval_coarse();
        let (ok_three_way, penalty_three_way) = check_coarse_clarity(
            &shared_dead2,
            &[shared_full, shared_dead1],
            WirePorts { origin: 1, dest: None },
            &[WirePorts { origin: 1, dest: Some(0) }, WirePorts { origin: 1, dest: None }],
        );
        assert!(
            ok_three_way && penalty_three_way == 0.0,
            "clean 3-way shared origin fork penalized: ok={ok_three_way}, penalty={penalty_three_way}",
        );
    }

    #[test]
    fn apply_underpass_swerves_centers_dipole_on_intersection_and_ignores_shallow_mask() {
        // At x = 120.0, wire_elevation(0, 120) < wire_elevation(1, 120) < wire_elevation(2, 120).
        // Wire 0 runs straight along y = 135; Wire 1 grazes at ~10 deg (sin^2 <= 0.25);
        // Wire 2 crosses vertically at x = 120 (sin^2 == 1.0).
        let wire0 = sample_pristine_bezier(CubicBezier {
            p0: (32.0, 135.0),
            p1: (164.0, 135.0),
            p2: (296.0, 135.0),
            p3: (428.0, 135.0),
        });
        let slope_10deg = 10.0_f32.to_radians().tan();
        let wire1 = sample_pristine_bezier(CubicBezier {
            p0: (32.0, 135.0 - 88.0 * slope_10deg),
            p1: (164.0, 135.0 + 44.0 * slope_10deg),
            p2: (296.0, 135.0 + 176.0 * slope_10deg),
            p3: (428.0, 135.0 + 308.0 * slope_10deg),
        });
        let wire2 = sample_pristine_bezier(CubicBezier {
            p0: (120.0, 35.0),
            p1: (120.0, 100.0),
            p2: (120.0, 170.0),
            p3: (120.0, 235.0),
        });

        let orig_wire0 = wire0.clone();
        let mut wires = vec![wire0, wire1, wire2];
        let ports = [
            WirePorts { origin: 0, dest: Some(0) },
            WirePorts { origin: 1, dest: Some(1) },
            WirePorts { origin: 2, dest: Some(2) },
        ];

        let waves = [
            WireWave { freq: 0.038, phase: 0.0, swerve_flip: false },
            WireWave { freq: 0.038, phase: 1.73, swerve_flip: false },
            WireWave { freq: 0.038, phase: 3.46, swerve_flip: false },
        ];

        apply_underpass_swerves(&mut wires, &ports, &waves, 6.5);
        let swerved0 = wires.first().unwrap();

        let dy_at = |target_x: f32| -> f32 {
            orig_wire0
                .iter()
                .zip(swerved0.iter())
                .min_by(|(a, _), (b, _)| (a.x - target_x).abs().total_cmp(&(b.x - target_x).abs()))
                .map_or(0.0, |(_, sw)| sw.y - 135.0)
        };

        let dy_center = dy_at(120.0);
        let dy_before = dy_at(114.0);
        let dy_after = dy_at(126.0);

        assert!(
            dy_center.abs() < 0.35,
            "dipole node shifted away from crossing center: dy_center={dy_center}",
        );
        assert!(
            dy_before.abs() > 2.0 && dy_after.abs() > 2.0,
            "steep crossing masked or under-deflected: before={dy_before}, after={dy_after}",
        );
        assert!(
            dy_before * dy_after < 0.0 && (dy_before + dy_after).abs() < 0.45,
            "dipole lobes asymmetric around crossing center: before={dy_before}, after={dy_after}",
        );
    }

    #[test]
    fn sample_wire_waves_randomizes_bridge_polarity_and_separates_phases() {
        let mut rng = rand::rng();
        let mut wire0_over_wire1 = 0usize;
        let mut flip_true_count = 0usize;
        const TRIALS: usize = 200;

        for _ in 0..TRIALS {
            let waves = sample_wire_waves(8, &mut rng);
            assert_eq!(waves.len(), 8);

            // Every pair within a challenge maintains distinct phase separation on the circle.
            for (i, wi) in waves.iter().enumerate() {
                if wi.swerve_flip {
                    flip_true_count += 1;
                }
                for wj in waves.iter().skip(i + 1) {
                    let diff = (wi.phase - wj.phase).abs().rem_euclid(2.0 * PI);
                    let circ_dist = diff.min(2.0 * PI - diff);
                    assert!(
                        circ_dist >= 0.35,
                        "wire phases collided within challenge: {circ_dist} rad",
                    );
                }
            }

            if wire_elevation_at(&waves, 0, 180.0) > wire_elevation_at(&waves, 1, 180.0) {
                wire0_over_wire1 += 1;
            }
        }

        assert!(
            (60..=140).contains(&wire0_over_wire1),
            "expected ~50/50 over/under polarity across challenges, got {wire0_over_wire1}/{TRIALS}",
        );
        assert!(
            (400..=1200).contains(&flip_true_count),
            "expected randomized swerve_flip bits, got {flip_true_count}/1600",
        );
    }

    #[test]
    fn decoy_arc_step_visible_varies_outer_arms_across_dash_phases() {
        let halo_sq = 10.5 * 10.5;
        let lock_sq = 16.0 * 16.0;

        // Inside halo is always hidden; inside solid collar is always visible across all phases.
        for p in 0..34 {
            let phase = p as f32;
            assert!(!decoy_arc_step_visible(8.0 * 8.0, halo_sq, lock_sq, 16.0, phase));
            assert!(decoy_arc_step_visible(13.0 * 13.0, halo_sq, lock_sq, 11.0, phase));
        }

        // Outer negative arm (r = 24, step = -24 -> arc_s = 0) and outer positive arm (r = 18, step = 18 -> arc_s = 42)
        // both toggle on and off across random dash phases.
        let neg_on_count = (0..34)
            .filter(|&p| decoy_arc_step_visible(24.0 * 24.0, halo_sq, lock_sq, 0.0, p as f32))
            .count();
        let pos_on_count = (0..34)
            .filter(|&p| decoy_arc_step_visible(18.0 * 18.0, halo_sq, lock_sq, 42.0, p as f32))
            .count();

        assert!(
            (15..=30).contains(&neg_on_count),
            "outer negative decoy arm failed to vary with phase: {neg_on_count}/34",
        );
        assert!(
            (15..=30).contains(&pos_on_count),
            "outer positive decoy arm failed to vary with phase: {pos_on_count}/34",
        );
    }

    #[test]
    fn organic_halo_and_brackets_keep_glyph_interior_clear() {
        let bg = Rgb([248, 249, 250]);
        let ink = Rgb([35, 35, 40]);
        let mut rng = rand::rng();

        for _ in 0..40 {
            let mut img = RgbImage::from_pixel(40, 40, bg);
            draw_organic_halo_mut(&mut img, (20, 20), 10.6, ink, &mut rng);
            // Every pixel inside the inner glyph core (r <= 7.5 px) stays solid dark fill.
            for dy in -7_i32..=7 {
                for dx in -7_i32..=7 {
                    if dx * dx + dy * dy <= 56 {
                        assert_eq!(
                            *img.get_pixel((20 + dx) as u32, (20 + dy) as u32),
                            ink,
                            "organic halo clipped inner glyph core at ({dx}, {dy})",
                        );
                    }
                }
            }

            let mut bracket_img = RgbImage::from_pixel(40, 40, bg);
            draw_badge_brackets_mut(&mut bracket_img, (20, 20), 0.25, ink, &mut rng);
            // Lateral brackets must leave the inner r <= 7.2 px glyph region untouched and draw outer caps.
            let mut bracket_ink_pixels = 0usize;
            for y in 0..40_u32 {
                for x in 0..40_u32 {
                    let dx = (x as i32) - 20;
                    let dy = (y as i32) - 20;
                    let px = *bracket_img.get_pixel(x, y);
                    if dx * dx + dy * dy <= 51 {
                        assert_eq!(
                            px, bg,
                            "badge bracket intruded into glyph area at ({dx}, {dy})"
                        );
                    } else if px != bg {
                        bracket_ink_pixels += 1;
                    }
                }
            }
            assert!(bracket_ink_pixels >= 12, "badge brackets failed to render visible arcs");
        }
    }

    #[test]
    fn correct_answer_retains_unique_symbols_across_challenges() {
        for level in [Hardness::Easy, Hardness::Medium, Hardness::Hard] {
            for _ in 0..12 {
                let challenge = generate_path_captcha(level).unwrap();
                let chars: Vec<char> = challenge.correct_answer.chars().collect();
                for (idx, &ch) in chars.iter().enumerate() {
                    assert!(
                        !chars.iter().skip(idx + 1).any(|&other| other == ch),
                        "duplicate character in correct_answer {:?} for {level}",
                        challenge.correct_answer,
                    );
                }
            }
        }
    }
}
