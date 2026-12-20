#!/usr/bin/env python3
import base64
import io
import itertools
import math
import os
import re
import sys
from dataclasses import dataclass

import numpy as np
import requests
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import (
    binary_dilation,
    convolve,
    gaussian_filter,
    label,
    maximum_filter,
)
from scipy.optimize import linear_sum_assignment

# Matches BASE32_ALPHABET in src/captcha.rs (exact case per character)
BASE32_ALPHABET: list[str] = [
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "B",
    "C",
    "d",
    "e",
    "F",
    "G",
    "h",
    "J",
    "K",
    "m",
    "n",
    "P",
    "q",
    "r",
    "S",
    "t",
    "u",
    "V",
    "W",
    "X",
    "y",
    "Z",
]
LEFT_PORT_LABELS: list[str] = ["1", "2", "3", "4", "5", "6", "7", "8"]

WIDTH: int = 460
HEIGHT: int = 270

# Unscaled skrifa font metric ratio for assets/minimal.ttf: units_per_em / (ascent - descent)
PX_HEIGHT_TO_PPEM: float = 1000.0 / 1180.0


@dataclass(frozen=True)
class PackedTemplateBank:
    chars: list[str]
    templates: NDArray[np.float32]
    norms_sq: NDArray[np.float32]
    variants_per_char: int


@dataclass
class DetectedBadge:
    x: float
    y: float
    inverted: bool
    scores: dict[str, float]
    max_score: float
    comp_mask: NDArray[np.bool_] | None
    char: str = ""


@dataclass(frozen=True)
class BeamTrajectory:
    score: float
    end_x: float
    end_y: float
    badges: tuple[int, ...]
    history: list[tuple[float, float, float, float]]


_TEMPLATE_CACHE: dict[tuple[str, float], dict[str, PackedTemplateBank]] = {}

_STEP_DA: list[tuple[float, float, float]] = [
    (float(da), math.cos(float(da)), math.sin(float(da)))
    for da in np.linspace(-0.30, 0.30, 11)
]
_BADGE_DA: list[tuple[float, float, float]] = [
    (float(da), math.cos(float(da)), math.sin(float(da)))
    for da in np.linspace(-0.36, 0.36, 13)
]
_DASH_DA: list[tuple[float, float, float]] = [
    (float(da), math.cos(float(da)), math.sin(float(da)))
    for da in np.linspace(-0.32, 0.32, 9)
]


def _resolve_default_font_path(font_path: str | None) -> str | None:
    if font_path and os.path.exists(font_path):
        return font_path
    bundled = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minimal.ttf")
    if os.path.exists(bundled):
        return bundled
    return font_path


def _vectorized_bilinear_padded(
    padded: NDArray[np.float32],
    sx: NDArray[np.float32],
    sy: NDArray[np.float32],
) -> NDArray[np.float32]:
    ph, pw = padded.shape
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    fx = sx - x0.astype(np.float32)
    fy = sy - y0.astype(np.float32)

    valid = (x0 >= 0) & (x0 + 1 < pw) & (y0 >= 0) & (y0 + 1 < ph)
    x0c = np.clip(x0, 0, pw - 2)
    y0c = np.clip(y0, 0, ph - 2)

    v00 = padded[y0c, x0c]
    v10 = padded[y0c, x0c + 1]
    v01 = padded[y0c + 1, x0c]
    v11 = padded[y0c + 1, x0c + 1]

    top = v00 * (1.0 - fx) + v10 * fx
    bot = v01 * (1.0 - fx) + v11 * fx
    interp = top * (1.0 - fy) + bot * fy
    return np.where(valid, interp, np.float32(0.0)).astype(np.float32)


def _sample_integral_2d(
    cs: NDArray[np.float64],
    x_pts: NDArray[np.float64],
    y_pts: NDArray[np.float64],
) -> NDArray[np.float64]:
    xx, yy = np.meshgrid(x_pts, y_pts)
    x0 = np.floor(xx).astype(np.int32)
    y0 = np.floor(yy).astype(np.int32)
    fx = xx - x0.astype(np.float64)
    fy = yy - y0.astype(np.float64)
    x0c = np.clip(x0, 0, cs.shape[1] - 2)
    y0c = np.clip(y0, 0, cs.shape[0] - 2)
    c00 = cs[y0c, x0c]
    c10 = cs[y0c, x0c + 1]
    c01 = cs[y0c + 1, x0c]
    c11 = cs[y0c + 1, x0c + 1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (
        c01 * (1.0 - fx) + c11 * fx
    ) * fy


def _build_font_banks(font_path: str) -> dict[str, PackedTemplateBank]:
    abs_p = os.path.abspath(font_path)
    cache_key = (abs_p, os.path.getmtime(abs_p))
    cached = _TEMPLATE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    hi_ppem = 200
    x_orig, y_orig = 40, 220
    font_hi = ImageFont.truetype(abs_p, hi_ppem)
    all_chars = list(dict.fromkeys(BASE32_ALPHABET + LEFT_PORT_LABELS))

    hi_glyphs: dict[str, tuple[NDArray[np.float64], float, float, float, float]] = {}
    for ch in all_chars:
        img = Image.new("L", (280, 280), 0)
        ImageDraw.Draw(img).text(
            (x_orig, y_orig), ch, font=font_hi, fill=255, anchor="ls"
        )
        arr = np.asarray(img, dtype=np.float64) / 255.0
        ys, xs = np.where(arr > 0.5)
        if len(xs) > 0:
            min_x_hi = float(np.min(xs)) - x_orig
            max_x_hi = float(np.max(xs) + 1) - x_orig
            min_y_hi = float(np.min(ys)) - y_orig
            max_y_hi = float(np.max(ys) + 1) - y_orig
            cs = np.pad(arr, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
            hi_glyphs[ch] = (cs, min_x_hi, max_x_hi, min_y_hi, max_y_hi)

    yy, xx = np.mgrid[-10:11, -10:11].astype(np.float32)

    def rasterize_glyph_buffer(ch: str, ppem: float) -> NDArray[np.float32]:
        cs, min_x_hi, max_x_hi, min_y_hi, max_y_hi = hi_glyphs[ch]
        s = ppem / hi_ppem
        ix0, ix1 = math.floor(min_x_hi * s), math.ceil(max_x_hi * s)
        iy0, iy1 = math.floor(min_y_hi * s), math.ceil(max_y_hi * s)
        gw, gh = max(1, ix1 - ix0), max(1, iy1 - iy0)
        hx0, hx1 = x_orig + ix0 / s, x_orig + ix1 / s
        hy0, hy1 = y_orig + iy0 / s, y_orig + iy1 / s
        gx = np.linspace(hx0, hx1, gw + 1, dtype=np.float64)
        gy = np.linspace(hy0, hy1, gh + 1, dtype=np.float64)
        cum = _sample_integral_2d(cs, gx, gy)
        area = ((hx1 - hx0) / gw) * ((hy1 - hy0) / gh)
        ab = (cum[1:, 1:] - cum[:-1, 1:] - cum[1:, :-1] + cum[:-1, :-1]) / max(
            area, 1e-6
        )
        return np.clip(ab, 0.0, 1.0).astype(np.float32)

    def make_packed_bank(
        chars: list[str],
        base_px: float,
        max_rot_deg: float,
        n_rot: int,
        inverted: bool,
    ) -> PackedTemplateBank:
        rots = np.deg2rad(
            np.linspace(-max_rot_deg, max_rot_deg, n_rot, dtype=np.float32)
        )
        shxs = np.tan(np.deg2rad(np.linspace(-15.0, 15.0, 7, dtype=np.float32)))
        shys = np.tan(np.deg2rad(np.array([-4.0, 0.0, 4.0], dtype=np.float32)))

        ct = np.cos(rots)[:, None, None]
        st = np.sin(rots)[:, None, None]
        shx = shxs[None, :, None]
        shy = shys[None, None, :]

        m00 = ct - st * shy
        m01 = ct * shx - st
        m10 = st + ct * shy
        m11 = st * shx + ct
        det = m00 * m11 - m01 * m10
        inv00 = (m11 / det).reshape(-1, 1, 1)
        inv01 = (-m01 / det).reshape(-1, 1, 1)
        inv10 = (-m10 / det).reshape(-1, 1, 1)
        inv11 = (m00 / det).reshape(-1, 1, 1)

        rx_part = (inv00 * xx[None, :, :] + inv01 * yy[None, :, :]).astype(np.float32)
        ry_part = (inv10 * xx[None, :, :] + inv11 * yy[None, :, :]).astype(np.float32)

        scales = (
            base_px * 0.955,
            base_px * 1.005,
            base_px * 1.055,
            base_px * 1.108,
        )
        gamma = 0.62 if inverted else 0.82
        gain = 1.25 if inverted else 1.10

        valid_chars = [ch for ch in chars if ch in hi_glyphs]
        per_char_mats: list[NDArray[np.float32]] = []
        n_var = 0
        for ch in valid_chars:
            tpl_chunks: list[NDArray[np.float32]] = []
            for px_h in scales:
                ab = rasterize_glyph_buffer(ch, px_h * PX_HEIGHT_TO_PPEM)
                gh, gw = ab.shape
                padded = np.pad(ab, 1, mode="constant", constant_values=np.float32(0.0))
                sx = rx_part + np.float32(0.5 * gw + 0.5)
                sy = ry_part + np.float32(0.5 * gh + 0.5)
                raw = _vectorized_bilinear_padded(padded, sx, sy)
                cov = np.clip(
                    np.power(np.maximum(raw, np.float32(0.0)), gamma) * gain,
                    0.0,
                    1.0,
                ).astype(np.float32)
                cov[cov <= 0.02] = 0.0
                tpl_chunks.append(cov.reshape(cov.shape[0], -1))
            t_char = np.concatenate(tpl_chunks, axis=0).astype(np.float32)
            n_var = int(t_char.shape[0])
            per_char_mats.append(t_char)

        t_all = np.concatenate(per_char_mats, axis=0).astype(np.float32)
        tn2_all = np.sum(t_all * t_all, axis=1, keepdims=True).T.astype(np.float32)
        return PackedTemplateBank(
            chars=valid_chars,
            templates=t_all,
            norms_sq=tn2_all,
            variants_per_char=n_var,
        )

    banks = {
        "left_norm": make_packed_bank(LEFT_PORT_LABELS, 20.0, 10.0, 7, False),
        "left_inv": make_packed_bank(LEFT_PORT_LABELS, 20.0, 10.0, 7, True),
        "port_norm": make_packed_bank(BASE32_ALPHABET, 20.0, 10.0, 7, False),
        "port_inv": make_packed_bank(BASE32_ALPHABET, 20.0, 10.0, 7, True),
        "badge_norm": make_packed_bank(BASE32_ALPHABET, 19.5, 20.0, 11, False),
        "badge_inv": make_packed_bank(BASE32_ALPHABET, 19.5, 20.0, 11, True),
    }
    _TEMPLATE_CACHE[cache_key] = banks
    return banks


class BezierCaptchaSolver:
    def __init__(self, font_path: str | None = "assets/minimal.ttf") -> None:
        resolved = _resolve_default_font_path(font_path)
        self.banks: dict[str, PackedTemplateBank] = (
            _build_font_banks(resolved) if resolved and os.path.exists(resolved) else {}
        )

    def parse_challenge_prompt(self, prompt: str) -> tuple[list[str], int]:
        """
        Parses queried left-port wire numbers and expected waypoint badges per wire.
        """
        match_wires = re.search(r"Trace wires ([\d\s,and]+):", prompt)
        if match_wires:
            raw = match_wires.group(1).replace("and", ",").split(",")
            queried = [w.strip() for w in raw if w.strip()]
        else:
            queried = ["1", "2"]

        match_chars = re.search(
            r"enter each wire's (\d+) (?:characters|digits)", prompt
        )
        if match_chars:
            badges_per_wire = int(match_chars.group(1))
        elif "waypoint character" in prompt or "waypoint digit" in prompt:
            badges_per_wire = 1
        else:
            match_total = re.search(r"\((\d+)\s*chars", prompt)
            if match_total and len(queried) > 0:
                badges_per_wire = max(1, int(match_total.group(1)) // len(queried) - 1)
            else:
                badges_per_wire = 1

        return queried, badges_per_wire

    @staticmethod
    def extract_dark_alpha(img_pil: Image.Image) -> NDArray[np.float32]:
        """
        Projects RGB pixels onto the canvas-to-stroke linear color segment in [0.0, 1.0].
        """
        arr = np.asarray(img_pil.convert("RGB"), dtype=np.float32)
        bg = np.array([248.0, 249.0, 250.0], dtype=np.float32)
        fg = np.array([35.0, 35.0, 40.0], dtype=np.float32)
        vec = bg - fg
        denom = float(np.sum(vec * vec))
        proj = np.sum((bg - arr) * vec, axis=2) / denom
        return np.clip(proj, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _extract_window_21(
        arr: NDArray[np.float32], cx: int, cy: int
    ) -> NDArray[np.float32]:
        out = np.zeros((21, 21), dtype=np.float32)
        y0, y1 = max(0, cy - 10), min(HEIGHT, cy + 11)
        x0, x1 = max(0, cx - 10), min(WIDTH, cx + 11)
        out[y0 - (cy - 10) : y1 - (cy - 10), x0 - (cx - 10) : x1 - (cx - 10)] = arr[
            y0:y1, x0:x1
        ]
        return out

    @staticmethod
    def _score_patch_packed(
        patch_21: NDArray[np.float32],
        bank: PackedTemplateBank,
    ) -> dict[str, float]:
        shifts = [
            np.roll(patch_21, (dy, dx), axis=(0, 1)).reshape(-1)
            for dy in (-2, -1, 0, 1, 2)
            for dx in (-2, -1, 0, 1, 2)
        ]
        s_mat = np.stack(shifts, axis=0).astype(np.float32)
        s_norm2 = np.sum(s_mat * s_mat, axis=1, keepdims=True)
        if float(np.max(s_norm2)) < 1.0 or bank.variants_per_char == 0:
            return {c: 0.0 for c in bank.chars}

        inter = s_mat @ bank.templates.T
        tanimoto = inter / np.maximum(s_norm2 + bank.norms_sq - inter, np.float32(1e-6))
        max_per_var = np.max(tanimoto, axis=0).reshape(
            len(bank.chars), bank.variants_per_char
        )
        best_per_char = np.max(max_per_var, axis=1)
        return {ch: float(best_per_char[i]) for i, ch in enumerate(bank.chars)}

    def _find_inverted_circles(
        self, dark_alpha: NDArray[np.float32]
    ) -> list[tuple[int, int]]:
        yy, xx = np.ogrid[-12:13, -12:13]
        r2 = xx * xx + yy * yy
        ring_k = ((r2 >= 72) & (r2 <= 100)).astype(np.float32)
        ring_k /= float(np.sum(ring_k))
        outer_k = ((r2 >= 121) & (r2 <= 169)).astype(np.float32)
        outer_k /= float(np.sum(outer_k))

        ring_m = convolve(dark_alpha, ring_k, mode="constant", cval=0.0)
        outer_m = convolve(dark_alpha, outer_k, mode="constant", cval=0.0)
        comb = ring_m - 0.5 * outer_m

        max_f = maximum_filter(comb, size=15)
        peaks = (comb == max_f) & (ring_m > 0.84) & (outer_m < 0.45)
        ys, xs = np.where(peaks)

        centers: list[tuple[int, int]] = []
        yy10, xx10 = np.ogrid[-10:11, -10:11]
        r2_10 = xx10 * xx10 + yy10 * yy10
        for y_val, x_val in zip(ys, xs):
            cx, cy = int(x_val), int(y_val)
            p21 = self._extract_window_21(dark_alpha, cx, cy)
            light_mass = float(np.sum((1.0 - p21)[r2_10 <= 64]))
            rim_dark = float(np.mean(p21[(r2_10 >= 78) & (r2_10 <= 98)]))
            if light_mass >= 10.0 and rim_dark >= 0.85:
                centers.append((cx, cy))
        return centers

    def _extract_inv_glyph_21(
        self, dark_alpha: NDArray[np.float32], cx: int, cy: int
    ) -> NDArray[np.float32]:
        p21 = (1.0 - self._extract_window_21(dark_alpha, cx, cy)).astype(np.float32)
        yy, xx = np.ogrid[-10:11, -10:11]
        p21[xx * xx + yy * yy > 82] = 0.0
        conn_struct = np.ones((3, 3), dtype=np.int32)
        labeled, n_comp = label(p21 > 0.12, structure=conn_struct)
        if n_comp > 0:
            keep = np.zeros((21, 21), dtype=np.bool_)
            for idx in range(1, int(n_comp) + 1):
                comp = np.asarray(labeled == idx, dtype=np.bool_)
                cys, cxs = np.where(comp)
                if float(np.min(np.hypot(cxs - 10.0, cys - 10.0))) <= 5.5:
                    keep |= comp
            keep_dil = np.asarray(binary_dilation(keep, iterations=1), dtype=np.bool_)
            p21 = np.where(keep_dil, p21, np.float32(0.0)).astype(np.float32)
        return p21

    def locate_ports_and_badges(
        self, dark_alpha: NDArray[np.float32]
    ) -> tuple[
        dict[str, tuple[float, float]],
        dict[str, tuple[float, float]],
        list[DetectedBadge],
        NDArray[np.float32],
    ]:
        inv_centers = self._find_inverted_circles(dark_alpha)

        clean_da = dark_alpha.copy()
        for icx, icy in inv_centers:
            y0, y1 = max(0, icy - 11), min(HEIGHT, icy + 12)
            x0, x1 = max(0, icx - 11), min(WIDTH, icx + 12)
            yy, xx = np.ogrid[y0 - icy : y1 - icy, x0 - icx : x1 - icx]
            clean_da[y0:y1, x0:x1][xx * xx + yy * yy <= 116] = 0.0

        left_items: list[tuple[float, float, bool, NDArray[np.float32]]] = []
        right_items: list[tuple[float, float, bool, NDArray[np.float32]]] = []
        inv_badges_raw: list[tuple[int, int, NDArray[np.float32]]] = []

        for icx, icy in inv_centers:
            p21 = self._extract_inv_glyph_21(dark_alpha, icx, icy)
            if icx < 32:
                left_items.append((float(icy), float(icx), True, p21))
            elif icx > WIDTH - 32:
                right_items.append((float(icy), float(icx), True, p21))
            else:
                inv_badges_raw.append((icx, icy, p21))

        conn_struct = np.ones((3, 3), dtype=np.int32)
        labeled_p, n_feat = label(clean_da > 0.15, structure=conn_struct)
        n_p = int(n_feat)

        for idx in range(1, n_p + 1):
            comp_mask = np.asarray(labeled_p == idx, dtype=np.bool_)
            ys, xs = np.where(comp_mask)
            if len(xs) < 10 or len(xs) > 220:
                continue
            min_x, max_x = int(np.min(xs)), int(np.max(xs))
            min_y, max_y = int(np.min(ys)), int(np.max(ys))
            w, h = max_x - min_x + 1, max_y - min_y + 1
            cx = 0.5 * (min_x + max_x)
            cy = 0.5 * (min_y + max_y)
            if max_x <= 29 and 7 <= h <= 20 and 3 <= w <= 16:
                if any(abs(cy - ey) < 14.0 for ey, _, _, _ in left_items):
                    continue
                dil = np.asarray(
                    binary_dilation(comp_mask, iterations=1), dtype=np.bool_
                )
                comp_da = np.where(dil, clean_da, np.float32(0.0)).astype(np.float32)
                p21 = self._extract_window_21(comp_da, round(cx), round(cy))
                left_items.append((cy, cx, False, p21))
            elif min_x >= WIDTH - 30 and 7 <= h <= 20 and 3 <= w <= 16:
                if any(abs(cy - ey) < 14.0 for ey, _, _, _ in right_items):
                    continue
                dil = np.asarray(
                    binary_dilation(comp_mask, iterations=1), dtype=np.bool_
                )
                comp_da = np.where(dil, clean_da, np.float32(0.0)).astype(np.float32)
                p21 = self._extract_window_21(comp_da, round(cx), round(cy))
                right_items.append((cy, cx, False, p21))

        left_items.sort(key=lambda it: it[0])
        right_items.sort(key=lambda it: it[0])

        # Exact minimum-cost bipartite assignment for vertically shuffled left ports 1..N
        n_left = len(left_items)
        active_left = LEFT_PORT_LABELS[: max(n_left, 5)]
        left_cost = np.zeros((n_left, len(active_left)), dtype=np.float32)
        for i, (_, _, is_inv, p21) in enumerate(left_items):
            bank = self.banks["left_inv" if is_inv else "left_norm"]
            sc_map = self._score_patch_packed(p21, bank)
            for j, lbl in enumerate(active_left):
                left_cost[i, j] = -sc_map.get(lbl, 0.0)

        r_ind, c_ind = linear_sum_assignment(left_cost)
        left_ports: dict[str, tuple[float, float]] = {}
        left_centers: list[tuple[float, float]] = []
        for r_i, c_j in zip(r_ind, c_ind):
            cy, cx, _, _ = left_items[int(r_i)]
            left_ports[active_left[int(c_j)]] = (cx + 13.0, cy)
            left_centers.append((cx, cy))

        n_right = len(right_items)
        right_score_rows: list[dict[str, float]] = []
        right_centers: list[tuple[float, float]] = []
        for cy, cx, is_inv, p21 in right_items:
            bank = self.banks["port_inv" if is_inv else "port_norm"]
            right_score_rows.append(self._score_patch_packed(p21, bank))
            right_centers.append((cx, cy))

        badge_candidates: list[DetectedBadge] = []
        for icx, icy, p21 in inv_badges_raw:
            sc_map = self._score_patch_packed(p21, self.banks["badge_inv"])
            badge_candidates.append(
                DetectedBadge(
                    x=float(icx),
                    y=float(icy),
                    inverted=True,
                    scores=sc_map,
                    max_score=max(sc_map.values(), default=0.0),
                    comp_mask=None,
                )
            )

        yy10, xx10 = np.ogrid[-10:11, -10:11]
        r2_10 = xx10 * xx10 + yy10 * yy10

        for idx in range(1, n_p + 1):
            comp_mask = np.asarray(labeled_p == idx, dtype=np.bool_)
            ys, xs = np.where(comp_mask)
            if len(xs) < 12 or len(xs) > 190:
                continue
            min_x, max_x = int(np.min(xs)), int(np.max(xs))
            min_y, max_y = int(np.min(ys)), int(np.max(ys))
            w, h = max_x - min_x + 1, max_y - min_y + 1
            cx0 = round(0.5 * (min_x + max_x))
            cy0 = round(0.5 * (min_y + max_y))
            if not (38 <= cx0 <= WIDTH - 38 and 14 <= cy0 <= HEIGHT - 14):
                continue
            if not (8 <= h <= 18 and 3 <= w <= 15):
                continue

            best_halo: tuple[float, int, int, float] | None = None
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    hx, hy = cx0 + dx, cy0 + dy
                    if hx < 12 or hx >= WIDTH - 12 or hy < 12 or hy >= HEIGHT - 12:
                        continue
                    sub_lbl = labeled_p[hy - 10 : hy + 11, hx - 10 : hx + 11]
                    sub_da = clean_da[hy - 10 : hy + 11, hx - 10 : hx + 11]
                    foreign = float(
                        np.sum(
                            sub_da[(r2_10 <= 95) & (sub_lbl != 0) & (sub_lbl != idx)]
                        )
                    )
                    moat = float(
                        np.sum(
                            sub_da[(r2_10 >= 80) & (r2_10 <= 100) & (sub_lbl == idx)]
                        )
                    )
                    err = foreign * 20.0 + moat + 0.04 * (dx * dx + dy * dy)
                    if best_halo is None or err < best_halo[0]:
                        best_halo = (err, hx, hy, foreign)
            if best_halo is None or best_halo[3] > 0.30:
                continue
            _, hx, hy, _ = best_halo

            y0, y1 = max(0, hy - 16), min(HEIGHT, hy + 17)
            x0, x1 = max(0, hx - 16), min(WIDTH, hx + 17)
            yy, xx = np.ogrid[y0 - hy : y1 - hy, x0 - hx : x1 - hx]
            r2 = xx * xx + yy * yy
            collar = (
                (r2 >= 110)
                & (r2 <= 265)
                & (clean_da[y0:y1, x0:x1] > 0.35)
                & (labeled_p[y0:y1, x0:x1] != idx)
            )
            cys, cxs = np.where(collar)
            if len(cxs) < 6:
                continue
            ux = (cxs + x0 - hx).astype(np.float32)
            uy = (cys + y0 - hy).astype(np.float32)
            un = np.maximum(np.hypot(ux, uy), np.float32(1e-4))
            ux /= un
            uy /= un
            if float(np.min(np.outer(ux, ux) + np.outer(uy, uy))) > -0.35:
                continue

            if any(math.hypot(hx - b.x, hy - b.y) < 18.0 for b in badge_candidates):
                continue

            comp_dil = np.asarray(
                binary_dilation(comp_mask, iterations=1), dtype=np.bool_
            )
            comp_da = np.where(comp_dil, clean_da, np.float32(0.0)).astype(np.float32)
            p21 = self._extract_window_21(comp_da, hx, hy)
            mass = float(np.sum(p21))
            if mass < 18.0 or mass > 80.0:
                continue

            sc_map = self._score_patch_packed(p21, self.banks["badge_norm"])
            max_sc = max(sc_map.values(), default=0.0)
            if max_sc < 0.77:
                continue

            badge_candidates.append(
                DetectedBadge(
                    x=float(hx),
                    y=float(hy),
                    inverted=False,
                    scores=sc_map,
                    max_score=max_sc,
                    comp_mask=comp_dil,
                )
            )

        # Joint global bipartite assignment across right ports and badges (SymbolPool uniqueness)
        n_b = len(badge_candidates)
        total_items = n_right + n_b
        cost = np.zeros((total_items, len(BASE32_ALPHABET)), dtype=np.float32)
        for i in range(n_right):
            for j, ch in enumerate(BASE32_ALPHABET):
                cost[i, j] = -1.15 * right_score_rows[i].get(ch, 0.0)
        for i in range(n_b):
            sc_map = badge_candidates[i].scores
            for j, ch in enumerate(BASE32_ALPHABET):
                cost[n_right + i, j] = -sc_map.get(ch, 0.0)

        assigned_char: dict[int, str] = {}
        if total_items > 0 and total_items <= len(BASE32_ALPHABET):
            rr, rc = linear_sum_assignment(cost)
            for r_i, c_j in zip(rr, rc):
                assigned_char[int(r_i)] = BASE32_ALPHABET[int(c_j)]
        elif total_items > len(BASE32_ALPHABET):
            rr, rc = linear_sum_assignment(cost[:n_right])
            for r_i, c_j in zip(rr, rc):
                assigned_char[int(r_i)] = BASE32_ALPHABET[int(c_j)]
            used_r = {assigned_char[i] for i in range(n_right) if i in assigned_char}
            avail = [c for c in BASE32_ALPHABET if c not in used_r] or BASE32_ALPHABET
            for i in range(n_b):
                sc_map = badge_candidates[i].scores
                assigned_char[n_right + i] = max(
                    avail, key=lambda c: sc_map.get(c, 0.0)
                )

        right_ports: dict[str, tuple[float, float]] = {}
        for i in range(n_right):
            cy, cx, _, _ = right_items[i]
            right_ports[assigned_char[i]] = (cx - 13.0, cy)

        used_right_chars = set(right_ports.keys())
        final_badges: list[DetectedBadge] = []
        for i, badge in enumerate(badge_candidates):
            best_excl = max(
                (v for k, v in badge.scores.items() if k not in used_right_chars),
                default=0.0,
            )
            if not badge.inverted and best_excl < 0.77:
                continue
            badge.char = assigned_char[n_right + i]
            final_badges.append(badge)

        wire_alpha = clean_da.copy()
        for badge in final_badges:
            if not badge.inverted and badge.comp_mask is not None:
                wire_alpha[badge.comp_mask] = 0.0
            else:
                bx, by = round(badge.x), round(badge.y)
                y0, y1 = max(0, by - 11), min(HEIGHT, by + 12)
                x0, x1 = max(0, bx - 11), min(WIDTH, bx + 12)
                yy, xx = np.ogrid[y0 - by : y1 - by, x0 - bx : x1 - bx]
                wire_alpha[y0:y1, x0:x1][xx * xx + yy * yy <= 114] = 0.0

        for cx, cy in left_centers + right_centers:
            icx, icy = round(cx), round(cy)
            y0, y1 = max(0, icy - 11), min(HEIGHT, icy + 12)
            x0, x1 = max(0, icx - 11), min(WIDTH, icx + 12)
            yy, xx = np.ogrid[y0 - icy : y1 - icy, x0 - icx : x1 - icx]
            wire_alpha[y0:y1, x0:x1][xx * xx + yy * yy <= 105] = 0.0

        return left_ports, right_ports, final_badges, wire_alpha

    @staticmethod
    def compute_stroke_director(
        wire_alpha: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """
        Computes smoothed stroke intensity and local unit tangent director (ux, uy) via structure tensor.
        """
        sm = np.asarray(gaussian_filter(wire_alpha, sigma=1.15), dtype=np.float32)
        gy, gx = np.gradient(sm)
        jxx = gaussian_filter(gx * gx, sigma=1.8)
        jxy = gaussian_filter(gx * gy, sigma=1.8)
        jyy = gaussian_filter(gy * gy, sigma=1.8)
        phi = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
        ux = (-np.sin(phi)).astype(np.float32)
        uy = np.cos(phi).astype(np.float32)
        return sm, ux, uy

    def trace_beam_dir(
        self,
        start_pt: tuple[float, float],
        direction: int,
        wire_alpha: NDArray[np.float32],
        sm_wire: NDArray[np.float32],
        ux_field: NDArray[np.float32],
        uy_field: NDArray[np.float32],
        badges: list[DetectedBadge],
        target_ports: dict[str, tuple[float, float]],
        expected_badges: int,
    ) -> list[BeamTrajectory]:
        wa_flat: list[float] = wire_alpha.ravel().tolist()
        sm_flat: list[float] = sm_wire.ravel().tolist()
        ux_flat: list[float] = ux_field.ravel().tolist()
        uy_flat: list[float] = uy_field.ravel().tolist()
        w_lim = WIDTH
        h_lim = HEIGHT

        sx, sy = start_pt
        badge_xy = [(b.x, b.y) for b in badges]
        n_badges = len(badge_xy)
        tport_xy = list(target_ports.values())

        # Multi-peak angular launch scan handles initial dash gaps and shared-port Y-forks
        ray_scores: list[tuple[float, float, float, float, float]] = []
        for ang_np in np.linspace(-1.05, 1.05, 43):
            ang = float(ang_np)
            ca = float(direction) * math.cos(ang)
            sa = math.sin(ang)
            sc = 0.0
            first_r = -1.0
            hits = 0
            for r in (1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 11.0, 13.0, 15.0, 17.0):
                ix = int(sx + r * ca + 0.5)
                iy = int(sy + r * sa + 0.5)
                if 0 <= ix < w_lim and 0 <= iy < h_lim:
                    idx = iy * w_lim + ix
                    sv = sm_flat[idx]
                    if sv > 0.14:
                        al = abs(ux_flat[idx] * ca + uy_flat[idx] * sa)
                        if al >= 0.66:
                            hits += 1
                            sc += sv * (0.3 + 0.7 * al)
                            if first_r < 0.0:
                                first_r = r
            if hits >= 2 and first_r >= 0.0:
                ray_scores.append((sc, ang, ca, sa, first_r))

        ray_scores.sort(reverse=True, key=lambda it: it[0])
        seed_angles: list[float] = []
        beam: list[
            tuple[
                float,
                float,
                float,
                float,
                float,
                tuple[int, ...],
                list[tuple[float, float, float, float]],
            ]
        ] = []
        for _sc, ang, ca, sa, first_r in ray_scores:
            if not any(abs(ang - prev_ang) < 0.18 for prev_ang in seed_angles):
                adv = first_r + 0.5
                x0 = sx + adv * ca
                y0 = sy + adv * sa
                init_sc = 0.20 * direction * (x0 - sx) - 0.15 * adv
                seed_angles.append(ang)
                beam.append(
                    (
                        init_sc,
                        x0,
                        y0,
                        ca,
                        sa,
                        (),
                        [(sx, sy, ca, sa), (x0, y0, ca, sa)],
                    )
                )
            if len(beam) >= 3:
                break

        if not beam:
            ca0 = float(direction)
            beam = [(0.0, sx, sy, ca0, 0.0, (), [(sx, sy, ca0, 0.0)])]

        completed: list[BeamTrajectory] = []
        step_px = 3.5

        for _ in range(175):
            new_beam: list[
                tuple[
                    float,
                    float,
                    float,
                    float,
                    float,
                    tuple[int, ...],
                    list[tuple[float, float, float, float]],
                ]
            ] = []
            for score, x, y, vx, vy, b_tup, hist in beam:
                if (direction == 1 and x >= w_lim - 34.0) or (
                    direction == -1 and x <= 34.0
                ):
                    completed.append(BeamTrajectory(score, x, y, b_tup, hist))
                    continue

                captured = False
                for px, py in tport_xy:
                    dxp, dyp = px - x, py - y
                    dp = math.hypot(dxp, dyp)
                    if dp <= 15.5 and (dxp * vx + dyp * vy) > -1.0:
                        prog = 0.20 * direction * dxp
                        lat_p = abs(-dxp * vy + dyp * vx)
                        completed.append(
                            BeamTrajectory(
                                score + prog + 8.0 - dp * 0.25 - lat_p * 0.9,
                                px,
                                py,
                                b_tup,
                                hist + [(px, py, vx, vy)],
                            )
                        )
                        captured = True
                if captured and (
                    (direction == 1 and x >= w_lim - 46.0)
                    or (direction == -1 and x <= 46.0)
                ):
                    continue

                # Macro tangent over ~24 px cancels localized dipole swerve deflections
                hlen = len(hist)
                if hlen >= 8:
                    ax, ay, _, _ = hist[-8]
                    mdx, mdy = x - ax, y - ay
                    mn = math.hypot(mdx, mdy)
                    mvx, mvy = (mdx / mn, mdy / mn) if mn > 1e-3 else (vx, vy)
                elif hlen >= 3:
                    ax, ay, _, _ = hist[0]
                    mdx, mdy = x - ax, y - ay
                    mn = math.hypot(mdx, mdy)
                    mvx, mvy = (mdx / mn, mdy / mn) if mn > 1e-3 else (vx, vy)
                else:
                    mvx, mvy = vx, vy

                # 1. Badge halo jump (verifies inner r=11.4..12.6 collar ink and outer radial director)
                for b_idx in range(n_badges):
                    if b_idx in b_tup:
                        continue
                    bx, by = badge_xy[b_idx]
                    dx_b, dy_b = bx - x, by - y
                    fwd_proj = dx_b * vx + dy_b * vy
                    if 4.0 < fwd_proj <= 14.5:
                        lat_proj = abs(-dx_b * vy + dy_b * vx)
                        dist_b = math.hypot(dx_b, dy_b)
                        if lat_proj <= 4.5 and dist_b <= 14.6:
                            in_vx, in_vy = dx_b / dist_b, dy_b / dist_b
                            entry_ok = False
                            for er in (11.3, 12.6, 13.8):
                                eix = int(bx - er * in_vx + 0.5)
                                eiy = int(by - er * in_vy + 0.5)
                                if (
                                    0 <= eix < w_lim
                                    and 0 <= eiy < h_lim
                                    and sm_flat[eiy * w_lim + eix] > 0.16
                                ):
                                    entry_ok = True
                                    break
                            if not entry_ok:
                                continue

                            rvx = 0.65 * in_vx + 0.35 * mvx
                            rvy = 0.65 * in_vy + 0.35 * mvy
                            rn = math.hypot(rvx, rvy)
                            rvx, rvy = rvx / rn, rvy / rn

                            b_cands: list[
                                tuple[
                                    float,
                                    float,
                                    float,
                                    float,
                                    float,
                                    tuple[int, ...],
                                    list[tuple[float, float, float, float]],
                                ]
                            ] = []
                            for da, c_da, s_da in _BADGE_DA:
                                ca = rvx * c_da - rvy * s_da
                                sa = rvy * c_da + rvx * s_da
                                if ca * direction < -0.08:
                                    continue
                                inner_hits = 0
                                outer_hits = 0
                                lock_sc = 0.0
                                for r in (11.4, 12.6):
                                    ix = int(bx + r * ca + 0.5)
                                    iy = int(by + r * sa + 0.5)
                                    if 0 <= ix < w_lim and 0 <= iy < h_lim:
                                        sv = sm_flat[iy * w_lim + ix]
                                        if sv > 0.16:
                                            inner_hits += 1
                                            lock_sc += sv
                                if inner_hits == 0:
                                    continue
                                for r in (13.8, 15.2, 16.5):
                                    ix = int(bx + r * ca + 0.5)
                                    iy = int(by + r * sa + 0.5)
                                    if 0 <= ix < w_lim and 0 <= iy < h_lim:
                                        idx = iy * w_lim + ix
                                        sv = sm_flat[idx]
                                        if sv > 0.14:
                                            al = abs(
                                                ux_flat[idx] * ca + uy_flat[idx] * sa
                                            )
                                            if al >= 0.78:
                                                outer_hits += 1
                                                lock_sc += sv * al
                                if inner_hits + outer_hits >= 2:
                                    nx = bx + 13.0 * ca
                                    ny = by + 13.0 * sa
                                    prog = 0.20 * direction * (nx - x)
                                    b_reward = (
                                        10.5 if len(b_tup) < expected_badges else 0.5
                                    )
                                    n_sc = (
                                        score
                                        + prog
                                        + b_reward
                                        + lock_sc * 1.1
                                        - abs(da) * 8.5
                                        - lat_proj * 0.85
                                    )
                                    b_cands.append(
                                        (
                                            n_sc,
                                            nx,
                                            ny,
                                            ca,
                                            sa,
                                            b_tup + (b_idx,),
                                            hist
                                            + [(bx, by, rvx, rvy), (nx, ny, ca, sa)],
                                        )
                                    )
                            if b_cands:
                                b_cands.sort(reverse=True, key=lambda it: it[0])
                                new_beam.extend(b_cands[:2])

                # 2. Continuous step along stroke with director alignment & shared-fork preservation
                fork_zone = direction == 1 and hlen <= 4
                al_min = 0.65 if fork_zone else 0.80
                step_cands: list[
                    tuple[
                        float,
                        float,
                        float,
                        float,
                        float,
                        tuple[int, ...],
                        list[tuple[float, float, float, float]],
                    ]
                ] = []
                for da, c_da, s_da in _STEP_DA:
                    ca = vx * c_da - vy * s_da
                    sa = vy * c_da + vx * s_da
                    if ca * direction < -0.08:
                        continue
                    hits = 0
                    pen_ink = 0.0
                    for r in (1.4, 2.6, 3.8):
                        ix = int(x + r * ca + 0.5)
                        iy = int(y + r * sa + 0.5)
                        if 0 <= ix < w_lim and 0 <= iy < h_lim:
                            idx = iy * w_lim + ix
                            sv = sm_flat[idx]
                            if sv > 0.14:
                                al = abs(ux_flat[idx] * ca + uy_flat[idx] * sa)
                                if al >= al_min:
                                    hits += 1
                                    pen_ink += (1.0 - min(sv / 0.45, 1.0)) * 0.35 + (
                                        1.0 - al
                                    ) * 0.75
                    if hits >= 2:
                        nx = x + step_px * ca
                        ny = y + step_px * sa
                        best_off = 0.0
                        best_w = -1.0
                        for off in (-1.0, 0.0, 1.0):
                            tx = int(nx - off * sa + 0.5)
                            ty = int(ny + off * ca + 0.5)
                            if 0 <= tx < w_lim and 0 <= ty < h_lim:
                                wv = sm_flat[ty * w_lim + tx]
                                if wv > best_w:
                                    best_w = wv
                                    best_off = off
                        nx -= 0.42 * best_off * sa
                        ny += 0.42 * best_off * ca

                        nvx = 0.55 * vx + 0.45 * ca
                        nvy = 0.55 * vy + 0.45 * sa
                        nn = math.hypot(nvx, nvy)
                        nvx, nvy = nvx / nn, nvy / nn

                        prog = 0.20 * direction * (nx - x)
                        macro_pen = (1.0 - (ca * mvx + sa * mvy)) * 2.8
                        sc_step = (
                            score + prog - pen_ink / hits - abs(da) * 3.8 - macro_pen
                        )
                        step_cands.append(
                            (
                                sc_step,
                                nx,
                                ny,
                                nvx,
                                nvy,
                                b_tup,
                                hist + [(nx, ny, nvx, nvy)],
                            )
                        )

                if step_cands:
                    step_cands.sort(reverse=True, key=lambda it: it[0])
                    kept_s: list[
                        tuple[
                            float,
                            float,
                            float,
                            float,
                            float,
                            tuple[int, ...],
                            list[tuple[float, float, float, float]],
                        ]
                    ] = []
                    for cand in step_cands:
                        if not any(
                            (cand[3] * k[3] + cand[4] * k[4]) > 0.965 for k in kept_s
                        ):
                            kept_s.append(cand)
                        if len(kept_s) >= 3:
                            break
                    new_beam.extend(kept_s)
                    continue

                # 3. Gap bridging across dash gaps (5..11 px) and underpass cuts (13..42 px)
                gap_cands: list[
                    tuple[
                        float,
                        float,
                        float,
                        float,
                        float,
                        tuple[int, ...],
                        list[tuple[float, float, float, float]],
                    ]
                ] = []

                bvx, bvy = 0.58 * vx + 0.42 * mvx, 0.58 * vy + 0.42 * mvy
                bn = math.hypot(bvx, bvy)
                bvx, bvy = bvx / bn, bvy / bn
                for j_dist in (5.0, 7.0, 9.0, 11.2):
                    for da, c_da, s_da in _DASH_DA:
                        ca = bvx * c_da - bvy * s_da
                        sa = bvy * c_da + bvx * s_da
                        if ca * direction < -0.08:
                            continue
                        jx = x + j_dist * ca
                        jy = y + j_dist * sa
                        ix, iy = int(jx + 0.5), int(jy + 0.5)
                        if not (22 <= ix < w_lim - 22 and 8 <= iy < h_lim - 8):
                            continue
                        idx0 = iy * w_lim + ix
                        if sm_flat[idx0] <= 0.14:
                            continue
                        ux0, uy0 = ux_flat[idx0], uy_flat[idx0]
                        if abs(ux0 * ca + uy0 * sa) < 0.78:
                            continue
                        # Reject landing on a continuous overpass through-wire that bypasses (x, y)
                        lx_d, ly_d = (
                            (ux0, uy0) if (ux0 * ca + uy0 * sa) >= 0.0 else (-ux0, -uy0)
                        )
                        back_ink = 0
                        min_back_d2 = 999.0
                        for br in (3.5, 6.0, 8.5):
                            bx_p = jx - br * lx_d
                            by_p = jy - br * ly_d
                            bix, biy = int(bx_p + 0.5), int(by_p + 0.5)
                            if (
                                0 <= bix < w_lim
                                and 0 <= biy < h_lim
                                and sm_flat[biy * w_lim + bix] > 0.16
                            ):
                                back_ink += 1
                                d2_tip = (bx_p - x) ** 2 + (by_p - y) ** 2
                                min_back_d2 = min(min_back_d2, d2_tip)
                        if back_ink >= 2 and min_back_d2 > 10.0:
                            continue

                        cont = 0
                        cont_al = 0.0
                        for r in (2.0, 4.0, 6.0):
                            tx = int(jx + r * ca + 0.5)
                            ty = int(jy + r * sa + 0.5)
                            if 0 <= tx < w_lim and 0 <= ty < h_lim:
                                idx_t = ty * w_lim + tx
                                if sm_flat[idx_t] > 0.14:
                                    al = abs(ux_flat[idx_t] * ca + uy_flat[idx_t] * sa)
                                    if al >= 0.74:
                                        cont += 1
                                        cont_al += al
                        if cont >= 2:
                            nvx = 0.50 * mvx + 0.50 * ca
                            nvy = 0.50 * mvy + 0.50 * sa
                            nn = math.hypot(nvx, nvy)
                            nvx, nvy = nvx / nn, nvy / nn
                            prog = 0.20 * direction * (jx - x)
                            g_sc = (
                                score
                                + prog
                                - 1.1
                                - j_dist * 0.17
                                - abs(da) * 7.5
                                + cont_al * 0.4
                            )
                            gap_cands.append(
                                (
                                    g_sc,
                                    jx,
                                    jy,
                                    nvx,
                                    nvy,
                                    b_tup,
                                    hist + [(jx, jy, nvx, nvy)],
                                )
                            )

                # Underpass cut + dipole swerve jump across a verified overpass bridge
                fwd_x, fwd_y = mvx, mvy
                nrm_x, nrm_y = -fwd_y, fwd_x
                if fwd_x * direction >= -0.05:
                    for j_dist in (13.0, 17.0, 21.0, 25.5, 30.5, 36.0, 42.0):
                        for lat_off in (-8.0, -5.5, -3.0, -1.0, 1.0, 3.0, 5.5, 8.0):
                            jx = x + j_dist * fwd_x + lat_off * nrm_x
                            jy = y + j_dist * fwd_y + lat_off * nrm_y
                            ix, iy = int(jx + 0.5), int(jy + 0.5)
                            if not (22 <= ix < w_lim - 22 and 8 <= iy < h_lim - 8):
                                continue
                            idx0 = iy * w_lim + ix
                            if sm_flat[idx0] <= 0.14:
                                continue

                            cdx, cdy = jx - x, jy - y
                            clen = math.hypot(cdx, cdy)
                            cux, cuy = cdx / clen, cdy / clen
                            has_overpass = False
                            for frac in (0.28, 0.44, 0.58, 0.72):
                                cx_m = int(x + frac * cdx + 0.5)
                                cy_m = int(y + frac * cdy + 0.5)
                                if 0 <= cx_m < w_lim and 0 <= cy_m < h_lim:
                                    idx_m = cy_m * w_lim + cx_m
                                    if wa_flat[idx_m] > 0.30:
                                        dot_m = abs(
                                            ux_flat[idx_m] * fwd_x
                                            + uy_flat[idx_m] * fwd_y
                                        )
                                        dot_c = abs(
                                            ux_flat[idx_m] * cux + uy_flat[idx_m] * cuy
                                        )
                                        if min(dot_m, dot_c) <= 0.96:
                                            has_overpass = True
                                            break
                            if not has_overpass:
                                continue

                            ux0, uy0 = ux_flat[idx0], uy_flat[idx0]
                            lx_dir, ly_dir = (
                                (ux0, uy0)
                                if (ux0 * fwd_x + uy0 * fwd_y) >= 0.0
                                else (-ux0, -uy0)
                            )
                            ix_in = int(jx + 3.0 * lx_dir + 0.5)
                            iy_in = int(jy + 3.0 * ly_dir + 0.5)
                            if not (0 <= ix_in < w_lim and 0 <= iy_in < h_lim):
                                continue
                            idx_in = iy_in * w_lim + ix_in
                            if sm_flat[idx_in] <= 0.14:
                                continue
                            ux_in, uy_in = ux_flat[idx_in], uy_flat[idx_in]
                            al_macro = abs(ux_in * fwd_x + uy_in * fwd_y)
                            al_tip = abs(ux_in * vx + uy_in * vy)
                            if max(al_macro, al_tip) < 0.78:
                                continue
                            if ux_in * fwd_x + uy_in * fwd_y < 0.0:
                                lx_dir, ly_dir = -ux_in, -uy_in
                            else:
                                lx_dir, ly_dir = ux_in, uy_in

                            has_cut_behind = False
                            for br in (3.0, 5.0, 7.0):
                                bix = int(jx - br * lx_dir + 0.5)
                                biy = int(jy - br * ly_dir + 0.5)
                                if (
                                    0 <= bix < w_lim
                                    and 0 <= biy < h_lim
                                    and sm_flat[biy * w_lim + bix] <= 0.13
                                ):
                                    has_cut_behind = True
                                    break
                            if not has_cut_behind:
                                continue

                            cont = 0
                            for r in (2.2, 4.5, 7.0):
                                tx = int(jx + r * lx_dir + 0.5)
                                ty = int(jy + r * ly_dir + 0.5)
                                if (
                                    0 <= tx < w_lim
                                    and 0 <= ty < h_lim
                                    and sm_flat[ty * w_lim + tx] > 0.14
                                ):
                                    cont += 1
                            if cont >= 2:
                                nvx = 0.62 * fwd_x + 0.38 * lx_dir
                                nvy = 0.62 * fwd_y + 0.38 * ly_dir
                                nn = math.hypot(nvx, nvy)
                                nvx, nvy = nvx / nn, nvy / nn
                                prog = 0.20 * direction * (jx - x)
                                u_sc = (
                                    score
                                    + prog
                                    - 2.4
                                    - j_dist * 0.16
                                    - abs(lat_off) * 0.28
                                )
                                gap_cands.append(
                                    (
                                        u_sc,
                                        jx,
                                        jy,
                                        nvx,
                                        nvy,
                                        b_tup,
                                        hist + [(jx, jy, nvx, nvy)],
                                    )
                                )

                if gap_cands:
                    gap_cands.sort(reverse=True, key=lambda it: it[0])
                    kept_g: list[
                        tuple[
                            float,
                            float,
                            float,
                            float,
                            float,
                            tuple[int, ...],
                            list[tuple[float, float, float, float]],
                        ]
                    ] = []
                    for cand in gap_cands:
                        if not any(
                            math.hypot(cand[1] - k[1], cand[2] - k[2]) < 4.2
                            for k in kept_g
                        ):
                            kept_g.append(cand)
                        if len(kept_g) >= 4:
                            break
                    new_beam.extend(kept_g)

            if not new_beam:
                break

            new_beam.sort(reverse=True, key=lambda it: it[0])
            pruned: list[
                tuple[
                    float,
                    float,
                    float,
                    float,
                    float,
                    tuple[int, ...],
                    list[tuple[float, float, float, float]],
                ]
            ] = []
            for cand in new_beam:
                _, cx, cy, cvx, cvy, cb, _ = cand
                dup = False
                for _, px, py, pvx, pvy, pb, _ in pruned:
                    if (
                        cb == pb
                        and math.hypot(cx - px, cy - py) < 4.2
                        and (cvx * pvx + cvy * pvy) > 0.94
                    ):
                        dup = True
                        break
                if not dup:
                    pruned.append(cand)
                if len(pruned) >= 26:
                    break
            beam = pruned

        for score, x, y, _vx, _vy, b_tup, hist in beam:
            completed.append(BeamTrajectory(score, x, y, b_tup, hist))
        return completed

    @staticmethod
    def _collect_badges_for_pts(
        pts: list[tuple[float, float]],
        b_tup: tuple[int, ...],
        badges: list[DetectedBadge],
        expected_badges: int,
    ) -> list[int]:
        if not pts:
            return []
        arr = np.asarray(pts, dtype=np.float32)
        collected = list(dict.fromkeys(b_tup))
        for idx, badge in enumerate(badges):
            if idx in collected:
                continue
            dist = float(np.min(np.hypot(arr[:, 0] - badge.x, arr[:, 1] - badge.y)))
            if dist <= 12.5:
                collected.append(idx)
        if len(collected) > expected_badges:
            collected.sort(
                key=lambda idx: float(
                    np.min(
                        np.hypot(
                            arr[:, 0] - badges[idx].x,
                            arr[:, 1] - badges[idx].y,
                        )
                    )
                )
            )
            collected = collected[:expected_badges]
        collected.sort(key=lambda idx: badges[idx].x)
        return collected

    def solve(self, image_data: bytes, prompt: str) -> str:
        img = Image.open(io.BytesIO(image_data))
        dark_alpha = self.extract_dark_alpha(img)
        left_ports, right_ports, badges, wire_alpha = self.locate_ports_and_badges(
            dark_alpha
        )
        sm_wire, ux_field, uy_field = self.compute_stroke_director(wire_alpha)

        queried, badges_per_wire = self.parse_challenge_prompt(prompt)
        queried_set = set(queried)

        right_labels = list(right_ports.keys())
        n_full = len(right_labels)
        full_left_labels = [
            lbl for lbl in LEFT_PORT_LABELS[:n_full] if lbl in left_ports
        ]
        for q_lbl in queried:
            if q_lbl in left_ports and q_lbl not in full_left_labels:
                full_left_labels.append(q_lbl)
        full_left_dict = {k: left_ports[k] for k in full_left_labels}

        fwd_trajs: dict[str, list[BeamTrajectory]] = {}
        bwd_trajs: dict[str, list[BeamTrajectory]] = {}

        for l_lbl in full_left_labels:
            fwd_trajs[l_lbl] = self.trace_beam_dir(
                left_ports[l_lbl],
                +1,
                wire_alpha,
                sm_wire,
                ux_field,
                uy_field,
                badges,
                right_ports,
                badges_per_wire,
            )
        for r_lbl in right_labels:
            bwd_trajs[r_lbl] = self.trace_beam_dir(
                right_ports[r_lbl],
                -1,
                wire_alpha,
                sm_wire,
                ux_field,
                uy_field,
                badges,
                full_left_dict,
                badges_per_wire,
            )

        def badge_bonus_for(l_lbl: str, n_found: int, n_in_beam: int) -> float:
            extra = (
                max(
                    0,
                    min(n_found, badges_per_wire) - min(n_in_beam, badges_per_wire),
                )
                * 9.0
            )
            if l_lbl in queried_set:
                return extra + (
                    6.0
                    if n_found == badges_per_wire
                    else -10.0 * (badges_per_wire - n_found)
                )
            return extra

        pair_fwd: dict[tuple[str, str], tuple[float, list[int]]] = {}
        pair_bwd: dict[tuple[str, str], tuple[float, list[int]]] = {}

        if right_ports:
            for l_lbl, trajs in fwd_trajs.items():
                for tr in trajs:
                    if tr.end_x < WIDTH - 48.0:
                        continue
                    best_r, best_d = min(
                        (
                            (rl, math.hypot(tr.end_x - rx, tr.end_y - ry))
                            for rl, (rx, ry) in right_ports.items()
                        ),
                        key=lambda it: it[1],
                    )
                    if best_d <= 19.0:
                        pts = [(p[0], p[1]) for p in tr.history]
                        b_list = self._collect_badges_for_pts(
                            pts, tr.badges, badges, badges_per_wire
                        )
                        tot = (
                            tr.score
                            + badge_bonus_for(l_lbl, len(b_list), len(tr.badges))
                            + 25.0
                            - best_d * 1.6
                        )
                        prev = pair_fwd.get((l_lbl, best_r))
                        if prev is None or tot > prev[0]:
                            pair_fwd[(l_lbl, best_r)] = (tot, b_list)

        if full_left_dict:
            for r_lbl, trajs in bwd_trajs.items():
                for tr in trajs:
                    if tr.end_x > 48.0:
                        continue
                    best_l, best_d = min(
                        (
                            (ll, math.hypot(tr.end_x - lx, tr.end_y - ly))
                            for ll, (lx, ly) in full_left_dict.items()
                        ),
                        key=lambda it: it[1],
                    )
                    if best_d <= 19.0:
                        pts = [(p[0], p[1]) for p in tr.history]
                        b_list = self._collect_badges_for_pts(
                            pts, tr.badges, badges, badges_per_wire
                        )
                        tot = (
                            tr.score
                            + badge_bonus_for(best_l, len(b_list), len(tr.badges))
                            + 25.0
                            - best_d * 1.6
                        )
                        prev = pair_bwd.get((best_l, r_lbl))
                        if prev is None or tot > prev[0]:
                            pair_bwd[(best_l, r_lbl)] = (tot, b_list)

        # Mid-canvas collinear trajectory splicing strictly for incomplete beams that stalled mid-canvas
        pair_stitch: dict[tuple[str, str], tuple[float, list[int]]] = {}
        top_fwd = {
            ll: sorted(
                [t for t in ts if 95.0 <= t.end_x < WIDTH - 52.0],
                reverse=True,
                key=lambda t: t.score,
            )[:6]
            for ll, ts in fwd_trajs.items()
        }
        top_bwd = {
            rl: sorted(
                [t for t in ts if 52.0 < t.end_x <= WIDTH - 95.0],
                reverse=True,
                key=lambda t: t.score,
            )[:6]
            for rl, ts in bwd_trajs.items()
        }

        for l_lbl, f_list in top_fwd.items():
            for r_lbl, b_list_tr in top_bwd.items():
                if (l_lbl, r_lbl) in pair_fwd or (l_lbl, r_lbl) in pair_bwd:
                    continue
                best_st: tuple[float, list[int]] | None = None
                for f_tr in f_list:
                    f_arr = np.asarray(f_tr.history, dtype=np.float32)
                    f_mid_idx = np.where(
                        (f_arr[:, 0] >= 80.0) & (f_arr[:, 0] <= 380.0)
                    )[0]
                    if len(f_mid_idx) == 0:
                        continue
                    f_sub = f_arr[f_mid_idx]
                    for b_tr in b_list_tr:
                        b_arr = np.asarray(b_tr.history, dtype=np.float32)
                        b_mid_idx = np.where(
                            (b_arr[:, 0] >= 80.0) & (b_arr[:, 0] <= 380.0)
                        )[0]
                        if len(b_mid_idx) == 0:
                            continue
                        b_sub = b_arr[b_mid_idx]
                        dx = f_sub[:, None, 0] - b_sub[None, :, 0]
                        dy = f_sub[:, None, 1] - b_sub[None, :, 1]
                        d2 = dx * dx + dy * dy
                        min_flat = int(np.argmin(d2))
                        ii, jj = divmod(min_flat, int(d2.shape[1]))
                        min_d2 = float(d2[ii, jj])
                        if min_d2 <= 18.0:
                            collinear = -float(
                                f_sub[ii, 2] * b_sub[jj, 2]
                                + f_sub[ii, 3] * b_sub[jj, 3]
                            )
                            if collinear >= 0.92:
                                kf = int(f_mid_idx[ii])
                                kb = int(b_mid_idx[jj])
                                stitched_pts = [
                                    (p[0], p[1]) for p in f_tr.history[: kf + 1]
                                ] + [
                                    (p[0], p[1])
                                    for p in reversed(b_tr.history[: kb + 1])
                                ]
                                frac_f = kf / max(len(f_tr.history) - 1, 1)
                                frac_b = kb / max(len(b_tr.history) - 1, 1)
                                b_comb = self._collect_badges_for_pts(
                                    stitched_pts, (), badges, badges_per_wire
                                )
                                est_in_beam = round(
                                    frac_f * len(f_tr.badges)
                                    + frac_b * len(b_tr.badges)
                                )
                                st_sc = (
                                    f_tr.score * frac_f
                                    + b_tr.score * frac_b
                                    + badge_bonus_for(l_lbl, len(b_comb), est_in_beam)
                                    + 12.0
                                    + collinear * 3.0
                                    - math.sqrt(min_d2) * 1.5
                                )
                                if best_st is None or st_sc > best_st[0]:
                                    best_st = (st_sc, b_comb)
                if best_st is not None:
                    pair_stitch[(l_lbl, r_lbl)] = best_st

        pair_best: dict[tuple[str, str], tuple[float, list[int]]] = {}
        for l_lbl in full_left_labels:
            for r_lbl in right_labels:
                key = (l_lbl, r_lbl)
                f_ev = pair_fwd.get(key)
                b_ev = pair_bwd.get(key)
                s_ev = pair_stitch.get(key)
                cands = [ev for ev in (f_ev, b_ev, s_ev) if ev is not None]
                if not cands:
                    continue
                best_sc, best_bl = max(cands, key=lambda it: it[0])
                if f_ev is not None and b_ev is not None:
                    shared_b = len(set(f_ev[1]) & set(b_ev[1]))
                    best_sc += 20.0 + 4.0 * shared_b
                    if (
                        len(f_ev[1]) == badges_per_wire
                        and len(b_ev[1]) < badges_per_wire
                    ):
                        best_bl = f_ev[1]
                    elif (
                        len(b_ev[1]) == badges_per_wire
                        and len(f_ev[1]) < badges_per_wire
                    ):
                        best_bl = b_ev[1]
                pair_best[key] = (best_sc, best_bl)

        # Global 1-to-1 full-span port permutation maximizing path evidence and badge disjointness
        nl = len(full_left_labels)
        nr = len(right_labels)
        assigned_dest: dict[str, str] = {}
        assigned_badges: dict[str, list[int]] = {}
        used_badges: set[int] = set()

        if nl > 0 and nl == nr and nl <= 6:
            best_perm_sc = -1e12
            best_perm: tuple[int, ...] = tuple(range(nr))
            base_mat = np.full((nl, nr), -150.0, dtype=np.float64)
            badge_sets: list[list[set[int]]] = [
                [set() for _ in range(nr)] for _ in range(nl)
            ]
            for i, ll in enumerate(full_left_labels):
                _lx, ly = left_ports[ll]
                for j, rl in enumerate(right_labels):
                    ev = pair_best.get((ll, rl))
                    if ev is not None:
                        base_mat[i, j] = ev[0]
                        badge_sets[i][j] = set(ev[1])
                    else:
                        _rx, ry = right_ports[rl]
                        base_mat[i, j] = -120.0 - 0.08 * abs(ry - ly)

            for perm in itertools.permutations(range(nr)):
                tot = 0.0
                seen_b: set[int] = set()
                for i in range(nl):
                    if full_left_labels[i] in queried_set:
                        j = perm[i]
                        tot += float(base_mat[i, j])
                        bs = badge_sets[i][j]
                        overlap = len(seen_b & bs)
                        distinct_new = len(bs - seen_b)
                        if distinct_new < badges_per_wire:
                            tot -= 18.0 * (badges_per_wire - distinct_new)
                        tot -= 32.0 * overlap
                        seen_b |= bs
                for i in range(nl):
                    if full_left_labels[i] not in queried_set:
                        j = perm[i]
                        tot += float(base_mat[i, j])
                        bs = badge_sets[i][j]
                        overlap = len(seen_b & bs)
                        tot -= 26.0 * overlap
                        seen_b |= bs
                if tot > best_perm_sc:
                    best_perm_sc = tot
                    best_perm = perm

            order = sorted(
                enumerate(best_perm),
                key=lambda ij: (
                    0 if full_left_labels[ij[0]] in queried_set else 1,
                    -float(base_mat[ij[0], ij[1]]),
                ),
            )
            for i, j in order:
                ll = full_left_labels[i]
                rl = right_labels[j]
                assigned_dest[ll] = rl
                bl = [
                    b
                    for b in pair_best.get((ll, rl), (0.0, []))[1]
                    if b not in used_badges
                ]
                used_badges.update(bl)
                assigned_badges[ll] = bl
        elif nl > 0 and nr > 0:
            cost_mat = np.full((nl, nr), 500.0, dtype=np.float32)
            for i, ll in enumerate(full_left_labels):
                for j, rl in enumerate(right_labels):
                    ev = pair_best.get((ll, rl))
                    if ev is not None:
                        cost_mat[i, j] = -ev[0]
            ri, ci = linear_sum_assignment(cost_mat)
            for r_i, c_j in zip(ri, ci):
                ll, rl = full_left_labels[int(r_i)], right_labels[int(c_j)]
                assigned_dest[ll] = rl
                bl = [
                    b
                    for b in pair_best.get((ll, rl), (0.0, []))[1]
                    if b not in used_badges
                ]
                used_badges.update(bl)
                assigned_badges[ll] = bl

        answer_parts: list[str] = []
        for q_wire in queried:
            dest_port = assigned_dest.get(
                q_wire, right_labels[0] if right_labels else BASE32_ALPHABET[0]
            )
            b_idxs = list(assigned_badges.get(q_wire, []))
            if len(b_idxs) < badges_per_wire and badges:
                lx, ly = left_ports.get(q_wire, (32.0, 135.0))
                rx, ry = right_ports.get(dest_port, (428.0, 135.0))
                band_span = 0.68 / max(badges_per_wire, 1)
                for band in range(badges_per_wire):
                    if len(b_idxs) >= badges_per_wire:
                        break
                    b_min_x = (0.16 + band * band_span) * WIDTH
                    b_max_x = (0.16 + (band + 1) * band_span) * WIDTH
                    if any(
                        b_min_x - 18.0 <= badges[idx].x <= b_max_x + 18.0
                        for idx in b_idxs
                    ):
                        continue
                    cands = [
                        idx
                        for idx in range(len(badges))
                        if idx not in used_badges
                        and (b_min_x - 28.0 <= badges[idx].x <= b_max_x + 28.0)
                    ]
                    if cands:
                        best_idx = min(
                            cands,
                            key=lambda idx: abs(
                                badges[idx].y
                                - (
                                    ly
                                    + (ry - ly)
                                    * ((badges[idx].x - lx) / max(rx - lx, 1.0))
                                )
                            ),
                        )
                        b_idxs.append(best_idx)
                        used_badges.add(best_idx)

            b_idxs.sort(key=lambda idx: badges[idx].x)
            digits = [badges[idx].char for idx in b_idxs[:badges_per_wire]]
            while len(digits) < badges_per_wire:
                digits.append("0")
            answer_parts.extend(digits)
            answer_parts.append(dest_port)

        return "".join(answer_parts)


def run_single_attempt() -> None:
    base_url = os.environ.get("CAPTCHA_URL", "http://127.0.0.1:3000")
    font_path = os.environ.get("FONT_PATH", "assets/minimal.ttf")

    session = requests.Session()
    hardness = os.environ.get("CAPTCHA_HARDNESS")
    url = f"{base_url}/api/captcha/challenge"
    if hardness:
        url += f"?hardness={hardness}"

    try:
        challenge_resp = session.get(url, timeout=10).json()
    except requests.exceptions.RequestException as err:
        print(f"Error connecting to server at {base_url}: {err}")
        sys.exit(1)

    prompt = str(challenge_resp["prompt"])
    token = str(challenge_resp["token"])
    raw_debug_answer = challenge_resp.get("debug_correct_answer")
    server_debug_answer = (
        str(raw_debug_answer) if raw_debug_answer is not None else None
    )

    image_b64 = str(challenge_resp["image_data_url"]).split(",")[1]
    image_bytes = base64.b64decode(image_b64)

    safe_truth = re.sub(r"[^A-Za-z0-9_-]", "", server_debug_answer or "unknown")
    output_filename = f"answer_{safe_truth}.webp"
    with open(output_filename, "wb") as out_file:
        _ = out_file.write(image_bytes)

    solver = BezierCaptchaSolver(font_path=font_path)
    predicted_answer = solver.solve(image_bytes, prompt)

    print("--- Single Attempt Execution ---")
    print(f"Prompt           : {prompt}")
    print(f"Saved Image      : {output_filename}")
    print(f"Predicted Answer : {predicted_answer} (Length: {len(predicted_answer)})")
    if server_debug_answer:
        print(f"Server Truth     : {server_debug_answer} (Ignored by solver)")

    verify_resp = session.post(
        f"{base_url}/api/captcha/verify",
        json={"token": token, "answer": predicted_answer},
        timeout=10,
    )
    resp_json = verify_resp.json()

    print(f"HTTP Status      : {verify_resp.status_code}")
    print(f"Server Response  : {resp_json}")

    if verify_resp.status_code == 200 and resp_json.get("valid") is True:
        print("RESULT: SUCCESS - Solver cracked the CAPTCHA in 1 attempt.")
        sys.exit(0)
    else:
        print("RESULT: FAILED - Incorrect answer or rejected by server.")
        sys.exit(2)


if __name__ == "__main__":
    run_single_attempt()
