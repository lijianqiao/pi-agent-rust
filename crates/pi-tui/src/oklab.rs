//! Oklab, OKLCH and OKHSL → sRGB conversion, plus 256-color quantization
//! (port of pi-tui `oklab.ts` / `colors.ts`).
//!
//! Oklab and OKHSL are Björn Ottosson's color spaces. This is a port of his reference
//! implementation (https://bottosson.github.io/posts/colorpicker/), Copyright (c) 2021
//! Björn Ottosson, used under the MIT license.

type V3 = [f64; 3];
type M3 = [V3; 3];

fn mul(m: &M3, v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

const LAB_TO_LMS: M3 = [
    [1.0, 0.3963377773761749, 0.2158037573099136],
    [1.0, -0.1055613458156586, -0.0638541728258133],
    [1.0, -0.0894841775298119, -1.2914855480194092],
];
const LMS_TO_LINEAR_SRGB: M3 = [
    [4.076741636075958, -3.307711539258063, 0.2309699031821043],
    [-1.2684379732850315, 2.609757349287688, -0.341319376002657],
    [-0.0041960761386756, -0.7034186179359362, 1.7076146940746117],
];
const LINEAR_SRGB_TO_LMS: M3 = [
    [0.4122214694707629, 0.5363325372617349, 0.0514459932675022],
    [0.2119034958178251, 0.6806995506452344, 0.1073969535369405],
    [0.0883024591900564, 0.2817188391361215, 0.6299787016738222],
];
const LMS_TO_LAB: M3 = [
    [0.210454268309314, 0.793617774702305, -0.0040720430116193],
    [1.9779985324311684, -2.42859224204858, 0.450593709617411],
    [0.0259040424655478, 0.7827717124575296, -0.8086757549230774],
];
const SATURATION_FIT: [([f64; 2], [f64; 5]); 3] = [
    (
        [-1.8817031, -0.80936501],
        [1.19086277, 1.76576728, 0.59662641, 0.75515197, 0.56771245],
    ),
    (
        [1.8144408, -1.19445267],
        [0.73956515, -0.45954404, 0.08285427, 0.12541073, -0.14503204],
    ),
    (
        [0.13110758, 1.81333971],
        [1.35733652, -0.00915799, -1.1513021, -0.50559606, 0.00692167],
    ),
];
const K1: f64 = 0.206;
const K2: f64 = 0.03;
const K3: f64 = (1.0 + K1) / (1.0 + K2);

fn okhsl_to_oklab_lightness(x: f64) -> f64 {
    (x * x + K1 * x) / (K3 * (x + K2))
}

fn linear_to_srgb(v: f64) -> f64 {
    if v > 0.0031308 {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    } else {
        12.92 * v
    }
}

fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Oklab [L, a, b] to linear sRGB (may leave the gamut).
pub fn oklab_to_linear_srgb(lab: V3) -> V3 {
    let lms = mul(&LAB_TO_LMS, lab);
    mul(
        &LMS_TO_LINEAR_SRGB,
        [lms[0].powi(3), lms[1].powi(3), lms[2].powi(3)],
    )
}

/// sRGB channels (0-255) to Oklab.
pub fn rgb_to_oklab(r: u8, g: u8, b: u8) -> V3 {
    let lin = [r, g, b].map(|c| srgb_to_linear(c as f64 / 255.0));
    let lms = mul(&LINEAR_SRGB_TO_LMS, lin);
    mul(&LMS_TO_LAB, lms.map(f64::cbrt))
}

/// Linear sRGB to 0-255 channels, clipping out-of-gamut values.
pub fn linear_srgb_to_rgb(lin: V3) -> (u8, u8, u8) {
    let c = |v: f64| (linear_to_srgb(v).clamp(0.0, 1.0) * 255.0).round() as u8;
    (c(lin[0]), c(lin[1]), c(lin[2]))
}

fn lms_slopes(a: f64, b: f64) -> V3 {
    [0, 1, 2].map(|i| LAB_TO_LMS[i][1] * a + LAB_TO_LMS[i][2] * b)
}

fn max_saturation(a: f64, b: f64) -> f64 {
    let channel = (0..3)
        .find(|&i| i == 2 || SATURATION_FIT[i].0[0] * a + SATURATION_FIT[i].0[1] * b > 1.0)
        .unwrap_or(2);
    let [k0, k1, k2, k3, k4] = SATURATION_FIT[channel].1;
    let w = LMS_TO_LINEAR_SRGB[channel];
    let s = k0 + k1 * a + k2 * b + k3 * a * a + k4 * a * b;
    let k = lms_slopes(a, b);
    let base = k.map(|ki| 1.0 + s * ki);
    let dot = |v: V3| w[0] * v[0] + w[1] * v[1] + w[2] * v[2];
    let f = dot(base.map(|x| x.powi(3)));
    let f1 = dot([0, 1, 2].map(|i| 3.0 * k[i] * base[i].powi(2)));
    let f2 = dot([0, 1, 2].map(|i| 6.0 * k[i].powi(2) * base[i]));
    s - (f * f1) / (f1 * f1 - 0.5 * f * f2)
}

fn cusp(a: f64, b: f64) -> (f64, f64) {
    let s = max_saturation(a, b);
    let rgb = oklab_to_linear_srgb([1.0, s * a, s * b]);
    let l = (1.0 / rgb[0].max(rgb[1]).max(rgb[2])).cbrt();
    (l, l * s)
}

fn max_chroma(a: f64, b: f64, l: f64, (cl, cc): (f64, f64)) -> f64 {
    if l <= cl {
        return cc * l / cl;
    }
    let t = cc * (l - 1.0) / (cl - 1.0);
    let k = lms_slopes(a, b);
    let lms = k.map(|ki| l + t * ki);
    let cubes = lms.map(|v| v.powi(3));
    let first = [0, 1, 2].map(|i| 3.0 * k[i] * lms[i].powi(2));
    let second = [0, 1, 2].map(|i| 6.0 * k[i].powi(2) * lms[i]);
    let dot = |row: V3, v: V3| row[0] * v[0] + row[1] * v[1] + row[2] * v[2];
    let step = |row: V3| {
        let f = dot(row, cubes) - 1.0;
        let f1 = dot(row, first);
        let f2 = dot(row, second);
        let u = f1 / (f1 * f1 - 0.5 * f * f2);
        if u >= 0.0 {
            -f * u
        } else {
            f64::MAX
        }
    };
    t + LMS_TO_LINEAR_SRGB
        .map(step)
        .into_iter()
        .fold(f64::MAX, f64::min)
}

fn chroma_stops(l: f64, a: f64, b: f64) -> (f64, f64, f64) {
    let peak = cusp(a, b);
    let c_max = max_chroma(a, b, l, peak);
    let k = c_max / (l * (peak.1 / peak.0)).min((1.0 - l) * (peak.1 / (1.0 - peak.0)));
    let mid_s = 0.11516993
        + 1.0
            / (7.4477897
                + 4.1590124 * b
                + a * (-2.19557347
                    + 1.75198401 * b
                    + a * (-2.13704948 - 10.02301043 * b
                        + a * (-4.24894561 + 5.38770819 * b + 4.69891013 * a))));
    let mid_t = 0.11239642
        + 1.0
            / (1.6132032 - 0.68124379 * b
                + a * (0.40370612
                    + 0.90148123 * b
                    + a * (-0.27087943
                        + 0.6122399 * b
                        + a * (0.00299215 - 0.45399568 * b - 0.14661872 * a))));
    let c_mid = 0.9
        * k
        * (1.0 / (1.0 / (l * mid_s).powi(4) + 1.0 / ((1.0 - l) * mid_t).powi(4)))
            .sqrt()
            .sqrt();
    let c0 = (1.0 / (1.0 / (l * 0.4).powi(2) + 1.0 / ((1.0 - l) * 0.8).powi(2))).sqrt();
    (c0, c_mid, c_max)
}

/// OKHSL (hue in degrees, saturation and lightness 0-1) to sRGB.
pub fn okhsl_to_rgb(hue: f64, saturation: f64, lightness: f64) -> (u8, u8, u8) {
    let l = okhsl_to_oklab_lightness(lightness);
    let mut lab = [l, 0.0, 0.0];
    if l > 0.0 && l < 1.0 && saturation > 0.0 {
        let angle = 2.0 * std::f64::consts::PI * (((hue % 360.0) + 360.0) % 360.0) / 360.0;
        let (a, b) = (angle.cos(), angle.sin());
        let (c0, c_mid, c_max) = chroma_stops(l, a, b);
        let chroma = if saturation < 0.8 {
            let t = 1.25 * saturation;
            let k1 = 0.8 * c0;
            t * k1 / (1.0 - (1.0 - k1 / c_mid) * t)
        } else {
            let t = 5.0 * (saturation - 0.8);
            let k1 = 0.2 * c_mid.powi(2) * 1.25f64.powi(2) / c0;
            c_mid + t * k1 / (1.0 - (1.0 - k1 / (c_max - c_mid)) * t)
        };
        lab = [l, chroma * a, chroma * b];
    }
    linear_srgb_to_rgb(oklab_to_linear_srgb(lab))
}

/// OKLCH to sRGB, reducing chroma until the color fits the gamut.
pub fn oklch_to_rgb(l: f64, c: f64, h: f64) -> (u8, u8, u8) {
    let r = h.to_radians();
    let (cos, sin) = (r.cos(), r.sin());
    let at = |chroma: f64| oklab_to_linear_srgb([l, chroma * cos, chroma * sin]);
    let in_gamut = |v: V3| v.iter().all(|&x| (-1e-7..=1.0 + 1e-7).contains(&x));
    let direct = at(c);
    if in_gamut(direct) {
        return linear_srgb_to_rgb(direct);
    }
    let (mut lo, mut hi, mut best) = (0.0, c, at(0.0));
    for _ in 0..20 {
        let mid = (lo + hi) / 2.0;
        let cand = at(mid);
        if in_gamut(cand) {
            lo = mid;
            best = cand;
        } else {
            hi = mid;
        }
    }
    linear_srgb_to_rgb(best)
}

const CUBE: [u8; 6] = [0, 95, 135, 175, 215, 255];

fn closest(values: &[i32], target: i32) -> usize {
    let mut best = 0;
    let mut dist = i32::MAX;
    for (i, &v) in values.iter().enumerate() {
        let d = (target - v).abs();
        if d < dist {
            best = i;
            dist = d;
        }
    }
    best
}

/// Nearest xterm 256-color index for an RGB color.
pub fn rgb_to_ansi256(r: u8, g: u8, b: u8) -> u8 {
    let cube: Vec<i32> = CUBE.iter().map(|&v| v as i32).collect();
    let (ri, gi, bi) = (
        closest(&cube, r as i32),
        closest(&cube, g as i32),
        closest(&cube, b as i32),
    );
    let cube_color = (CUBE[ri], CUBE[gi], CUBE[bi]);
    let cube_index = 16 + 36 * ri + 6 * gi + bi;
    let grays: Vec<i32> = (0..24).map(|i| 8 + i * 10).collect();
    let gray = (0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64).round() as i32;
    let go = closest(&grays, gray);
    let gv = grays[go] as u8;
    let dist = |a: (u8, u8, u8), b: (u8, u8, u8)| {
        let (dr, dg, db) = (
            a.0 as f64 - b.0 as f64,
            a.1 as f64 - b.1 as f64,
            a.2 as f64 - b.2 as f64,
        );
        dr * dr * 0.299 + dg * dg * 0.587 + db * db * 0.114
    };
    let spread = r.max(g).max(b) - r.min(g).min(b);
    if spread < 10 && dist((r, g, b), (gv, gv, gv)) < dist((r, g, b), cube_color) {
        return 232 + go as u8;
    }
    cube_index as u8
}

/// Whether the terminal advertises 24-bit color (`COLORTERM=truecolor|24bit`).
pub fn truecolor_supported() -> bool {
    matches!(
        std::env::var("COLORTERM").as_deref(),
        Ok("truecolor") | Ok("24bit")
    )
}

/// Parse a number with an optional `%` (divided by 100) or `deg` suffix.
fn num(s: &str) -> Option<(f64, bool)> {
    let s = s.trim().trim_end_matches("deg");
    match s.strip_suffix('%') {
        Some(n) => n.parse().ok().map(|v| (v, true)),
        None => s.parse().ok().map(|v| (v, false)),
    }
}

/// Parse `okhsl(h s l)` or `oklch(l c h)` into RGB.
pub fn parse_ok_color(v: &str) -> Option<(u8, u8, u8)> {
    let lower = v.trim().to_ascii_lowercase();
    let (kind, inner) = lower.split_once('(')?;
    let inner = inner.strip_suffix(')')?;
    let parts: Vec<&str> = inner.split_whitespace().collect();
    if parts.len() != 3 {
        return None;
    }
    match kind.trim() {
        "okhsl" => {
            let (h, _) = num(parts[0])?;
            let (s, sp) = num(parts[1])?;
            let (l, lp) = num(parts[2])?;
            let s = if sp { s / 100.0 } else { s };
            let l = if lp { l / 100.0 } else { l };
            if !(0.0..=1.0).contains(&s) || !(0.0..=1.0).contains(&l) {
                return None;
            }
            Some(okhsl_to_rgb(h, s, l))
        }
        "oklch" => {
            let (l, lp) = num(parts[0])?;
            let (c, _) = num(parts[1])?;
            let (h, _) = num(parts[2])?;
            let l = if lp { l / 100.0 } else { l };
            Some(oklch_to_rgb(l, c, h))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_known_colors() {
        // Pure gray lightness endpoints.
        assert_eq!(okhsl_to_rgb(0.0, 0.0, 0.0), (0, 0, 0));
        assert_eq!(okhsl_to_rgb(0.0, 0.0, 1.0), (255, 255, 255));
        // Round trip of sRGB red through Oklab/OKLCH.
        let lab = rgb_to_oklab(255, 0, 0);
        let c = lab[1].hypot(lab[2]);
        let h = lab[2].atan2(lab[1]).to_degrees();
        assert_eq!(oklch_to_rgb(lab[0], c, h), (255, 0, 0));
        // A saturated okhsl color is colorful and in range.
        let (r, g, b) = parse_ok_color("okhsl(20 72% 67%)").unwrap();
        assert!(r > g && r > b, "{r} {g} {b}");
        assert_eq!(rgb_to_ansi256(255, 0, 0), 196);
        assert_eq!(rgb_to_ansi256(128, 128, 128), 244);
    }
}
