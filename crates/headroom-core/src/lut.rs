//! Adobe `.cube` 1D / 3D LUT parser and tetrahedral interpolation.

use std::path::Path;

use anyhow::{Context, bail};

/// Parsed 3D LUT (1D `.cube` LUTs are automatically promoted into an equivalent 3D grid for unified GPU sampling).
#[derive(Debug, Clone)]
pub struct CubeLut {
    pub title: Option<String>,
    /// Grid dimension `N` (`data.len() == N * N * N`).
    pub size: u32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// Packed `[R, G, B, 1.0]` entries in `.cube` order: Red varies fastest, then Green, then Blue
    /// (`idx = r + g * N + b * N * N`), ready for direct upload to a WGSL `array<vec4<f32>>` storage buffer.
    pub table_rgba: Vec<[f32; 4]>,
}

impl CubeLut {
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read .cube LUT at {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("Invalid .cube LUT in {}", path.display()))
    }

    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let mut title: Option<String> = None;
        let mut lut_3d_size: Option<u32> = None;
        let mut lut_1d_size: Option<u32> = None;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut rows: Vec<[f32; 3]> = Vec::new();

        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }

            let mut parts = line.split_whitespace();
            let first = parts.next().unwrap();

            match first {
                "TITLE" => {
                    let rest = line["TITLE".len()..].trim().trim_matches('"');
                    title = Some(rest.to_owned());
                }
                "LUT_3D_SIZE" => {
                    let n: u32 = parts
                        .next()
                        .context("Missing value for LUT_3D_SIZE")?
                        .parse()
                        .context("Invalid integer in LUT_3D_SIZE")?;
                    if !(2..=256).contains(&n) {
                        bail!("Unsupported LUT_3D_SIZE {n} on line {}", line_no + 1);
                    }
                    lut_3d_size = Some(n);
                    rows.reserve((n as usize).pow(3));
                }
                "LUT_1D_SIZE" => {
                    let n: u32 = parts
                        .next()
                        .context("Missing value for LUT_1D_SIZE")?
                        .parse()
                        .context("Invalid integer in LUT_1D_SIZE")?;
                    if !(2..=65536).contains(&n) {
                        bail!("Unsupported LUT_1D_SIZE {n} on line {}", line_no + 1);
                    }
                    lut_1d_size = Some(n);
                }
                "DOMAIN_MIN" => {
                    domain_min = parse_triplet(&mut parts, line_no)?;
                }
                "DOMAIN_MAX" => {
                    domain_max = parse_triplet(&mut parts, line_no)?;
                }
                "LUT_1D_INPUT_RANGE" | "LUT_3D_INPUT_RANGE" => {
                    let lo: f32 = parts
                        .next()
                        .context("Missing min in INPUT_RANGE")?
                        .parse()?;
                    let hi: f32 = parts
                        .next()
                        .context("Missing max in INPUT_RANGE")?
                        .parse()?;
                    domain_min = [lo, lo, lo];
                    domain_max = [hi, hi, hi];
                }
                _ => {
                    let r: f32 = first.parse().with_context(|| {
                        format!("Unexpected token '{first}' on line {}", line_no + 1)
                    })?;
                    let g: f32 = parts
                        .next()
                        .with_context(|| format!("Missing G value on line {}", line_no + 1))?
                        .parse()?;
                    let b: f32 = parts
                        .next()
                        .with_context(|| format!("Missing B value on line {}", line_no + 1))?
                        .parse()?;
                    rows.push([r, g, b]);
                }
            }
        }

        for ch in 0..3 {
            if (domain_max[ch] - domain_min[ch]).abs() < 1e-7 {
                bail!("Degenerate LUT domain on channel {ch}");
            }
        }

        if let Some(n) = lut_3d_size {
            let expected = (n as usize).pow(3);
            if rows.len() != expected {
                bail!(
                    "LUT_3D_SIZE {n} expects {expected} RGB rows, found {}",
                    rows.len()
                );
            }
            let table_rgba = rows.into_iter().map(|[r, g, b]| [r, g, b, 1.0]).collect();
            return Ok(Self {
                title,
                size: n,
                domain_min,
                domain_max,
                table_rgba,
            });
        }

        if let Some(n1d) = lut_1d_size {
            if rows.len() != n1d as usize {
                bail!(
                    "LUT_1D_SIZE {n1d} expects {n1d} RGB rows, found {}",
                    rows.len()
                );
            }
            // Promote 1D shaper LUT into a 65^3 separable 3D grid so GPU uses a single tetrahedral path
            let grid = 65_u32;
            let mut table_rgba = Vec::with_capacity((grid as usize).pow(3));
            let eval_1d = |t: f32, ch: usize| -> f32 {
                let pos = t.clamp(0.0, 1.0) * (n1d - 1) as f32;
                let i0 = (pos.floor() as usize).min(n1d as usize - 1);
                let i1 = (i0 + 1).min(n1d as usize - 1);
                let frac = pos - i0 as f32;
                rows[i0][ch] * (1.0 - frac) + rows[i1][ch] * frac
            };
            for bi in 0..grid {
                let tb = bi as f32 / (grid - 1) as f32;
                let b_val = eval_1d(tb, 2);
                for gi in 0..grid {
                    let tg = gi as f32 / (grid - 1) as f32;
                    let g_val = eval_1d(tg, 1);
                    for ri in 0..grid {
                        let tr = ri as f32 / (grid - 1) as f32;
                        let r_val = eval_1d(tr, 0);
                        table_rgba.push([r_val, g_val, b_val, 1.0]);
                    }
                }
            }
            return Ok(Self {
                title,
                size: grid,
                domain_min,
                domain_max,
                table_rgba,
            });
        }

        bail!("Missing LUT_3D_SIZE or LUT_1D_SIZE header in .cube file")
    }

    /// Reference 4-point tetrahedral interpolation matching `grade.wgsl`.
    pub fn sample_tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.size;
        let max_idx = (n - 1) as f32;

        let map_c = |v: f32, ch: usize| -> f32 {
            let norm = (v - self.domain_min[ch]) / (self.domain_max[ch] - self.domain_min[ch]);
            norm.clamp(0.0, 1.0) * max_idx
        };

        let r_pos = map_c(rgb[0], 0);
        let g_pos = map_c(rgb[1], 1);
        let b_pos = map_c(rgb[2], 2);

        let r0 = (r_pos.floor() as u32).min(n - 1);
        let g0 = (g_pos.floor() as u32).min(n - 1);
        let b0 = (b_pos.floor() as u32).min(n - 1);

        let r1 = (r0 + 1).min(n - 1);
        let g1 = (g0 + 1).min(n - 1);
        let b1 = (b0 + 1).min(n - 1);

        let dr = r_pos - r0 as f32;
        let dg = g_pos - g0 as f32;
        let db = b_pos - b0 as f32;

        let fetch = |ri: u32, gi: u32, bi: u32| -> [f32; 3] {
            let idx = (ri + gi * n + bi * n * n) as usize;
            let p = self.table_rgba[idx];
            [p[0], p[1], p[2]]
        };

        let c000 = fetch(r0, g0, b0);
        let c111 = fetch(r1, g1, b1);

        let mut out = [0.0_f32; 3];
        if dr >= dg {
            if dg >= db {
                // dr >= dg >= db
                let c100 = fetch(r1, g0, b0);
                let c110 = fetch(r1, g1, b0);
                for i in 0..3 {
                    out[i] = (1.0 - dr) * c000[i]
                        + (dr - dg) * c100[i]
                        + (dg - db) * c110[i]
                        + db * c111[i];
                }
            } else if dr >= db {
                // dr >= db > dg
                let c100 = fetch(r1, g0, b0);
                let c101 = fetch(r1, g0, b1);
                for i in 0..3 {
                    out[i] = (1.0 - dr) * c000[i]
                        + (dr - db) * c100[i]
                        + (db - dg) * c101[i]
                        + dg * c111[i];
                }
            } else {
                // db > dr >= dg
                let c001 = fetch(r0, g0, b1);
                let c101 = fetch(r1, g0, b1);
                for i in 0..3 {
                    out[i] = (1.0 - db) * c000[i]
                        + (db - dr) * c001[i]
                        + (dr - dg) * c101[i]
                        + dg * c111[i];
                }
            }
        } else if db > dg {
            // db > dg > dr
            let c001 = fetch(r0, g0, b1);
            let c011 = fetch(r0, g1, b1);
            for i in 0..3 {
                out[i] = (1.0 - db) * c000[i]
                    + (db - dg) * c001[i]
                    + (dg - dr) * c011[i]
                    + dr * c111[i];
            }
        } else if db > dr {
            // dg >= db > dr
            let c010 = fetch(r0, g1, b0);
            let c011 = fetch(r0, g1, b1);
            for i in 0..3 {
                out[i] = (1.0 - dg) * c000[i]
                    + (dg - db) * c010[i]
                    + (db - dr) * c011[i]
                    + dr * c111[i];
            }
        } else {
            // dg > dr >= db
            let c010 = fetch(r0, g1, b0);
            let c110 = fetch(r1, g1, b0);
            for i in 0..3 {
                out[i] = (1.0 - dg) * c000[i]
                    + (dg - dr) * c010[i]
                    + (dr - db) * c110[i]
                    + db * c111[i];
            }
        }
        out
    }

    /// Generates an identity 3D LUT of size `n` (useful for tests and synthetic LUT creation).
    pub fn identity(n: u32) -> Self {
        let mut table_rgba = Vec::with_capacity((n as usize).pow(3));
        for bi in 0..n {
            let b = bi as f32 / (n - 1) as f32;
            for gi in 0..n {
                let g = gi as f32 / (n - 1) as f32;
                for ri in 0..n {
                    let r = ri as f32 / (n - 1) as f32;
                    table_rgba.push([r, g, b, 1.0]);
                }
            }
        }
        Self {
            title: Some("Identity".to_owned()),
            size: n,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            table_rgba,
        }
    }
}

fn parse_triplet<'a>(
    parts: &mut impl Iterator<Item = &'a str>,
    line_no: usize,
) -> anyhow::Result<[f32; 3]> {
    let r: f32 = parts
        .next()
        .with_context(|| format!("Missing R on line {}", line_no + 1))?
        .parse()?;
    let g: f32 = parts
        .next()
        .with_context(|| format!("Missing G on line {}", line_no + 1))?
        .parse()?;
    let b: f32 = parts
        .next()
        .with_context(|| format!("Missing B on line {}", line_no + 1))?
        .parse()?;
    Ok([r, g, b])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_tetrahedral_sample_cube() {
        let mut cube = String::from(
            "# Sample C-Log3 to PQ test LUT\nTITLE \"Canon Test LUT\"\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\nLUT_3D_SIZE 17\n",
        );
        for bi in 0..17 {
            let b = bi as f32 / 16.0;
            for gi in 0..17 {
                let g = gi as f32 / 16.0;
                for ri in 0..17 {
                    let r = ri as f32 / 16.0;
                    // Linear function f(r,g,b) = [0.5*r + 0.25*g, 0.8*g, 0.9*b] -> tetrahedral must be exact!
                    cube.push_str(&format!("{:.6} {:.6} {:.6}\n", 0.5 * r + 0.25 * g, 0.8 * g, 0.9 * b));
                }
            }
        }

        let lut = CubeLut::parse(&cube).expect("parse cube");
        assert_eq!(lut.title.as_deref(), Some("Canon Test LUT"));
        assert_eq!(lut.size, 17);

        for &[r, g, b] in &[
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.37, 0.19, 0.83],
            [0.72, 0.61, 0.12],
            [0.15, 0.88, 0.44],
        ] {
            let out = lut.sample_tetrahedral([r, g, b]);
            assert!((out[0] - (0.5 * r + 0.25 * g)).abs() < 1e-5);
            assert!((out[1] - 0.8 * g).abs() < 1e-5);
            assert!((out[2] - 0.9 * b).abs() < 1e-5);
        }
    }
}
