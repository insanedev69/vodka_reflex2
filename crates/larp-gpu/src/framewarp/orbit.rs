//! Third-person orbit fit for Frame Warp.
//!
//! An orbit camera sits at a fixed offset from a pivot near the player,
//! given in the camera's own axes (right, up, back):
//!
//! ```text
//! C = P + o.r * right + o.u * up + o.b * back
//! ```
//!
//! Between two real frames the camera position therefore moves by
//!
//! ```text
//! dC = [d_right d_up d_back] * o + v * dt
//! ```
//!
//! with `v` the pivot's own velocity (the player walking). A six-state
//! Kalman filter fits `o` and `v` together, so walking while turning, an
//! over-the-shoulder side offset and a camera above the pivot are all part
//! of the model instead of reasons to distrust it. A first-person camera
//! fits `o` near zero, which is the plain rotation warp.
//!
//! Frame Warp then moves the predicted camera with the predicted rotation:
//! `C' = C + o.r * (right' - right) + o.u * (up' - up) + o.b * (back' - back)`,
//! which keeps the pivot (the player) where it is on screen and swings the
//! background behind it.

/// Rows are camera axes (right, up, back, position), as in [`super::View`].
pub(super) type M4 = [[f64; 4]; 4];

/// Measurement noise of one frame's camera position, metres (camera
/// smoothing and float noise).
const MEASURE_SIGMA: f64 = 0.004;
/// Per-frame random walk of the offset at 60 fps, metres: zoom, collision.
/// While the fit keeps failing, it is let go faster (`REFIT_DRIFT`).
const OFFSET_DRIFT: f64 = 0.004;
/// Per-frame random walk of the pivot's velocity at 60 fps, metres per
/// second: starting, stopping and turning the character.
const VELOCITY_DRIFT: f64 = 0.12;
/// Starting uncertainty of the offset (metres) and velocity (m/s).
const OFFSET_PRIOR: f64 = 3.0;
const REFIT_DRIFT: f64 = 0.05;
const VELOCITY_PRIOR: f64 = 3.0;
/// Below this, the camera's axes barely turned: the frame says little
/// about the offset and is left out of the fit's error.
const MIN_TURN: f64 = 0.002;
/// Rotation-driven motion below this is too small to judge the fit by.
const MIN_ORBIT_MOTION: f64 = 0.004;
/// Offset uncertainty (metres) at which an axis is fully and not at all
/// used. Loose: a steady turn leaves the offset ambiguous with a circling
/// pivot, and the fit error already catches a wrong model.
const SIGMA_FULL: f64 = 0.4;
const SIGMA_NONE: f64 = 1.2;
/// Unexplained share of rotation-driven motion at which the fit is fully
/// and not at all used.
const ERROR_FULL: f64 = 0.2;
const ERROR_NONE: f64 = 0.5;

/// What the fit currently believes, for logs and the overlay.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct OrbitStats {
    /// Fitted offset from the pivot, camera axes (right, up, back), metres.
    pub(super) raw: [f64; 3],
    /// The offset Frame Warp uses: `raw` scaled by confidence, per axis.
    pub(super) effective: [f64; 3],
    /// 0 (rotation-only warp) to 1 (full orbit warp).
    pub(super) confidence: f64,
    /// Smoothed share of rotation-driven motion the fit fails to explain.
    pub(super) fit_error: f64,
    /// Uncertainty of each offset axis, metres.
    pub(super) sigma: [f64; 3],
}

#[derive(Clone)]
pub(super) struct OrbitFit {
    /// `[o.r, o.u, o.b, v.x, v.y, v.z]`.
    x: [f64; 6],
    p: [[f64; 6]; 6],
    fit_error: f64,
}

impl Default for OrbitFit {
    fn default() -> Self {
        let mut p = [[0.0; 6]; 6];
        for k in 0..3 {
            p[k][k] = OFFSET_PRIOR * OFFSET_PRIOR;
            p[k + 3][k + 3] = VELOCITY_PRIOR * VELOCITY_PRIOR;
        }
        Self {
            x: [0.0; 6],
            p,
            fit_error: 1.0,
        }
    }
}

fn row3(m: &M4, r: usize) -> [f64; 3] {
    [m[r][0], m[r][1], m[r][2]]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn len2(a: [f64; 3]) -> f64 {
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

fn ramp(value: f64, full: f64, none: f64) -> f64 {
    ((none - value) / (none - full)).clamp(0.0, 1.0)
}

/// Inverse of a symmetric 3x3 matrix, if it is not singular.
fn inverse3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c = [
        [
            m[1][1] * m[2][2] - m[1][2] * m[2][1],
            m[0][2] * m[2][1] - m[0][1] * m[2][2],
            m[0][1] * m[1][2] - m[0][2] * m[1][1],
        ],
        [
            m[1][2] * m[2][0] - m[1][0] * m[2][2],
            m[0][0] * m[2][2] - m[0][2] * m[2][0],
            m[0][2] * m[1][0] - m[0][0] * m[1][2],
        ],
        [
            m[1][0] * m[2][1] - m[1][1] * m[2][0],
            m[0][1] * m[2][0] - m[0][0] * m[2][1],
            m[0][0] * m[1][1] - m[0][1] * m[1][0],
        ],
    ];
    let det = m[0][0] * c[0][0] + m[0][1] * c[1][0] + m[0][2] * c[2][0];
    if !det.is_finite() || det.abs() < 1e-30 {
        return None;
    }
    Some(c.map(|r| r.map(|v| v / det)))
}

impl OrbitFit {
    /// Takes one pair of consecutive real cameras, `dt` seconds apart.
    pub(super) fn observe(&mut self, prev: &M4, cur: &M4, dt: f64) {
        if !(dt.is_finite() && dt > 0.0) {
            return;
        }
        let moved = sub3(row3(cur, 3), row3(prev, 3));
        let d_axes = [0, 1, 2].map(|r| sub3(row3(cur, r), row3(prev, r)));
        let turn2 = (len2(d_axes[0]) + len2(d_axes[1]) + len2(d_axes[2])) * 0.5;

        // Predict: the offset and velocity drift a little every frame.
        let frames = (dt * 60.0).clamp(0.25, 4.0);
        for k in 0..3 {
            self.p[k][k] += OFFSET_DRIFT * OFFSET_DRIFT * frames;
            self.p[k + 3][k + 3] += VELOCITY_DRIFT * VELOCITY_DRIFT * frames;
        }

        // h[i] is the measurement row for world axis i.
        let h: [[f64; 6]; 3] = std::array::from_fn(|i| {
            let mut row = [0.0; 6];
            for k in 0..3 {
                row[k] = d_axes[k][i];
            }
            row[3 + i] = dt;
            row
        });
        let predicted: [f64; 3] =
            std::array::from_fn(|i| (0..6).map(|k| h[i][k] * self.x[k]).sum());
        let e = sub3(moved, predicted);

        // How much of the motion the rotation should explain is left over.
        if turn2 > MIN_TURN * MIN_TURN {
            let walk = [3, 4, 5].map(|k| self.x[k] * dt);
            let orbit_motion = sub3(moved, walk);
            if len2(orbit_motion) > MIN_ORBIT_MOTION * MIN_ORBIT_MOTION {
                let ratio = (len2(e) / len2(orbit_motion)).min(2.0);
                self.fit_error += (ratio - self.fit_error) * 0.25;
                // The camera moved to a new offset (a wall, aiming): let
                // the old one go instead of averaging the two.
                if ratio > ERROR_FULL {
                    for k in 0..3 {
                        self.p[k][k] += REFIT_DRIFT * REFIT_DRIFT * ratio;
                    }
                }
            }
        }

        // Update.
        let pht: [[f64; 3]; 6] = std::array::from_fn(|r| {
            std::array::from_fn(|i| (0..6).map(|k| self.p[r][k] * h[i][k]).sum())
        });
        let mut s: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..6).map(|k| h[i][k] * pht[k][j]).sum())
        });
        for (i, row) in s.iter_mut().enumerate() {
            row[i] += MEASURE_SIGMA * MEASURE_SIGMA;
        }
        let Some(mut s_inv) = inverse3(s) else { return };
        // Robust gate: an unlikely step gets a weak update instead of
        // throwing the fit off. A jump far beyond anything the model allows
        // (a wall pulling the camera in, a cut) re-opens the fit instead.
        let d2: f64 = (0..3)
            .map(|i| (0..3).map(|j| e[i] * s_inv[i][j] * e[j]).sum::<f64>())
            .sum();
        const GATE: f64 = 25.0;
        const BREAK: f64 = 400.0;
        if d2 > BREAK {
            for k in 0..3 {
                self.p[k][k] = self.p[k][k].max(1.0);
                self.p[k + 3][k + 3] = self.p[k + 3][k + 3].max(1.0);
            }
            self.fit_error = self.fit_error.max(ERROR_NONE);
            return;
        }
        if d2 > GATE {
            let shrink = GATE / d2;
            s_inv = s_inv.map(|r| r.map(|v| v * shrink));
        }
        let gain: [[f64; 3]; 6] = std::array::from_fn(|r| {
            std::array::from_fn(|j| (0..3).map(|i| pht[r][i] * s_inv[i][j]).sum())
        });
        for r in 0..6 {
            self.x[r] += (0..3).map(|j| gain[r][j] * e[j]).sum::<f64>();
        }
        let mut p = self.p;
        for r in 0..6 {
            for c in 0..6 {
                p[r][c] -= (0..3).map(|j| gain[r][j] * pht[c][j]).sum::<f64>();
            }
        }
        for r in 0..6 {
            for c in r..6 {
                let v = 0.5 * (p[r][c] + p[c][r]);
                p[r][c] = v;
                p[c][r] = v;
            }
            p[r][r] = p[r][r].max(1e-12);
        }
        if p.iter().flatten().all(|v| v.is_finite()) && self.x.iter().all(|v| v.is_finite()) {
            self.p = p;
        } else {
            *self = Self::default();
        }
    }

    pub(super) fn stats(&self) -> OrbitStats {
        let raw = [self.x[0], self.x[1], self.x[2]];
        // A camera in front of its pivot or metres to its side is not the
        // follow camera this models.
        let plausible = (0.3..=8.0).contains(&raw[2]) && raw[0].abs() <= 2.5 && raw[1].abs() <= 2.5;
        let sigma = |k: usize| self.p[k][k].max(0.0).sqrt();
        let confidence = if plausible {
            ramp(sigma(2), SIGMA_FULL, SIGMA_NONE) * ramp(self.fit_error, ERROR_FULL, ERROR_NONE)
        } else {
            0.0
        };
        let effective =
            std::array::from_fn(|k| raw[k] * confidence * ramp(sigma(k), SIGMA_FULL, SIGMA_NONE));
        OrbitStats {
            raw,
            effective,
            confidence,
            fit_error: self.fit_error,
            sigma: [0, 1, 2].map(sigma),
        }
    }
}

/// Camera translation that keeps the pivot fixed when the camera's axes turn
/// from `before` to `after` (rows right, up, back), for camera-axis offset
/// `offset`, at most `limit` metres long.
pub(super) fn pivot_shift(
    before: [[f64; 3]; 3],
    after: [[f64; 3]; 3],
    offset: [f64; 3],
    limit: f64,
) -> [f64; 3] {
    let shift: [f64; 3] = std::array::from_fn(|i| {
        (0..3)
            .map(|k| offset[k] * (after[k][i] - before[k][i]))
            .sum()
    });
    let len = len2(shift).sqrt();
    if len > limit && len > 0.0 {
        shift.map(|v| v * limit / len)
    } else {
        shift
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Camera at yaw/pitch (radians) whose pivot is at `pivot`, `offset`
    /// away in its own axes. Z up, the camera looks along -back.
    fn camera(pivot: [f64; 3], yaw: f64, pitch: f64, offset: [f64; 3]) -> M4 {
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let forward = [sy * cp, cy * cp, sp];
        let right = [cy, -sy, 0.0];
        let up = [-sy * sp, -cy * sp, cp];
        let back = forward.map(|v| -v);
        let pos: [f64; 3] = std::array::from_fn(|i| {
            pivot[i] + offset[0] * right[i] + offset[1] * up[i] + offset[2] * back[i]
        });
        [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [pos[0], pos[1], pos[2], 1.0],
        ]
    }

    /// A small deterministic noise source.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    struct Sim {
        fit: OrbitFit,
        pivot: [f64; 3],
        yaw: f64,
        pitch: f64,
        prev: M4,
        rng: Lcg,
    }

    impl Sim {
        fn new(offset: [f64; 3]) -> Self {
            let pivot = [100.0, -40.0, 12.0];
            Self {
                fit: OrbitFit::default(),
                pivot,
                yaw: 0.3,
                pitch: -0.1,
                prev: camera(pivot, 0.3, -0.1, offset),
                rng: Lcg(7),
            }
        }

        /// One frame: turn by (dyaw, dpitch), walk at `speed` m/s along
        /// the camera's heading, with `noise` metres of position noise.
        fn step(
            &mut self,
            offset: [f64; 3],
            dyaw: f64,
            dpitch: f64,
            speed: f64,
            noise: f64,
            dt: f64,
        ) {
            self.yaw += dyaw;
            self.pitch = (self.pitch + dpitch).clamp(-0.8, 0.8);
            self.pivot[0] += self.yaw.sin() * speed * dt;
            self.pivot[1] += self.yaw.cos() * speed * dt;
            let mut cur = camera(self.pivot, self.yaw, self.pitch, offset);
            for i in 0..3 {
                cur[3][i] += noise * self.rng.next();
            }
            self.fit.observe(&self.prev, &cur, dt);
            self.prev = cur;
        }

        fn turn(&mut self) -> (f64, f64) {
            (0.02 + 0.015 * self.rng.next(), 0.006 * self.rng.next())
        }
    }

    const GTA_LIKE: [f64; 3] = [0.45, 0.35, 2.8];

    fn close(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < tol)
    }

    #[test]
    fn standing_turn_fits_shoulder_offset_quickly() {
        let mut sim = Sim::new(GTA_LIKE);
        for _ in 0..15 {
            let (y, p) = sim.turn();
            sim.step(GTA_LIKE, y, p, 0.0, 0.0, 1.0 / 30.0);
        }
        let s = sim.fit.stats();
        assert!(close(s.raw, GTA_LIKE, 0.03), "{s:?}");
        assert!(s.confidence > 0.9, "{s:?}");
    }

    #[test]
    fn walking_while_turning_with_noise_still_fits() {
        let mut sim = Sim::new(GTA_LIKE);
        for _ in 0..40 {
            let (y, p) = sim.turn();
            sim.step(GTA_LIKE, y, p, 1.6, 0.002, 1.0 / 28.0);
        }
        let s = sim.fit.stats();
        // Up is barely observable with this little pitch; its own sigma
        // keeps it out of the warp instead.
        assert!(
            (s.raw[0] - GTA_LIKE[0]).abs() < 0.08 && (s.raw[2] - GTA_LIKE[2]).abs() < 0.08,
            "{s:?}"
        );
        assert!((s.effective[1] - GTA_LIKE[1]).abs() < 0.35, "{s:?}");
        assert!(s.confidence > 0.8, "{s:?}");
    }

    #[test]
    fn walking_straight_keeps_what_turning_learned() {
        let mut sim = Sim::new(GTA_LIKE);
        for _ in 0..30 {
            let (y, p) = sim.turn();
            sim.step(GTA_LIKE, y, p, 0.0, 0.0, 1.0 / 30.0);
        }
        // Three seconds of running straight, no camera turn.
        for i in 0..90 {
            let speed = (f64::from(i) / 15.0).min(1.0) * 5.0;
            sim.step(GTA_LIKE, 0.0, 0.0, speed, 0.001, 1.0 / 30.0);
        }
        let s = sim.fit.stats();
        assert!(close(s.raw, GTA_LIKE, 0.08), "{s:?}");
        assert!(s.confidence > 0.8, "{s:?}");
    }

    #[test]
    fn stop_and_go_while_turning_stays_close() {
        let mut sim = Sim::new(GTA_LIKE);
        let mut worst: f64 = 0.0;
        for i in 0..240 {
            // Walk for a second, stand for a second, with short ramps.
            let phase = i % 60;
            let speed = 1.6
                * (f64::from(phase.min(59 - phase)) / 8.0).min(1.0)
                * f64::from(u8::from(i % 120 < 60));
            let (y, p) = sim.turn();
            sim.step(GTA_LIKE, y * 0.6, p, speed, 0.002, 1.0 / 30.0);
            if i >= 30 {
                let s = sim.fit.stats();
                worst = worst
                    .max((s.effective[2] - GTA_LIKE[2]).abs())
                    .max((s.effective[0] - GTA_LIKE[0]).abs());
            }
        }
        assert!(worst < 0.3, "worst {worst}");
    }

    #[test]
    fn long_steady_turn_does_not_drift() {
        let mut sim = Sim::new(GTA_LIKE);
        // Thirty seconds of a stick held right.
        for _ in 0..900 {
            sim.step(GTA_LIKE, 0.025, 0.0, 0.0, 0.002, 1.0 / 30.0);
        }
        // A perfectly steady turn also fits a pivot circling at the same
        // rate, so the offset is known less well here, but stays in use.
        let s = sim.fit.stats();
        assert!(
            (s.raw[0] - GTA_LIKE[0]).abs() < 0.15 && (s.raw[2] - GTA_LIKE[2]).abs() < 0.15,
            "{s:?}"
        );
        assert!(
            s.confidence > 0.8 && (s.effective[2] - GTA_LIKE[2]).abs() < 0.4,
            "{s:?}"
        );
    }

    #[test]
    fn first_person_fits_no_offset() {
        let mut sim = Sim::new([0.0; 3]);
        for _ in 0..40 {
            let (y, p) = sim.turn();
            sim.step([0.0; 3], y, p, 1.4, 0.001, 1.0 / 60.0);
        }
        let s = sim.fit.stats();
        assert!(s.effective.iter().all(|v| v.abs() < 0.05), "{s:?}");
    }

    #[test]
    fn unrelated_translation_is_not_trusted() {
        let mut sim = Sim::new(GTA_LIKE);
        let mut shake = Lcg(99);
        for _ in 0..60 {
            let (y, p) = sim.turn();
            let jitter = [0.08 * shake.next(), 0.0, 0.08 * shake.next()];
            sim.step(jitter, y, p, 0.0, 0.0, 1.0 / 30.0);
        }
        assert!(sim.fit.stats().confidence < 0.3, "{:?}", sim.fit.stats());
    }

    #[test]
    fn camera_pulled_in_by_a_wall_refits() {
        let mut sim = Sim::new(GTA_LIKE);
        for _ in 0..30 {
            let (y, p) = sim.turn();
            sim.step(GTA_LIKE, y, p, 0.0, 0.0, 1.0 / 30.0);
        }
        let near = [0.3, 0.3, 1.2];
        for _ in 0..30 {
            let (y, p) = sim.turn();
            sim.step(near, y, p, 0.0, 0.0, 1.0 / 30.0);
        }
        let s = sim.fit.stats();
        assert!(close(s.raw, near, 0.08), "{s:?}");
        assert!(s.confidence > 0.6, "{s:?}");
    }

    #[test]
    fn pivot_shift_keeps_pivot_fixed_and_respects_limit() {
        let pivot = [3.0, 4.0, 5.0];
        let a = camera(pivot, 0.2, 0.1, GTA_LIKE);
        let b = camera(pivot, 0.23, 0.09, GTA_LIKE);
        let axes = |m: &M4| [row3(m, 0), row3(m, 1), row3(m, 2)];
        let shift = pivot_shift(axes(&a), axes(&b), GTA_LIKE, 1.0);
        let moved = sub3(row3(&b, 3), row3(&a, 3));
        assert!(len2(sub3(shift, moved)) < 1e-20);
        let capped = pivot_shift(axes(&a), axes(&b), GTA_LIKE, 0.01);
        assert!((len2(capped).sqrt() - 0.01).abs() < 1e-12);
    }
}
