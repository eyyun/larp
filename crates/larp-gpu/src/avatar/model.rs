//! Pure-Rust 3D model representation, procedural Minecraft Steve & Roblox Noob
//! builders, minimal PNG decoder (via `zlib-rs`), glTF 2.0 `.glb` loader
//! (textured + solid-color materials, full node hierarchy, skinned humanoid
//! rigs), and zero-twist shortest-arc quaternion skinning in RAGE Z-up space.

use std::collections::HashMap;
use std::path::Path;

/// Number of canonical GTA VI humanoid joints bridged from `Cron.asi`.
pub(crate) const JOINT_COUNT: usize = 17;

pub(crate) const J_PELVIS: usize = 0;
#[allow(dead_code)]
pub(crate) const J_SPINE1: usize = 1;
pub(crate) const J_SPINE4: usize = 2;
pub(crate) const J_NECK: usize = 3;
pub(crate) const J_HEAD: usize = 4;
pub(crate) const J_L_UPPERARM: usize = 5;
pub(crate) const J_L_FOREARM: usize = 6;
pub(crate) const J_L_HAND: usize = 7;
pub(crate) const J_R_UPPERARM: usize = 8;
pub(crate) const J_R_FOREARM: usize = 9;
pub(crate) const J_R_HAND: usize = 10;
pub(crate) const J_L_THIGH: usize = 11;
pub(crate) const J_L_CALF: usize = 12;
pub(crate) const J_L_FOOT: usize = 13;
pub(crate) const J_R_THIGH: usize = 14;
pub(crate) const J_R_CALF: usize = 15;
pub(crate) const J_R_FOOT: usize = 16;

// --- Compact 3D math (RAGE right-handed: +X right, +Y forward, +Z up) ---

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn len_sq(self) -> f32 {
        self.dot(self)
    }
    pub fn len(self) -> f32 {
        self.len_sq().sqrt()
    }
    pub fn norm_or(self, fallback: Self) -> Self {
        let l = self.len();
        if l > 1e-6 { self.scale(1.0 / l) } else { fallback }
    }
    pub fn to_arr(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Quat {
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let a = axis.norm_or(Vec3::new(0.0, 0.0, 1.0));
        let (s, c) = (angle * 0.5).sin_cos();
        Self { x: a.x * s, y: a.y * s, z: a.z * s, w: c }
    }

    /// Shortest-arc quaternion rotating unit vector `from` onto unit vector `to`,
    /// clamped to `max_angle` radians to prevent non-anatomical limb inversion.
    pub fn from_to_clamped(from: Vec3, to: Vec3, max_angle: f32) -> Self {
        let f = from.norm_or(Vec3::new(0.0, 0.0, -1.0));
        let t = to.norm_or(f);
        let d = f.dot(t).clamp(-1.0, 1.0);
        if d > 0.9999 {
            return Self::IDENTITY;
        }
        let angle = d.acos().min(max_angle);
        let axis = if d < -0.9995 {
            let ortho = if f.x.abs() < 0.8 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
            f.cross(ortho)
        } else {
            f.cross(t)
        };
        Self::from_axis_angle(axis, angle)
    }

    pub fn mul(self, o: Self) -> Self {
        Self {
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
        }
        .norm()
    }

    pub fn norm(self) -> Self {
        let l = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if l > 1e-6 {
            Self { x: self.x / l, y: self.y / l, z: self.z / l, w: self.w / l }
        } else {
            Self::IDENTITY
        }
    }

    pub fn rotate(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = qv.cross(v).scale(2.0);
        v.add(t.scale(self.w)).add(qv.cross(t))
    }

    pub fn slerp(self, mut o: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let mut dot = self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w;
        if dot < 0.0 {
            dot = -dot;
            o = Self { x: -o.x, y: -o.y, z: -o.z, w: -o.w };
        }
        if dot > 0.9995 {
            return Self {
                x: self.x + (o.x - self.x) * t,
                y: self.y + (o.y - self.y) * t,
                z: self.z + (o.z - self.z) * t,
                w: self.w + (o.w - self.w) * t,
            }
            .norm();
        }
        let theta = dot.clamp(-1.0, 1.0).acos();
        let sin_t = theta.sin().max(1e-6);
        let w0 = ((1.0 - t) * theta).sin() / sin_t;
        let w1 = (t * theta).sin() / sin_t;
        Self {
            x: self.x * w0 + o.x * w1,
            y: self.y * w0 + o.y * w1,
            z: self.z * w0 + o.z * w1,
            w: self.w * w0 + o.w * w1,
        }
        .norm()
    }
}

/// Column-major 4x4 affine/homogeneous matrix (`m[col][row]`), matching glTF.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mat4 {
    pub c: [[f32; 4]; 4],
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        c: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    pub fn from_cols_slice(s: &[f32]) -> Self {
        Self {
            c: [
                [s[0], s[1], s[2], s[3]],
                [s[4], s[5], s[6], s[7]],
                [s[8], s[9], s[10], s[11]],
                [s[12], s[13], s[14], s[15]],
            ],
        }
    }

    pub fn from_trs(t: Vec3, q: Quat, s: Vec3) -> Self {
        let rx = q.rotate(Vec3::new(s.x, 0.0, 0.0));
        let ry = q.rotate(Vec3::new(0.0, s.y, 0.0));
        let rz = q.rotate(Vec3::new(0.0, 0.0, s.z));
        Self {
            c: [
                [rx.x, rx.y, rx.z, 0.0],
                [ry.x, ry.y, ry.z, 0.0],
                [rz.x, rz.y, rz.z, 0.0],
                [t.x, t.y, t.z, 1.0],
            ],
        }
    }

    pub fn from_basis(right: Vec3, fwd: Vec3, up: Vec3, pos: Vec3) -> Self {
        Self {
            c: [
                [right.x, right.y, right.z, 0.0],
                [fwd.x, fwd.y, fwd.z, 0.0],
                [up.x, up.y, up.z, 0.0],
                [pos.x, pos.y, pos.z, 1.0],
            ],
        }
    }

    pub fn mul(self, rhs: Self) -> Self {
        let mut out = [[0.0f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                out[col][row] = self.c[0][row] * rhs.c[col][0]
                    + self.c[1][row] * rhs.c[col][1]
                    + self.c[2][row] * rhs.c[col][2]
                    + self.c[3][row] * rhs.c[col][3];
            }
        }
        Self { c: out }
    }

    pub fn transform_point(self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.c[0][0] * p.x + self.c[1][0] * p.y + self.c[2][0] * p.z + self.c[3][0],
            self.c[0][1] * p.x + self.c[1][1] * p.y + self.c[2][1] * p.z + self.c[3][1],
            self.c[0][2] * p.x + self.c[1][2] * p.y + self.c[2][2] * p.z + self.c[3][2],
        )
    }

    pub fn transform_dir(self, d: Vec3) -> Vec3 {
        Vec3::new(
            self.c[0][0] * d.x + self.c[1][0] * d.y + self.c[2][0] * d.z,
            self.c[0][1] * d.x + self.c[1][1] * d.y + self.c[2][1] * d.z,
            self.c[0][2] * d.x + self.c[1][2] * d.y + self.c[2][2] * d.z,
        )
    }

    /// Rigid/uniform-scale affine inverse (used for bind-pose conversions).
    pub fn inverse_affine(self) -> Self {
        let a = self.c;
        let a00 = a[0][0]; let a01 = a[1][0]; let a02 = a[2][0];
        let a10 = a[0][1]; let a11 = a[1][1]; let a12 = a[2][1];
        let a20 = a[0][2]; let a21 = a[1][2]; let a22 = a[2][2];

        let c00 = a11 * a22 - a12 * a21;
        let c01 = a12 * a20 - a10 * a22;
        let c02 = a10 * a21 - a11 * a20;
        let det = a00 * c00 + a01 * c01 + a02 * c02;
        if det.abs() < 1e-10 {
            return Self::IDENTITY;
        }
        let inv_det = 1.0 / det;
        let i00 = c00 * inv_det;
        let i01 = (a02 * a21 - a01 * a22) * inv_det;
        let i02 = (a01 * a12 - a02 * a11) * inv_det;
        let i10 = c01 * inv_det;
        let i11 = (a00 * a22 - a02 * a20) * inv_det;
        let i12 = (a02 * a10 - a00 * a12) * inv_det;
        let i20 = c02 * inv_det;
        let i21 = (a01 * a20 - a00 * a21) * inv_det;
        let i22 = (a00 * a11 - a01 * a10) * inv_det;

        let tx = a[3][0];
        let ty = a[3][1];
        let tz = a[3][2];
        let itx = -(i00 * tx + i01 * ty + i02 * tz);
        let ity = -(i10 * tx + i11 * ty + i12 * tz);
        let itz = -(i20 * tx + i21 * ty + i22 * tz);

        Self {
            c: [
                [i00, i10, i20, 0.0],
                [i01, i11, i21, 0.0],
                [i02, i12, i22, 0.0],
                [itx, ity, itz, 1.0],
            ],
        }
    }
}

#[inline]
fn gltf_to_rage_mat() -> Mat4 {
    Mat4 {
        c: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    }
}

// --- GPU Vertex & Model Structures ---

/// Maximum joint/part matrices uploaded per model into the GPU skinning CB (`b1`).
pub(crate) const MAX_GPU_BONES: usize = 64;

/// Static GPU-skinned vertex stored ONCE in `D3D12_HEAP_TYPE_DEFAULT` VRAM (`56 bytes`).
/// Zero per-frame CPU vertex skinning or VB memcpy!
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuSourceVert {
    pub pos: [f32; 3],    // offset  0 (R32G32B32_FLOAT)
    pub norm: [f32; 3],   // offset 12 (R32G32B32_FLOAT)
    pub uv: [f32; 2],     // offset 24 (R32G32_FLOAT)
    pub color: [f32; 4],  // offset 32 (R32G32B32A32_FLOAT)
    pub joints: [u8; 4],  // offset 48 (R8G8B8A8_UINT)
    pub weights: [u8; 4], // offset 52 (R8G8B8A8_UNORM)
}
const _: () = assert!(size_of::<GpuSourceVert>() == 56);

impl GpuSourceVert {
    pub fn from_source(v: &SourceVert) -> Self {
        let mut w = [
            v.weights[0].clamp(0.0, 1.0),
            v.weights[1].clamp(0.0, 1.0),
            v.weights[2].clamp(0.0, 1.0),
            v.weights[3].clamp(0.0, 1.0),
        ];
        let sum = w[0] + w[1] + w[2] + w[3];
        if sum > 1e-5 {
            for x in &mut w {
                *x /= sum;
            }
        } else {
            w = [1.0, 0.0, 0.0, 0.0];
        }
        let mut wb = [
            (w[0] * 255.0).round() as u8,
            (w[1] * 255.0).round() as u8,
            (w[2] * 255.0).round() as u8,
            (w[3] * 255.0).round() as u8,
        ];
        let bsum: i32 = wb.iter().map(|&b| i32::from(b)).sum();
        if bsum != 255 {
            let max_i = (0..4).max_by_key(|&i| wb[i]).unwrap_or(0);
            wb[max_i] = (i32::from(wb[max_i]) + (255 - bsum)).clamp(0, 255) as u8;
        }
        let jb = [
            v.joints[0].min((MAX_GPU_BONES - 1) as u16) as u8,
            v.joints[1].min((MAX_GPU_BONES - 1) as u16) as u8,
            v.joints[2].min((MAX_GPU_BONES - 1) as u16) as u8,
            v.joints[3].min((MAX_GPU_BONES - 1) as u16) as u8,
        ];
        Self {
            pos: v.pos.to_arr(),
            norm: v.norm.norm_or(Vec3::new(0.0, 0.0, 1.0)).to_arr(),
            uv: v.uv,
            color: v.color,
            joints: jb,
            weights: wb,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceVert {
    pub pos: Vec3,
    pub norm: Vec3,
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

#[derive(Clone, Debug)]
pub(crate) struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Material shading class passed to the deferred HDR PBR composite pass.
pub(crate) const MAT_CHARACTER: u8 = 0;
pub(crate) const MAT_CAR_PAINT: u8 = 1;
pub(crate) const MAT_CAR_GLASS: u8 = 2;
pub(crate) const MAT_CAR_CHROME: u8 = 3;
pub(crate) const MAT_CAR_RUBBER: u8 = 4;
pub(crate) const MAT_CAR_HEADLIGHT: u8 = 5;
pub(crate) const MAT_CAR_TAILLIGHT: u8 = 6;
pub(crate) const MAT_CAR_PLATE: u8 = 7;

#[derive(Clone, Copy, Debug)]
pub(crate) struct DrawPart {
    pub index_start: u32,
    pub index_count: u32,
    pub tex_index: usize,
    pub point_filter: bool,
    pub mat_class: u8,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct SkinnedJoint {
    pub name: String,
    pub parent: Option<usize>,
    pub rest_pos: Vec3,
    /// Rest bone aim vector toward its primary anatomical child in RAGE space.
    pub rest_dir: Option<Vec3>,
    /// Canonical GTA VI bone pair `(from_joint, to_joint)` driving this joint's aim.
    pub gta_pair: Option<(usize, usize)>,
    pub max_swing_rad: f32,
    /// Fractional blend weight (`0.0..1.0`) applied to the target rotation (e.g. split spine lean).
    pub aim_weight: f32,
    pub is_hips: bool,
    pub inv_bind: Mat4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RigKind {
    /// Rigid static mesh (unskinned props or single-piece vehicles).
    Rigid,
    /// 4-wheel vehicle mesh with `joints[0]` tagging 0=Body, 1=FL, 2=FR, 3=RL, 4=RR.
    Vehicle4Wheel,
    /// Built-in 6-part articulated character (Steve / Roblox Noob):
    /// joint 0=Torso, 1=Head, 2=L_Arm, 3=R_Arm, 4=L_Leg, 5=R_Leg.
    Articulated6,
    /// Skinned glTF 2.0 humanoid rig (e.g. Recep İvedik).
    SkinnedGlb,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct Model {
    pub name: String,
    pub rig: RigKind,
    pub verts: Vec<SourceVert>,
    pub indices: Vec<u32>,
    pub parts: Vec<DrawPart>,
    /// `textures[0]` is always a 1×1 pure white `[255,255,255,255]` fallback.
    pub textures: Vec<RgbaImage>,
    pub joints: Vec<SkinnedJoint>,
    /// Local wheel center pivots `[FL, FR, RL, RR]` in RAGE space for `Vehicle4Wheel`.
    pub wheel_pivots: [Vec3; 4],
    /// Local front door hinge pivots `[Door_FL, Door_FR]` in RAGE space.
    pub door_pivots: [Vec3; 2],
    pub has_doors: [bool; 2],
    /// Model bounding height in RAGE meters (Z max after grounding Z min = 0).
    pub height: f32,
    /// Model bounding radius in XY (for sizing ground contact shadow).
    pub shadow_radius: f32,
}

fn white_1x1() -> RgbaImage {
    RgbaImage { width: 1, height: 1, rgba: vec![255, 255, 255, 255] }
}

// --- Pure-Rust PNG Decoder (8-bit Gray/RGB/PLTE/GA/RGBA + zlib-rs) ---

pub(crate) fn decode_png(bytes: &[u8]) -> Result<RgbaImage, String> {
    const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if bytes.len() < 33 || bytes[..8] != SIG {
        return Err("not a PNG signature".into());
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        pos += 8;
        if pos + len + 4 > bytes.len() {
            break;
        }
        let data = &bytes[pos..pos + len];
        pos += len + 4; // skip CRC
        match kind {
            b"IHDR" if len >= 13 => {
                width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                bit_depth = data[8];
                color_type = data[9];
                interlace = data[12];
            }
            b"PLTE" => {
                for rgb in data.chunks_exact(3) {
                    palette.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"tRNS" => {
                trns.extend_from_slice(data);
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
    }

    if width == 0 || height == 0 || width > 4096 || height > 4096 {
        return Err(format!("invalid PNG dimensions {width}x{height}"));
    }
    if bit_depth != 8 || interlace != 0 {
        return Err(format!("unsupported PNG depth={bit_depth} interlace={interlace}"));
    }
    let bpp: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return Err(format!("unsupported PNG color_type={color_type}")),
    };
    let stride = (width as usize) * bpp;
    let expected = (stride + 1) * (height as usize);
    let raw = inflate_zlib(&idat, expected)?;
    if raw.len() < expected {
        return Err("truncated PNG IDAT".into());
    }

    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];

    let paeth = |a: u8, b: u8, c: u8| -> u8 {
        let (a, b, c) = (i32::from(a), i32::from(b), i32::from(c));
        let p = a + b - c;
        let pa = (p - a).abs();
        let pb = (p - b).abs();
        let pc = (p - c).abs();
        if pa <= pb && pa <= pc {
            a as u8
        } else if pb <= pc {
            b as u8
        } else {
            c as u8
        }
    };

    for y in 0..height as usize {
        let row = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let filter = row[0];
        let src = &row[1..];
        for i in 0..stride {
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            cur[i] = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(a),
                2 => src[i].wrapping_add(b),
                3 => src[i].wrapping_add(((u16::from(a) + u16::from(b)) >> 1) as u8),
                4 => src[i].wrapping_add(paeth(a, b, c)),
                _ => return Err(format!("invalid PNG filter {filter}")),
            };
        }
        let dst_row = &mut rgba[y * (width as usize) * 4..(y + 1) * (width as usize) * 4];
        match color_type {
            0 => {
                for x in 0..width as usize {
                    let g = cur[x];
                    dst_row[x * 4..x * 4 + 4].copy_from_slice(&[g, g, g, 255]);
                }
            }
            2 => {
                for x in 0..width as usize {
                    dst_row[x * 4..x * 4 + 4].copy_from_slice(&[cur[x * 3], cur[x * 3 + 1], cur[x * 3 + 2], 255]);
                }
            }
            3 => {
                for x in 0..width as usize {
                    let idx = cur[x] as usize;
                    let rgb = palette.get(idx).copied().unwrap_or([255, 0, 255]);
                    let a = trns.get(idx).copied().unwrap_or(255);
                    dst_row[x * 4..x * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], a]);
                }
            }
            4 => {
                for x in 0..width as usize {
                    let g = cur[x * 2];
                    let a = cur[x * 2 + 1];
                    dst_row[x * 4..x * 4 + 4].copy_from_slice(&[g, g, g, a]);
                }
            }
            6 => dst_row.copy_from_slice(&cur),
            _ => unreachable!(),
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    Ok(RgbaImage { width, height, rgba })
}

fn inflate_zlib(source: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    let mut state = zlib_rs::Inflate::new(true, 15);
    let mut out = vec![0u8; expected.max(4096)];
    let (mut in_pos, mut out_pos) = (0usize, 0usize);
    loop {
        if out_pos == out.len() {
            out.resize(out.len().saturating_mul(2), 0);
        }
        let status = state
            .decompress(&source[in_pos..], &mut out[out_pos..], zlib_rs::InflateFlush::NoFlush)
            .map_err(|e| format!("zlib inflate failed: {e:?}"))?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => {
                out.truncate(next_out);
                return Ok(out);
            }
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            _ => return Err(format!("zlib inflate stalled: {status:?}")),
        }
    }
}

// --- Minimal Self-Contained JSON Parser for glTF 2.0 ---

#[derive(Debug)]
#[allow(dead_code)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(HashMap<String, Json>),
}

impl Json {
    fn as_obj(&self) -> Option<&HashMap<String, Json>> {
        if let Json::Obj(m) = self { Some(m) } else { None }
    }
    fn as_arr(&self) -> Option<&[Json]> {
        if let Json::Arr(a) = self { Some(a) } else { None }
    }
    fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self { Some(s) } else { None }
    }
    fn as_f64(&self) -> Option<f64> {
        if let Json::Num(n) = self { Some(*n) } else { None }
    }
    fn as_usize(&self) -> Option<usize> {
        self.as_f64().and_then(|n| (n >= 0.0).then_some(n as usize))
    }
    fn get(&self, k: &str) -> Option<&Json> {
        self.as_obj()?.get(k)
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }
    fn parse_val(&mut self) -> Result<Json, String> {
        self.skip_ws();
        if self.i >= self.b.len() {
            return Err("unexpected EOF in glTF JSON".into());
        }
        match self.b[self.i] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(Json::Str),
            b't' if self.b[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(Json::Bool(true))
            }
            b'f' if self.b[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(Json::Bool(false))
            }
            b'n' if self.b[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(Json::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte {c:#x} in glTF JSON at {}", self.i)),
        }
    }
    fn parse_obj(&mut self) -> Result<Json, String> {
        self.i += 1; // '{'
        let mut map = HashMap::new();
        self.skip_ws();
        if self.i < self.b.len() && self.b[self.i] == b'}' {
            self.i += 1;
            return Ok(Json::Obj(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.i >= self.b.len() || self.b[self.i] != b':' {
                return Err("expected ':' in JSON object".into());
            }
            self.i += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b',' {
                self.i += 1;
                continue;
            }
            if self.i < self.b.len() && self.b[self.i] == b'}' {
                self.i += 1;
                return Ok(Json::Obj(map));
            }
            return Err("expected ',' or '}' in JSON object".into());
        }
    }
    fn parse_arr(&mut self) -> Result<Json, String> {
        self.i += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.i < self.b.len() && self.b[self.i] == b']' {
            self.i += 1;
            return Ok(Json::Arr(arr));
        }
        loop {
            arr.push(self.parse_val()?);
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b',' {
                self.i += 1;
                continue;
            }
            if self.i < self.b.len() && self.b[self.i] == b']' {
                self.i += 1;
                return Ok(Json::Arr(arr));
            }
            return Err("expected ',' or ']' in JSON array".into());
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        if self.i >= self.b.len() || self.b[self.i] != b'"' {
            return Err("expected '\"'".into());
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                if self.i >= self.b.len() {
                    return Err("unterminated escape".into());
                }
                let e = self.b[self.i];
                self.i += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' if self.i + 4 <= self.b.len() => {
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).unwrap_or("003F");
                        let cp = u32::from_str_radix(hex, 16).unwrap_or(0x3F);
                        self.i += 4;
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                    _ => out.push(e as char),
                }
            } else if c < 0x80 {
                out.push(c as char);
            } else {
                // Multi-byte UTF-8 sequence
                let start = self.i - 1;
                while self.i < self.b.len() && (self.b[self.i] & 0xC0) == 0x80 {
                    self.i += 1;
                }
                out.push_str(&String::from_utf8_lossy(&self.b[start..self.i]));
            }
        }
        Err("unterminated JSON string".into())
    }
    fn parse_num(&mut self) -> Result<Json, String> {
        let start = self.i;
        while self.i < self.b.len()
            && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "invalid utf8 num")?;
        s.parse::<f64>().map(Json::Num).map_err(|e| format!("bad number '{s}': {e}"))
    }
}

// --- Pure-Rust glTF 2.0 `.glb` Loader ---

struct Accessor<'a> {
    data: &'a [u8],
    stride: usize,
    count: usize,
    comp_type: u32,
}

impl<'a> Accessor<'a> {
    fn from_gltf(root: &Json, bin: &'a [u8], idx: usize) -> Option<Self> {
        let acc = root.get("accessors")?.as_arr()?.get(idx)?;
        let bv_idx = acc.get("bufferView")?.as_usize()?;
        let bv = root.get("bufferViews")?.as_arr()?.get(bv_idx)?;
        let bv_off = bv.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
        let acc_off = acc.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
        let count = acc.get("count")?.as_usize()?;
        let comp_type = acc.get("componentType")?.as_usize()? as u32;
        let kind = acc.get("type")?.as_str()?;
        let comps: usize = match kind {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            _ => return None,
        };
        let comp_size: usize = match comp_type {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            _ => return None,
        };
        let elem_size = comps * comp_size;
        let stride = bv.get("byteStride").and_then(Json::as_usize).unwrap_or(elem_size);
        let start = bv_off + acc_off;
        let needed = if count == 0 { 0 } else { (count - 1) * stride + elem_size };
        if start + needed > bin.len() {
            return None;
        }
        Some(Self { data: &bin[start..], stride, count, comp_type })
    }

    fn read_f32(&self, i: usize, c: usize) -> f32 {
        let off = i * self.stride;
        match self.comp_type {
            5126 => {
                let p = off + c * 4;
                f32::from_le_bytes(self.data[p..p + 4].try_into().unwrap())
            }
            5121 => f32::from(self.data[off + c]) / 255.0,
            5123 => {
                let p = off + c * 2;
                f32::from(u16::from_le_bytes(self.data[p..p + 2].try_into().unwrap())) / 65535.0
            }
            _ => 0.0,
        }
    }

    fn read_u32(&self, i: usize, c: usize) -> u32 {
        let off = i * self.stride;
        match self.comp_type {
            5121 => u32::from(self.data[off + c]),
            5123 => {
                let p = off + c * 2;
                u32::from(u16::from_le_bytes(self.data[p..p + 2].try_into().unwrap()))
            }
            5125 => {
                let p = off + c * 4;
                u32::from_le_bytes(self.data[p..p + 4].try_into().unwrap())
            }
            _ => 0,
        }
    }
}

fn node_local_mat(node: &Json) -> Mat4 {
    if let Some(arr) = node.get("matrix").and_then(Json::as_arr)
        && arr.len() == 16
    {
        let mut m = [0.0f32; 16];
        for (i, v) in arr.iter().enumerate() {
            m[i] = v.as_f64().unwrap_or(0.0) as f32;
        }
        return Mat4::from_cols_slice(&m);
    }
    let t = node
        .get("translation")
        .and_then(Json::as_arr)
        .filter(|a| a.len() >= 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
            )
        })
        .unwrap_or(Vec3::ZERO);
    let q = node
        .get("rotation")
        .and_then(Json::as_arr)
        .filter(|a| a.len() >= 4)
        .map(|a| {
            Quat {
                x: a[0].as_f64().unwrap_or(0.0) as f32,
                y: a[1].as_f64().unwrap_or(0.0) as f32,
                z: a[2].as_f64().unwrap_or(0.0) as f32,
                w: a[3].as_f64().unwrap_or(1.0) as f32,
            }
            .norm()
        })
        .unwrap_or(Quat::IDENTITY);
    let s = node
        .get("scale")
        .and_then(Json::as_arr)
        .filter(|a| a.len() >= 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(1.0) as f32,
                a[1].as_f64().unwrap_or(1.0) as f32,
                a[2].as_f64().unwrap_or(1.0) as f32,
            )
        })
        .unwrap_or(Vec3::new(1.0, 1.0, 1.0));
    Mat4::from_trs(t, q, s)
}

/// Maps a standard humanoid joint name (Mixamo/Blender/glTF/VRM) to the
/// canonical GTA VI joint pair `(parent_gta, child_gta)`, anatomical swing limit,
/// and fractional weight (prevents double-bending on Hips/Spine/Neck/Head!).
fn map_humanoid_joint(name: &str) -> (bool, Option<(usize, usize)>, f32, f32) {
    let low = name.to_ascii_lowercase();
    let is_left = low.contains("left") || low.starts_with("l_") || low.contains("_l_") || low.ends_with("_l") || low.ends_with(".l");
    let is_right = low.contains("right") || low.starts_with("r_") || low.contains("_r_") || low.ends_with("_r") || low.ends_with(".r");

    // Keep Hips upright in pitch/roll (yaw twist is driven separately from live hip line).
    if low.contains("hips") || low.contains("pelvis") {
        return (true, None, 0.0, 0.0);
    }
    // Split torso lean from the long, stable Pelvis->Spine4 vector across Spine + Spine2.
    if low.contains("spine2") || low.contains("chest") || low.contains("spine4") {
        return (false, Some((J_PELVIS, J_SPINE4)), 0.42, 0.50);
    }
    if low.contains("spine") {
        return (false, Some((J_PELVIS, J_SPINE4)), 0.30, 0.40);
    }
    // Only drive Head (not both Neck and Head, which doubled head tilt!).
    if low.contains("neck") {
        return (false, None, 0.0, 0.0);
    }
    if low.contains("head") {
        return (false, Some((J_NECK, J_HEAD)), 0.48, 0.80);
    }
    if is_left {
        if low.contains("forearm") || low.contains("lowerarm") {
            return (false, Some((J_L_FOREARM, J_L_HAND)), 2.15, 0.94);
        }
        if low.contains("shoulder") || low.contains("clavicle") {
            return (false, None, 0.0, 0.0);
        }
        if low.contains("arm") {
            return (false, Some((J_L_UPPERARM, J_L_FOREARM)), 1.95, 0.92);
        }
        if low.contains("upleg") || low.contains("thigh") {
            return (false, Some((J_L_THIGH, J_L_CALF)), 1.45, 0.92);
        }
        if low.contains("leg") || low.contains("calf") || low.contains("shin") {
            return (false, Some((J_L_CALF, J_L_FOOT)), 1.75, 0.92);
        }
    }
    if is_right {
        if low.contains("forearm") || low.contains("lowerarm") {
            return (false, Some((J_R_FOREARM, J_R_HAND)), 2.15, 0.94);
        }
        if low.contains("shoulder") || low.contains("clavicle") {
            return (false, None, 0.0, 0.0);
        }
        if low.contains("arm") {
            return (false, Some((J_R_UPPERARM, J_R_FOREARM)), 1.95, 0.92);
        }
        if low.contains("upleg") || low.contains("thigh") {
            return (false, Some((J_R_THIGH, J_R_CALF)), 1.45, 0.92);
        }
        if low.contains("leg") || low.contains("calf") || low.contains("shin") {
            return (false, Some((J_R_CALF, J_R_FOOT)), 1.75, 0.92);
        }
    }
    (false, None, 0.0, 0.0)
}

fn vehicle_part_role(node_name: &str) -> u16 {
    let low = node_name.to_ascii_lowercase();
    if low == "wheel_fl" || (low.contains("wheel") && low.contains("fl")) {
        1
    } else if low == "wheel_fr" || (low.contains("wheel") && low.contains("fr")) {
        2
    } else if low == "wheel_rl" || (low.contains("wheel") && low.contains("rl")) {
        3
    } else if low == "wheel_rr" || (low.contains("wheel") && low.contains("rr")) {
        4
    } else if low == "door_fl" || (low.contains("door") && (low.contains("fl") || low.contains("left"))) {
        5
    } else if low == "door_fr" || (low.contains("door") && (low.contains("fr") || low.contains("right"))) {
        6
    } else {
        0
    }
}

fn classify_material(is_vehicle: bool, mat_name: &str, metallic: f32, roughness: f32, alpha: f32) -> u8 {
    if !is_vehicle {
        return MAT_CHARACTER;
    }
    let low = mat_name.to_ascii_lowercase();
    if low.contains("glass") || low.contains("window") || low.contains("windshield") || alpha < 0.85 {
        MAT_CAR_GLASS
    } else if low.contains("front light") || low.contains("headlight") || low.contains("fog light") {
        MAT_CAR_HEADLIGHT
    } else if low.contains("rear light") || low.contains("taillight") || low.contains("brake") {
        MAT_CAR_TAILLIGHT
    } else if low.contains("chrom") || low.contains("rim") || low.contains("metal") || metallic > 0.45 {
        MAT_CAR_CHROME
    } else if low.contains("tire") || low.contains("rubber") || low.contains("hole") || low.contains("interior") || low == "material" {
        MAT_CAR_RUBBER
    } else if low.contains("plate") {
        MAT_CAR_PLATE
    } else if roughness > 0.72 {
        MAT_CAR_RUBBER
    } else {
        MAT_CAR_PAINT
    }
}

pub(crate) fn load_glb(path: &Path, is_vehicle: bool) -> Result<Model, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("not a .glb binary glTF 2.0 file".into());
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != 2 {
        return Err(format!("unsupported glTF version {version}"));
    }

    let mut pos = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let clen = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        pos += 8;
        if pos + clen > bytes.len() {
            break;
        }
        if ctype == b"JSON" {
            json_slice = Some(&bytes[pos..pos + clen]);
        } else if ctype == b"BIN\0" {
            bin_slice = &bytes[pos..pos + clen];
        }
        pos += clen;
    }
    let json_bytes = json_slice.ok_or_else(|| "missing JSON chunk in GLB".to_owned())?;
    let root = JsonParser { b: json_bytes, i: 0 }.parse_val()?;

    // 1) Decode embedded PNG images (`textures[0]` is always white 1x1).
    let mut textures = vec![white_1x1()];
    let mut image_to_tex_slot: HashMap<usize, usize> = HashMap::new();
    if let Some(images) = root.get("images").and_then(Json::as_arr) {
        for (img_idx, img) in images.iter().enumerate() {
            let Some(bv_idx) = img.get("bufferView").and_then(Json::as_usize) else { continue };
            let Some(bv) = root.get("bufferViews").and_then(Json::as_arr).and_then(|a| a.get(bv_idx)) else {
                continue;
            };
            let off = bv.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
            let len = bv.get("byteLength").and_then(Json::as_usize).unwrap_or(0);
            if off + len <= bin_slice.len()
                && let Ok(decoded) = decode_png(&bin_slice[off..off + len])
            {
                let slot = textures.len();
                textures.push(decoded);
                image_to_tex_slot.insert(img_idx, slot);
            }
        }
    }

    // Resolve glTF texture index -> our `textures` slot.
    let mut gltf_tex_to_slot: HashMap<usize, usize> = HashMap::new();
    if let Some(texs) = root.get("textures").and_then(Json::as_arr) {
        for (t_idx, t) in texs.iter().enumerate() {
            if let Some(src) = t.get("source").and_then(Json::as_usize)
                && let Some(&slot) = image_to_tex_slot.get(&src)
            {
                gltf_tex_to_slot.insert(t_idx, slot);
            }
        }
    }

    // 2) Compute full node world transforms (in glTF Y-up space) & parent links.
    let nodes = root.get("nodes").and_then(Json::as_arr).unwrap_or(&[]);
    let mut parent_of = vec![None; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        if let Some(children) = n.get("children").and_then(Json::as_arr) {
            for ch in children {
                if let Some(ci) = ch.as_usize()
                    && ci < nodes.len()
                {
                    parent_of[ci] = Some(i);
                }
            }
        }
    }
    let mut node_world = vec![Mat4::IDENTITY; nodes.len()];
    let mut computed = vec![false; nodes.len()];
    fn resolve_node(
        i: usize,
        nodes: &[Json],
        parent_of: &[Option<usize>],
        world: &mut [Mat4],
        done: &mut [bool],
    ) {
        if done[i] {
            return;
        }
        let local = node_local_mat(&nodes[i]);
        if let Some(p) = parent_of[i] {
            resolve_node(p, nodes, parent_of, world, done);
            world[i] = world[p].mul(local);
        } else {
            world[i] = local;
        }
        done[i] = true;
    }
    for i in 0..nodes.len() {
        resolve_node(i, nodes, &parent_of, &mut node_world, &mut computed);
    }

    // 3) Read optional skin (`skins[0]`) for character models.
    let to_rage = gltf_to_rage_mat();
    let from_rage = to_rage.inverse_affine();
    let mut joints: Vec<SkinnedJoint> = Vec::new();
    let mut has_skin = false;
    if !is_vehicle
        && let Some(skin) = root.get("skins").and_then(Json::as_arr).and_then(|s| s.first())
        && let Some(j_arr) = skin.get("joints").and_then(Json::as_arr)
        && !j_arr.is_empty()
    {
        let ibm_acc = skin
            .get("inverseBindMatrices")
            .and_then(Json::as_usize)
            .and_then(|idx| Accessor::from_gltf(&root, bin_slice, idx));
        let joint_nodes: Vec<usize> = j_arr.iter().filter_map(Json::as_usize).collect();
        let node_to_joint: HashMap<usize, usize> =
            joint_nodes.iter().enumerate().map(|(ji, &ni)| (ni, ji)).collect();

        for (ji, &ni) in joint_nodes.iter().enumerate() {
            let name = nodes
                .get(ni)
                .and_then(|n| n.get("name"))
                .and_then(Json::as_str)
                .unwrap_or("joint")
                .to_owned();
            let parent = parent_of.get(ni).copied().flatten().and_then(|p| node_to_joint.get(&p).copied());
            let world_rage = to_rage.mul(node_world.get(ni).copied().unwrap_or(Mat4::IDENTITY));
            let rest_pos = world_rage.transform_point(Vec3::ZERO);
            let inv_bind = if let Some(ref acc) = ibm_acc
                && ji < acc.count
            {
                let mut m = [0.0f32; 16];
                for c in 0..16 {
                    m[c] = acc.read_f32(ji, c);
                }
                // `inv_bind_rage = R * inv_bind_gltf * R^-1`? Wait: vertices are stored
                // in RAGE space `v_rage = R * v_gltf`, and joint world is `W_rage = R * W_gltf`,
                // so `W_rage * inv_bind_gltf * R^-1 * v_rage = R * W_gltf * inv_bind_gltf * v_gltf`!
                // Therefore `inv_bind_effective = inv_bind_gltf * from_rage`, OR convert
                // BOTH joint world and inv_bind into RAGE space:
                // `W_rage_joint = R * W_gltf * R^-1`, `IBM_rage = R * IBM_gltf * R^-1` ->
                // `W_rage_joint * IBM_rage = R * W_gltf * IBM_gltf * R^-1`!
                to_rage.mul(Mat4::from_cols_slice(&m)).mul(from_rage)
            } else {
                Mat4::from_trs(rest_pos, Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0)).inverse_affine()
            };
            let (is_hips, gta_pair, max_swing_rad, aim_weight) = map_humanoid_joint(&name);
            joints.push(SkinnedJoint {
                name,
                parent,
                rest_pos,
                rest_dir: None,
                gta_pair,
                max_swing_rad,
                aim_weight,
                is_hips,
                inv_bind,
            });
        }

        // Derive each joint's rest aim direction from its primary ANATOMICAL child
        // (never letting `Hips` pick `LeftUpLeg` or `Spine2` pick zero-length `LeftShoulder`!).
        let mut child_pos: Vec<Option<(i32, f32, Vec3)>> = vec![None; joints.len()];
        for ch in &joints {
            let Some(p) = ch.parent else { continue };
            let p_low = joints[p].name.to_ascii_lowercase();
            let c_low = ch.name.to_ascii_lowercase();
            let dist = ch.rest_pos.sub(joints[p].rest_pos).len();
            if dist <= 0.015 {
                continue;
            }
            let p_axial = p_low.contains("hips")
                || p_low.contains("pelvis")
                || p_low.contains("spine")
                || p_low.contains("chest")
                || p_low.contains("neck");
            let c_axial = c_low.contains("spine")
                || c_low.contains("chest")
                || c_low.contains("neck")
                || c_low.contains("head");
            let c_limb = c_low.contains("leg")
                || c_low.contains("thigh")
                || c_low.contains("shoulder")
                || c_low.contains("clavicle")
                || c_low.contains("arm");
            let score = if p_axial {
                if c_axial { 100 } else if c_limb { -100 } else { 0 }
            } else {
                10
            };
            let better = match child_pos[p] {
                None => true,
                Some((prev_s, prev_d, _)) => score > prev_s || (score == prev_s && dist > prev_d),
            };
            if better {
                child_pos[p] = Some((score, dist, ch.rest_pos));
            }
        }
        for (ji, j) in joints.iter_mut().enumerate() {
            let low = j.name.to_ascii_lowercase();
            let is_axial = low.contains("hips")
                || low.contains("pelvis")
                || low.contains("spine")
                || low.contains("chest")
                || low.contains("neck")
                || low.contains("head");
            if let Some((score, _, cp)) = child_pos[ji]
                && (!is_axial || score >= 0)
            {
                let d = cp.sub(j.rest_pos);
                if d.len() > 0.015 {
                    j.rest_dir = Some(d.norm_or(Vec3::new(0.0, 0.0, 1.0)));
                }
            } else if is_axial {
                j.rest_dir = Some(Vec3::new(0.0, 0.0, 1.0));
            }
        }
        has_skin = joints.iter().any(|j| j.gta_pair.is_some());
    }

    // 4) Collect all mesh primitives across all scene nodes.
    let meshes = root.get("meshes").and_then(Json::as_arr).unwrap_or(&[]);
    let materials = root.get("materials").and_then(Json::as_arr).unwrap_or(&[]);
    let mut verts: Vec<SourceVert> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut parts: Vec<DrawPart> = Vec::new();

    let mut mesh_nodes: Vec<(usize, Mat4, bool, u16)> = Vec::new();
    let mut wheel_pivots = [Vec3::ZERO; 4];
    let mut wheel_seen = [false; 4];
    let mut door_pivots = [Vec3::ZERO; 2];
    let mut has_doors = [false; 2];
    for (ni, node) in nodes.iter().enumerate() {
        if let Some(mi) = node.get("mesh").and_then(Json::as_usize) {
            let skinned_node = has_skin && node.get("skin").is_some();
            let world = if skinned_node { to_rage } else { to_rage.mul(node_world[ni]) };
            let role = if is_vehicle {
                let nname = node.get("name").and_then(Json::as_str).unwrap_or("");
                let r = vehicle_part_role(nname);
                if (1..=4).contains(&r) {
                    wheel_pivots[(r - 1) as usize] = world.transform_point(Vec3::ZERO);
                    wheel_seen[(r - 1) as usize] = true;
                } else if (5..=6).contains(&r) {
                    door_pivots[(r - 5) as usize] = world.transform_point(Vec3::ZERO);
                    has_doors[(r - 5) as usize] = true;
                }
                r
            } else {
                0
            };
            mesh_nodes.push((mi, world, skinned_node, role));
        }
    }
    if mesh_nodes.is_empty() {
        for mi in 0..meshes.len() {
            mesh_nodes.push((mi, to_rage, has_skin, 0));
        }
    }

    for (mi, world, skinned_node, wheel_role) in mesh_nodes {
        let Some(mesh) = meshes.get(mi) else { continue };
        let Some(prims) = mesh.get("primitives").and_then(Json::as_arr) else { continue };
        for prim in prims {
            let mode = prim.get("mode").and_then(Json::as_usize).unwrap_or(4);
            if mode != 4 {
                continue; // triangles only
            }
            let Some(attrs) = prim.get("attributes") else { continue };
            let Some(pos_acc) = attrs
                .get("POSITION")
                .and_then(Json::as_usize)
                .and_then(|i| Accessor::from_gltf(&root, bin_slice, i))
            else {
                continue;
            };
            let norm_acc = attrs
                .get("NORMAL")
                .and_then(Json::as_usize)
                .and_then(|i| Accessor::from_gltf(&root, bin_slice, i));
            let uv_acc = attrs
                .get("TEXCOORD_0")
                .and_then(Json::as_usize)
                .and_then(|i| Accessor::from_gltf(&root, bin_slice, i));
            let j_acc = if skinned_node {
                attrs
                    .get("JOINTS_0")
                    .and_then(Json::as_usize)
                    .and_then(|i| Accessor::from_gltf(&root, bin_slice, i))
            } else {
                None
            };
            let w_acc = if skinned_node {
                attrs
                    .get("WEIGHTS_0")
                    .and_then(Json::as_usize)
                    .and_then(|i| Accessor::from_gltf(&root, bin_slice, i))
            } else {
                None
            };

            // Material baseColorFactor + optional baseColorTexture + PBR material class!
            let mut base_color = [1.0f32, 1.0, 1.0, 1.0];
            let mut tex_index = 0usize; // 0 = pure white 1x1
            let mut mat_class = if is_vehicle { MAT_CAR_PAINT } else { MAT_CHARACTER };
            if let Some(mat_idx) = prim.get("material").and_then(Json::as_usize)
                && let Some(mat) = materials.get(mat_idx)
            {
                let mat_name = mat.get("name").and_then(Json::as_str).unwrap_or("");
                let mut metallic = 0.0f32;
                let mut roughness = 0.5f32;
                if let Some(pbr) = mat.get("pbrMetallicRoughness") {
                    if let Some(f) = pbr.get("baseColorFactor").and_then(Json::as_arr)
                        && f.len() >= 4
                    {
                        base_color = [
                            f[0].as_f64().unwrap_or(1.0) as f32,
                            f[1].as_f64().unwrap_or(1.0) as f32,
                            f[2].as_f64().unwrap_or(1.0) as f32,
                            f[3].as_f64().unwrap_or(1.0) as f32,
                        ];
                    }
                    if let Some(m) = pbr.get("metallicFactor").and_then(Json::as_f64) {
                        metallic = m as f32;
                    }
                    if let Some(rg) = pbr.get("roughnessFactor").and_then(Json::as_f64) {
                        roughness = rg as f32;
                    }
                    if let Some(t_idx) = pbr
                        .get("baseColorTexture")
                        .and_then(|t| t.get("index"))
                        .and_then(Json::as_usize)
                        && let Some(&slot) = gltf_tex_to_slot.get(&t_idx)
                    {
                        tex_index = slot;
                    }
                }
                mat_class = classify_material(is_vehicle, mat_name, metallic, roughness, base_color[3]);
            }

            let base_v = verts.len() as u32;
            let idx_start = indices.len() as u32;

            for vi in 0..pos_acc.count {
                let p_raw = Vec3::new(pos_acc.read_f32(vi, 0), pos_acc.read_f32(vi, 1), pos_acc.read_f32(vi, 2));
                let pos = world.transform_point(p_raw);
                let norm = if let Some(ref na) = norm_acc {
                    let n_raw = Vec3::new(na.read_f32(vi, 0), na.read_f32(vi, 1), na.read_f32(vi, 2));
                    world.transform_dir(n_raw).norm_or(Vec3::new(0.0, 0.0, 1.0))
                } else {
                    Vec3::new(0.0, 0.0, 1.0)
                };
                let uv = if let Some(ref ua) = uv_acc {
                    [ua.read_f32(vi, 0), ua.read_f32(vi, 1)]
                } else {
                    [0.0, 0.0]
                };
                let (jv, wv) = if let (Some(ja), Some(wa)) = (&j_acc, &w_acc) {
                    let j0 = ja.read_u32(vi, 0) as u16;
                    let j1 = ja.read_u32(vi, 1) as u16;
                    let j2 = ja.read_u32(vi, 2) as u16;
                    let j3 = ja.read_u32(vi, 3) as u16;
                    let mut w = [wa.read_f32(vi, 0), wa.read_f32(vi, 1), wa.read_f32(vi, 2), wa.read_f32(vi, 3)];
                    let sum = w[0] + w[1] + w[2] + w[3];
                    if sum > 1e-5 {
                        for x in &mut w {
                            *x /= sum;
                        }
                    } else {
                        w = [1.0, 0.0, 0.0, 0.0];
                    }
                    ([j0, j1, j2, j3], w)
                } else {
                    ([wheel_role, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
                };
                verts.push(SourceVert { pos, norm, uv, color: base_color, joints: jv, weights: wv });
            }

            if let Some(idx_acc) = prim
                .get("indices")
                .and_then(Json::as_usize)
                .and_then(|i| Accessor::from_gltf(&root, bin_slice, i))
            {
                for ii in 0..idx_acc.count {
                    indices.push(base_v + idx_acc.read_u32(ii, 0));
                }
            } else {
                for ii in 0..pos_acc.count {
                    indices.push(base_v + ii as u32);
                }
            }

            let idx_count = (indices.len() as u32) - idx_start;
            if idx_count >= 3 {
                // Recompute smooth normals if primitive had no NORMAL attribute.
                if norm_acc.is_none() {
                    let slice = &indices[idx_start as usize..];
                    let mut accum = vec![Vec3::ZERO; pos_acc.count];
                    for tri in slice.chunks_exact(3) {
                        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                        let e1 = verts[i1].pos.sub(verts[i0].pos);
                        let e2 = verts[i2].pos.sub(verts[i0].pos);
                        let fnrm = e1.cross(e2);
                        accum[i0 - base_v as usize] = accum[i0 - base_v as usize].add(fnrm);
                        accum[i1 - base_v as usize] = accum[i1 - base_v as usize].add(fnrm);
                        accum[i2 - base_v as usize] = accum[i2 - base_v as usize].add(fnrm);
                    }
                    for (k, n) in accum.into_iter().enumerate() {
                        verts[base_v as usize + k].norm = n.norm_or(Vec3::new(0.0, 0.0, 1.0));
                    }
                }
                parts.push(DrawPart {
                    index_start: idx_start,
                    index_count: idx_count,
                    tex_index,
                    point_filter: false,
                    mat_class,
                });
            }
        }
    }

    if verts.is_empty() || indices.is_empty() {
        return Err("GLB contains no triangle meshes".into());
    }

    // 5) Ground model cleanly so Z_min == 0.0 (and center XY for vehicles / unskinned characters).
    let (mut xmin, mut xmax) = (f32::MAX, f32::MIN);
    let (mut ymin, mut ymax) = (f32::MAX, f32::MIN);
    let (mut zmin, mut zmax) = (f32::MAX, f32::MIN);
    for v in &verts {
        xmin = xmin.min(v.pos.x); xmax = xmax.max(v.pos.x);
        ymin = ymin.min(v.pos.y); ymax = ymax.max(v.pos.y);
        zmin = zmin.min(v.pos.z); zmax = zmax.max(v.pos.z);
    }
    let shift = if has_skin {
        Vec3::new(0.0, 0.0, -zmin)
    } else {
        Vec3::new(-0.5 * (xmin + xmax), -0.5 * (ymin + ymax), -zmin)
    };
    if shift.len_sq() > 1e-6 {
        let t_inv = Mat4::from_trs(shift.scale(-1.0), Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0));
        for v in &mut verts {
            v.pos = v.pos.add(shift);
        }
        for j in &mut joints {
            j.rest_pos = j.rest_pos.add(shift);
            j.inv_bind = j.inv_bind.mul(t_inv);
        }
        for wp in &mut wheel_pivots {
            *wp = wp.add(shift);
        }
        for dp in &mut door_pivots {
            *dp = dp.add(shift);
        }
    }

    let has_4_wheels = is_vehicle && wheel_seen.iter().all(|&s| s);
    let height = (zmax - zmin).max(0.2);
    let shadow_radius = if is_vehicle {
        0.54 * (xmax - xmin).max(ymax - ymin)
    } else {
        0.50
    };

    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("custom.glb")
        .to_owned();

    Ok(Model {
        name,
        rig: if has_skin {
            RigKind::SkinnedGlb
        } else if has_4_wheels {
            RigKind::Vehicle4Wheel
        } else {
            RigKind::Rigid
        },
        verts,
        indices,
        parts,
        textures,
        joints,
        wheel_pivots,
        door_pivots,
        has_doors,
        height,
        shadow_radius,
    })
}

// --- Built-in Procedural Models: Minecraft Steve & Roblox Noob R6 ---

fn push_box(
    verts: &mut Vec<SourceVert>,
    indices: &mut Vec<u32>,
    cx: f32,
    cy: f32,
    cz: f32,
    hx: f32,
    hy: f32,
    hz: f32,
    joint: u16,
    color: [f32; 4],
    face_uvs: [[f32; 4]; 6], // [u0, v0, u1, v1] for +Y(front), -Y(back), +X(right), -X(left), +Z(top), -Z(bottom)
) {
    let faces: [([Vec3; 4], Vec3, usize); 6] = [
        // +Y Front
        ([Vec3::new(cx - hx, cy + hy, cz + hz), Vec3::new(cx + hx, cy + hy, cz + hz), Vec3::new(cx + hx, cy + hy, cz - hz), Vec3::new(cx - hx, cy + hy, cz - hz)], Vec3::new(0.0, 1.0, 0.0), 0),
        // -Y Back
        ([Vec3::new(cx + hx, cy - hy, cz + hz), Vec3::new(cx - hx, cy - hy, cz + hz), Vec3::new(cx - hx, cy - hy, cz - hz), Vec3::new(cx + hx, cy - hy, cz - hz)], Vec3::new(0.0, -1.0, 0.0), 1),
        // +X Right
        ([Vec3::new(cx + hx, cy + hy, cz + hz), Vec3::new(cx + hx, cy - hy, cz + hz), Vec3::new(cx + hx, cy - hy, cz - hz), Vec3::new(cx + hx, cy + hy, cz - hz)], Vec3::new(1.0, 0.0, 0.0), 2),
        // -X Left
        ([Vec3::new(cx - hx, cy - hy, cz + hz), Vec3::new(cx - hx, cy + hy, cz + hz), Vec3::new(cx - hx, cy + hy, cz - hz), Vec3::new(cx - hx, cy - hy, cz - hz)], Vec3::new(-1.0, 0.0, 0.0), 3),
        // +Z Top
        ([Vec3::new(cx - hx, cy - hy, cz + hz), Vec3::new(cx + hx, cy - hy, cz + hz), Vec3::new(cx + hx, cy + hy, cz + hz), Vec3::new(cx - hx, cy + hy, cz + hz)], Vec3::new(0.0, 0.0, 1.0), 4),
        // -Z Bottom
        ([Vec3::new(cx - hx, cy + hy, cz - hz), Vec3::new(cx + hx, cy + hy, cz - hz), Vec3::new(cx + hx, cy - hy, cz - hz), Vec3::new(cx - hx, cy - hy, cz - hz)], Vec3::new(0.0, 0.0, -1.0), 5),
    ];
    for (pts, norm, fi) in faces {
        let [u0, v0, u1, v1] = face_uvs[fi];
        let uvs = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
        let base = verts.len() as u32;
        for k in 0..4 {
            verts.push(SourceVert {
                pos: pts[k],
                norm,
                uv: uvs[k],
                color,
                joints: [joint, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn steve_skin_64x64() -> RgbaImage {
    let mut img = vec![0u8; 64 * 64 * 4];
    let mut fill = |x0: usize, y0: usize, w: usize, h: usize, c: [u8; 4]| {
        for y in y0..(y0 + h).min(64) {
            for x in x0..(x0 + w).min(64) {
                let i = (y * 64 + x) * 4;
                img[i..i + 4].copy_from_slice(&c);
            }
        }
    };
    let skin = [198, 150, 114, 255];
    let skin_dk = [176, 126, 94, 255];
    let hair = [58, 38, 22, 255];
    let beard = [74, 48, 28, 255];
    let eye_w = [245, 245, 248, 255];
    let eye_b = [72, 68, 178, 255];
    let shirt = [0, 168, 176, 255];
    let shirt_dk = [0, 140, 148, 255];
    let pants = [54, 58, 148, 255];
    let pants_dk = [42, 46, 122, 255];
    let shoe = [94, 94, 98, 255];

    // Base fill
    fill(0, 0, 64, 64, shirt);
    // Head layout: Front (8,8,8,8), Sides (0,8,8,8) & (16,8,8,8), Back (24,8,8,8), Top (8,0,8,8), Bottom (16,0,8,8)
    fill(0, 0, 32, 16, skin);
    fill(8, 0, 8, 8, hair); // top
    fill(24, 8, 8, 8, hair); // back
    fill(0, 8, 8, 3, hair); fill(0, 11, 2, 2, hair); // left side hair
    fill(16, 8, 8, 3, hair); fill(22, 11, 2, 2, hair); // right side hair
    fill(8, 8, 8, 2, hair); fill(8, 10, 1, 1, hair); fill(15, 10, 1, 1, hair); // bangs
    // Eyes & nose & goatee
    fill(9, 12, 1, 1, eye_w); fill(10, 12, 1, 1, eye_b);
    fill(13, 12, 1, 1, eye_b); fill(14, 12, 1, 1, eye_w);
    fill(11, 13, 2, 1, skin_dk);
    fill(10, 14, 4, 2, beard); fill(11, 14, 2, 1, skin_dk);

    // Torso block (16..40, 16..32)
    fill(16, 16, 24, 16, shirt);
    fill(20, 20, 8, 1, skin); fill(22, 21, 4, 1, skin); // V-neck collar
    fill(20, 31, 8, 1, shirt_dk); // hem

    // Arms (40..56, 16..32): top 4px cyan sleeve, bottom 8px skin
    fill(40, 16, 16, 8, shirt);
    fill(40, 24, 16, 8, skin);
    fill(44, 20, 4, 1, shirt_dk);

    // Legs (0..16, 16..32): blue jeans + grey shoes at bottom 2px
    fill(0, 16, 16, 14, pants);
    fill(4, 20, 4, 1, pants_dk);
    fill(0, 30, 16, 2, shoe);
    fill(8, 16, 4, 4, shoe);

    RgbaImage { width: 64, height: 64, rgba: img }
}

pub(crate) fn build_steve() -> Model {
    // Exact 1.82m ground-anchored Minecraft Steve (1 pixel = 1.82/32 = 0.056875 m).
    let px = 1.82f32 / 32.0;
    let leg_h = 12.0 * px; // 0.6825 m (Z = 0 .. 0.6825)
    let torso_h = 12.0 * px; // 0.6825 m (Z = 0.6825 .. 1.365)
    let head_h = 8.0 * px; // 0.455 m (Z = 1.365 .. 1.820)
    let uv = |x: f32, y: f32, w: f32, h: f32| [x / 64.0, y / 64.0, (x + w) / 64.0, (y + h) / 64.0];

    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let w = [1.0, 1.0, 1.0, 1.0];

    // Joint 0: Torso (8x4x12 px) centered at Z = leg_h + torso_h/2
    push_box(
        &mut verts, &mut indices, 0.0, 0.0, leg_h + torso_h * 0.5,
        4.0 * px, 2.0 * px, torso_h * 0.5, 0, w,
        [uv(20.0, 20.0, 8.0, 12.0), uv(32.0, 20.0, 8.0, 12.0), uv(28.0, 20.0, 4.0, 12.0), uv(16.0, 20.0, 4.0, 12.0), uv(20.0, 16.0, 8.0, 4.0), uv(28.0, 16.0, 8.0, 4.0)],
    );
    // Joint 1: Head (8x8x8 px) centered at Z = leg_h + torso_h + head_h/2
    push_box(
        &mut verts, &mut indices, 0.0, 0.0, leg_h + torso_h + head_h * 0.5,
        4.0 * px, 4.0 * px, head_h * 0.5, 1, w,
        [uv(8.0, 8.0, 8.0, 8.0), uv(24.0, 8.0, 8.0, 8.0), uv(16.0, 8.0, 8.0, 8.0), uv(0.0, 8.0, 8.0, 8.0), uv(8.0, 0.0, 8.0, 8.0), uv(16.0, 0.0, 8.0, 8.0)],
    );
    let arm_uv = [uv(44.0, 20.0, 4.0, 12.0), uv(52.0, 20.0, 4.0, 12.0), uv(48.0, 20.0, 4.0, 12.0), uv(40.0, 20.0, 4.0, 12.0), uv(44.0, 16.0, 4.0, 4.0), uv(48.0, 16.0, 4.0, 4.0)];
    // Joint 2: Left Arm (-X)
    push_box(&mut verts, &mut indices, -6.0 * px, 0.0, leg_h + torso_h * 0.5, 2.0 * px, 2.0 * px, torso_h * 0.5, 2, w, arm_uv);
    // Joint 3: Right Arm (+X)
    push_box(&mut verts, &mut indices, 6.0 * px, 0.0, leg_h + torso_h * 0.5, 2.0 * px, 2.0 * px, torso_h * 0.5, 3, w, arm_uv);

    let leg_uv = [uv(4.0, 20.0, 4.0, 12.0), uv(12.0, 20.0, 4.0, 12.0), uv(8.0, 20.0, 4.0, 12.0), uv(0.0, 20.0, 4.0, 12.0), uv(4.0, 16.0, 4.0, 4.0), uv(8.0, 16.0, 4.0, 4.0)];
    // Joint 4: Left Leg (-X)
    push_box(&mut verts, &mut indices, -2.0 * px, 0.0, leg_h * 0.5, 2.0 * px, 2.0 * px, leg_h * 0.5, 4, w, leg_uv);
    // Joint 5: Right Leg (+X)
    push_box(&mut verts, &mut indices, 2.0 * px, 0.0, leg_h * 0.5, 2.0 * px, 2.0 * px, leg_h * 0.5, 5, w, leg_uv);

    let part = DrawPart { index_start: 0, index_count: indices.len() as u32, tex_index: 1, point_filter: true, mat_class: MAT_CHARACTER };
    Model {
        name: "Minecraft Steve".into(),
        rig: RigKind::Articulated6,
        verts,
        indices,
        parts: vec![part],
        textures: vec![white_1x1(), steve_skin_64x64()],
        joints: Vec::new(),
        wheel_pivots: [Vec3::ZERO; 4],
        door_pivots: [Vec3::ZERO; 2],
        has_doors: [false; 2],
        height: 1.82,
        shadow_radius: 0.48,
    }
}

fn roblox_face_256x256() -> RgbaImage {
    let (w, h) = (256usize, 256usize);
    let mut img = vec![0u8; w * h * 4];
    for px in img.chunks_exact_mut(4) {
        px.copy_from_slice(&[245, 205, 48, 255]); // classic Roblox yellow #F5CD30
    }
    let mut set_dark = |x: i32, y: i32| {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            let i = (y as usize * w + x as usize) * 4;
            img[i..i + 4].copy_from_slice(&[24, 24, 28, 255]);
        }
    };
    // Crisp oval eyes on front quadrant (U in [0.25..0.75] -> x in [64..192])
    for &(ex, ey) in &[(104.0f32, 108.0f32), (152.0f32, 108.0f32)] {
        for y in 86..132 {
            for x in 86..170 {
                let dx = (x as f32 - ex) / 8.5;
                let dy = (y as f32 - ey) / 13.0;
                if dx * dx + dy * dy <= 1.0 {
                    set_dark(x, y);
                }
            }
        }
    }
    // Classic `:)` smile arc
    for y in 130..186 {
        for x in 84..172 {
            let dx = x as f32 - 128.0;
            let dy = y as f32 - 134.0;
            let r = (dx * dx + dy * dy).sqrt();
            if dy > 6.0 && (r - 29.0).abs() <= 4.2 && dx.abs() <= 27.0 {
                set_dark(x, y);
            }
        }
    }
    RgbaImage { width: w as u32, height: h as u32, rgba: img }
}

pub(crate) fn build_roblox_noob() -> Model {
    // Classic Roblox R6 proportions normalized to 1.82m (leg 0.72m, torso 0.72m, head 0.38m).
    let leg_h = 0.72f32;
    let torso_h = 0.72f32;
    let head_h = 0.38f32;
    let yellow = [0.96f32.powf(2.2), 0.80f32.powf(2.2), 0.19f32.powf(2.2), 1.0];
    let blue = [0.05f32.powf(2.2), 0.41f32.powf(2.2), 0.67f32.powf(2.2), 1.0];
    let green = [0.29f32.powf(2.2), 0.59f32.powf(2.2), 0.29f32.powf(2.2), 1.0];
    let unit_uv = [[0.0, 0.0, 1.0, 1.0]; 6];

    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let mut parts = Vec::new();

    // Part 0: Body/Limbs (solid vertex colors using white_1x1 tex 0)
    push_box(&mut verts, &mut indices, 0.0, 0.0, leg_h + torso_h * 0.5, 0.34, 0.17, torso_h * 0.5, 0, blue, unit_uv);
    push_box(&mut verts, &mut indices, -0.51, 0.0, leg_h + torso_h * 0.5, 0.16, 0.16, torso_h * 0.5, 2, yellow, unit_uv);
    push_box(&mut verts, &mut indices, 0.51, 0.0, leg_h + torso_h * 0.5, 0.16, 0.16, torso_h * 0.5, 3, yellow, unit_uv);
    push_box(&mut verts, &mut indices, -0.17, 0.0, leg_h * 0.5, 0.165, 0.17, leg_h * 0.5, 4, green, unit_uv);
    push_box(&mut verts, &mut indices, 0.17, 0.0, leg_h * 0.5, 0.165, 0.17, leg_h * 0.5, 5, green, unit_uv);
    parts.push(DrawPart { index_start: 0, index_count: indices.len() as u32, tex_index: 0, point_filter: false, mat_class: MAT_CHARACTER });

    // Part 1: Smooth 24-segment beveled cylinder head with `:)` face texture (tex 1)
    let head_idx_start = indices.len() as u32;
    let segs = 24usize;
    let z0 = leg_h + torso_h;
    let r_mid = 0.205f32;
    let rings: [(f32, f32, f32); 6] = [
        (0.00, 0.00, 1.00),
        (0.00, r_mid * 0.78, 0.96),
        (0.055, r_mid, 0.85),
        (head_h - 0.055, r_mid, 0.15),
        (head_h, r_mid * 0.78, 0.04),
        (head_h, 0.00, 0.00),
    ];
    let head_base = verts.len() as u32;
    for &(dz, rad, v_tex) in &rings {
        for s in 0..=segs {
            // Angle so s = segs/2 points straight +Y (front face -> U = 0.5!)
            let frac = s as f32 / segs as f32;
            let ang = (frac - 0.5) * std::f32::consts::TAU + std::f32::consts::FRAC_PI_2;
            let (sa, ca) = ang.sin_cos();
            let pos = Vec3::new(rad * ca, rad * sa, z0 + dz);
            let norm = if rad < 1e-4 {
                Vec3::new(0.0, 0.0, if dz < 0.01 { -1.0 } else { 1.0 })
            } else {
                Vec3::new(ca, sa, (dz - head_h * 0.5) * 0.6).norm_or(Vec3::new(0.0, 1.0, 0.0))
            };
            // Map front hemisphere (+Y) to U in [0.25..0.75] cleanly
            let u = 1.0 - frac;
            verts.push(SourceVert {
                pos,
                norm,
                uv: [u, v_tex],
                color: [1.0, 1.0, 1.0, 1.0],
                joints: [1, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }
    let row = (segs + 1) as u32;
    for r in 0..(rings.len() - 1) as u32 {
        for s in 0..segs as u32 {
            let a = head_base + r * row + s;
            let b = a + 1;
            let c = a + row;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    parts.push(DrawPart {
        index_start: head_idx_start,
        index_count: (indices.len() as u32) - head_idx_start,
        tex_index: 1,
        point_filter: false,
        mat_class: MAT_CHARACTER,
    });

    Model {
        name: "Roblox Noob R6".into(),
        rig: RigKind::Articulated6,
        verts,
        indices,
        parts,
        textures: vec![white_1x1(), roblox_face_256x256()],
        joints: Vec::new(),
        wheel_pivots: [Vec3::ZERO; 4],
        door_pivots: [Vec3::ZERO; 2],
        has_doors: [false; 2],
        height: 1.82,
        shadow_radius: 0.48,
    }
}

// --- Twist-Aware Shortest-Arc GPU Skinning Matrices & Procedural Fallback ---

pub(crate) struct LivePose {
    pub entity_right: Vec3,
    pub entity_fwd: Vec3,
    pub entity_up: Vec3,
    pub entity_pos: Vec3,
    /// Ground-anchored feet world Z (already includes `char_z_offset`).
    pub feet_z: f32,
    pub scale: f32,
    pub speed: f32,
    pub in_air: bool,
    /// Action bitmask from `Cron.asi`: bit 0 = armed/aiming, bit 1 = phone/prop, bit 2 = melee combat.
    pub action_mask: u32,
    pub phase: f32,
    /// Entity-local live bone positions read from GTA VI `crSkeleton` (`None` if unavailable).
    pub bones_local: [Option<Vec3>; JOINT_COUNT],
}

impl LivePose {
    fn dir_local(&self, a: usize, b: usize) -> Option<Vec3> {
        let pa = self.bones_local[a]?;
        let pb = self.bones_local[b]?;
        let d = pb.sub(pa);
        (d.len() > 0.02).then(|| d.norm_or(Vec3::new(0.0, 0.0, -1.0)))
    }

    /// Computes live horizontal yaw twist (radians around +Z, 0 = facing entity_fwd) from a
    /// left->right bone pair (`lt -> rt` for pelvis, `la -> ra` for chest/shoulders).
    fn line_yaw(&self, left_j: usize, right_j: usize, min_span: f32, max_rad: f32) -> Option<f32> {
        let l = self.bones_local[left_j]?;
        let r = self.bones_local[right_j]?;
        let v = r.sub(l);
        let span = (v.x * v.x + v.y * v.y).sqrt();
        if span > min_span {
            Some(v.y.atan2(v.x).clamp(-max_rad, max_rad))
        } else {
            None
        }
    }
}

/// Evaluates up to `MAX_GPU_BONES` world-space skinning matrices for `model` into `out_mats`
/// (zero per-vertex CPU skinning!), anchoring XY to live `SKEL_Pelvis` and applying live
/// hip + shoulder yaw twist so melee punches, kicks, phone use, and gun aiming match Jason 1:1.
/// Returns the grounded world origin (used for the contact shadow disc).
pub(crate) fn evaluate_character_bones(
    model: &Model,
    pose: &LivePose,
    dt: f32,
    smooth_state: &mut Vec<Quat>,
    out_mats: &mut [Mat4; MAX_GPU_BONES],
) -> Vec3 {
    // Anchor horizontal root XY to Jason's live `SKEL_Pelvis` with smooth clamping
    // (eliminates the ~19 cm offset AND prevents hard snaps during jumps/vaults!).
    let pelvis_xy_world = if let Some(pel) = pose.bones_local[J_PELVIS] {
        pose.entity_right
            .scale(pel.x.clamp(-0.55, 0.55))
            .add(pose.entity_fwd.scale(pel.y.clamp(-0.55, 0.55)))
    } else {
        Vec3::ZERO
    };
    let root_origin = Vec3::new(
        pose.entity_pos.x + pelvis_xy_world.x,
        pose.entity_pos.y + pelvis_xy_world.y,
        pose.feet_z,
    );
    let root_world = Mat4::from_basis(
        pose.entity_right.scale(pose.scale),
        pose.entity_fwd.scale(pose.scale),
        pose.entity_up.scale(pose.scale),
        root_origin,
    );

    let busy_hands = (pose.action_mask & 7) != 0;
    let in_melee = (pose.action_mask & 4) != 0;
    let veh_trans = (pose.action_mask & 8) != 0;
    let has_live_bones = pose.bones_local[J_PELVIS].is_some();
    // Smooth natural rotational slerp so transitions, jumps, and combat punches carry weight
    // instead of looking twitchy or overly fast (root XY still tracks zero-lag directly).
    let smooth_hz = if has_live_bones {
        if in_melee || busy_hands { 34.0 } else { 24.0 }
    } else {
        20.0
    };
    let smooth_alpha = (1.0 - (-dt.clamp(0.001, 0.1) * smooth_hz).exp()).clamp(0.16, 0.72);

    // Tighter anatomical yaw caps prevent shirt/shoulder wing stretching during car enter/exit
    // and keep thighs/knees aligned cleanly with the stride direction.
    let max_hip_yaw = if veh_trans { 0.45 } else { 0.78 };
    let max_chest_twist = if veh_trans { 0.40 } else { 0.68 };
    let hip_yaw = pose.line_yaw(J_L_THIGH, J_R_THIGH, 0.06, max_hip_yaw).unwrap_or(0.0);
    let shoulder_yaw = pose.line_yaw(J_L_UPPERARM, J_R_UPPERARM, 0.12, 1.10).unwrap_or(hip_yaw);
    let pelvis_twist = hip_yaw * 0.55;
    let chest_twist = (shoulder_yaw - pelvis_twist).clamp(-max_chest_twist, max_chest_twist);

    match model.rig {
        RigKind::Rigid | RigKind::Vehicle4Wheel => {
            out_mats[0] = root_world;
        }
        RigKind::Articulated6 => {
            let swing = pose.phase.sin() * (pose.speed / 5.5).clamp(0.0, 1.0) * 0.72;
            let bob = if pose.in_air { 0.0 } else { pose.phase.sin().abs() * (pose.speed / 6.0).clamp(0.0, 1.0) * 0.04 };
            let torso_yaw = Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), shoulder_yaw * 0.75);
            let torso_tilt = pose
                .dir_local(J_PELVIS, J_SPINE4)
                .map(|d| Quat::IDENTITY.slerp(Quat::from_to_clamped(Vec3::new(0.0, 0.0, 1.0), d, 0.40), 0.55))
                .unwrap_or(Quat::IDENTITY)
                .mul(torso_yaw);
            let head_rot = pose
                .dir_local(J_NECK, J_HEAD)
                .map(|mut d| {
                    d.y -= 0.18;
                    Quat::from_to_clamped(Vec3::new(0.0, 0.0, 1.0), d.norm_or(Vec3::new(0.0, 0.0, 1.0)), 0.48)
                })
                .unwrap_or(Quat::IDENTITY);

            let down = Vec3::new(0.0, 0.0, -1.0);
            let aim_or_swing = |a: usize, b: usize, fallback_pitch: f32, max_a: f32| -> Quat {
                if let Some(d) = pose.dir_local(a, b) {
                    Quat::from_to_clamped(down, d, max_a)
                } else {
                    Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), fallback_pitch)
                }
            };

            let target_rots = [
                torso_tilt,
                head_rot,
                aim_or_swing(J_L_UPPERARM, J_L_FOREARM, -swing, 1.85),
                aim_or_swing(J_R_UPPERARM, J_R_FOREARM, swing, 1.85),
                aim_or_swing(J_L_THIGH, J_L_CALF, swing * 0.9, 1.40),
                aim_or_swing(J_R_THIGH, J_R_CALF, -swing * 0.9, 1.40),
            ];
            if smooth_state.len() != 6 {
                smooth_state.clear();
                smooth_state.extend_from_slice(&target_rots);
            } else {
                for i in 0..6 {
                    smooth_state[i] = smooth_state[i].slerp(target_rots[i], smooth_alpha);
                }
            }

            let hip_z = 0.70f32;
            let sh_z = 1.32f32;
            let neck_z = 1.38f32;
            let pivots = [
                Vec3::new(0.0, 0.0, hip_z),
                Vec3::new(0.0, 0.0, neck_z),
                Vec3::new(-0.34, 0.0, sh_z),
                Vec3::new(0.34, 0.0, sh_z),
                Vec3::new(-0.14, 0.0, hip_z),
                Vec3::new(0.14, 0.0, hip_z),
            ];
            for i in 0..6 {
                let piv = pivots[i];
                let local_rot = Mat4::from_trs(piv.add(Vec3::new(0.0, 0.0, bob)), smooth_state[i], Vec3::new(1.0, 1.0, 1.0))
                    .mul(Mat4::from_trs(piv.scale(-1.0), Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0)));
                out_mats[i] = root_world.mul(local_rot);
            }
        }
        RigKind::SkinnedGlb => {
            let n = model.joints.len().min(MAX_GPU_BONES);
            if smooth_state.len() != n {
                smooth_state.clear();
                smooth_state.resize(n, Quat::IDENTITY);
            }
            let mut posed_rot = [Quat::IDENTITY; MAX_GPU_BONES];
            let mut posed_pos = [Vec3::ZERO; MAX_GPU_BONES];

            let swing = pose.phase.sin() * (pose.speed / 5.5).clamp(0.0, 1.0) * 0.62;
            let proc_dir = |pair: (usize, usize)| -> Option<Vec3> {
                let p = match pair {
                    (J_L_UPPERARM, J_L_FOREARM) => -swing,
                    (J_R_UPPERARM, J_R_FOREARM) => swing,
                    (J_L_THIGH, J_L_CALF) => swing * 0.85,
                    (J_R_THIGH, J_R_CALF) => -swing * 0.85,
                    _ => return None,
                };
                Some(Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), p).rotate(Vec3::new(0.0, 0.0, -1.0)))
            };

            let mut done = [false; MAX_GPU_BONES];
            for _pass in 0..n {
                let mut progress = false;
                for ji in 0..n {
                    if done[ji] {
                        continue;
                    }
                    let j = &model.joints[ji];
                    if let Some(p) = j.parent
                        && p < n
                        && !done[p]
                    {
                        continue;
                    }
                    let (base_rot, base_pos) = if let Some(p) = j.parent
                        && p < n
                    {
                        let pr = posed_rot[p];
                        let offset = j.rest_pos.sub(model.joints[p].rest_pos);
                        (pr, posed_pos[p].add(pr.rotate(offset)))
                    } else {
                        (Quat::IDENTITY, j.rest_pos)
                    };

                    let low = j.name.to_ascii_lowercase();
                    // Apply real hip/chest yaw twist across Hips -> Spine -> Spine2 so punches,
                    // kicks, hooks, and weapon stances twist Recep's torso naturally!
                    let yaw_twist = if j.is_hips {
                        Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), pelvis_twist)
                    } else if low.contains("spine2") || low.contains("chest") || low.contains("spine4") {
                        Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), chest_twist * 0.55)
                    } else if low.contains("spine") {
                        Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), chest_twist * 0.45)
                    } else if low.contains("head") {
                        // Subtle counter-yaw keeps Recep looking forward toward target during torso wind-up!
                        Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), -chest_twist * 0.35)
                    } else {
                        Quat::IDENTITY
                    };

                    let mut target_delta = yaw_twist;
                    // Scapulohumeral rhythm: the clavicle/shoulder bone follows ~30% of the live
                    // upper-arm swing away from its rest direction, so the deltoid cap lifts with the
                    // arm instead of collapsing (the child arm still aims at the exact world target).
                    let is_clav = j.gta_pair.is_none() && (low.contains("shoulder") || low.contains("clavicle"));
                    if is_clav {
                        let is_l = low.contains("left") || low.starts_with("l_") || low.ends_with("_l") || low.ends_with(".l");
                        let pair = if is_l { (J_L_UPPERARM, J_L_FOREARM) } else { (J_R_UPPERARM, J_R_FOREARM) };
                        let arm_rest = model.joints[..n]
                            .iter()
                            .find(|c| c.parent == Some(ji) && c.gta_pair == Some(pair))
                            .and_then(|c| c.rest_dir);
                        if let (Some(arm_rest), Some(live)) = (arm_rest, pose.dir_local(pair.0, pair.1)) {
                            let cur = base_rot.rotate(arm_rest);
                            let raw = Quat::from_to_clamped(cur, live, 1.9);
                            target_delta = Quat::IDENTITY.slerp(raw, 0.30);
                        }
                    }
                    if let (Some(rest_dir), Some(pair)) = (j.rest_dir, j.gta_pair)
                        && j.aim_weight > 0.01
                    {
                        let cur_dir = yaw_twist.mul(base_rot).rotate(rest_dir);
                        // For the torso axis `(J_PELVIS, J_SPINE4)`, use shoulder midpoint instead of
                        // raw `SKEL_Spine4` (which sits ~7.2 cm behind chest center on Jason's spine
                        // and tilted Recep's chest/head ~18 deg backward behind Jason!).
                        let live_target = if pair == (J_PELVIS, J_SPINE4) {
                            if let (Some(pel), Some(la), Some(ra)) = (
                                pose.bones_local[J_PELVIS],
                                pose.bones_local[J_L_UPPERARM],
                                pose.bones_local[J_R_UPPERARM],
                            ) {
                                let mid_sh = la.add(ra).scale(0.5);
                                let mut d = mid_sh.sub(pel);
                                d.y += 0.036; // neutral standing alignment -> 0 deg vertical
                                let len = d.len();
                                if len > 0.05 { Some(d.scale(1.0 / len)) } else { pose.dir_local(pair.0, pair.1) }
                            } else {
                                pose.dir_local(pair.0, pair.1)
                            }
                        } else {
                            pose.dir_local(pair.0, pair.1)
                        };
                        if let Some(mut target_dir) = live_target.or_else(|| proc_dir(pair)) {
                            // Compensate Jason's neutral ~11 deg forward head-neck posture so Recep
                            // holds his head naturally upright when standing instead of bowing down.
                            if pair == (J_NECK, J_HEAD) {
                                target_dir.y -= 0.18;
                                target_dir = target_dir.norm_or(cur_dir);
                            }
                            // Gentle outward arm clearance ONLY when idle/walking unarmed; disabled
                            // during guns, smartphone, held props, and melee combat!
                            if !busy_hands {
                                if pair == (J_L_UPPERARM, J_L_FOREARM) && target_dir.x > -0.10 {
                                    target_dir.x = (target_dir.x - 0.07).max(-0.42);
                                    target_dir = target_dir.norm_or(cur_dir);
                                } else if pair == (J_R_UPPERARM, J_R_FOREARM) && target_dir.x < 0.10 {
                                    target_dir.x = (target_dir.x + 0.07).min(0.42);
                                    target_dir = target_dir.norm_or(cur_dir);
                                }
                            }
                            // Prevent backward shoulder hyperextension (e.g. car exit hand reaching
                            // back onto roof/seat, which stretched the striped shirt sleeve into a wing!).
                            let is_upper_arm = matches!(pair, (J_L_UPPERARM, J_L_FOREARM) | (J_R_UPPERARM, J_R_FOREARM));
                            if is_upper_arm {
                                let chest_fwd = base_rot.rotate(Vec3::new(0.0, 1.0, 0.0));
                                let back_dot = target_dir.dot(chest_fwd);
                                let min_fwd = if veh_trans { -0.22 } else { -0.45 };
                                if back_dot < min_fwd {
                                    target_dir = target_dir
                                        .add(chest_fwd.scale(min_fwd - back_dot))
                                        .norm_or(cur_dir);
                                }
                            }
                            let eff_w = if busy_hands
                                && matches!(
                                    pair,
                                    (J_L_UPPERARM, J_L_FOREARM)
                                        | (J_L_FOREARM, J_L_HAND)
                                        | (J_R_UPPERARM, J_R_FOREARM)
                                        | (J_R_FOREARM, J_R_HAND)
                                ) {
                                0.97
                            } else if veh_trans && is_upper_arm {
                                0.65
                            } else {
                                j.aim_weight
                            };
                            let eff_max = if veh_trans && is_upper_arm {
                                j.max_swing_rad.min(1.15)
                            } else if !busy_hands && is_upper_arm {
                                j.max_swing_rad.min(1.55)
                            } else {
                                j.max_swing_rad
                            };
                            let raw_swing = Quat::from_to_clamped(cur_dir, target_dir, eff_max);
                            let weighted_swing = Quat::IDENTITY.slerp(raw_swing, eff_w);
                            target_delta = weighted_swing.mul(yaw_twist);
                        }
                    }

                    let clav_alpha = if is_clav { (smooth_alpha * 0.65).clamp(0.10, 0.48) } else { smooth_alpha };
                    smooth_state[ji] = smooth_state[ji].slerp(target_delta, clav_alpha);
                    let final_rot = smooth_state[ji].mul(base_rot);
                    posed_rot[ji] = final_rot;
                    posed_pos[ji] = base_pos;

                    let local_skin = Mat4::from_trs(base_pos, final_rot, Vec3::new(1.0, 1.0, 1.0))
                        .mul(Mat4::from_trs(j.rest_pos.scale(-1.0), Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0)));
                    out_mats[ji] = root_world.mul(local_skin);
                    done[ji] = true;
                    progress = true;
                }
                if !progress {
                    break;
                }
            }
        }
    }
    root_origin
}

/// Evaluates GPU skinning matrices for a character seated cleanly in the Fiat 126 Bis driver's seat.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_character_seated_bones(
    model: &Model,
    veh_right: Vec3,
    veh_fwd: Vec3,
    veh_up: Vec3,
    veh_origin: Vec3,
    veh_scale: f32,
    steer_rad: f32,
    out_mats: &mut [Mat4; MAX_GPU_BONES],
) {
    // Full adult scale inside the compact Fiat 126 Bis cabin: head sits ~5 cm below
    // the 1.25 m headliner, shoulders fill the driver's window, boots stay inside footwell!
    let seat_scale = 0.96 * veh_scale;
    let seat_local = Vec3::new(-0.32 * veh_scale, -0.14 * veh_scale, -0.54 * veh_scale);
    let seat_world_origin = veh_origin
        .add(veh_right.scale(seat_local.x))
        .add(veh_fwd.scale(seat_local.y))
        .add(veh_up.scale(seat_local.z));
    let root_world = Mat4::from_basis(
        veh_right.scale(seat_scale),
        veh_fwd.scale(seat_scale),
        veh_up.scale(seat_scale),
        seat_world_origin,
    );

    let turn = steer_rad.clamp(-0.6, 0.6);
    if model.rig != RigKind::SkinnedGlb {
        for m in out_mats.iter_mut().take(6) {
            *m = root_world;
        }
        return;
    }

    let n = model.joints.len().min(MAX_GPU_BONES);
    let mut posed_rot = [Quat::IDENTITY; MAX_GPU_BONES];
    let mut posed_pos = [Vec3::ZERO; MAX_GPU_BONES];
    let mut done = [false; MAX_GPU_BONES];

    for _pass in 0..n {
        let mut progress = false;
        for ji in 0..n {
            if done[ji] {
                continue;
            }
            let j = &model.joints[ji];
            if let Some(p) = j.parent
                && p < n
                && !done[p]
            {
                continue;
            }
            let (base_rot, base_pos) = if let Some(p) = j.parent
                && p < n
            {
                let pr = posed_rot[p];
                let offset = j.rest_pos.sub(model.joints[p].rest_pos);
                (pr, posed_pos[p].add(pr.rotate(offset)))
            } else {
                (Quat::IDENTITY, j.rest_pos)
            };

            let low = j.name.to_ascii_lowercase();
            let is_left = low.contains("left") || low.starts_with("l_");
            let is_right = low.contains("right") || low.starts_with("r_");
            let local_delta = if low.contains("upleg") || low.contains("thigh") {
                Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), 1.72)
            } else if (low.contains("leg") || low.contains("calf")) && !low.contains("upleg") {
                Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), -0.65)
            } else if low.contains("forearm") || low.contains("lowerarm") {
                let yaw = if is_left { -0.28 } else { 0.28 };
                Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), yaw)
                    .mul(Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), 0.35))
            } else if low.contains("arm") && !low.contains("shoulder") {
                let lift = 1.08 + if is_left { -turn * 0.32 } else { turn * 0.32 };
                let inward = if is_left { -0.18 } else if is_right { 0.18 } else { 0.0 };
                Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), inward)
                    .mul(Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), lift))
            } else if low.contains("head") {
                Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), turn * 0.45)
            } else if low.contains("spine") {
                Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), -0.10)
            } else {
                Quat::IDENTITY
            };

            let final_rot = local_delta.mul(base_rot);
            posed_rot[ji] = final_rot;
            posed_pos[ji] = base_pos;
            let local_skin = Mat4::from_trs(base_pos, final_rot, Vec3::new(1.0, 1.0, 1.0))
                .mul(Mat4::from_trs(j.rest_pos.scale(-1.0), Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0)));
            out_mats[ji] = root_world.mul(local_skin);
            done[ji] = true;
            progress = true;
        }
        if !progress {
            break;
        }
    }
}

pub(crate) struct VehicleAnim {
    pub right: Vec3,
    pub fwd: Vec3,
    pub up: Vec3,
    pub pos: Vec3,
    pub scale: f32,
    pub z_offset: f32,
    /// Dynamic distance from `CVehicle` origin down to tire bottom (meters).
    pub ground_offset: f32,
    pub wheel_spin_rad: f32,
    pub steer_rad: f32,
    pub door_fl: f32,
    pub door_fr: f32,
    pub body_pitch: f32,
    pub body_roll: f32,
}

/// Evaluates GPU transform matrices (`out_mats[0..7]`) for a vehicle (Body, 4 wheels, 2 A-pillar doors)
/// with live wheel spin, steering, door swings, and suspension pitch/roll. Returns grounded chassis origin.
pub(crate) fn evaluate_vehicle_bones(model: &Model, anim: &VehicleAnim, out_mats: &mut [Mat4; MAX_GPU_BONES]) -> Vec3 {
    let gnd = if anim.ground_offset.is_finite() && anim.ground_offset > 0.12 && anim.ground_offset < 1.6 {
        anim.ground_offset
    } else {
        0.38
    };
    let origin = anim.pos.add(anim.up.scale(-gnd + anim.z_offset));
    let world = Mat4::from_basis(
        anim.right.scale(anim.scale),
        anim.fwd.scale(anim.scale),
        anim.up.scale(anim.scale),
        origin,
    );

    if model.rig != RigKind::Vehicle4Wheel {
        out_mats[0] = world;
        return origin;
    }

    let susp_piv = Vec3::new(0.0, 0.0, 0.45);
    let q_susp = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), anim.body_pitch.clamp(-0.07, 0.07))
        .mul(Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), anim.body_roll.clamp(-0.08, 0.08)));
    let body_local = Mat4::from_trs(susp_piv, q_susp, Vec3::new(1.0, 1.0, 1.0))
        .mul(Mat4::from_trs(susp_piv.scale(-1.0), Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0)));
    let body_world = world.mul(body_local);

    for m in out_mats.iter_mut().take(7) {
        *m = body_world;
    }
    let q_spin = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), -anim.wheel_spin_rad);
    let q_steer = Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), anim.steer_rad.clamp(-0.55, 0.55));
    for wi in 0..4 {
        let piv = model.wheel_pivots[wi];
        let q = if wi < 2 { q_steer.mul(q_spin) } else { q_spin };
        let local_w = Mat4::from_trs(piv, q, Vec3::new(1.0, 1.0, 1.0))
            .mul(Mat4::from_trs(piv.scale(-1.0), Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0)));
        out_mats[wi + 1] = world.mul(local_w);
    }
    let door_angles = [
        -anim.door_fl.clamp(0.0, 1.0) * 1.08,
        anim.door_fr.clamp(0.0, 1.0) * 1.08,
    ];
    for di in 0..2 {
        if model.has_doors[di] {
            let piv = model.door_pivots[di];
            let q = Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), door_angles[di]);
            let local_d = Mat4::from_trs(piv, q, Vec3::new(1.0, 1.0, 1.0))
                .mul(Mat4::from_trs(piv.scale(-1.0), Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0)));
            out_mats[5 + di] = body_world.mul(local_d);
        }
    }
    origin
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steve_and_roblox_builders_are_grounded_and_valid() {
        for m in [build_steve(), build_roblox_noob()] {
            assert!(!m.verts.is_empty());
            assert!(!m.indices.is_empty());
            assert_eq!(m.rig, RigKind::Articulated6);
            let zmin = m.verts.iter().map(|v| v.pos.z).fold(f32::MAX, f32::min);
            let zmax = m.verts.iter().map(|v| v.pos.z).fold(f32::MIN, f32::max);
            assert!(zmin.abs() < 0.01, "{} zmin={zmin}", m.name);
            assert!((zmax - 1.82).abs() < 0.03, "{} zmax={zmax}", m.name);
            assert!(m.textures.len() >= 2);
            let gv = GpuSourceVert::from_source(&m.verts[0]);
            let wsum: u32 = gv.weights.iter().map(|&b| u32::from(b)).sum();
            assert_eq!(wsum, 255);
        }
    }

    #[test]
    fn shortest_arc_clamps_without_nan_on_antiparallel_vectors() {
        let q = Quat::from_to_clamped(Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 1.0), 1.2);
        let r = q.rotate(Vec3::new(0.0, 0.0, -1.0));
        assert!(r.x.is_finite() && r.y.is_finite() && r.z.is_finite());
        assert!((r.len() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn loads_local_fiat_and_recep_glbs_and_verifies_melee_twist() {
        let fiat = Path::new(r"X:\larp\mods\Cron\vehicles\fiat_126_bis.glb");
        if fiat.exists() {
            let m = load_glb(fiat, true).expect("fiat_126_bis.glb must load");
            assert_eq!(m.rig, RigKind::Vehicle4Wheel);
            assert_eq!(m.has_doors, [true, true], "expected separated Door_FL and Door_FR");
            assert!(m.verts.len() > 1_000);
            assert!(m.textures.len() >= 2, "expected embedded license plate PNG");
            assert!(m.parts.iter().any(|p| p.mat_class == MAT_CAR_PAINT));
            assert!(m.parts.iter().any(|p| p.mat_class == MAT_CAR_GLASS));
            assert!(m.parts.iter().any(|p| p.mat_class == MAT_CAR_CHROME));
            assert!(m.parts.iter().any(|p| p.mat_class == MAT_CAR_RUBBER));
            assert!(m.parts.iter().any(|p| p.mat_class == MAT_CAR_HEADLIGHT));
            assert!(m.parts.iter().any(|p| p.mat_class == MAT_CAR_TAILLIGHT));
            let zmin = m.verts.iter().map(|v| v.pos.z).fold(f32::MAX, f32::min);
            assert!(zmin.abs() < 0.01);
        }
        let recep = Path::new(r"X:\larp\mods\Cron\models\recep_ivedik.glb");
        if recep.exists() {
            let m = load_glb(recep, false).expect("recep_ivedik.glb must load");
            assert_eq!(m.rig, RigKind::SkinnedGlb);
            assert!(m.joints.len() >= 15 && m.joints.len() <= MAX_GPU_BONES);
            assert!(m.textures.len() >= 2, "expected embedded albedo PNG");
            for j in &m.joints {
                let low = j.name.to_ascii_lowercase();
                if low == "hips" || low == "spine" || low == "spine2" || low == "neck" || low == "head" {
                    let rd = j.rest_dir.expect("axial joint must have rest_dir");
                    assert!(rd.z > 0.95, "joint {} rest_dir={rd:?} must point +Z", j.name);
                }
            }
            // Simulate a live GTA VI melee right-hook punch with pelvis +0.19m forward & 45 deg chest twist!
            let mut bones = [None; JOINT_COUNT];
            bones[J_PELVIS] = Some(Vec3::new(-0.01, 0.19, 0.05));
            bones[J_SPINE4] = Some(Vec3::new(-0.01, 0.21, 0.35));
            bones[J_NECK] = Some(Vec3::new(-0.01, 0.23, 0.50));
            bones[J_HEAD] = Some(Vec3::new(-0.01, 0.27, 0.65));
            bones[J_L_THIGH] = Some(Vec3::new(-0.10, 0.17, -0.04));
            bones[J_R_THIGH] = Some(Vec3::new(0.10, 0.22, -0.04));
            // Shoulders twisted +45 deg CCW (right shoulder forward, left shoulder back)
            bones[J_L_UPPERARM] = Some(Vec3::new(-0.14, 0.08, 0.48));
            bones[J_R_UPPERARM] = Some(Vec3::new(0.14, 0.36, 0.48));
            bones[J_R_FOREARM] = Some(Vec3::new(0.10, 0.62, 0.52));
            bones[J_R_HAND] = Some(Vec3::new(-0.08, 0.80, 0.54));

            let pose = LivePose {
                entity_right: Vec3::new(1.0, 0.0, 0.0),
                entity_fwd: Vec3::new(0.0, 1.0, 0.0),
                entity_up: Vec3::new(0.0, 0.0, 1.0),
                entity_pos: Vec3::new(10.0, 20.0, 1.0),
                feet_z: 0.0,
                scale: 1.0,
                speed: 0.5,
                in_air: false,
                action_mask: 4, // melee combat!
                phase: 0.0,
                bones_local: bones,
            };
            let mut smooth = Vec::new();
            let mut mats = [Mat4::IDENTITY; MAX_GPU_BONES];
            let mut root = Vec3::ZERO;
            for _ in 0..10 {
                root = evaluate_character_bones(&m, &pose, 0.033, &mut smooth, &mut mats);
            }
            // Root XY must anchor to pelvis.xy!
            assert!((root.y - 20.19).abs() < 0.01, "expected root anchored to pelvis.y, got {root:?}");
            // Spine2 right-axis (+X) must twist forward (+Y) during the melee hook!
            let sp2_idx = m.joints.iter().position(|j| j.name.eq_ignore_ascii_case("Spine2")).unwrap();
            let sp2_right = mats[sp2_idx].transform_dir(Vec3::new(1.0, 0.0, 0.0));
            assert!(sp2_right.y > 0.35, "expected Spine2 yaw twist during melee hook, got {sp2_right:?}");
        }
    }
}
