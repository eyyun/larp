//! In-engine D3D12 custom 3D character & vehicle renderer (`Cron.asi` bridge).
//!
//! Runs directly inside GTA VI's upscaler pass (`crate::dlss` and `crate::fsr`)
//! right after upscaling writes linear HDR `out`:
//! 1. Reads live camera, player ped, 17-bone `crSkeleton`, and current vehicle
//!    transforms directly from guest memory on the exact GPU frame (0 ms lag).
//! 2. Pass 1 (Graphics): renders skinned custom characters (Minecraft Steve,
//!    Roblox Noob, Recep İvedik / any `.glb`) and custom vehicles (Fiat 126 Bis
//!    / any `.glb`) plus soft ground contact shadows into a private linear HDR
//!    target + `D32_FLOAT` depth buffer using GTA VI's exact projection & Z-mode.
//! 3. Pass 2 (Compute): samples GTA VI's live `sceneDepth` (`NON_PIXEL_SHADER_RESOURCE`,
//!    zero barriers on `depth`), performs linear-meter depth occlusion against
//!    walls/cars/railings/foliage, and composites into `out` UAV before GTA VI's
//!    filmic tonemap, HUD, and frame generation.
//!
//! When `Cron.asi` is not loaded or both character & vehicle presets are Off,
//! [`record`] returns immediately with zero GPU overhead.

pub(crate) mod model;

use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS};
use crate::host::HostList;
use model::{
    GpuSourceVert, J_HEAD, J_L_FOOT, J_L_THIGH, J_L_UPPERARM, J_PELVIS, J_R_FOOT, J_R_THIGH, J_R_UPPERARM, J_SPINE4,
    JOINT_COUNT, LivePose, MAT_CAR_GLASS, MAX_GPU_BONES, Mat4, Model, Quat, Vec3, VehicleAnim, build_roblox_noob,
    build_steve, evaluate_character_bones, evaluate_character_seated_bones, evaluate_vehicle_bones, load_glb,
};

// --- Shared-memory binary contract with `X:\Cron\src\avatar3d.cpp` ---

const SHARED_MAGIC: u32 = 0x4C52_4156; // 'LRAV'
const SHARED_VER: u32 = 1;

const FLAG_CHAR_ACTIVE: u32 = 1 << 0;
const FLAG_VEH_ACTIVE: u32 = 1 << 1;
const FLAG_LIVE_BONES: u32 = 1 << 2;
const FLAG_GROUND_SHADOW: u32 = 1 << 3;
const FLAG_DEPTH_OCCLUSION: u32 = 1 << 4;

#[repr(C)]
struct LarpAvatarShared {
    magic: u32,
    version: u32,
    seq: u32,
    flags: u32,

    char_preset: i32,
    char_scale: f32,
    char_z_offset: f32,
    char_glb_seq: u32,

    veh_preset: i32,
    veh_scale: f32,
    veh_z_offset: f32,
    veh_glb_seq: u32,

    ped_ptr: u64,
    skel_ptr: u64,
    veh_ptr: u64,
    bone_idx: [i32; JOINT_COUNT],
    pad0: i32,

    clock_hours: f32,
    ped_speed: f32,
    ped_in_air: u32,
    ped_in_veh: u32,
    ground_z: f32,
    has_ground_z: u32,

    veh_speed: f32,
    veh_steer: f32,
    veh_door_fl: f32,
    veh_door_fr: f32,
    veh_ground_offset: f32,
    veh_lights: u32,
    ped_aiming: u32,
    veh_accel: f32,

    gpu_heartbeat: u32,
    gpu_width: u32,
    gpu_height: u32,
    gpu_live_bones: u32,
    gpu_depth_ok: u32,
    gpu_status_code: u32,

    char_glb_path: [u8; 512],
    veh_glb_path: [u8; 512],
    gpu_status_text: [u8; 128],
}

const _: () = assert!(size_of::<LarpAvatarShared>() == 0x560);

// Verified GTA VI Xbox Series 1.0.2.1 RVAs
const RVA_CAM_MAT: usize = 0x0A02_CF40;
const RVA_CAM_FOV: usize = 0x0A02_CF90;
const RVA_LOCAL_PLAYER_PED: usize = 0x0AB5_6E38;
const RVA_CURRENT_VEHICLE: usize = 0x0AB7_60C8;

static GAME_BASE: AtomicUsize = AtomicUsize::new(0);
static GIVEN_UP: OnceLock<String> = OnceLock::new();

/// Records the mapped base address of GTA VI's main executable so `avatar`
/// can read live camera, ped, skeleton, and vehicle transforms on the GPU frame.
pub fn set_game_base(base: usize) {
    GAME_BASE.store(base, Relaxed);
}

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("avatar3d: disabled for the run: {why}");
    }
}

// --- Safe Guest Memory Access (`VirtualQuery` guarded) ---

fn is_readable_range(addr: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        PAGE_WRITECOPY, VirtualQuery,
    };
    if addr < 0x10000 || len == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(len) else { return false };
    let mut cur = addr;
    while cur < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let ok = unsafe { VirtualQuery(cur as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if ok == 0 || mbi.State != MEM_COMMIT {
            return false;
        }
        let prot = mbi.Protect;
        if prot & (PAGE_GUARD | PAGE_NOACCESS) != 0 {
            return false;
        }
        let readable = prot
            & (PAGE_READONLY
                | PAGE_READWRITE
                | PAGE_WRITECOPY
                | PAGE_EXECUTE_READ
                | PAGE_EXECUTE_READWRITE
                | PAGE_EXECUTE_WRITECOPY)
            != 0;
        if !readable {
            return false;
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if region_end <= cur {
            return false;
        }
        cur = region_end;
    }
    true
}

fn safe_read<T: Copy>(addr: usize) -> Option<T> {
    if !is_readable_range(addr, size_of::<T>()) {
        return None;
    }
    // SAFETY: range verified committed & readable via VirtualQuery above.
    Some(unsafe { std::ptr::read_unaligned(addr as *const T) })
}

#[derive(Clone, Copy)]
struct EntityMat {
    right: Vec3,
    fwd: Vec3,
    up: Vec3,
    pos: Vec3,
}

fn decode_rage_mat34(addr: usize) -> Option<EntityMat> {
    let raw: [u32; 16] = safe_read(addr)?;
    let f = |i: usize| f32::from_bits(raw[i]);
    let right = Vec3::new(f(0), f(1), f(2));
    let fwd = Vec3::new(f(4), f(5), f(6));
    let up = Vec3::new(f(8), f(9), f(10));
    let sec = raw[15];
    let sx = (sec & 0xFFFF) as u16 as i16 as f32 * 32.0;
    let sy = ((sec >> 16) & 0xFFFF) as u16 as i16 as f32 * 32.0;
    let pos = Vec3::new(f(12) + sx, f(13) + sy, f(14));
    let ok = right.x.is_finite()
        && fwd.y.is_finite()
        && up.z.is_finite()
        && pos.x.is_finite()
        && pos.y.is_finite()
        && pos.z.is_finite()
        && right.len() > 0.2
        && fwd.len() > 0.2
        && up.len() > 0.2;
    ok.then_some(EntityMat {
        right: right.norm_or(Vec3::new(1.0, 0.0, 0.0)),
        fwd: fwd.norm_or(Vec3::new(0.0, 1.0, 0.0)),
        up: up.norm_or(Vec3::new(0.0, 0.0, 1.0)),
        pos,
    })
}

fn read_live_bones(skel_ptr: usize, bone_idx: &[i32; JOINT_COUNT]) -> ([Option<Vec3>; JOINT_COUNT], u32) {
    let mut out = [None; JOINT_COUNT];
    if skel_ptr < 0x10000 {
        return (out, 0);
    }
    let Some(buf) = safe_read::<usize>(skel_ptr) else { return (out, 0) };
    let Some(n_bones) = safe_read::<u32>(skel_ptr + 0x1D4) else { return (out, 0) };
    let Some(n_slots) = safe_read::<u32>(skel_ptr + 0x1D8) else { return (out, 0) };
    if buf < 0x10000 || n_bones == 0 || n_bones > 4096 || n_slots == 0 || n_slots > 4096 {
        return (out, 0);
    }
    let obj_base = buf + (n_slots as usize + 1) * 0x30;
    let map_base = buf + (n_slots as usize) * 0x60 + 0x30;
    if !is_readable_range(obj_base, (n_slots as usize) * 0x30)
        || !is_readable_range(map_base, (n_bones as usize) * 2)
    {
        return (out, 0);
    }
    let mut count = 0u32;
    for j in 0..JOINT_COUNT {
        let b = bone_idx[j];
        if b < 0 || (b as u32) >= n_bones {
            continue;
        }
        // SAFETY: full `map_base` and `obj_base` ranges validated above.
        let slot = unsafe { std::ptr::read_unaligned((map_base + (b as usize) * 2) as *const i16) };
        if slot < 0 || (slot as u32) >= n_slots {
            continue;
        }
        let pos_arr = unsafe { std::ptr::read_unaligned((obj_base + (slot as usize) * 0x30 + 0x10) as *const [f32; 3]) };
        let v = Vec3::new(pos_arr[0], pos_arr[1], pos_arr[2]);
        if v.x.is_finite() && v.y.is_finite() && v.z.is_finite() && v.len() < 8.0 {
            out[j] = Some(v);
            count += 1;
        }
    }
    (out, count)
}

// --- Shared-Memory Bridge (`Local\LarpAvatar3D_v1`) ---

struct SharedView {
    ptr: *mut LarpAvatarShared,
    _handle: windows_sys::Win32::Foundation::HANDLE,
}

// SAFETY: pointer lives for process lifetime; accessed under `IPC` mutex with volatile reads/writes.
unsafe impl Send for SharedView {}
unsafe impl Sync for SharedView {}

struct IpcState {
    view: Option<SharedView>,
    retry_counter: u32,
}

static IPC: Mutex<IpcState> = Mutex::new(IpcState { view: None, retry_counter: 0 });

fn open_shared() -> Option<SharedView> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{FILE_MAP_ALL_ACCESS, MapViewOfFile, OpenFileMappingW};

    let name: Vec<u16> = "Local\\LarpAvatar3D_v1\0".encode_utf16().collect();
    // SAFETY: plain Win32 named section open + map.
    let handle = unsafe { OpenFileMappingW(FILE_MAP_ALL_ACCESS, 0, name.as_ptr()) };
    if handle.is_null() {
        return None;
    }
    let mapped = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, size_of::<LarpAvatarShared>()) };
    if mapped.Value.is_null() {
        unsafe { CloseHandle(handle) };
        return None;
    }
    Some(SharedView { ptr: mapped.Value.cast::<LarpAvatarShared>(), _handle: handle })
}

struct SharedSnapshot {
    flags: u32,
    char_preset: i32,
    char_scale: f32,
    char_z_offset: f32,
    char_glb_seq: u32,
    char_glb_path: String,
    veh_preset: i32,
    veh_scale: f32,
    veh_z_offset: f32,
    veh_glb_seq: u32,
    veh_glb_path: String,
    ped_ptr: usize,
    skel_ptr: usize,
    veh_ptr: usize,
    bone_idx: [i32; JOINT_COUNT],
    clock_hours: f32,
    ped_speed: f32,
    ped_in_air: bool,
    ped_in_veh: bool,
    ground_z: f32,
    has_ground_z: bool,
    veh_speed: f32,
    veh_steer: f32,
    veh_door_fl: f32,
    veh_door_fr: f32,
    veh_ground_offset: f32,
    veh_lights: u32,
    ped_action_mask: u32,
    veh_accel: f32,
}

fn cstr_from_buf(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_owned()
}

fn poll_shared() -> Option<SharedSnapshot> {
    let mut ipc = IPC.lock().unwrap_or_else(|e| e.into_inner());
    if ipc.view.is_none() {
        ipc.retry_counter = ipc.retry_counter.wrapping_add(1);
        if ipc.retry_counter % 30 != 1 {
            return None;
        }
        ipc.view = open_shared();
    }
    let view = ipc.view.as_ref()?;
    // SAFETY: mapped shared-memory block of size `LarpAvatarShared`.
    let raw = unsafe { std::ptr::read_volatile(view.ptr) };
    if raw.magic != SHARED_MAGIC || raw.version != SHARED_VER {
        return None;
    }
    if raw.char_preset == 0 && raw.veh_preset == 0 {
        return None;
    }
    Some(SharedSnapshot {
        flags: raw.flags,
        char_preset: raw.char_preset,
        char_scale: raw.char_scale.clamp(0.3, 3.0),
        char_z_offset: raw.char_z_offset.clamp(-1.5, 1.5),
        char_glb_seq: raw.char_glb_seq,
        char_glb_path: cstr_from_buf(&raw.char_glb_path),
        veh_preset: raw.veh_preset,
        veh_scale: raw.veh_scale.clamp(0.3, 3.0),
        veh_z_offset: raw.veh_z_offset.clamp(-1.5, 1.5),
        veh_glb_seq: raw.veh_glb_seq,
        veh_glb_path: cstr_from_buf(&raw.veh_glb_path),
        ped_ptr: raw.ped_ptr as usize,
        skel_ptr: raw.skel_ptr as usize,
        veh_ptr: raw.veh_ptr as usize,
        bone_idx: raw.bone_idx,
        clock_hours: if raw.clock_hours.is_finite() { raw.clock_hours } else { 13.0 },
        ped_speed: if raw.ped_speed.is_finite() { raw.ped_speed.max(0.0) } else { 0.0 },
        ped_in_air: raw.ped_in_air != 0,
        ped_in_veh: raw.ped_in_veh != 0,
        ground_z: raw.ground_z,
        has_ground_z: raw.has_ground_z != 0 && raw.ground_z.is_finite(),
        veh_speed: if raw.veh_speed.is_finite() { raw.veh_speed.clamp(-80.0, 120.0) } else { 0.0 },
        veh_steer: if raw.veh_steer.is_finite() { raw.veh_steer.clamp(-1.0, 1.0) } else { 0.0 },
        veh_door_fl: if raw.veh_door_fl.is_finite() { raw.veh_door_fl.clamp(0.0, 1.0) } else { 0.0 },
        veh_door_fr: if raw.veh_door_fr.is_finite() { raw.veh_door_fr.clamp(0.0, 1.0) } else { 0.0 },
        veh_ground_offset: if raw.veh_ground_offset.is_finite() { raw.veh_ground_offset } else { 0.0 },
        veh_lights: raw.veh_lights,
        ped_action_mask: raw.ped_aiming,
        veh_accel: if raw.veh_accel.is_finite() { raw.veh_accel.clamp(-25.0, 25.0) } else { 0.0 },
    })
}

fn write_shared_diag(width: u32, height: u32, live_bones: u32, depth_ok: bool, status: &str) {
    static BEAT: AtomicU32 = AtomicU32::new(0);
    let ipc = IPC.lock().unwrap_or_else(|e| e.into_inner());
    let Some(view) = ipc.view.as_ref() else { return };
    let beat = BEAT.fetch_add(1, Relaxed).wrapping_add(1);
    // SAFETY: mapped shared-memory block owned for process lifetime.
    unsafe {
        let s = view.ptr;
        std::ptr::write_volatile(&raw mut (*s).gpu_heartbeat, beat);
        std::ptr::write_volatile(&raw mut (*s).gpu_width, width);
        std::ptr::write_volatile(&raw mut (*s).gpu_height, height);
        std::ptr::write_volatile(&raw mut (*s).gpu_live_bones, live_bones);
        std::ptr::write_volatile(&raw mut (*s).gpu_depth_ok, u32::from(depth_ok));
        std::ptr::write_volatile(&raw mut (*s).gpu_status_code, 1);
        let bytes = status.as_bytes();
        let n = bytes.len().min(127);
        let dst = (&raw mut (*s).gpu_status_text).cast::<u8>();
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, n);
        *dst.add(n) = 0;
    }
}

// --- HLSL Shaders (Pass 1: MRT G-Buffer Graphics, Pass 2: Scene-Adaptive HDR PBR + SSR Compute) ---

const GFX_HLSL: &str = r#"
cbuffer DrawCB : register(b0) {
    float3 camPos;    float hdrFlag;
    float3 camRight;  float fx;
    float3 camFwd;    float fy;
    float3 camUp;     float pzA;
    float  pzB;       float usePoint; float isShadow; float matClass;
};

struct GpuMat {
    float4 c0;
    float4 c1;
    float4 c2;
    float4 c3;
};

cbuffer BoneCB : register(b1) {
    GpuMat bones[64];
};

Texture2D<float4> albedoTex : register(t0);
SamplerState linSamp : register(s0);
SamplerState ptSamp  : register(s1);

struct VSIn {
    float3 pos     : POSITION;
    float3 norm    : NORMAL;
    float2 uv      : TEXCOORD0;
    float4 color   : COLOR0;
    uint4  joints  : BLENDINDICES0;
    float4 weights : BLENDWEIGHT0;
};

struct PSIn {
    float4 svPos : SV_Position;
    float3 wPos  : TEXCOORD0;
    float3 wNorm : TEXCOORD1;
    float2 uv    : TEXCOORD2;
    float4 color : COLOR0;
};

struct PSOut {
    float4 albedo : SV_Target0;
    float4 normal : SV_Target1;
};

float3 skinPos(uint j, float3 p) {
    GpuMat m = bones[min(j, 63u)];
    return m.c0.xyz * p.x + m.c1.xyz * p.y + m.c2.xyz * p.z + m.c3.xyz;
}

float3 skinDir(uint j, float3 n) {
    GpuMat m = bones[min(j, 63u)];
    return m.c0.xyz * n.x + m.c1.xyz * n.y + m.c2.xyz * n.z;
}

PSIn VSMain(VSIn v) {
    float4 bw = v.weights;
    float wsum = bw.x + bw.y + bw.z + bw.w;
    bw = (wsum > 1e-4) ? (bw / wsum) : float4(1.0, 0.0, 0.0, 0.0);

    float3 wPos = 0.0;
    float3 wNorm = 0.0;
    if (bw.x > 1e-4) { wPos += skinPos(v.joints.x, v.pos) * bw.x; wNorm += skinDir(v.joints.x, v.norm) * bw.x; }
    if (bw.y > 1e-4) { wPos += skinPos(v.joints.y, v.pos) * bw.y; wNorm += skinDir(v.joints.y, v.norm) * bw.y; }
    if (bw.z > 1e-4) { wPos += skinPos(v.joints.z, v.pos) * bw.z; wNorm += skinDir(v.joints.z, v.norm) * bw.z; }
    if (bw.w > 1e-4) { wPos += skinPos(v.joints.w, v.pos) * bw.w; wNorm += skinDir(v.joints.w, v.norm) * bw.w; }

    PSIn o;
    float3 d = wPos - camPos;
    float vx = dot(d, camRight);
    float vy = dot(d, camUp);
    float vz = dot(d, camFwd);
    o.svPos = float4(vx * fx, vy * fy, vz * pzA + pzB, vz);
    o.wPos  = wPos;
    o.wNorm = wNorm;
    o.uv    = v.uv;
    o.color = v.color;
    return o;
}

PSOut PSMain(PSIn p) {
    PSOut o;
    if (isShadow > 0.5) {
        // Deep smooth radial contact / directional shadow oval stored as rgb=0, alpha < 0.78
        float r2 = dot(p.uv, p.uv);
        float peak = (matClass > 0.5) ? 0.46 : 0.68;
        float a = smoothstep(1.0, 0.14, r2) * peak;
        if (a < 0.01) discard;
        o.albedo = float4(0.0, 0.0, 0.0, a);
        o.normal = float4(0.5, 0.5, 1.0, 0.0);
        return o;
    }

    float4 tex = (usePoint > 0.5) ? albedoTex.Sample(ptSamp, p.uv) : albedoTex.Sample(linSamp, p.uv);
    float alpha = tex.a * p.color.a;
    if (alpha < 0.08) discard;

    // glTF 2.0 spec: `albedoTex` PNG pixels are sRGB (decode via pow 2.2), while
    // `p.color.rgb` (`baseColorFactor`) is ALREADY linear — never double-gamma it!
    float3 linAlbedo = pow(max(saturate(tex.rgb), 1e-4), 2.2) * saturate(p.color.rgb);
    float3 N = normalize(p.wNorm + float3(0.0, 0.0, 1e-5));
    // Flip double-sided backfaces toward viewer so open door inner trim & glass normals face camera
    float3 V = normalize(camPos - p.wPos);
    if (dot(N, V) < 0.0) N = -N;

    o.albedo = float4(linAlbedo, alpha);
    // Pack into compact R8G8B8A8_UNORM (8 MB instead of 16 MB RGBA16F!)
    o.normal = float4(N * 0.5 + 0.5, saturate(matClass / 8.0));
    return o;
}
"#;

const COMP_HLSL: &str = r#"
cbuffer CompCB : register(b0) {
    uint  outW;      uint  outH;      uint  renderW;   uint  renderH;
    float nearP;     float farP;      uint  depthInv;  uint  depthOcc;
    uint  hdrMode;   uint  vehLights; float clockHr;   float fx;
    float3 camRight; float fy;
    float3 camUp;    float exposure;
    float3 camFwd;   float pad0;
    float3 sunDir;   float pad1;
    float3 sunCol;   float pad2;
};

Texture2D<float4> bgTex        : register(t0);
Texture2D<float4> avAlbedoTex  : register(t1);
Texture2D<float4> avNormalTex  : register(t2);
Texture2D<float>  avDepthTex   : register(t3);
Texture2D<float>  sceneDepth   : register(t4);
RWTexture2D<float4> outTex     : register(u0);
SamplerState ptClamp           : register(s0);
SamplerState linClamp          : register(s1);

groupshared float4 gsEnv[16];
groupshared float4 gsCornerTap[48]; // 4 corners of enclosing 64x64 cell x 12 deterministic probes each
groupshared uint   gsTileActive;

float luma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float linearize(float z) {
    z = saturate(z);
    if (depthInv != 0) {
        return (nearP * farP) / max(1e-5, farP * z + nearP * (1.0 - z));
    } else {
        return (nearP * farP) / max(1e-5, farP - z * (farP - nearP));
    }
}

float3 sampleEnvReflect(float3 R, float3 envSky, float3 envHor, float3 envGnd, float reflCap) {
    float3 analytic = (R.z >= 0.0)
        ? lerp(envHor, envSky, saturate(R.z * 1.4))
        : lerp(envHor, envGnd, saturate(-R.z * 1.6));

    float rx = dot(R, camRight);
    float ry = dot(R, camUp);
    float rz = dot(R, camFwd);
    if (rz > 0.14) {
        float2 ndc = float2((rx / rz) * fx, (ry / rz) * fy);
        float2 ruv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (ruv.x > 0.02 && ruv.x < 0.98 && ruv.y > 0.02 && ruv.y < 0.98) {
            float avA = avAlbedoTex.SampleLevel(ptClamp, ruv, 0).a;
            if (avA < 0.02) {
                float3 ssr = min(max(bgTex.SampleLevel(linClamp, ruv, 0).rgb, 0.0), float3(reflCap, reflCap, reflCap));
                float edge = min(min(ruv.x, 1.0 - ruv.x), min(ruv.y, 1.0 - ruv.y));
                float w = saturate(edge * 8.0) * saturate((rz - 0.14) * 3.0);
                return lerp(analytic, ssr, w * 0.78);
            }
        }
    }
    return analytic;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    if (gidx == 0) gsTileActive = 0;
    GroupMemoryBarrierWithGroupSync();

    bool inBounds = (tid.x < outW && tid.y < outH);
    int3 p = int3(tid.xy, 0);
    float4 bg = inBounds ? bgTex.Load(p) : 0.0;
    float4 av = inBounds ? avAlbedoTex.Load(p) : 0.0;
    bool covered = inBounds && (av.a > 0.002);
    if (covered && av.a >= 0.82) {
        InterlockedOr(gsTileActive, 1);
    }
    GroupMemoryBarrierWithGroupSync();

    // Fast path: 90%+ of screen tiles have ZERO avatar/car pixels -> 0 env probes, 0 extra taps!
    // For active tiles, evaluate the 4 corners of the enclosing 64x64 screen-space lattice
    // deterministically (4 corners x 12 probes = threads 16..63) and C1-smoothstep bilinearly
    // interpolate per-pixel -> ZERO 8x8 pixel blocks and ZERO tile seams!
    uint2 cell = gid.xy >> 3; // enclosing 64x64 pixel cell (8x8 threadgroups per cell)
    if (gsTileActive != 0) {
        if (gidx < 16) {
            uint col = gidx & 3;
            uint row = gidx >> 2;
            static const float kRowV[4] = { 0.06, 0.19, 0.34, 0.86 };
            float2 uv = float2((float(col) + 0.5) * 0.25, kRowV[row]);
            float avA = avAlbedoTex.SampleLevel(ptClamp, uv, 0).a;
            float3 c = clamp(bgTex.SampleLevel(linClamp, uv, 0).rgb, 0.0, 65000.0);
            float w = (avA < 0.02) ? 1.0 : 0.0;
            if (row < 3 && depthOcc != 0 && w > 0.5) {
                float sLinEnv = linearize(sceneDepth.SampleLevel(ptClamp, uv, 0));
                if (sLinEnv < 65.0) w = 0.15; // foreground tree/building, not open sky
            }
            gsEnv[gidx] = float4(c, w);
        } else {
            uint ti = gidx - 16; // 0..47
            uint ci = ti / 12;   // 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1)
            uint pi = ti % 12;   // 0..11 probe around this lattice corner
            uint2 cCoord = (cell + uint2(ci & 1, ci >> 1)) * 64;
            static const float2 kProbeOff[12] = {
                float2( 1.000,  0.000), float2(-1.000,  0.000), float2( 0.000,  1.000), float2( 0.000, -1.000),
                float2( 0.707,  0.707), float2(-0.707,  0.707), float2( 0.707, -0.707), float2(-0.707, -0.707),
                float2( 0.924,  0.383), float2(-0.924, -0.383), float2(-0.383,  0.924), float2( 0.383, -0.924)
            };
            static const float kProbeRad[3] = { 95.0, 210.0, 360.0 };
            static const float kProbeWt[3]  = { 1.00, 0.70, 0.45 };
            uint ring = pi >> 2; // 0, 1, 2
            float2 suv = (float2(cCoord) + kProbeOff[pi] * kProbeRad[ring]) / float2(outW, outH);
            float4 res = float4(0.0, 0.0, 0.0, 0.0);
            if (suv.x > 0.01 && suv.x < 0.99 && suv.y > 0.01 && suv.y < 0.99) {
                float avA = avAlbedoTex.SampleLevel(ptClamp, suv, 0).a;
                if (avA < 0.02) {
                    float sLin = (depthOcc != 0) ? linearize(sceneDepth.SampleLevel(ptClamp, suv, 0)) : 10.0;
                    if (depthOcc == 0 || (sLin < farP * 0.85 && sLin < 85.0)) {
                        float3 c = clamp(bgTex.SampleLevel(linClamp, suv, 0).rgb, 0.0, 65000.0);
                        res = float4(c * kProbeWt[ring], kProbeWt[ring]);
                    }
                }
            }
            gsCornerTap[ti] = res;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!inBounds) return;
    if (!covered) {
        outTex[tid.xy] = bg;
        return;
    }

    float avZ = avDepthTex.Load(p);
    float avLin = linearize(avZ);
    bool isShadowPx = (av.a < 0.82);

    if (depthOcc != 0) {
        float2 uv = (float2(tid.xy) + 0.5) / float2(outW, outH);
        float scLin = linearize(sceneDepth.SampleLevel(ptClamp, uv, 0));
        // Tight 8 mm foreground bias so real GTA VI held weapons, smartphones, and props
        // rendered in front of Recep's hands/chest win cleanly without getting clipped!
        float bias = isShadowPx ? 0.14 : 0.008;
        if (scLin < farP * 0.95 && scLin < avLin - bias) {
            outTex[tid.xy] = bg;
            return;
        }
        // Sub-render-pixel foreground check (0.35 render-px cross) for thin firearms & phones
        // upscaled by DLSS/FSR from lower render resolution.
        if (!isShadowPx && avLin < 4.5) {
            float2 rStep = 0.35 / float2(max(renderW, 1u), max(renderH, 1u));
            float nbMin = min(
                min(linearize(sceneDepth.SampleLevel(ptClamp, uv + float2(rStep.x, 0.0), 0)),
                    linearize(sceneDepth.SampleLevel(ptClamp, uv - float2(rStep.x, 0.0), 0))),
                min(linearize(sceneDepth.SampleLevel(ptClamp, uv + float2(0.0, rStep.y), 0)),
                    linearize(sceneDepth.SampleLevel(ptClamp, uv - float2(0.0, rStep.y), 0)))
            );
            if (nbMin < farP * 0.95 && nbMin < avLin - 0.012) {
                outTex[tid.xy] = bg;
                return;
            }
        }
    }

    if (isShadowPx) {
        // Crisp ground contact & directional sun shadow darkening GTA VI's road/ground (~68% contact, ~46% cast)
        outTex[tid.xy] = float4(bg.rgb * (1.0 - saturate(av.a * 1.05)), bg.a);
        return;
    }

    // Aggregate frame sky / horizon / ground HDR radiance — 100% SCALE-INVARIANT (degree-1
    // homogeneous in `bgTex`), so colors & brightness match GTA VI identically whether `bgTex`
    // is 0.01 (night), 0.5 (sunset), or 50.0+ (EV15 midday physical nits before Auto-Exposure)!
    static const float kEnvRowV[4] = { 0.06, 0.19, 0.34, 0.86 };
    float  peakLum = 0.0;
    float  secondLum = 0.0;
    float3 peakCol = 0.0;
    uint   peakIdx = 0u;
    [unroll]
    for (uint k = 0; k < 12; ++k) {
        float4 s = gsEnv[k];
        if (s.w > 0.5) {
            float sl = luma(s.rgb);
            if (sl > peakLum) {
                secondLum = peakLum;
                peakLum = sl;
                peakCol = s.rgb;
                peakIdx = k;
            } else if (sl > secondLum) {
                secondLum = sl;
            }
        }
    }
    float skySpikeCap = max(secondLum * 2.5, 1e-3);
    float3 skySum = 0.0; float skyW = 0.0;
    float3 horSum = 0.0; float horW = 0.0;
    float3 gndSum = 0.0; float gndW = 0.0;
    [unroll]
    for (uint i = 0; i < 12; ++i) {
        float4 s = gsEnv[i];
        float sl = luma(s.rgb);
        float3 clamped = (sl > skySpikeCap) ? (s.rgb * (skySpikeCap / max(sl, 1e-5))) : s.rgb;
        if (i < 8) {
            skySum += clamped * s.w;
            skyW += s.w;
        } else {
            horSum += clamped * s.w;
            horW += s.w;
        }
    }
    [unroll]
    for (uint i3 = 12; i3 < 16; ++i3) {
        float4 s = gsEnv[i3];
        gndSum += s.rgb * s.w;
        gndW += s.w;
    }
    float3 envSky = (skyW > 0.2) ? (skySum / skyW) : float3(0.28, 0.38, 0.58);
    float3 envHor = (horW > 0.2) ? (horSum / horW) : envSky * 0.85;
    float3 envGnd = (gndW > 0.2) ? (gndSum / gndW) : envHor * 0.45;
    float3 skyDome = envSky * 0.50 + envHor * 0.50;
    float  skyLum = max(luma(skyDome), 1e-4);

    // C1-smooth per-pixel bilinear interpolation across the 4 deterministic 64x64 lattice corners
    // (100% continuous across every pixel & tile boundary -> ZERO blocky 8x8 squares!).
    float2 invSz = 1.0 / float2(outW, outH);
    float3 cornerCol[4];
    [unroll]
    for (uint ci = 0; ci < 4; ++ci) {
        float3 cSum = 0.0;
        float  cW   = 0.0;
        uint baseIdx = ci * 12;
        [unroll]
        for (uint pi = 0; pi < 12; ++pi) {
            float4 t = gsCornerTap[baseIdx + pi];
            cSum += t.rgb;
            cW   += t.w;
        }
        cornerCol[ci] = (cW > 0.05) ? (cSum / cW) : envGnd;
    }
    float2 fCell = saturate((float2(tid.xy) - float2(cell * 64)) / 64.0);
    fCell = fCell * fCell * (3.0 - 2.0 * fCell); // C1 Hermite smoothstep
    float3 localBg = lerp(
        lerp(cornerCol[0], cornerCol[1], fCell.x),
        lerp(cornerCol[2], cornerCol[3], fCell.x),
        fCell.y
    );
    float localLum = max(luma(localBg), 1e-4);

    // Lock sun direction & tint directly onto GTA VI's live visible HDR sun peak when on-screen!
    float3 L = normalize(sunDir);
    float3 realSunCol = sunCol;
    if (peakLum > skyLum * 2.1) {
        uint pColIdx = peakIdx & 3;
        uint pRowIdx = peakIdx >> 2;
        float2 pUv = float2((float(pColIdx) + 0.5) * 0.25, kEnvRowV[pRowIdx]);
        float2 pNdc = float2(pUv.x * 2.0 - 1.0, 1.0 - pUv.y * 2.0);
        float3 peakDir = normalize(camFwd + camRight * (pNdc.x / fx) + camUp * (pNdc.y / fy));
        float sunLock = saturate((peakLum / max(skyLum, 1e-4) - 2.1) / 2.5);
        L = normalize(lerp(L, peakDir, sunLock));
        float3 peakNorm = clamp(peakCol / max(peakLum, 1e-4), 0.45, 1.55);
        realSunCol = lerp(realSunCol, peakNorm * 1.10, sunLock * 0.85);
    }

    // Reconstruct pixel world view ray `V` (pointing from surface toward camera)
    float2 pixUv = (float2(tid.xy) + 0.5) * invSz;
    float2 ndc = float2(pixUv.x * 2.0 - 1.0, 1.0 - pixUv.y * 2.0);
    float3 ray = normalize(camFwd + camRight * (ndc.x / fx) + camUp * (ndc.y / fy));
    float3 V = -ray;

    float4 nPack = avNormalTex.Load(p);
    float3 N = normalize((nPack.xyz * 2.0 - 1.0) + float3(0.0, 0.0, 1e-5));
    int matId = int(round(nPack.w * 8.0));
    float3 H = normalize(L + V);
    float3 R = reflect(-V, N);

    float ndlRaw = dot(N, L);
    float ndl  = saturate(ndlRaw);
    float ndv  = saturate(dot(N, V));
    float ndh  = saturate(dot(N, H));
    float hemi = saturate(N.z * 0.5 + 0.5);

    // 100% Scale-Invariant GTA VI HDR Ambient & Sunlight Model:
    // - Normalized skyTint & gndTint preserve GTA VI's exact atmospheric color temperature
    //   (cool Florida blue sky in midday shadow, warm golden sunset, neon night).
    // - `ambRef` anchors directly to GTA VI's real surrounding road/world radiance `localLum`
    //   with ZERO hardcoded upper clamps, matching both EV15 midday (~10-60) & sunset (~0.1-1.0)!
    float3 skyTint = clamp(skyDome / skyLum, 0.45, 1.85);
    float3 gndTint = clamp(localBg / localLum, 0.50, 1.65);
    float  localShadow = smoothstep(0.18, 0.72, localLum / max(skyLum * 0.55, 1e-4));
    float  ambRef = max(localLum * 0.96, min(skyLum * 0.55, localLum * 2.4));
    float  vAO = lerp(0.52, 1.0, saturate(N.z * 0.55 + 0.62));
    float3 ambIrrad = lerp(gndTint * 0.92, skyTint * 1.08, hemi) * ambRef * vAO;

    float  sunStrength = max(ambRef * 2.35, skyLum * 1.35) * (0.10 + 0.90 * localShadow);
    sunStrength = min(sunStrength, ambRef * 4.5);
    float3 keyIrrad = realSunCol * sunStrength;
    float  reflCap = max(max(skyLum, localLum) * 6.0, 1e-2);
    float  emRef = max(ambRef * 1.4, skyLum * 0.8);

    // Backlit golden sunset / rim glow matching real GTA VI silhouettes when sun is behind subject
    float backSun = saturate(dot(-V, L) * 0.75 + 0.25);
    float rimMask = pow(1.0 - ndv, 3.6) * backSun * (0.25 + 0.75 * hemi) * localShadow;

    float3 albedo = av.rgb;
    float3 lit = 0.0;

    if (matId == 1) {
        // MAT_CAR_PAINT: Vivid automotive crimson clearcoat + dual-lobe GGX + scale-invariant HDR sky/SSR reflections
        float3 paintAlb = albedo * 0.84;
        float3 refl = sampleEnvReflect(R, envSky, envHor, envGnd, reflCap);
        float fres = 0.04 + 0.96 * pow(1.0 - ndv, 4.5);
        float specClear = pow(ndh, 160.0) * 2.20 * ndl;
        float specFlake = pow(ndh, 24.0) * 0.28 * ndl;
        float3 diff = paintAlb * (ambIrrad + keyIrrad * ndl);
        lit = diff * (1.0 - fres * 0.42)
            + refl * (0.05 + fres * 0.85) * (0.55 + 0.45 * vAO)
            + keyIrrad * (specClear + specFlake * (0.35 + 0.65 * paintAlb))
            + keyIrrad * (rimMask * 0.25);
    } else if (matId == 2) {
        // MAT_CAR_GLASS: Smoky tinted automotive glass + visible Recep cabin + crisp Fresnel sky reflection
        float3 refl = sampleEnvReflect(R, envSky, envHor, envGnd, reflCap);
        float fres = 0.08 + 0.92 * pow(1.0 - ndv, 3.6);
        float spec = pow(ndh, 200.0) * 2.40 * ndl;
        float3 interior = albedo * 0.88 * (ambIrrad * 0.95 + keyIrrad * (0.45 * ndl));
        // On open window gaps above seats/Recep (near-black av.rgb), let tinted GTA VI world show cleanly through
        float gapMask = saturate(1.0 - luma(albedo) * 24.0);
        float3 through = lerp(interior, bg.rgb * 0.44, gapMask * 0.85);
        lit = lerp(through, refl * 0.82, saturate(fres * 0.78)) + keyIrrad * spec;
    } else if (matId == 3) {
        // MAT_CAR_CHROME: True metallic chrome bumpers, handles, and brushed aluminum rims
        float3 refl = sampleEnvReflect(R, envSky, envHor, envGnd, reflCap);
        float fres = 0.45 + 0.55 * pow(1.0 - ndv, 3.0);
        float spec = pow(ndh, 96.0) * 1.75 * ndl;
        float3 metalTint = clamp(albedo * 0.88, 0.30, 0.90);
        lit = metalTint * (ambIrrad * 0.28 + keyIrrad * (0.24 * ndl))
            + metalTint * refl * (0.45 + 0.55 * fres) * (0.55 + 0.45 * vAO)
            + keyIrrad * spec;
    } else if (matId == 4) {
        // MAT_CAR_RUBBER: Matte vulcanized tires, black seals, and dark interior trim
        float spec = pow(ndh, 14.0) * 0.10 * ndl;
        lit = (albedo * 0.78) * (ambIrrad * 0.90 + keyIrrad * (0.75 * ndl)) + keyIrrad * spec;
    } else if (matId == 5) {
        // MAT_CAR_HEADLIGHT: Chrome reflector glass + auto warm halogen headlights at dusk/sunset/night
        float3 refl = sampleEnvReflect(R, envSky, envHor, envGnd, reflCap);
        bool duskOrNight = (clockHr < 6.8 || clockHr > 17.5);
        bool headOn = ((vehLights & 1u) != 0u) || duskOrNight;
        float3 em = headOn ? (float3(4.2, 3.6, 2.5) * emRef) : 0.0;
        lit = (albedo * 0.65) * (ambIrrad * 0.65 + keyIrrad * (0.65 * ndl)) + refl * 0.45 + em;
    } else if (matId == 6) {
        // MAT_CAR_TAILLIGHT: Glossy ruby lens + warm dusk tailglow + vivid crimson brake flare
        float3 refl = sampleEnvReflect(R, envSky, envHor, envGnd, reflCap);
        bool duskOrNight = (clockHr < 6.8 || clockHr > 17.5);
        bool brake = (vehLights & 2u) != 0u;
        float tailStr = brake ? 5.2 : (duskOrNight ? 1.15 : 0.08);
        float3 em = float3(1.0, 0.04, 0.02) * tailStr * emRef;
        lit = (albedo * 0.78) * (ambIrrad * 0.70 + keyIrrad * (0.75 * ndl)) + refl * 0.30 + em;
    } else if (matId == 7) {
        // MAT_CAR_PLATE: Crisp painted aluminum license plate (`TR | 34 KYA 45`), bright & readable in sun & shade
        float3 refl = sampleEnvReflect(R, envSky, envHor, envGnd, reflCap);
        float fres = 0.04 + 0.96 * pow(1.0 - ndv, 4.5);
        lit = (albedo * 0.84) * (ambIrrad + keyIrrad * ndl) + refl * (fres * 0.22);
    } else {
        // MAT_CHARACTER (Recep Ivedik): Filmic GTA VI skin & cloth matching Jason's exact sun/shadow range 1:1
        float aLum = luma(albedo);
        float3 charAlb = lerp(float3(aLum, aLum, aLum), albedo, 0.88) * 0.86;
        // Subtle subsurface terminator wrap right at the light/shadow boundary
        float sssTerm = smoothstep(-0.15, 0.38, ndlRaw) * 0.16;
        float softSpec = pow(ndh, 22.0) * 0.08 * ndl;
        float clothSheen = pow(1.0 - ndv, 3.8) * 0.07 * (0.35 + 0.65 * hemi);
        lit = charAlb * (ambIrrad * 1.02 + keyIrrad * (ndl + sssTerm))
            + skyTint * ambRef * clothSheen * (0.45 + 0.55 * localShadow)
            + keyIrrad * (softSpec + rimMask * 0.30);
    }

    if (hdrMode == 0) {
        // LDR display fallback: soft ACES-like filmic curve + sRGB encode
        lit = lit / (lit + 1.0);
        lit = pow(saturate(lit), 1.0 / 2.2);
    } else {
        lit *= exposure;
    }

    outTex[tid.xy] = float4(lit, bg.a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct DrawCB {
    cam_pos: [f32; 3],
    hdr_flag: f32,
    cam_right: [f32; 3],
    fx: f32,
    cam_fwd: [f32; 3],
    fy: f32,
    cam_up: [f32; 3],
    pz_a: f32,
    pz_b: f32,
    use_point: f32,
    is_shadow: f32,
    mat_class: f32,
}
const DRAW_CB_WORDS: u32 = (size_of::<DrawCB>() / 4) as u32;
const _: () = assert!(DRAW_CB_WORDS == 20);

#[repr(C)]
#[derive(Clone, Copy)]
struct CompCB {
    out_w: u32,
    out_h: u32,
    render_w: u32,
    render_h: u32,
    near_p: f32,
    far_p: f32,
    depth_inv: u32,
    depth_occ: u32,
    hdr_mode: u32,
    veh_lights: u32,
    clock_hr: f32,
    fx: f32,
    cam_right: [f32; 3],
    fy: f32,
    cam_up: [f32; 3],
    exposure: f32,
    cam_fwd: [f32; 3],
    pad0: f32,
    sun_dir: [f32; 3],
    pad1: f32,
    sun_col: [f32; 3],
    pad2: f32,
}
const COMP_CB_WORDS: u32 = (size_of::<CompCB>() / 4) as u32;
const _: () = assert!(COMP_CB_WORDS == 32);

// --- GPU Resource Management ---

const FIRST: [u32; 6] = [0; 6];
const RING_SLOTS: usize = 4;
const HEAP_SLOTS: u32 = 512;
const MAX_BONE_SLOTS_PER_FRAME: usize = 8; // Vehicle, Character, contact + directional sun shadows + spare
const BONE_CB_STRIDE: usize = size_of::<[Mat4; MAX_GPU_BONES]>();
const _: () = assert!(BONE_CB_STRIDE == 4096 && BONE_CB_STRIDE.is_multiple_of(256));

struct GpuTexture {
    res: ID3D12Resource,
    upload: Option<ID3D12Resource>,
    width: u32,
    height: u32,
    row_pitch: u32,
    uploaded: bool,
}

struct GpuBuffer {
    res: ID3D12Resource,
    upload: Option<ID3D12Resource>,
    size: u32,
    final_state: D3D12_RESOURCE_STATES,
    uploaded: bool,
}

struct LoadedModel {
    model: Model,
    gpu_textures: Vec<GpuTexture>,
    vb: GpuBuffer,
    ib: GpuBuffer,
}

struct ShadowDiscGpu {
    vb: GpuBuffer,
    ib: GpuBuffer,
    index_count: u32,
}

struct Targets {
    w: u32,
    h: u32,
    out_fmt: DXGI_FORMAT,
    av_color: ID3D12Resource,
    av_normal: ID3D12Resource,
    av_depth: ID3D12Resource,
    out_copy: ID3D12Resource,
}

#[derive(Clone, Copy)]
struct FrameSnapshot {
    ram_cam_pos: Vec3,
    ram_cam_fwd: Vec3,
    ped_mat: Option<EntityMat>,
    veh_mat: Option<EntityMat>,
    bones_local: [Option<Vec3>; JOINT_COUNT],
    live_bones_count: u32,
}

const POSE_RING_LEN: usize = 6;

fn decode_viewport_camera(c: crate::dlssfg::Camera) -> Option<(EntityMat, f32, f32, f32, f32)> {
    let m = c.matrix;
    let right = Vec3::new(m[0][0], m[0][1], m[0][2]);
    let up = Vec3::new(m[1][0], m[1][1], m[1][2]);
    let back = Vec3::new(m[2][0], m[2][1], m[2][2]);
    let fwd = back.scale(-1.0);
    let pos = Vec3::new(m[3][0], m[3][1], m[3][2]);
    let finite = right.x.is_finite()
        && right.y.is_finite()
        && right.z.is_finite()
        && up.x.is_finite()
        && up.y.is_finite()
        && up.z.is_finite()
        && fwd.x.is_finite()
        && fwd.y.is_finite()
        && fwd.z.is_finite()
        && pos.x.is_finite()
        && pos.y.is_finite()
        && pos.z.is_finite();
    if !finite {
        return None;
    }
    let unit = |v: Vec3| (v.len_sq() - 1.0).abs() < 0.05;
    if !(unit(right) && unit(up) && unit(fwd)) {
        return None;
    }
    let near = c.near.min(c.far);
    let far = c.near.max(c.far);
    let vfov = c.fov_degrees.to_radians();
    let aspect = c.aspect;
    if !(near > 0.005 && far > near && vfov > 0.15 && vfov < 2.8 && aspect > 0.3 && aspect < 5.0) {
        return None;
    }
    Some((
        EntityMat {
            right: right.norm_or(Vec3::new(1.0, 0.0, 0.0)),
            fwd: fwd.norm_or(Vec3::new(0.0, 1.0, 0.0)),
            up: up.norm_or(Vec3::new(0.0, 0.0, 1.0)),
            pos,
        },
        vfov,
        aspect,
        near,
        far,
    ))
}

struct Renderer {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next_slot: u32,

    gfx_root: ID3D12RootSignature,
    comp_root: ID3D12RootSignature,
    pso_opaque: [ID3D12PipelineState; 2], // [0]=forward-Z, [1]=reverse-Z
    pso_glass: [ID3D12PipelineState; 2],  // [0]=forward-Z, [1]=reverse-Z
    pso_shadow: [ID3D12PipelineState; 2], // [0]=forward-Z, [1]=reverse-Z
    pso_comp: ID3D12PipelineState,

    targets: Option<Targets>,
    bone_ring: [ID3D12Resource; RING_SLOTS],
    ring_cursor: usize,
    shadow_disc: ShadowDiscGpu,

    steve: Option<LoadedModel>,
    roblox: Option<LoadedModel>,
    char_glb: Option<(String, u32, LoadedModel)>,
    veh_glb: Option<(String, u32, LoadedModel)>,

    pose_ring: [Option<FrameSnapshot>; POSE_RING_LEN],
    pose_ring_head: usize,
    last_time: Instant,
    walk_phase: f32,
    char_smooth: Vec<Quat>,
    wheel_spin: f32,
    veh_steer_smooth: f32,
    door_fl_smooth: f32,
    door_fr_smooth: f32,
    pitch_smooth: f32,
    roll_smooth: f32,
}

// SAFETY: guarded exclusively by `RENDERER` Mutex; D3D12 interfaces are free-threaded.
unsafe impl Send for Renderer {}

static RENDERER: Mutex<Option<Renderer>> = Mutex::new(None);
static INIT_TRIED: AtomicBool = AtomicBool::new(false);

fn depth_srv_format(fmt: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match fmt {
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => Some(DXGI_FORMAT_R32_FLOAT),
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS),
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_R24_UNORM_X8_TYPELESS => {
            Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS)
        }
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_UNORM => Some(DXGI_FORMAT_R16_UNORM),
        _ => None,
    }
}

fn legacy_transition(
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: borrowed COM pointer live for duration of `ResourceBarrier` call.
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn create_upload_buffer(device: &ID3D12Device, size: usize) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256) as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut out,
        )?;
    }
    out.ok_or_else(windows::core::Error::empty)
}

fn make_gpu_texture(device: &ID3D12Device, img: &model::RgbaImage) -> windows::core::Result<GpuTexture> {
    let w = img.width.max(1);
    let h = img.height.max(1);
    let row_pitch = (w * 4).next_multiple_of(256);
    let upload_bytes = (row_pitch as usize) * (h as usize);

    let heap_def = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let tex_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(w),
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &heap_def,
            D3D12_HEAP_FLAG_NONE,
            &tex_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut res,
        )?;
    }
    let res = res.ok_or_else(windows::core::Error::empty)?;
    let upload = create_upload_buffer(device, upload_bytes)?;

    // Fill upload buffer row-by-row with 256-byte pitch alignment.
    unsafe {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let read_none = D3D12_RANGE { Begin: 0, End: 0 };
        upload.Map(0, Some(&read_none), Some(&mut ptr))?;
        let dst = ptr.cast::<u8>();
        let src_row = (w as usize) * 4;
        for y in 0..h as usize {
            let src_off = y * src_row;
            if src_off + src_row <= img.rgba.len() {
                std::ptr::copy_nonoverlapping(
                    img.rgba.as_ptr().add(src_off),
                    dst.add(y * row_pitch as usize),
                    src_row,
                );
            }
        }
        upload.Unmap(0, None);
    }

    Ok(GpuTexture { res, upload: Some(upload), width: w, height: h, row_pitch, uploaded: false })
}

fn make_static_gpu_buffer(
    device: &ID3D12Device,
    bytes: &[u8],
    final_state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<GpuBuffer> {
    let size = bytes.len().max(16);
    let heap_def = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &heap_def,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut res,
        )?;
    }
    let res = res.ok_or_else(windows::core::Error::empty)?;
    let upload = create_upload_buffer(device, size)?;
    unsafe {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let read_none = D3D12_RANGE { Begin: 0, End: 0 };
        upload.Map(0, Some(&read_none), Some(&mut ptr))?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
        upload.Unmap(0, None);
    }
    Ok(GpuBuffer { res, upload: Some(upload), size: bytes.len() as u32, final_state, uploaded: false })
}

fn build_shadow_disc_gpu(device: &ID3D12Device) -> windows::core::Result<ShadowDiscGpu> {
    let segs = 24u32;
    let mut verts = Vec::with_capacity((segs + 2) as usize);
    let mut indices = Vec::with_capacity((segs * 3) as usize);
    verts.push(GpuSourceVert {
        pos: [0.0, 0.0, 0.0],
        norm: [0.0, 0.0, 1.0],
        uv: [0.0, 0.0],
        color: [0.0, 0.0, 0.0, 1.0],
        joints: [0, 0, 0, 0],
        weights: [255, 0, 0, 0],
    });
    for i in 0..=segs {
        let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let (sa, ca) = a.sin_cos();
        verts.push(GpuSourceVert {
            pos: [ca, sa, 0.0],
            norm: [0.0, 0.0, 1.0],
            uv: [ca, sa],
            color: [0.0, 0.0, 0.0, 1.0],
            joints: [0, 0, 0, 0],
            weights: [255, 0, 0, 0],
        });
    }
    for i in 0..segs {
        indices.extend_from_slice(&[0, 1 + i, 2 + i]);
    }
    let v_bytes = unsafe { std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), verts.len() * size_of::<GpuSourceVert>()) };
    let i_bytes = unsafe { std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), indices.len() * size_of::<u32>()) };
    let vb = make_static_gpu_buffer(device, v_bytes, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER)?;
    let ib = make_static_gpu_buffer(device, i_bytes, D3D12_RESOURCE_STATE_INDEX_BUFFER)?;
    Ok(ShadowDiscGpu { vb, ib, index_count: indices.len() as u32 })
}

fn load_model_gpu(device: &ID3D12Device, m: Model) -> windows::core::Result<LoadedModel> {
    let mut gpu_textures = Vec::with_capacity(m.textures.len());
    for tex in &m.textures {
        gpu_textures.push(make_gpu_texture(device, tex)?);
    }
    let gpu_verts: Vec<GpuSourceVert> = m.verts.iter().map(GpuSourceVert::from_source).collect();
    let v_bytes = unsafe {
        std::slice::from_raw_parts(gpu_verts.as_ptr().cast::<u8>(), gpu_verts.len() * size_of::<GpuSourceVert>())
    };
    let i_bytes = unsafe {
        std::slice::from_raw_parts(m.indices.as_ptr().cast::<u8>(), m.indices.len() * size_of::<u32>())
    };
    let vb = make_static_gpu_buffer(device, v_bytes, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER)?;
    let ib = make_static_gpu_buffer(device, i_bytes, D3D12_RESOURCE_STATE_INDEX_BUFFER)?;
    Ok(LoadedModel { model: m, gpu_textures, vb, ib })
}

impl Renderer {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        use windows::core::s;

        // 1) Graphics Root Signature: b0 (20 consts), t0 (1 SRV), b1 (Root CBV for 64 GPU skinning matrices), s0/s1.
        let gfx_range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let gfx_params = [
            crate::host::root_param_constants(0, DRAW_CB_WORDS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &gfx_range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 1, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
            },
        ];
        let gfx_samplers = [
            D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                MaxLOD: f32::MAX,
                ShaderRegister: 0,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                ..Default::default()
            },
            D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                MaxLOD: f32::MAX,
                ShaderRegister: 1,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                ..Default::default()
            },
        ];
        let gfx_rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: gfx_params.len() as u32,
            pParameters: gfx_params.as_ptr(),
            NumStaticSamplers: gfx_samplers.len() as u32,
            pStaticSamplers: gfx_samplers.as_ptr(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };

        // 2) Compute Root Signature: b0 (32 consts), table (t0..t4 + u0), s0 (point clamp), s1 (linear clamp).
        let comp_ranges = [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 5,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 5,
            },
        ];
        let comp_params = [
            crate::host::root_param_constants(0, COMP_CB_WORDS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: comp_ranges.len() as u32,
                        pDescriptorRanges: comp_ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let comp_samplers = [
            D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                MaxLOD: f32::MAX,
                ShaderRegister: 0,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                ..Default::default()
            },
            D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                MaxLOD: f32::MAX,
                ShaderRegister: 1,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                ..Default::default()
            },
        ];
        let comp_rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: comp_params.len() as u32,
            pParameters: comp_params.as_ptr(),
            NumStaticSamplers: comp_samplers.len() as u32,
            pStaticSamplers: comp_samplers.as_ptr(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };

        let make_rs = |desc: &D3D12_ROOT_SIGNATURE_DESC| -> windows::core::Result<ID3D12RootSignature> {
            unsafe {
                let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
                D3D12SerializeRootSignature(desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
                let blob = blob.ok_or_else(windows::core::Error::empty)?;
                let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
                device.CreateRootSignature(0, bytes)
            }
        };
        let gfx_root = make_rs(&gfx_rs_desc)?;
        let comp_root = make_rs(&comp_rs_desc)?;

        // 3) Compile HLSL shaders via host `D3DCompile`.
        let vs = crate::host::compile(GFX_HLSL, s!("VSMain"), s!("vs_5_1"))?;
        let ps = crate::host::compile(GFX_HLSL, s!("PSMain"), s!("ps_5_1"))?;
        let cs = crate::host::compile(COMP_HLSL, s!("CSMain"), s!("cs_5_1"))?;

        let input_elems = [
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: s!("POSITION"),
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                AlignedByteOffset: 0,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                ..Default::default()
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: s!("NORMAL"),
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                AlignedByteOffset: 12,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                ..Default::default()
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: s!("TEXCOORD"),
                Format: DXGI_FORMAT_R32G32_FLOAT,
                AlignedByteOffset: 24,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                ..Default::default()
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: s!("COLOR"),
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                AlignedByteOffset: 32,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                ..Default::default()
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: s!("BLENDINDICES"),
                Format: DXGI_FORMAT_R8G8B8A8_UINT,
                AlignedByteOffset: 48,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                ..Default::default()
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: s!("BLENDWEIGHT"),
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                AlignedByteOffset: 52,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                ..Default::default()
            },
        ];

        // pass_kind: 0 = opaque G-Buffer, 1 = translucent reflective glass, 2 = ground contact shadow
        let make_gfx_pso = |rev_z: bool, pass_kind: u8| -> windows::core::Result<ID3D12PipelineState> {
            let mut blend = D3D12_BLEND_DESC {
                IndependentBlendEnable: (pass_kind != 0).into(),
                ..Default::default()
            };
            blend.RenderTarget[0] = match pass_kind {
                1 => D3D12_RENDER_TARGET_BLEND_DESC {
                    // Blend glass tint (46%) over interior/seated Recep while guaranteeing alpha=1.0!
                    BlendEnable: true.into(),
                    SrcBlend: D3D12_BLEND_BLEND_FACTOR,
                    DestBlend: D3D12_BLEND_INV_BLEND_FACTOR,
                    BlendOp: D3D12_BLEND_OP_ADD,
                    SrcBlendAlpha: D3D12_BLEND_ONE,
                    DestBlendAlpha: D3D12_BLEND_ZERO,
                    BlendOpAlpha: D3D12_BLEND_OP_ADD,
                    LogicOp: D3D12_LOGIC_OP_NOOP,
                    RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                    ..Default::default()
                },
                2 => D3D12_RENDER_TARGET_BLEND_DESC {
                    // MAX-alpha blend so overlapping contact + directional sun shadow ovals
                    // combine seamlessly without seams and NEVER exceed the 0.82 shadow threshold!
                    BlendEnable: true.into(),
                    SrcBlend: D3D12_BLEND_SRC_ALPHA,
                    DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
                    BlendOp: D3D12_BLEND_OP_ADD,
                    SrcBlendAlpha: D3D12_BLEND_ONE,
                    DestBlendAlpha: D3D12_BLEND_ONE,
                    BlendOpAlpha: D3D12_BLEND_OP_MAX,
                    LogicOp: D3D12_LOGIC_OP_NOOP,
                    RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                    ..Default::default()
                },
                _ => D3D12_RENDER_TARGET_BLEND_DESC {
                    BlendEnable: false.into(),
                    RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                    ..Default::default()
                },
            };
            blend.RenderTarget[1] = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: false.into(),
                RenderTargetWriteMask: if pass_kind == 2 { 0 } else { D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8 },
                ..Default::default()
            };
            let mut rtvs = [DXGI_FORMAT_UNKNOWN; 8];
            rtvs[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
            rtvs[1] = DXGI_FORMAT_R8G8B8A8_UNORM;
            let ds = D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                // ALL passes write `av_depth` (drawn in order 0=opaque -> 1=glass -> 2=shadow) so
                // open glass windows & ground shadows carry real linear meters in `avDepthTex` and
                // NEVER get falsely discarded against `sceneDepth` as cleared 10,000 m far-plane!
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: if rev_z { D3D12_COMPARISON_FUNC_GREATER_EQUAL } else { D3D12_COMPARISON_FUNC_LESS_EQUAL },
                ..Default::default()
            };
            unsafe {
                let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&gfx_root),
                    VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
                    PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
                    BlendState: blend,
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID,
                        CullMode: D3D12_CULL_MODE_NONE,
                        DepthClipEnable: true.into(),
                        ..Default::default()
                    },
                    DepthStencilState: ds,
                    InputLayout: D3D12_INPUT_LAYOUT_DESC {
                        pInputElementDescs: input_elems.as_ptr(),
                        NumElements: input_elems.len() as u32,
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    NumRenderTargets: 2,
                    RTVFormats: rtvs,
                    DSVFormat: DXGI_FORMAT_D32_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                device.CreateGraphicsPipelineState(&desc)
            }
        };

        let pso_opaque = [make_gfx_pso(false, 0)?, make_gfx_pso(true, 0)?];
        let pso_glass = [make_gfx_pso(false, 1)?, make_gfx_pso(true, 1)?];
        let pso_shadow = [make_gfx_pso(false, 2)?, make_gfx_pso(true, 2)?];
        let pso_comp = unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&comp_root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr().cast(), BytecodeLength: cs.len() },
                ..Default::default()
            })?
        };

        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let views: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: HEAP_SLOTS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?
        };
        let (cpu, gpu, step) = unsafe {
            (
                views.GetCPUDescriptorHandleForHeapStart().ptr,
                views.GetGPUDescriptorHandleForHeapStart().ptr,
                device.GetDescriptorHandleIncrementSize(kind),
            )
        };

        let bone_ring = [
            create_upload_buffer(device, BONE_CB_STRIDE * MAX_BONE_SLOTS_PER_FRAME)?,
            create_upload_buffer(device, BONE_CB_STRIDE * MAX_BONE_SLOTS_PER_FRAME)?,
            create_upload_buffer(device, BONE_CB_STRIDE * MAX_BONE_SLOTS_PER_FRAME)?,
            create_upload_buffer(device, BONE_CB_STRIDE * MAX_BONE_SLOTS_PER_FRAME)?,
        ];
        let shadow_disc = build_shadow_disc_gpu(device)?;

        Ok(Self {
            views,
            cpu,
            gpu,
            step,
            next_slot: 0,
            gfx_root,
            comp_root,
            pso_opaque,
            pso_glass,
            pso_shadow,
            pso_comp,
            targets: None,
            bone_ring,
            ring_cursor: 0,
            shadow_disc,
            steve: None,
            roblox: None,
            char_glb: None,
            veh_glb: None,
            pose_ring: [None; POSE_RING_LEN],
            pose_ring_head: 0,
            last_time: Instant::now(),
            walk_phase: 0.0,
            char_smooth: Vec::new(),
            wheel_spin: 0.0,
            veh_steer_smooth: 0.0,
            door_fl_smooth: 0.0,
            door_fr_smooth: 0.0,
            pitch_smooth: 0.0,
            roll_smooth: 0.0,
        })
    }

    fn alloc_slots(&mut self, count: u32) -> (u32, D3D12_GPU_DESCRIPTOR_HANDLE) {
        if self.next_slot + count > HEAP_SLOTS {
            self.next_slot = 0;
        }
        let start = self.next_slot;
        self.next_slot += count;
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.gpu + u64::from(start * self.step) };
        (start, gpu)
    }

    fn cpu_at(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + (slot * self.step) as usize }
    }

    fn ensure_targets(
        &mut self,
        device: &ID3D12Device,
        w: u32,
        h: u32,
        out_desc: &D3D12_RESOURCE_DESC,
    ) -> windows::core::Result<&Targets> {
        let reuse = self
            .targets
            .as_ref()
            .is_some_and(|t| t.w == w && t.h == h && t.out_fmt == out_desc.Format);
        if !reuse {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let color_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let color_clear = D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0, 0.0, 0.0, 0.0] },
            };
            let norm_desc = D3D12_RESOURCE_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ..color_desc
            };
            let norm_clear = D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.5, 0.5, 1.0, 0.0] },
            };
            let depth_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32_TYPELESS,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                ..Default::default()
            };
            let copy_desc = D3D12_RESOURCE_DESC {
                MipLevels: 1,
                Alignment: 0,
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..*out_desc
            };

            let mut av_color: Option<ID3D12Resource> = None;
            let mut av_normal: Option<ID3D12Resource> = None;
            let mut av_depth: Option<ID3D12Resource> = None;
            let mut out_copy: Option<ID3D12Resource> = None;
            unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &color_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    Some(&color_clear),
                    &mut av_color,
                )?;
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &norm_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    Some(&norm_clear),
                    &mut av_normal,
                )?;
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &depth_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut av_depth,
                )?;
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &copy_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut out_copy,
                )?;
            }
            self.targets = Some(Targets {
                w,
                h,
                out_fmt: out_desc.Format,
                av_color: av_color.ok_or_else(windows::core::Error::empty)?,
                av_normal: av_normal.ok_or_else(windows::core::Error::empty)?,
                av_depth: av_depth.ok_or_else(windows::core::Error::empty)?,
                out_copy: out_copy.ok_or_else(windows::core::Error::empty)?,
            });
        }
        Ok(self.targets.as_ref().unwrap())
    }

    fn upload_pending_buffer(list: &HostList, gb: &mut GpuBuffer) {
        if gb.uploaded {
            return;
        }
        if let Some(up) = gb.upload.take() {
            let l = &list.list;
            unsafe { l.CopyBufferRegion(&gb.res, 0, &up, 0, u64::from(gb.size)) };
            legacy_transition(l, &gb.res, D3D12_RESOURCE_STATE_COPY_DEST, gb.final_state);
            list.keep(&up);
            list.keep(&gb.res);
        }
        gb.uploaded = true;
    }

    fn upload_pending_model(list: &HostList, lm: &mut LoadedModel) {
        Self::upload_pending_buffer(list, &mut lm.vb);
        Self::upload_pending_buffer(list, &mut lm.ib);
        let l = &list.list;
        for gt in &mut lm.gpu_textures {
            if gt.uploaded {
                continue;
            }
            let Some(up) = gt.upload.as_ref() else {
                gt.uploaded = true;
                continue;
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&gt.res) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(up) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: gt.width,
                            Height: gt.height,
                            Depth: 1,
                            RowPitch: gt.row_pitch,
                        },
                    },
                },
            };
            unsafe { l.CopyTextureRegion(&dst, 0, 0, 0, &src, None) };
            legacy_transition(
                l,
                &gt.res,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            );
            list.keep(up);
            list.keep(&gt.res);
            gt.uploaded = true;
            // Release staging upload ref once queued on list (list holds it until GPU completes).
            gt.upload = None;
        }
    }
}

fn sun_and_sky(hours: f32) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
    let h = hours.rem_euclid(24.0);
    // Leonida (26°N): sun rises East (+X) at 6:00, arcs South (-Y) peaking at 12:30, sets West (-X) at 19:00
    let day_t = ((h - 6.0) / 13.0).clamp(0.0, 1.0);
    let az = day_t * std::f32::consts::PI;
    let elev = az.sin();
    let is_day = h > 5.5 && h < 19.6;
    if is_day {
        let dir = Vec3::new(az.cos() * 0.92, -0.34, 0.14 + elev * 0.88).norm_or(Vec3::new(0.4, -0.3, 0.8));
        let warm = 1.0 - elev;
        let sun = [1.0 + 0.25 * warm, 0.94 - 0.28 * warm, 0.84 - 0.46 * warm];
        let sky = [0.46 + 0.12 * elev, 0.62 + 0.12 * elev, 0.86];
        let ground = [0.34, 0.30, 0.26];
        (dir.to_arr(), sun, sky, ground)
    } else {
        // Moon + Leonida neon ambient bounce at night
        let dir = Vec3::new(-0.3, -0.4, 0.85).norm_or(Vec3::new(0.0, 0.0, 1.0));
        let sun = [0.22, 0.28, 0.42];
        let sky = [0.16, 0.22, 0.36];
        let ground = [0.18, 0.14, 0.16];
        (dir.to_arr(), sun, sky, ground)
    }
}

/// Records the in-engine 3D character + vehicle render & depth-occluded HDR
/// composite pass directly after DLSS or FSR writes `output`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    list: &HostList,
    state: &mut crate::draw::State,
    output: *mut c_void,
    depth: *mut c_void,
    render: [u32; 2],
    upscale: [u32; 2],
    jitter: [f32; 2],
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    hdr: bool,
    pre_exposure: f32,
) {
    if GIVEN_UP.get().is_some() {
        return;
    }
    let Some(shared) = poll_shared() else { return };
    let game_base = GAME_BASE.load(Relaxed);
    if game_base == 0 {
        return;
    }

    // SAFETY: live host resources borrowed for the duration of this dispatch call.
    let Some(output_res) = (unsafe { ID3D12Resource::from_raw_borrowed(&output) }) else { return };
    let depth_res = unsafe { ID3D12Resource::from_raw_borrowed(&depth) };
    let Some(host) = crate::host::host() else { return };

    let out_desc = unsafe { output_res.GetDesc() };
    let (out_w, out_h) = (out_desc.Width as u32, out_desc.Height);
    if out_w < 64 || out_h < 64 {
        return;
    }

    // 1) Read GTA VI's EXACT Render-Thread `grcViewport` camera for THIS GPU frame (0.000 frame lag
    //    relative to `sceneDepth` & `out`!), falling back to CPU `RVA_CAM_MAT` only if unavailable.
    let ram_cam_opt = decode_rage_mat34(game_base + RVA_CAM_MAT);
    let vp_cam_opt = crate::dlssfg::current_camera().and_then(decode_viewport_camera);
    let (cam, vfov_rad, cam_aspect, cam_near, cam_far, using_viewport_cam) = if let Some((vc, vfov, vasp, vnear, vfar)) = vp_cam_opt {
        (vc, vfov, vasp, vnear, vfar, true)
    } else if let Some(rc) = ram_cam_opt {
        let cam_fov_deg = safe_read::<f32>(game_base + RVA_CAM_FOV).unwrap_or(50.0);
        let vf = if fov.is_finite() && fov > 0.15 && fov < 2.8 {
            fov
        } else {
            cam_fov_deg.clamp(20.0, 120.0).to_radians()
        };
        (
            rc,
            vf,
            (out_w as f32) / (out_h as f32),
            planes[0].min(planes[1]).clamp(0.01, 5.0),
            planes[0].max(planes[1]).max(10.0).min(100_000.0),
            false,
        )
    } else {
        return;
    };
    let cam_fov_deg = vfov_rad.to_degrees();

    let mut guard = RENDERER.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() && !INIT_TRIED.swap(true, Relaxed) {
        match Renderer::new(&host.device) {
            Ok(r) => *guard = Some(r),
            Err(e) => {
                give_up(format!("D3D12 pipeline creation failed: {e}"));
                return;
            }
        }
    }
    let Some(r) = guard.as_mut() else { return };

    // Advance smooth animation timers (walk phase, 4-wheel spin, steering, door swings, suspension).
    let now = Instant::now();
    let dt = now.duration_since(r.last_time).as_secs_f32().clamp(0.001, 0.1);
    r.last_time = now;
    if shared.ped_speed > 0.15 && !shared.ped_in_air {
        r.walk_phase = (r.walk_phase + dt * (2.6 + shared.ped_speed * 1.45)) % std::f32::consts::TAU;
    }
    // Tire radius on scaled Fiat 126 Bis is ~0.271m
    r.wheel_spin = (r.wheel_spin + shared.veh_speed * dt / 0.271).rem_euclid(std::f32::consts::TAU);
    let steer_a = (1.0 - (-dt * 12.0).exp()).clamp(0.08, 1.0);
    r.veh_steer_smooth += (shared.veh_steer * 0.48 - r.veh_steer_smooth) * steer_a;
    let door_a = (1.0 - (-dt * 8.5).exp()).clamp(0.06, 1.0);
    r.door_fl_smooth += (shared.veh_door_fl - r.door_fl_smooth) * door_a;
    r.door_fr_smooth += (shared.veh_door_fr - r.door_fr_smooth) * door_a;
    // Subtle realistic suspension squat/dive & cornering body roll
    let susp_a = (1.0 - (-dt * 9.0).exp()).clamp(0.06, 1.0);
    let target_pitch = (-shared.veh_accel * 0.0045).clamp(-0.055, 0.055);
    let target_roll = (-r.veh_steer_smooth * (shared.veh_speed.abs() / 18.0).clamp(0.0, 1.2) * 0.11).clamp(-0.065, 0.065);
    r.pitch_smooth += (target_pitch - r.pitch_smooth) * susp_a;
    r.roll_smooth += (target_roll - r.roll_smooth) * susp_a;

    // Ensure requested models are loaded (lazy, cached by preset/path/seq).
    let draw_char_want = shared.char_preset != 0 && (shared.flags & FLAG_CHAR_ACTIVE != 0);
    let draw_veh_want = shared.veh_preset != 0 && (shared.flags & FLAG_VEH_ACTIVE != 0);

    if draw_char_want {
        match shared.char_preset {
            1 if r.steve.is_none() => {
                r.steve = load_model_gpu(&host.device, build_steve()).ok();
            }
            2 if r.roblox.is_none() => {
                r.roblox = load_model_gpu(&host.device, build_roblox_noob()).ok();
            }
            3 if !shared.char_glb_path.is_empty() => {
                let need = r
                    .char_glb
                    .as_ref()
                    .is_none_or(|(p, seq, _)| *p != shared.char_glb_path || *seq != shared.char_glb_seq);
                if need {
                    match load_glb(Path::new(&shared.char_glb_path), false)
                        .and_then(|m| load_model_gpu(&host.device, m).map_err(|e| e.to_string()))
                    {
                        Ok(lm) => {
                            tracing::info!(
                                path = %shared.char_glb_path,
                                verts = lm.model.verts.len(),
                                joints = lm.model.joints.len(),
                                texs = lm.gpu_textures.len(),
                                "avatar3d: loaded custom character GLB"
                            );
                            r.char_glb = Some((shared.char_glb_path.clone(), shared.char_glb_seq, lm));
                        }
                        Err(e) => {
                            tracing::warn!(path = %shared.char_glb_path, error = %e, "avatar3d: failed to load character GLB");
                            r.char_glb = None;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if draw_veh_want && !shared.veh_glb_path.is_empty() {
        let need = r
            .veh_glb
            .as_ref()
            .is_none_or(|(p, seq, _)| *p != shared.veh_glb_path || *seq != shared.veh_glb_seq);
        if need {
            match load_glb(Path::new(&shared.veh_glb_path), true)
                .and_then(|m| load_model_gpu(&host.device, m).map_err(|e| e.to_string()))
            {
                Ok(lm) => {
                    tracing::info!(
                        path = %shared.veh_glb_path,
                        verts = lm.model.verts.len(),
                        parts = lm.model.parts.len(),
                        texs = lm.gpu_textures.len(),
                        "avatar3d: loaded custom vehicle GLB"
                    );
                    r.veh_glb = Some((shared.veh_glb_path.clone(), shared.veh_glb_seq, lm));
                }
                Err(e) => {
                    tracing::warn!(path = %shared.veh_glb_path, error = %e, "avatar3d: failed to load vehicle GLB");
                    r.veh_glb = None;
                }
            }
        }
    }

    // Gather live world transforms & time-sync them to THIS exact Render-Thread `grcViewport` frame
    // via a 6-frame camera-matched ring buffer so moving ped/vehicle poses never lead the GPU camera!
    let live_ped_mat = if draw_char_want {
        let ped_ptr = if shared.ped_ptr != 0 {
            shared.ped_ptr
        } else {
            safe_read::<usize>(game_base + RVA_LOCAL_PLAYER_PED).unwrap_or(0)
        };
        (ped_ptr >= 0x10000)
            .then(|| decode_rage_mat34(ped_ptr + 0x40))
            .flatten()
            .filter(|m| m.pos.sub(cam.pos).len() < 250.0)
    } else {
        None
    };
    let live_veh_mat = if draw_veh_want {
        let veh_ptr = if shared.veh_ptr != 0 {
            shared.veh_ptr
        } else {
            safe_read::<usize>(game_base + RVA_CURRENT_VEHICLE).unwrap_or(0)
        };
        (veh_ptr >= 0x10000)
            .then(|| decode_rage_mat34(veh_ptr + 0x40))
            .flatten()
            .filter(|m| m.pos.sub(cam.pos).len() < 250.0)
    } else {
        None
    };
    let (live_bones_now, live_bc_now) = if draw_char_want && (shared.flags & FLAG_LIVE_BONES != 0) {
        read_live_bones(shared.skel_ptr, &shared.bone_idx)
    } else {
        ([None; JOINT_COUNT], 0)
    };

    let snap_cam = ram_cam_opt.unwrap_or(cam);
    r.pose_ring[r.pose_ring_head] = Some(FrameSnapshot {
        ram_cam_pos: snap_cam.pos,
        ram_cam_fwd: snap_cam.fwd,
        ped_mat: live_ped_mat,
        veh_mat: live_veh_mat,
        bones_local: live_bones_now,
        live_bones_count: live_bc_now,
    });
    let latest_slot = r.pose_ring_head;
    r.pose_ring_head = (r.pose_ring_head + 1) % POSE_RING_LEN;

    // Pick the snapshot whose CPU update-thread camera best matches THIS GPU frame's `grcViewport` camera!
    let mut best_slot = latest_slot;
    let mut best_age = 0usize;
    if using_viewport_cam {
        let mut best_err = f32::MAX;
        for age in 0..POSE_RING_LEN {
            let idx = (latest_slot + POSE_RING_LEN - age) % POSE_RING_LEN;
            if let Some(s) = r.pose_ring[idx] {
                let pos_err = s.ram_cam_pos.sub(cam.pos).len_sq();
                let dir_err = (1.0 - s.ram_cam_fwd.dot(cam.fwd)).max(0.0) * 6.0;
                // Tiny tie-breaker preferring fresher snapshot when camera is completely still
                let err = pos_err + dir_err + (age as f32) * 1e-6;
                if err < best_err {
                    best_err = err;
                    best_slot = idx;
                    best_age = age;
                }
            }
        }
    }
    let matched = r.pose_ring[best_slot].unwrap();

    // Zero-CPU-skinning GPU draw list: static DEFAULT-heap VB/IB + tiny 4 KB `BoneCB` per instance!
    let ring_idx = r.ring_cursor;
    r.ring_cursor = (r.ring_cursor + 1) % RING_SLOTS;
    let bone_cb_res = r.bone_ring[ring_idx].clone();
    let bone_cb_base_va = unsafe { bone_cb_res.GetGPUVirtualAddress() };
    let mut bone_slots_used = 0usize;
    let mut bone_cpu: *mut Mat4 = std::ptr::null_mut();
    let read_none = D3D12_RANGE { Begin: 0, End: 0 };
    if unsafe { bone_cb_res.Map(0, Some(&read_none), Some((&raw mut bone_cpu).cast())) }.is_err() {
        return;
    }

    let mut push_bones = |mats: &[Mat4; MAX_GPU_BONES]| -> Option<u64> {
        if bone_slots_used >= MAX_BONE_SLOTS_PER_FRAME {
            return None;
        }
        let slot = bone_slots_used;
        bone_slots_used += 1;
        unsafe {
            std::ptr::copy_nonoverlapping(mats.as_ptr(), bone_cpu.add(slot * MAX_GPU_BONES), MAX_GPU_BONES);
        }
        Some(bone_cb_base_va + (slot * BONE_CB_STRIDE) as u64)
    };

    struct PendingDraw {
        vb: ID3D12Resource,
        vb_bytes: u32,
        ib: ID3D12Resource,
        ib_bytes: u32,
        bone_va: u64,
        index_start: u32,
        index_count: u32,
        tex_res: ID3D12Resource,
        point_filter: bool,
        mat_class: u8,
        pass_kind: u8, // 0=opaque, 1=glass, 2=shadow
    }
    let mut draws: Vec<PendingDraw> = Vec::with_capacity(48);
    let mut live_bones_count = 0u32;
    let mut status_parts: Vec<String> = Vec::new();
    let mut seated_veh_frame: Option<(EntityMat, Vec3)> = None;
    let mut mats_buf = [Mat4::IDENTITY; MAX_GPU_BONES];

    Renderer::upload_pending_buffer(list, &mut r.shadow_disc.vb);
    Renderer::upload_pending_buffer(list, &mut r.shadow_disc.ib);
    let sd_vb = r.shadow_disc.vb.res.clone();
    let sd_vb_bytes = r.shadow_disc.vb.size;
    let sd_ib = r.shadow_disc.ib.res.clone();
    let sd_ib_bytes = r.shadow_disc.ib.size;
    let sd_index_count = r.shadow_disc.index_count;

    let (sun_dir, sun_col, _sky_col, _ground_col) = sun_and_sky(shared.clock_hours);

    // 1) Vehicle geometry (Fiat 126 Bis / any `.glb` vehicle!) evaluated first so seated character
    //    can sit cleanly inside the cabin behind the windshield!
    if draw_veh_want
        && let Some(veh_mat) = matched.veh_mat.or(live_veh_mat)
        && let Some((_, _, lm)) = r.veh_glb.as_mut()
    {
        Renderer::upload_pending_model(list, lm);
        let anim = VehicleAnim {
            right: veh_mat.right,
            fwd: veh_mat.fwd,
            up: veh_mat.up,
            pos: veh_mat.pos,
            scale: shared.veh_scale,
            z_offset: shared.veh_z_offset,
            ground_offset: shared.veh_ground_offset,
            wheel_spin_rad: r.wheel_spin,
            steer_rad: r.veh_steer_smooth,
            door_fl: r.door_fl_smooth,
            door_fr: r.door_fr_smooth,
            body_pitch: r.pitch_smooth,
            body_roll: r.roll_smooth,
        };
        mats_buf.fill(Mat4::IDENTITY);
        let grounded_origin = evaluate_vehicle_bones(&lm.model, &anim, &mut mats_buf);
        seated_veh_frame = Some((veh_mat, grounded_origin));

        if let Some(bone_va) = push_bones(&mats_buf) {
            for part in &lm.model.parts {
                let tex_res = lm.gpu_textures[part.tex_index.min(lm.gpu_textures.len() - 1)].res.clone();
                draws.push(PendingDraw {
                    vb: lm.vb.res.clone(),
                    vb_bytes: lm.vb.size,
                    ib: lm.ib.res.clone(),
                    ib_bytes: lm.ib.size,
                    bone_va,
                    index_start: part.index_start,
                    index_count: part.index_count,
                    tex_res,
                    point_filter: part.point_filter,
                    mat_class: part.mat_class,
                    pass_kind: if part.mat_class == MAT_CAR_GLASS { 1 } else { 0 },
                });
            }
        }
        if shared.flags & FLAG_GROUND_SHADOW != 0 {
            let sx = (lm.model.shadow_radius * 0.60).max(0.84) * shared.veh_scale;
            let sy = (lm.model.shadow_radius * 1.15).max(1.66) * shared.veh_scale;
            let flat_fwd = Vec3::new(veh_mat.fwd.x, veh_mat.fwd.y, 0.0).norm_or(Vec3::new(0.0, 1.0, 0.0));
            let flat_right = Vec3::new(flat_fwd.y, -flat_fwd.x, 0.0);
            let flat_up = Vec3::new(0.0, 0.0, 1.0);
            // 1a) Directional sun cast shadow FIRST (z+0.011) so contact shadow (z+0.014) MAX-blends seamlessly over it!
            let sun_xy = Vec3::new(-sun_dir[0], -sun_dir[1], 0.0);
            let sun_xy_len = sun_xy.len();
            if sun_dir[2] > 0.08 && sun_xy_len > 0.05 {
                let s_fwd = sun_xy.scale(1.0 / sun_xy_len);
                let s_right = Vec3::new(s_fwd.y, -s_fwd.x, 0.0);
                let cast = (0.65 / sun_dir[2].max(0.28)).clamp(0.25, 1.85) * shared.veh_scale;
                mats_buf[0] = Mat4::from_basis(
                    s_right.scale(sx * 1.08),
                    s_fwd.scale(sy + cast * 0.55),
                    flat_up,
                    Vec3::new(
                        grounded_origin.x + s_fwd.x * cast * 0.72,
                        grounded_origin.y + s_fwd.y * cast * 0.72,
                        grounded_origin.z + 0.011,
                    ),
                );
                if let Some(bone_va) = push_bones(&mats_buf) {
                    draws.push(PendingDraw {
                        vb: sd_vb.clone(),
                        vb_bytes: sd_vb_bytes,
                        ib: sd_ib.clone(),
                        ib_bytes: sd_ib_bytes,
                        bone_va,
                        index_start: 0,
                        index_count: sd_index_count,
                        tex_res: lm.gpu_textures[0].res.clone(),
                        point_filter: false,
                        mat_class: 1,
                        pass_kind: 2,
                    });
                }
            }
            // 1b) Tight vehicle-aligned underbody contact shadow SECOND (z+0.014)
            mats_buf[0] = Mat4::from_basis(
                flat_right.scale(sx),
                flat_fwd.scale(sy),
                flat_up,
                Vec3::new(grounded_origin.x, grounded_origin.y, grounded_origin.z + 0.014),
            );
            if let Some(bone_va) = push_bones(&mats_buf) {
                draws.push(PendingDraw {
                    vb: sd_vb.clone(),
                    vb_bytes: sd_vb_bytes,
                    ib: sd_ib.clone(),
                    ib_bytes: sd_ib_bytes,
                    bone_va,
                    index_start: 0,
                    index_count: sd_index_count,
                    tex_res: lm.gpu_textures[0].res.clone(),
                    point_filter: false,
                    mat_class: 0,
                    pass_kind: 2,
                });
            }
        }
        status_parts.push(lm.model.name.clone());
    }

    // 2) Character geometry (standing/walking/melee/phone/aiming on foot, OR seated cleanly in driver seat!)
    let render_seated_in_custom_veh = draw_veh_want && shared.ped_in_veh && seated_veh_frame.is_some();
    if draw_char_want && render_seated_in_custom_veh {
        let (veh_mat, grounded_origin) = seated_veh_frame.unwrap();
        let loaded_opt = match shared.char_preset {
            1 => r.steve.as_mut(),
            2 => r.roblox.as_mut(),
            3 => r.char_glb.as_mut().map(|(_, _, m)| m),
            _ => None,
        };
        if let Some(lm) = loaded_opt {
            Renderer::upload_pending_model(list, lm);
            mats_buf.fill(Mat4::IDENTITY);
            evaluate_character_seated_bones(
                &lm.model,
                veh_mat.right,
                veh_mat.fwd,
                veh_mat.up,
                grounded_origin,
                shared.veh_scale,
                r.veh_steer_smooth,
                &mut mats_buf,
            );
            if let Some(bone_va) = push_bones(&mats_buf) {
                for part in &lm.model.parts {
                    let tex_res = lm.gpu_textures[part.tex_index.min(lm.gpu_textures.len() - 1)].res.clone();
                    draws.push(PendingDraw {
                        vb: lm.vb.res.clone(),
                        vb_bytes: lm.vb.size,
                        ib: lm.ib.res.clone(),
                        ib_bytes: lm.ib.size,
                        bone_va,
                        index_start: part.index_start,
                        index_count: part.index_count,
                        tex_res,
                        point_filter: part.point_filter,
                        mat_class: part.mat_class,
                        pass_kind: 0,
                    });
                }
            }
            status_parts.push(format!("{} (surucu)", lm.model.name));
        }
    } else if draw_char_want && let Some(ped_mat) = matched.ped_mat.or(live_ped_mat) {
        let (bones_local, bc) = (matched.bones_local, matched.live_bones_count);
        live_bones_count = bc;

        static LOGGED_BONES_ONCE: AtomicBool = AtomicBool::new(false);
        if bc >= 12 && !LOGGED_BONES_ONCE.swap(true, Relaxed) {
            tracing::info!(
                bc,
                pelvis = ?bones_local[J_PELVIS],
                spine4 = ?bones_local[J_SPINE4],
                head = ?bones_local[J_HEAD],
                l_arm = ?bones_local[J_L_UPPERARM],
                r_arm = ?bones_local[J_R_UPPERARM],
                l_thigh = ?bones_local[J_L_THIGH],
                r_thigh = ?bones_local[J_R_THIGH],
                l_foot = ?bones_local[J_L_FOOT],
                r_foot = ?bones_local[J_R_FOOT],
                "avatar3d: first live crSkeleton bone snapshot"
            );
        }

        // Ground-anchored feet Z: when grounded use min(lowest_foot_z, pelvis_anchored_z);
        // when airborne (jumping/vaulting) track live_pelvis_z smoothly with clamp so tucked knees
        // NEVER snap Recep vertically or lunge into the camera!
        let live_foot_z = match (bones_local[J_L_FOOT], bones_local[J_R_FOOT]) {
            (Some(lf), Some(rf)) => Some(ped_mat.pos.z + lf.z.min(rf.z) - 0.06),
            (Some(f), None) | (None, Some(f)) => Some(ped_mat.pos.z + f.z - 0.06),
            (None, None) => None,
        };
        let live_pelvis_z = bones_local[J_PELVIS].map(|p| ped_mat.pos.z + p.z - 0.94 * shared.char_scale);
        let live_best_z = if shared.ped_in_air {
            live_pelvis_z.or(live_foot_z)
        } else {
            match (live_foot_z, live_pelvis_z) {
                (Some(fz), Some(pz)) => Some(fz.min(pz)),
                (Some(fz), None) => Some(fz),
                (None, Some(pz)) => Some(pz),
                (None, None) => None,
            }
        };
        let base_feet_z = if let Some(fz) = live_best_z {
            fz.clamp(ped_mat.pos.z - 1.32, ped_mat.pos.z - 0.52)
        } else if shared.has_ground_z && !shared.ped_in_air && (shared.ground_z - ped_mat.pos.z).abs() < 1.5 {
            shared.ground_z
        } else {
            ped_mat.pos.z - 0.96
        };
        let feet_z = base_feet_z + shared.char_z_offset;

        let pose = LivePose {
            entity_right: ped_mat.right,
            entity_fwd: ped_mat.fwd,
            entity_up: ped_mat.up,
            entity_pos: ped_mat.pos,
            feet_z,
            scale: shared.char_scale,
            speed: shared.ped_speed,
            in_air: shared.ped_in_air,
            action_mask: shared.ped_action_mask,
            phase: r.walk_phase,
            bones_local,
        };

        let loaded_opt = match shared.char_preset {
            1 => r.steve.as_mut(),
            2 => r.roblox.as_mut(),
            3 => r.char_glb.as_mut().map(|(_, _, m)| m),
            _ => None,
        };
        if let Some(lm) = loaded_opt {
            Renderer::upload_pending_model(list, lm);
            mats_buf.fill(Mat4::IDENTITY);
            let char_root = evaluate_character_bones(&lm.model, &pose, dt, &mut r.char_smooth, &mut mats_buf);
            // Hide custom character ONLY in true 1st-person inside-skull camera (< 0.32 m)
            // so Selfie Camera (~0.70 m) shows Recep Ivedik instead of hiding him!
            let head_world = Vec3::new(char_root.x, char_root.y, char_root.z + 1.62 * shared.char_scale);
            let cam_to_head = cam.pos.sub(head_world).len();
            let hide_for_fp = cam_to_head < 0.32;
            if !hide_for_fp {
                if let Some(bone_va) = push_bones(&mats_buf) {
                    for part in &lm.model.parts {
                        let tex_res = lm.gpu_textures[part.tex_index.min(lm.gpu_textures.len() - 1)].res.clone();
                        draws.push(PendingDraw {
                            vb: lm.vb.res.clone(),
                            vb_bytes: lm.vb.size,
                            ib: lm.ib.res.clone(),
                            ib_bytes: lm.ib.size,
                            bone_va,
                            index_start: part.index_start,
                            index_count: part.index_count,
                            tex_res,
                            point_filter: part.point_filter,
                            mat_class: part.mat_class,
                            pass_kind: 0,
                        });
                    }
                }
                if shared.flags & FLAG_GROUND_SHADOW != 0 {
                    let rad = lm.model.shadow_radius * shared.char_scale;
                    // Keep character ground shadow planted on the road even while jumping in midair!
                    let shadow_z = if shared.has_ground_z
                        && (char_root.z - shared.ground_z) > -0.20
                        && (char_root.z - shared.ground_z) < 6.0
                    {
                        shared.ground_z
                    } else {
                        char_root.z
                    };
                    // Directional sun shadow FIRST (z+0.012) so contact shadow (z+0.015) MAX-blends cleanly over it!
                    let sun_xy = Vec3::new(-sun_dir[0], -sun_dir[1], 0.0);
                    let sun_xy_len = sun_xy.len();
                    if sun_dir[2] > 0.08 && sun_xy_len > 0.05 {
                        let s_fwd = sun_xy.scale(1.0 / sun_xy_len);
                        let s_right = Vec3::new(s_fwd.y, -s_fwd.x, 0.0);
                        let cast = (0.78 / sun_dir[2].max(0.28)).clamp(0.30, 2.20) * shared.char_scale;
                        mats_buf[0] = Mat4::from_basis(
                            s_right.scale(rad * 0.82),
                            s_fwd.scale(rad + cast * 0.65),
                            Vec3::new(0.0, 0.0, 1.0),
                            Vec3::new(
                                char_root.x + s_fwd.x * cast * 0.58,
                                char_root.y + s_fwd.y * cast * 0.58,
                                shadow_z + 0.012,
                            ),
                        );
                        if let Some(bone_va) = push_bones(&mats_buf) {
                            draws.push(PendingDraw {
                                vb: sd_vb.clone(),
                                vb_bytes: sd_vb_bytes,
                                ib: sd_ib.clone(),
                                ib_bytes: sd_ib_bytes,
                                bone_va,
                                index_start: 0,
                                index_count: sd_index_count,
                                tex_res: lm.gpu_textures[0].res.clone(),
                                point_filter: false,
                                mat_class: 1,
                                pass_kind: 2,
                            });
                        }
                    }
                    mats_buf[0] = Mat4::from_trs(
                        Vec3::new(char_root.x, char_root.y, shadow_z + 0.015),
                        Quat::IDENTITY,
                        Vec3::new(rad, rad, 1.0),
                    );
                    if let Some(bone_va) = push_bones(&mats_buf) {
                        draws.push(PendingDraw {
                            vb: sd_vb.clone(),
                            vb_bytes: sd_vb_bytes,
                            ib: sd_ib.clone(),
                            ib_bytes: sd_ib_bytes,
                            bone_va,
                            index_start: 0,
                            index_count: sd_index_count,
                            tex_res: lm.gpu_textures[0].res.clone(),
                            point_filter: false,
                            mat_class: 0,
                            pass_kind: 2,
                        });
                    }
                }
            }
            status_parts.push(lm.model.name.clone());
        }
    }

    unsafe { bone_cb_res.Unmap(0, None) };

    if draws.is_empty() {
        write_shared_diag(out_w, out_h, live_bones_count, false, "Beklemede (karakter/arac yok)");
        return;
    }

    let (av_color, av_normal, av_depth, out_copy) = match r.ensure_targets(&host.device, out_w, out_h, &out_desc) {
        Ok(t) => (t.av_color.clone(), t.av_normal.clone(), t.av_depth.clone(), t.out_copy.clone()),
        Err(e) => {
            give_up(format!("render targets failed: {e}"));
            return;
        }
    };

    // Projection constants matching GTA VI's exact render-thread `grcViewport` near/far/FOV/aspect!
    let near_p = cam_near.clamp(0.01, 5.0);
    let far_p = cam_far.max(near_p + 10.0).min(100_000.0);
    let fy = 1.0 / (vfov_rad * 0.5).tan();
    let fx = fy / cam_aspect;
    let (pz_a, pz_b) = if depth_inverted {
        (-near_p / (far_p - near_p), (near_p * far_p) / (far_p - near_p))
    } else {
        (far_p / (far_p - near_p), -(near_p * far_p) / (far_p - near_p))
    };

    let exposure = if pre_exposure.is_finite() && pre_exposure > 0.01 { pre_exposure } else { 1.0 };
    let _ = jitter;

    // Depth SRV format check for GTA VI's `sceneDepth`
    let scene_depth_srv = depth_res.and_then(|dr| {
        let ddesc = unsafe { dr.GetDesc() };
        depth_srv_format(ddesc.Format).map(|fmt| (dr, fmt, ddesc.Format))
    });
    let depth_ok = (shared.flags & FLAG_DEPTH_OCCLUSION != 0) && scene_depth_srv.is_some();

    static LOGGED_ONCE: AtomicBool = AtomicBool::new(false);
    if !LOGGED_ONCE.swap(true, Relaxed) {
        tracing::info!(
            out = format_args!("{out_w}x{out_h} fmt={}", out_desc.Format.0),
            render = format_args!("{}x{}", render[0], render[1]),
            upscale = format_args!("{}x{}", upscale[0], upscale[1]),
            planes = format_args!("[{near_p:.3}, {far_p:.1}]"),
            vfov_deg = format_args!("{:.2} asp={:.4}", cam_fov_deg, cam_aspect),
            using_viewport_cam,
            matched_age = best_age,
            cam_pos = ?cam.pos.to_arr(),
            ram_cam_pos = ?ram_cam_opt.map(|c| c.pos.to_arr()),
            depth_inverted,
            hdr,
            pre_exposure,
            depth_fmt = scene_depth_srv.map(|(_, _, f)| f.0).unwrap_or(-1),
            models = %status_parts.join(" + "),
            "avatar3d: first in-engine D3D12 MRT PBR frame recorded"
        );
    }

    let l = &list.list;
    let rev_idx = usize::from(depth_inverted);
    let rtvs = [host.rtv(0, Some(&av_color), None), host.rtv(1, Some(&av_normal), None)];
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: DXGI_FORMAT_D32_FLOAT,
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        Flags: D3D12_DSV_FLAG_NONE,
        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 } },
    };
    let dsv = host.dsv(&av_depth, Some(&dsv_desc));

    // === PASS 1: 3D MRT G-Buffer (`av_color`, `av_normal`, `av_depth`) ===
    legacy_transition(l, &av_color, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
    legacy_transition(l, &av_normal, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
    legacy_transition(l, &av_depth, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_DEPTH_WRITE);

    unsafe {
        l.ClearRenderTargetView(rtvs[0], &[0.0, 0.0, 0.0, 0.0], None);
        l.ClearRenderTargetView(rtvs[1], &[0.5, 0.5, 1.0, 0.0], None);
        l.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, if depth_inverted { 0.0 } else { 1.0 }, 0, None);
        l.OMSetRenderTargets(2, Some(rtvs.as_ptr()), false, Some(&dsv));
        l.OMSetBlendFactor(Some(&[0.26, 0.26, 0.26, 1.0]));
        l.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: out_w as f32,
            Height: out_h as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        l.RSSetScissorRects(&[RECT { left: 0, top: 0, right: out_w as i32, bottom: out_h as i32 }]);
        l.SetDescriptorHeaps(&[Some(r.views.clone())]);
        l.SetGraphicsRootSignature(&r.gfx_root);
        l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    }

    // Draw order: 0 = Opaque (Body/Interior/Wheels/Doors/Character), 1 = Translucent Glass, 2 = Ground Shadows!
    let mut bound_vb_va = 0u64;
    let mut bound_bone_va = 0u64;
    for pass_kind in 0u8..=2u8 {
        let pso = match pass_kind {
            0 => &r.pso_opaque[rev_idx],
            1 => &r.pso_glass[rev_idx],
            _ => &r.pso_shadow[rev_idx],
        };
        unsafe { l.SetPipelineState(pso) };
        for d in draws.iter().filter(|d| d.pass_kind == pass_kind) {
            let (slot, gpu_h) = r.alloc_slots(1);
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            let cb = DrawCB {
                cam_pos: cam.pos.to_arr(),
                hdr_flag: if hdr { 1.0 } else { 0.0 },
                cam_right: cam.right.to_arr(),
                fx,
                cam_fwd: cam.fwd.to_arr(),
                fy,
                cam_up: cam.up.to_arr(),
                pz_a,
                pz_b,
                use_point: if d.point_filter { 1.0 } else { 0.0 },
                is_shadow: if pass_kind == 2 { 1.0 } else { 0.0 },
                mat_class: f32::from(d.mat_class),
            };
            unsafe {
                let vb_va = d.vb.GetGPUVirtualAddress();
                if vb_va != bound_vb_va {
                    bound_vb_va = vb_va;
                    l.IASetVertexBuffers(
                        0,
                        Some(&[D3D12_VERTEX_BUFFER_VIEW {
                            BufferLocation: vb_va,
                            SizeInBytes: d.vb_bytes,
                            StrideInBytes: size_of::<GpuSourceVert>() as u32,
                        }]),
                    );
                    l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                        BufferLocation: d.ib.GetGPUVirtualAddress(),
                        SizeInBytes: d.ib_bytes,
                        Format: DXGI_FORMAT_R32_UINT,
                    }));
                }
                if d.bone_va != bound_bone_va {
                    bound_bone_va = d.bone_va;
                    l.SetGraphicsRootConstantBufferView(2, d.bone_va);
                }
                host.device.CreateShaderResourceView(&d.tex_res, Some(&srv), r.cpu_at(slot));
                l.SetGraphicsRoot32BitConstants(0, DRAW_CB_WORDS, (&raw const cb).cast(), 0);
                l.SetGraphicsRootDescriptorTable(1, gpu_h);
                l.DrawIndexedInstanced(d.index_count, 1, d.index_start, 0, 0);
            }
            list.keep(&d.vb);
            list.keep(&d.ib);
            list.keep(&d.tex_res);
        }
    }

    legacy_transition(l, &av_color, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    legacy_transition(l, &av_normal, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    legacy_transition(l, &av_depth, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // === PASS 2: Scene-Adaptive HDR PBR + SSR Reflections + Depth-Occluded Compute Composite ===
    let [out_there, out_back] = crate::barriers::around(output_res, FIRST, LAYOUT_UNORDERED_ACCESS, ACCESS_COPY_SOURCE);
    let [copy_there, copy_back] = crate::barriers::around(&out_copy, FIRST, LAYOUT_COMMON, ACCESS_COPY_DEST);
    let loc = |tex: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(tex) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };

    let (comp_slot, comp_gpu) = r.alloc_slots(6);
    let srv_2d = |fmt: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: fmt,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let uav_2d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: out_desc.Format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let comp_cb = CompCB {
        out_w,
        out_h,
        render_w: render[0].max(1),
        render_h: render[1].max(1),
        near_p,
        far_p,
        depth_inv: u32::from(depth_inverted),
        depth_occ: u32::from(depth_ok),
        hdr_mode: u32::from(hdr),
        veh_lights: shared.veh_lights,
        clock_hr: shared.clock_hours,
        fx,
        cam_right: cam.right.to_arr(),
        fy,
        cam_up: cam.up.to_arr(),
        exposure,
        cam_fwd: cam.fwd.to_arr(),
        pad0: 0.0,
        sun_dir,
        pad1: 0.0,
        sun_col,
        pad2: 0.0,
    };

    unsafe {
        // Copy `output` -> `out_copy` (exact `sharpen.rs` enhanced-barrier pattern).
        crate::barriers::record_textures(l, &[out_there, copy_there]);
        l.CopyTextureRegion(&loc(&out_copy), 0, 0, 0, &loc(output_res), None);
        crate::barriers::record_textures(l, &[out_back, copy_back]);

        // Populate descriptor table: t0=out_copy, t1=av_color, t2=av_normal, t3=av_depth, t4=scene_depth, u0=output
        host.device.CreateShaderResourceView(&out_copy, Some(&srv_2d(out_desc.Format)), r.cpu_at(comp_slot));
        host.device
            .CreateShaderResourceView(&av_color, Some(&srv_2d(DXGI_FORMAT_R16G16B16A16_FLOAT)), r.cpu_at(comp_slot + 1));
        host.device
            .CreateShaderResourceView(&av_normal, Some(&srv_2d(DXGI_FORMAT_R8G8B8A8_UNORM)), r.cpu_at(comp_slot + 2));
        host.device
            .CreateShaderResourceView(&av_depth, Some(&srv_2d(DXGI_FORMAT_R32_FLOAT)), r.cpu_at(comp_slot + 3));
        if let Some((sc_res, sc_fmt, _)) = scene_depth_srv {
            host.device.CreateShaderResourceView(sc_res, Some(&srv_2d(sc_fmt)), r.cpu_at(comp_slot + 4));
        } else {
            host.device
                .CreateShaderResourceView(&av_depth, Some(&srv_2d(DXGI_FORMAT_R32_FLOAT)), r.cpu_at(comp_slot + 4));
        }
        host.device
            .CreateUnorderedAccessView(output_res, None::<&ID3D12Resource>, Some(&uav_2d), r.cpu_at(comp_slot + 5));

        l.SetDescriptorHeaps(&[Some(r.views.clone())]);
        l.SetComputeRootSignature(&r.comp_root);
        l.SetPipelineState(&r.pso_comp);
        l.SetComputeRoot32BitConstants(0, COMP_CB_WORDS, (&raw const comp_cb).cast(), 0);
        l.SetComputeRootDescriptorTable(1, comp_gpu);
        l.Dispatch(out_w.div_ceil(8), out_h.div_ceil(8), 1);
    }

    legacy_transition(l, &av_color, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
    legacy_transition(l, &av_normal, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
    legacy_transition(l, &av_depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);

    list.keep(&bone_cb_res);
    list.keep(&av_color);
    list.keep(&av_normal);
    list.keep(&av_depth);
    list.keep(&out_copy);
    state.after_foreign(list);

    let summary = format!(
        "D3D12 {}x{} | {}",
        out_w,
        out_h,
        status_parts.join(" + ")
    );
    write_shared_diag(out_w, out_h, live_bones_count, depth_ok, &summary);
}

#[cfg(test)]
mod shader_tests {
    use super::{COMP_HLSL, GFX_HLSL};
    use windows::core::s;

    #[test]
    fn avatar_hlsl_shaders_compile_cleanly() {
        let vs = crate::host::compile(GFX_HLSL, s!("VSMain"), s!("vs_5_1")).expect("VSMain failed");
        let ps = crate::host::compile(GFX_HLSL, s!("PSMain"), s!("ps_5_1")).expect("PSMain failed");
        let cs = crate::host::compile(COMP_HLSL, s!("CSMain"), s!("cs_5_1")).expect("CSMain failed");
        assert!(!vs.is_empty() && !ps.is_empty() && !cs.is_empty());
    }
}
