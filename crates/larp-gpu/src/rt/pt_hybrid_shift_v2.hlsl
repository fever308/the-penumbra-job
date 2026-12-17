// ============================================================================
// HybridShift v2: ReSTIR PT Temporal Diffuse Resampling Pass (PtTemporalShiftCS)
// ============================================================================
// Canonical rebased u247 tail: [HS_BASE_U247 = 0x17049800u .. HS_U247_END = 0x1B44E600u)
// Uses clean-room GPL-3.0-or-later penumbra_restir_pt.hlsli (zero proprietary headers).
//
// Fresh Host Root Signature (10 / 64 root DWORDs):
//   Param 0: Root CBV   b0, space0  (TemporalShiftCB, 160 B / 40 DW, 256-B aligned)
//   Param 1: Root UAV   u0, space0  (RWByteAddressBuffer hsBuf: u247 GPU VA or private buf)
//   Param 2: Root UAV   u1, space0  (RWStructuredBuffer<PtPathReservoirPacked> ptReservoirBuf:
//                                    u247 GPU VA + hsBase + HS_OFF_RESERVOIRS (0x1748E600))
//   Param 3: Root SRV   t0, space0  (RaytracingAccelerationStructure ptScene, near-TLAS)
//   Param 4: SRV Table  t1..t8, space0 (depth, gbufNorm, gbufMat, mv, prevDepth, prevNorm, prevMeta, gbufAlbedo)
//   Param 5: UAV Table  u2, space0  (RWTexture2D<uint> preHDiffTex, packed R9G9B9E5; null when APPLY_DIFFUSE is off)
//   Static Sampler      s0, space0  (PointClamp)
//
// Dispatch: Dispatch(120, 136, 1)  [WaveSize(32)] [numthreads(8, 4, 1)] -> 960 x 544 half-res tiles.
//
// Firefly-Safe Unbiased MIS & Fail-Closed Disocclusion Hardening (v2):
//   - Gate 0: Canonical ABI guard (rejects legacy colliding bases < 0x17049800u unless 0 private mode)
//   - Gate 1: Strict 1:1 (hmEpoch, frameIndex) continuity + camera teleport rejection (<= 3 m/frame)
//   - Gate 2: Motion-vector finiteness & screen-bounds validation
//   - Gate 3: Depth, normal, material-class, AND tangent-plane thin-wall / moving-object rejection
//             (prevents thin-wall light leak & moving-object ghosting even when relDepth < 5%)
//   - Gate 4: History cap (default 12, max 20) + age-based rejection (default 20, max 31)
//   - Gate 5: Footprint invertibility + Symmetric Unbiased Jacobian-Ratio MIS Gate
//             (max(d2Cur/d2Prev, d2Prev/d2Cur) <= cbMaxJacobian applied identically in forward &
//              inverse BiasCorrection -> exact partition of unity m_cur + m_prev == 1, 0% energy bias!)
//   - Gate 6: Conservative near-TLAS visibility (0xc0u opaque mask)
//   - Gate 7: Generalized balance-heuristic BiasCorrection MIS + finite/non-negative NaN guard
//   - Gate 8: Screen-corroborated Y' material for rcVertexLength == 3 RandomReplay (fail closed)
// ============================================================================

#include "hybrid_shift_v2_layout.hlsli"
#include "penumbra_restir_pt.hlsli"

cbuffer TemporalShiftCB : register(b0, space0)
{
    uint   cbHsBaseOffset;         // +0x00: HS_BASE_U247 (0x17049800u) or 0 for private buffer
    uint   cbEpoch;                // +0x04: current hmEpoch (>= 1)
    uint   cbFrameIndex;           // +0x08: current frameIndex
    uint   cbFlags;                // +0x0C: HS_FLAG_* bitmask

    uint2  cbFullDim;              // +0x10: (1920, 1088)
    uint2  cbTileDim;              // +0x18: (960, 544)

    uint   cbMaxHistoryLength;     // +0x20: default 12 (clamped 1..20)
    uint   cbMaxReservoirAge;      // +0x24: default 20 (clamped 1..31)
    uint   cbEnableReproj;         // +0x28: cbMain_d[2].x (0 disables temporal reproj)
    uint   cbMode;                 // +0x2C: cbMain_d[31].z (0=full, nonzero=checkerboard)

    float  cbNormalThreshold;      // +0x30: default 0.90f
    float  cbDepthThreshold;       // +0x34: default 0.05f
    float  cbMaxJacobian;          // +0x38: symmetric Jacobian-ratio MIS gate bound (default 10.0f)
    float  cbRayTMax;              // +0x3C: near-TLAS PT_INPUT_TMAX (default 256.0f)

    float2 cbMvScale;              // +0x40: camBuf+76 motion vector scale
    float2 cbInvFullDim;           // +0x48: 1.0f / float2(cbFullDim)

    float4 cbPrevVP0;              // +0x50: cbPrevVP_d[26] row 0
    float4 cbPrevVP1;              // +0x60: cbPrevVP_d[27] row 1
    float4 cbPrevVP2;              // +0x70: cbPrevVP_d[28] row 2
    float4 cbPrevVP3;              // +0x80: cbPrevVP_d[29] row 3

    float3 cbHostCamNeg;           // +0x90: optional host override when HS_FLAG_USE_HOST_CAM
    uint   cbUniformRandomNumber;  // +0x9C: per-frame permutation salt (0 in identity mode)
};

RWByteAddressBuffer                         hsBuf          : register(u0, space0);
RWStructuredBuffer<PtPathReservoirPacked>   ptReservoirBuf : register(u1, space0);
RWTexture2D<uint>                           preHDiffTex    : register(u2, space0);

RaytracingAccelerationStructure ptScene       : register(t0, space0);
Texture2D<float4>               depthTex      : register(t1, space0);
Texture2D<float4>               gbufNormTex   : register(t2, space0);
Texture2D<float4>               gbufMatTex    : register(t3, space0);
Texture2D<float4>               mvTex         : register(t4, space0);
Texture2D<float4>               prevDepthTex  : register(t5, space0);
Texture2D<float4>               prevNormTex   : register(t6, space0);
Texture2D<float4>               prevMetaTex   : register(t7, space0);
Texture2D<float4>               gbufAlbedoTex : register(t8, space0);

SamplerState sPointClamp : register(s0, space0);

#define PT_PATH_RESERVOIR_BUFFER ptReservoirBuf
#include "penumbra_restir_pt.hlsli"

// ============================================================================
// Vodka G-buffer & Camera Ring Decoding Helpers (matching 34fb51b8 & 2dc364df)
// ============================================================================
static const float HS_INV_PI = 0.31830988618379067f;
static const float HS_TWO_PI = 6.28318530717958648f;

struct HsCamStamp
{
    bool   valid;
    uint   epoch;
    uint   frame;
    uint2  dim;
    uint   mode;
    uint   activePlCount;
    bool   sunValid;
    float3 camNeg;
    float4 cam8;
    float4 cam24;
    float3 cam40;
    float2 expCur;
    float4 cam68;
    float3 sunDir;
    float  sunCap;
    float3 sunColorOverPi;
    float  sunCosMax;
};

HsCamStamp HsLoadCamStamp(uint hsBase, uint epoch)
{
    HsCamStamp c = (HsCamStamp)0;
    if (epoch == 0u) return c;
    uint off = HsCamRingSlotOffset(hsBase, epoch);
    uint4 w0 = hsBuf.Load4(off + 0x00u);
    if (w0.x != HS_MAGIC_CAM || w0.y != epoch) return c;
    uint4 w1  = hsBuf.Load4(off + 0x10u);
    float4 w2 = asfloat(hsBuf.Load4(off + 0x20u));
    float4 w3 = asfloat(hsBuf.Load4(off + 0x30u));
    float4 w4 = asfloat(hsBuf.Load4(off + 0x40u));
    float4 w5 = asfloat(hsBuf.Load4(off + 0x50u));
    float4 w6 = asfloat(hsBuf.Load4(off + 0x60u));
    float4 w7 = asfloat(hsBuf.Load4(off + 0x70u));
    float4 w8 = asfloat(hsBuf.Load4(off + 0x80u));

    c.valid          = HsFinite3(w2.xyz) && HsFinite(w2.w);
    c.epoch          = w0.y;
    c.frame          = w0.z;
    c.dim            = uint2(w0.w & 65535u, w0.w >> 16u);
    c.mode           = w1.x;
    c.activePlCount  = w1.y;
    c.sunValid       = (w1.z != 0u);
    c.camNeg         = w2.xyz;
    c.cam8           = float4(w2.w, w3.x, w3.y, w3.z);
    c.cam24          = float4(w3.w, w4.x, w4.y, w4.z);
    c.cam40          = float3(w4.w, w5.x, w5.y);
    c.expCur         = float2(w5.z, w5.w);
    c.cam68          = w6;
    c.sunDir         = w7.xyz;
    c.sunCap         = w7.w;
    c.sunColorOverPi = w8.xyz;
    c.sunCosMax      = w8.w;
    return c;
}

float3 HsDecodeOct(float2 e)
{
    float nz = 1.0f - abs(e.x) - abs(e.y);
    float t  = saturate(-nz);
    float2 xy = e + select(e >= 0.0f, -t, t);
    float l2 = dot(float3(xy, nz), float3(xy, nz));
    return (l2 > 1e-12f) ? (float3(xy, nz) * rsqrt(l2)) : float3(0.0f, 0.0f, 1.0f);
}

float3 HsDecodeOct24(float3 normRGB)
{
    uint3 n8 = uint3(255.0f * saturate(normRGB));
    uint n24 = n8.x | (n8.y << 8u) | (n8.z << 16u);
    float2 octRaw = mad(0.000488400517f, float2(n24 & 4095u, (n24 >> 12u) & 4095u), -1.0f);
    return HsDecodeOct(octRaw);
}

float3 HsReconstructRay(float2 uv, float4 cam8, float4 cam24, float3 cam40)
{
    float2 ndc = float2(mad(uv.x, 2.0f, -1.0f), mad(uv.y, -2.0f, 1.0f));
    return float3(
        mad(cam8.z,  ndc.x, mad(cam8.w,  ndc.y, cam24.x)),
        mad(cam24.y, ndc.x, mad(cam24.z, ndc.y, cam24.w)),
        mad(cam40.x, ndc.x, mad(cam40.y, ndc.y, cam40.z)));
}

uint HsDecodeSurfaceClass(uint matFlags)
{
    uint matId3 = matFlags & 7u;
    uint matId2 = matFlags & 3u;
    bool isMat1 = (matId2 == 1u);
    bool isMat2 = (matId3 == 2u);
    return select(isMat1, 1u,
           select(isMat2, 2u,
           select((matId3 == 3u) | ((matFlags & 64u) != 0u), 3u, 0u)));
}

// Bit-exact DXGI_FORMAT_R9G9B9E5_SHAREDEXP pack/unpack matching 2dc364df / 940c2635 / 34fb51b8.
uint HsPackRgb9e5(float3 rgb)
{
    float3 c = min(max(rgb, 0.0f), 65408.0f);
    float maxC = max(1.52587891e-05f, max(c.x, max(c.y, c.z)));
    uint e = (asuint(maxC) + 125845504u) & 2139095040u;
    float bias = asfloat(e);
    uint r = asuint(bias + c.x) & 511u;
    uint g = asuint(bias + c.y) & 511u;
    uint b = asuint(bias + c.z) & 511u;
    return ((e << 4u) + 268435456u) | (b << 18u) | (g << 9u) | r;
}

float3 HsUnpackRgb9e5(uint w)
{
    float scale = exp2((float)((int)(w >> 27u) - 24));
    return float3(w & 511u, (w >> 9u) & 511u, (w >> 18u) & 511u) * scale;
}

// ============================================================================
// Per-Thread Context (holds stamped cameras, anchor, and symmetric gate state)
// ============================================================================
struct HsThreadState
{
    HsCamStamp curCam;
    HsCamStamp prevCam;
    float3     anchorCamNeg;
    uint       curSlot;
    uint       prevSlot;
    bool       identityMode;
    bool       enableVis;
    bool       enableLocal;
    bool       enablePlaneGate;
    bool       enableSymJGate;
    bool       continuityOk;
    float      expectedPrevZ;
    bool       hasCurSurf;
    float3     curSurfPos;
    float3     curSurfNormal;
    float      curLinearZ;
    bool       hasPrevSurf;
    float3     prevSurfPos;
    bool       visOccluded;
    bool       planeRejected;
    bool       symJRejected;
    bool       localTranslated;
    bool       localUnmapped;
};

static HsThreadState gHs;

// ============================================================================
// Penumbra PtSurf* / PtPath* Bridge Types & Functions
// ============================================================================
struct PtSurfMat
{
    uint  surfaceClass;
    float roughness;
};

struct PtSurf
{
    float3 p;            // Anchored world position: posRel - (camNeg - anchorCamNeg)
    float3 n;            // Unit world normal
    float3 v;            // Unit view vector towards camera
    float  linearDepth;  // Positive linear camera depth
    float  roughness;    // Diffuse roughness (1.0f for Lambertian GI)
    uint   surfaceClass; // 0..3 material class
    uint2  fullPixel;    // Full-res 1920x1088 pixel coordinate
    float3 albedo;       // Screen albedo (used for Gate 8 rc3 replay)
    bool   valid;
};

struct PtPathRayHit
{
    float  t;
    bool   hit;
    float3 hitPos;
    float3 hitNormal;
    float3 hitAlbedo;
};

struct PtPathLightInfo
{
    uint   id;
    uint   kind;
    bool   valid;
    bool   isSun;
    float3 anchoredPos;
    float3 axis;
    float3 colorRgb;
    float  radius;
    float  halfLen;
    float  cutoff;
    float  gainIntensity;
    float3 sunDir;
    float  sunCap;
    float3 sunColorOverPi;
};

struct PtPathLightEval
{
    float3 pos;
    float3 radiance;
    float  omegaPdf;
    bool   valid;
    bool   isDistant;
};

struct PtPathTraceState
{
    uint  pathType;
    uint  gateCode;
    bool  replayFailed;
    bool  lightUnmapped;
    bool  visOccluded;
    bool  invertFailed;
    uint  localTranslated;
    uint  localUnmapped;
};

PtSurf PtSurfEmpty() { return (PtSurf)0; }
bool   PtSurfIsValid(PtSurf s) { return s.valid; }
float3 PtSurfPos(PtSurf s) { return s.p; }
float3 PtSurfNormal(PtSurf s) { return s.n; }
float3 PtSurfView(PtSurf s) { return s.v; }
float  PtSurfLinearDepth(PtSurf s) { return s.linearDepth; }
void   PtSurfSetPos(inout PtSurf s, float3 p) { s.p = p; }
void   PtSurfSetNormal(inout PtSurf s, float3 n) { s.n = n; }
float  PtPathRayHitT(PtPathRayHit h) { return h.t; }
float  PtPathLightEvalPdf(PtPathLightEval l) { return l.omegaPdf; }
uint   PtSurfGetDupCount(int2 pos) { return 0u; }
void   PtPathStateSetKind(inout PtPathTraceState d, uint kind) { d.pathType = kind; }

PtSurfMat PtSurfGetMat(PtSurf s)
{
    PtSurfMat m;
    m.surfaceClass = s.surfaceClass;
    m.roughness    = s.roughness;
    return m;
}

bool PtSurfMatsSimilar(PtSurfMat a, PtSurfMat b)
{
    return a.surfaceClass == b.surfaceClass;
}

float PtSurfEvalBrdfPdf(PtSurf s, float3 dir)
{
    return saturate(dot(s.n, dir)) * HS_INV_PI;
}

// Firefly-safe unbiased target PDF evaluation with Symmetric Jacobian-Ratio MIS Gate.
// Applied identically in forward shift (prev -> cur) and inverse BiasCorrection (cur -> prev),
// preserving exact partition of unity m_cur + m_prev == 1 (0% energy bias).
float3 PtSurfEvalTargetPdf(float3 rcPos, float3 radiance, PtSurf surf, out bool symJRejected)
{
    symJRejected = false;
    float3 d = rcPos - surf.p;
    float d2 = dot(d, d);
    if (!HsFinite(d2) || d2 <= 1e-12f || !HsFinite3(radiance) || any(radiance < 0.0f))
    {
        return float3(0.0f, 0.0f, 0.0f);
    }

    if (!gHs.identityMode && gHs.enableSymJGate && gHs.hasCurSurf && gHs.hasPrevSurf)
    {
        float3 dCur  = rcPos - gHs.curSurfPos;
        float3 dPrev = rcPos - gHs.prevSurfPos;
        float d2Cur  = dot(dCur, dCur);
        float d2Prev = dot(dPrev, dPrev);
        // Apply only to finite surface reconnection points (sky sits at ~10000 m, d2 ~ 1e8).
        if (d2Cur < 2.5e7f && d2Prev < 2.5e7f)
        {
            if (!HsFinite(d2Cur) || !HsFinite(d2Prev) || d2Cur <= 1e-8f || d2Prev <= 1e-8f)
            {
                symJRejected = true;
                gHs.symJRejected = true;
                return float3(0.0f, 0.0f, 0.0f);
            }
            float maxJ = (HsFinite(cbMaxJacobian) && cbMaxJacobian >= 1.0f) ? cbMaxJacobian : 10.0f;
            float ratio = max(d2Cur / d2Prev, d2Prev / d2Cur);
            if (!HsFinite(ratio) || ratio > maxJ)
            {
                symJRejected = true;
                gHs.symJRejected = true;
                return float3(0.0f, 0.0f, 0.0f);
            }
        }
    }

    float3 wi = d * rsqrt(d2);
    float ndotl = saturate(dot(surf.n, wi));
    return radiance * (ndotl * HS_INV_PI);
}

// Reconstruct primary surface from current or previous Vodka G-buffer at a half-res tile.
PtSurf PtSurfLoadGBuffer(int2 tilePos, bool isPrevFrame)
{
    PtSurf s = (PtSurf)0;
    if (tilePos.x < 0 || tilePos.y < 0 || tilePos.x >= int(cbTileDim.x) || tilePos.y >= int(cbTileDim.y))
    {
        return s;
    }

    const bool usePrev = isPrevFrame && !gHs.identityMode;
    const uint slot = usePrev ? gHs.prevSlot : gHs.curSlot;
    const uint expectEpoch = usePrev ? gHs.prevCam.epoch : gHs.curCam.epoch;
    HsCamStamp cam = gHs.curCam;
    if (usePrev) cam = gHs.prevCam;
    if (!cam.valid) return s;

    // Verify per-tile epoch stamp & subpixel from G's sideband (eliminates stale epoch-2 reads).
    uint meta = hsBuf.Load(HsTileMetaByteOffset(cbHsBaseOffset, uint2(tilePos), slot));
    if ((meta & HS_META_EPOCH_MASK) != (expectEpoch & HS_META_EPOCH_MASK)) return s;
    if ((meta & HS_META_BIT_VALID) == 0u) return s;

    uint2 sub = uint2((meta >> 24u) & 1u, (meta >> 25u) & 1u);
    uint2 fullPix = (uint2(tilePos) << 1u) + sub;
    if (any(fullPix >= cbFullDim)) return s;

    float2 invDim = (cam.dim.x > 0u && cam.dim.y > 0u) ? (1.0f / float2(cam.dim)) : cbInvFullDim;
    float2 uv = saturate((float2(fullPix) + 0.5f) * invDim);
    float linearZ = 0.0f;
    float3 N = float3(0.0f, 0.0f, 1.0f);
    uint surfClass = (meta >> 30u) & 3u;
    float3 albedo = float3(1.0f, 1.0f, 1.0f);

    if (!usePrev)
    {
        float depth = depthTex.Load(int3(fullPix, 0)).x;
        if (depth <= 0.0f) return s;
        float denom = (cam.cam8.y + 1.0f) - depth;
        if (!HsFinite(denom) || abs(denom) <= 1e-12f) return s;
        linearZ = cam.cam8.x / denom;
        if (!HsFinite(linearZ) || linearZ <= 0.0f) return s;

        N = HsDecodeOct24(gbufNormTex.Load(int3(fullPix, 0)).xyz);
        uint matFlags = asuint(gbufMatTex.Load(int3(fullPix, 0)).y);
        surfClass = HsDecodeSurfaceClass(matFlags);
        albedo = saturate(gbufAlbedoTex.Load(int3(fullPix, 0)).xyz);
    }
    else
    {
        // Previous-frame G-buffer stamped by H (34fb51b8): prevDepthTex, prevNormTex, prevMetaTex.
        linearZ = abs(prevDepthTex.Load(int3(fullPix, 0)).x);
        if (!HsFinite(linearZ) || linearZ <= 0.0f) return s;

        // Gate 3a: Depth disocclusion floor.
        if (gHs.expectedPrevZ > 0.0f)
        {
            float depthThr = (HsFinite(cbDepthThreshold) && cbDepthThreshold > 0.0f) ? cbDepthThreshold : 0.05f;
            float maxDz = max(0.02f, depthThr * gHs.expectedPrevZ);
            if (abs(linearZ - gHs.expectedPrevZ) > maxDz) return s;
        }

        float2 pOct = prevNormTex.Load(int3(fullPix, 0)).xy;
        N = HsDecodeOct(mad(pOct, 2.0f, -1.0f));
        uint prevMetaByte = asuint(prevMetaTex.Load(int3(fullPix, 0)).x);
        surfClass = (prevMetaByte >> 6u) & 3u;
    }

    float3 rayDir = HsReconstructRay(uv, cam.cam8, cam.cam24, cam.cam40);
    float3 posRel = rayDir * linearZ;
    float rLen2 = dot(posRel, posRel);
    if (!HsFinite3(posRel) || rLen2 <= 1e-12f) return s;

    // Session-anchored world coordinates: identical Euclidean space for frame t and t-1.
    float3 anchoredShift = cam.camNeg - gHs.anchorCamNeg;
    float3 anchoredPos = posRel - anchoredShift;

    // Gate 3b: Tangent-plane thin-wall & moving-object disocclusion rejection.
    // Catches thin walls (e.g. 5 cm wall at 5 m depth) and moving objects even when relDepth < 5%.
    if (usePrev && gHs.enablePlaneGate && gHs.hasCurSurf)
    {
        float maxPlaneDist = max(0.015f, 0.008f * gHs.curLinearZ);
        float planeDist = abs(dot(anchoredPos - gHs.curSurfPos, gHs.curSurfNormal));
        if (!HsFinite(planeDist) || planeDist > maxPlaneDist)
        {
            gHs.planeRejected = true;
            return s;
        }
    }

    s.p            = anchoredPos;
    s.n            = N;
    s.v            = -posRel * rsqrt(rLen2);
    s.linearDepth  = linearZ;
    s.roughness    = 1.0f;
    s.surfaceClass = surfClass;
    s.fullPixel    = fullPix;
    s.albedo       = albedo;
    s.valid        = true;

    if (!usePrev)
    {
        gHs.curSurfPos    = s.p;
        gHs.curSurfNormal = s.n;
        gHs.curLinearZ    = s.linearDepth;
        gHs.hasCurSurf    = true;
    }
    else
    {
        gHs.prevSurfPos = s.p;
        gHs.hasPrevSurf = true;
    }
    return s;
}

// Gate 6: Conservative near-TLAS visibility (0xc0u opaque mask, matching 2dc364df PlVisible).
bool HsTraceVisibilityRay(PtSurf surf, float3 targetAnchoredPos, bool isDistant)
{
    if (!gHs.enableVis) return true;
    float3 d = targetAnchoredPos - surf.p;
    float d2 = dot(d, d);
    if (!HsFinite(d2) || d2 <= 1e-10f) return false;
    float dist = sqrt(d2);
    float3 wi = d / dist;
    if (dot(surf.n, wi) <= 0.0f) return false;

    float3 originRel = surf.p + (gHs.curCam.camNeg - gHs.anchorCamNeg);
    float bias = clamp(0.00004f * length(originRel), 0.002f, 0.005f);
    float rayTMax = (cbRayTMax > 1.0f) ? cbRayTMax : 256.0f;
    float endT = isDistant ? rayTMax : min(dist - bias * 2.0f, rayTMax);
    if (endT <= 0.0001f) return false;

    RayDesc ray;
    ray.Origin    = originRel + surf.n * bias;
    ray.TMin      = 0.0f;
    ray.Direction = wi;
    ray.TMax      = endT;

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
             RAY_FLAG_CULL_BACK_FACING_TRIANGLES | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(ptScene, RAY_FLAG_NONE, 0xc0u, ray);
    q.Proceed();
    bool vis = (q.CommittedStatus() == COMMITTED_NOTHING);
    if (!vis) gHs.visOccluded = true;
    return vis;
}

float PtSurfVisiblePos(PtSurf surf, float3 targetPos)
{
    float dist = length(targetPos - surf.p);
    bool isDistant = (dist > 5000.0f);
    return HsTraceVisibilityRay(surf, targetPos, isDistant) ? 1.0f : 0.0f;
}

bool PtSurfVisibleLight(PtSurf surf, PtPathLightEval ls)
{
    if (!ls.valid) return false;
    return HsTraceVisibilityRay(surf, ls.pos, ls.isDistant);
}

// Section A.4: Light-ID translation via PtMatchLightsCS prevToCur / curToPrev tables.
int PtPathTranslateLight(uint lightIndex, bool currentToPrevious)
{
    if (lightIndex == HS_SUN_LIGHT_ID)
    {
        bool ok = currentToPrevious ? gHs.prevCam.sunValid : gHs.curCam.sunValid;
        return ok ? int(HS_SUN_LIGHT_ID) : -1;
    }
    if (!gHs.enableLocal || lightIndex >= HS_PL_MAX_LIGHTS) return -1;
    if (gHs.identityMode) return int(lightIndex);

    uint off = currentToPrevious
        ? HsCurToPrevOffset(cbHsBaseOffset, lightIndex)
        : HsPrevToCurOffset(cbHsBaseOffset, lightIndex);
    int mapped = asint(hsBuf.Load(off));
    if (mapped < 0 || mapped >= int(HS_PL_MAX_LIGHTS))
    {
        gHs.localUnmapped = true;
        return -1;
    }
    gHs.localTranslated = true;
    return mapped;
}

// Section A.4: Inverse shift internally maps curId -> prevId via curToPrev[id] when isPrevFrame == true.
PtPathLightInfo PtPathLoadLight(uint lightIndex, bool isPrevFrame)
{
    PtPathLightInfo info = (PtPathLightInfo)0;
    const bool usePrev = isPrevFrame && !gHs.identityMode;
    HsCamStamp cam = gHs.curCam;
    if (usePrev) cam = gHs.prevCam;

    if (lightIndex == HS_SUN_LIGHT_ID)
    {
        if (!cam.valid || !cam.sunValid || cam.sunCap <= 0.0f) return info;
        info.id             = HS_SUN_LIGHT_ID;
        info.valid          = true;
        info.isSun          = true;
        info.sunDir         = cam.sunDir;
        info.sunCap         = cam.sunCap;
        info.sunColorOverPi = cam.sunColorOverPi;
        return info;
    }

    if (!gHs.enableLocal || lightIndex >= HS_PL_MAX_LIGHTS) return info;

    uint resolvedId = lightIndex;
    if (usePrev)
    {
        int prevId = asint(hsBuf.Load(HsCurToPrevOffset(cbHsBaseOffset, lightIndex)));
        if (prevId < 0 || prevId >= int(HS_PL_MAX_LIGHTS)) return info;
        resolvedId = uint(prevId);
    }

    uint slot = usePrev ? gHs.prevSlot : gHs.curSlot;
    HsPlFingerprint fp = HsLoadPlFingerprint(hsBuf, cbHsBaseOffset, slot, resolvedId);
    if (!HsPlFpIsActive(fp)) return info;

    info.id            = resolvedId;
    info.kind          = HsPlFpKind(fp);
    info.valid         = true;
    info.isSun         = false;
    info.anchoredPos   = fp.worldPos + gHs.anchorCamNeg;
    info.axis          = fp.axis;
    info.colorRgb      = fp.colorRgb;
    info.radius        = fp.radius;
    info.halfLen       = fp.halfLen;
    info.cutoff        = fp.cutoff;
    info.gainIntensity = fp.gainIntensity;
    return info;
}

PtPathLightEval PtPathSampleLight(PtPathLightInfo info, PtSurf surf, float2 uv)
{
    PtPathLightEval ls = (PtPathLightEval)0;
    if (!info.valid || !surf.valid) return ls;

    if (info.isSun)
    {
        float3 n = info.sunDir;
        float3 up = abs(n.z) < 0.98f ? float3(0.0f, 0.0f, 1.0f) : float3(0.0f, 1.0f, 0.0f);
        float3 t = normalize(cross(up, n));
        float3 b = cross(n, t);
        float dz = uv.x * info.sunCap;
        float sPhi, cPhi;
        sincos(6.28318530718f * uv.y, sPhi, cPhi);
        float3 wi = normalize(n * (1.0f - dz) + (cPhi * t + sPhi * b) * sqrt(max(0.0f, dz * (2.0f - dz))));
        float lPdf = 1.0f / (HS_TWO_PI * info.sunCap);
        ls.pos       = surf.p + HS_DISTANT_LIGHT_DIST * wi;
        ls.omegaPdf  = lPdf;
        ls.radiance  = info.sunColorOverPi * lPdf;
        ls.valid     = HsFinite(lPdf) && lPdf > 0.0f;
        ls.isDistant = true;
        return ls;
    }

    float3 delta = info.anchoredPos - surf.p;
    if (info.kind == 2u && info.halfLen > 0.0f)
    {
        delta -= info.axis * clamp(dot(delta, info.axis), -info.halfLen, info.halfLen);
    }
    float d2 = dot(delta, delta);
    float r2 = info.radius * info.radius;
    if (!HsFinite(d2) || d2 <= max(r2, 1e-6f)) return ls;

    float atten = saturate(1.0f - (info.cutoff * d2) * (info.cutoff * d2));
    atten *= atten;
    if (atten <= 0.0f) return ls;

    float solid = r2 / (d2 + r2);
    float omegaPdf = max(1e-6f, solid);
    ls.pos       = surf.p + delta;
    ls.omegaPdf  = omegaPdf;
    ls.radiance  = info.colorRgb * (info.gainIntensity * solid * atten * HS_INV_PI) * omegaPdf;
    ls.valid     = HsFinite3(ls.radiance) && any(ls.radiance > 0.0f);
    ls.isDistant = false;
    return ls;
}

float3 PtSurfEvalReflected(float3 lightPos, float3 lightRad, PtSurf surf)
{
    float3 d = lightPos - surf.p;
    float d2 = dot(d, d);
    if (!HsFinite(d2) || d2 <= 1e-12f || !HsFinite3(lightRad)) return float3(0.0f, 0.0f, 0.0f);
    float ndotl = saturate(dot(surf.n, d * rsqrt(d2)));
    return lightRad * ndotl;
}

// Include clean-room PtPathShiftContext + PtPathTracerCtx before PtPathTrace.
#define PT_PATH_ENABLE_SHIFT_CTX
#include "penumbra_restir_pt.hlsli"

// Vodka cosine-weighted hemisphere sampler (matching 2dc364df pjCos / pjRandomPair).
float2 HsRandomPair(inout PtPathRng rng)
{
    float u = PtPathRngNext(rng);
    float v = PtPathRngNext(rng);
    return float2(u, v);
}

float3 HsCosHemisphere(float3 n, float2 u)
{
    float3 basis = abs(n.z) < 0.999f ? float3(0.0f, 0.0f, 1.0f) : float3(0.0f, 1.0f, 0.0f);
    float3 t = normalize(cross(basis, n));
    float s, c;
    sincos(HS_TWO_PI * u.y, s, c);
    return sqrt(u.x) * (c * t + s * cross(n, t)) + sqrt(saturate(1.0f - u.x)) * n;
}

// Gate 8: Offscreen material corroboration for rcVertexLength == 3 RandomReplay (X' -> Y').
bool HsCorroborateScreenY(float3 yPosRel, float3 wi, out float3 outNormal, out float3 outAlbedo)
{
    outNormal = float3(0.0f, 0.0f, 0.0f);
    outAlbedo = float3(0.0f, 0.0f, 0.0f);
    HsCamStamp cam = gHs.curCam;
    if (!cam.valid) return false;

    float3 bx = float3(cam.cam8.z,  cam.cam24.y, cam.cam40.x);
    float3 by = float3(cam.cam8.w,  cam.cam24.z, cam.cam40.y);
    float3 bz = float3(cam.cam24.x, cam.cam24.w, cam.cam40.z);
    float3 c0 = cross(by, bz);
    float3 c1 = cross(bz, bx);
    float3 c2 = cross(bx, by);
    float det = dot(bx, c0);
    if (!HsFinite(det) || abs(det) <= 1e-12f) return false;

    float invDet = 1.0f / det;
    float linZ = dot(yPosRel, c2) * invDet;
    if (!HsFinite(linZ) || linZ <= 1e-4f) return false;

    float ndcX = (dot(yPosRel, c0) * invDet) / linZ;
    float ndcY = (dot(yPosRel, c1) * invDet) / linZ;
    float2 uv = float2(mad(ndcX, 0.5f, 0.5f), mad(ndcY, -0.5f, 0.5f));
    if (any(uv < 0.0f) || any(uv >= 1.0f)) return false;

    uint2 activeDim = (cam.dim.x > 0u && cam.dim.y > 0u) ? min(cam.dim, cbFullDim) : cbFullDim;
    uint2 pix = min(uint2(uv * float2(activeDim)), activeDim - 1u);
    float depth = depthTex.Load(int3(pix, 0)).x;
    if (depth <= 0.0f) return false;
    float denom = (cam.cam8.y + 1.0f) - depth;
    if (!HsFinite(denom) || abs(denom) <= 1e-12f) return false;
    float screenZ = cam.cam8.x / denom;
    if (!HsFinite(screenZ) || screenZ <= 0.0f || abs(screenZ - linZ) > max(0.05f, 0.05f * linZ)) return false;

    float3 nY = HsDecodeOct24(gbufNormTex.Load(int3(pix, 0)).xyz);
    if (dot(nY, -wi) <= 0.0f) return false;

    outNormal = nY;
    outAlbedo = saturate(gbufAlbedoTex.Load(int3(pix, 0)).xyz);
    return HsFinite3(outAlbedo) && any(outAlbedo > 0.0f);
}

// RandomReplay path tracer callback (invoked ONLY for rcLen == 3 light-reconnection paths).
void PtPathTrace(inout PtPathTracerCtx<PtPathShiftContext> ctx,
                 inout PtPathRngPair rng,
                 inout PtPathTraceState ptud)
{
    ctx.BeginPathState();
    PtSurf x = ctx.GetSurface();
    if (!x.valid)
    {
        ptud.replayFailed = true;
        ctx.SetTerminated(true);
        return;
    }

    float3 wi = HsCosHemisphere(x.n, HsRandomPair(rng.replay));
    float pdf = saturate(dot(x.n, wi)) * HS_INV_PI;
    if (!HsFinite(pdf) || pdf <= 0.0f)
    {
        ptud.replayFailed = true;
        ctx.SetTerminated(true);
        return;
    }

    PtPathBrdfSample scatter = (PtPathBrdfSample)0;
    scatter.outPdf       = pdf;
    scatter.outDir       = wi;
    scatter.brdfTimesNoL = pdf.xxx;
    scatter.flags.SetContinuous();
    scatter.flags.SetDiffuse();
    scatter.flags.SetReflection();
    ctx.SetBrdfSample(scatter);

    if (!ctx.IsBrdfOverPdfValid())
    {
        ptud.replayFailed = true;
        ctx.SetTerminated(true);
        return;
    }
    ctx.MulThroughput(ctx.GetBrdfOverPdf());

    float3 originRel = x.p + (gHs.curCam.camNeg - gHs.anchorCamNeg);
    float bias = clamp(0.00004f * length(originRel), 0.002f, 0.005f);
    float rayTMax = (cbRayTMax > 1.0f) ? cbRayTMax : 256.0f;

    RayDesc ray;
    ray.Origin    = originRel + x.n * bias;
    ray.TMin      = 0.0f;
    ray.Direction = wi;
    ray.TMax      = rayTMax;
    ctx.SetRay(ray);

    if (!ctx.CheckReconnectBeforeTrace())
    {
        ptud.replayFailed = true;
        return;
    }

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
             RAY_FLAG_CULL_BACK_FACING_TRIANGLES | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(ptScene, RAY_FLAG_NONE, 0xc0u, ray);
    q.Proceed();

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
        ptud.replayFailed = true;
        ctx.RecordMiss(rng.initial);
        return;
    }

    float hitT = q.CommittedRayT();
    float3 yPosRel = ray.Origin + wi * hitT;
    float3 yNorm, yAlbedo;
    if (!HsCorroborateScreenY(yPosRel, wi, yNorm, yAlbedo))
    {
        ptud.replayFailed = true;
        ctx.SetTerminated(true);
        return;
    }

    ctx.MulThroughput(yAlbedo);

    PtPathRayHit payload = (PtPathRayHit)0;
    payload.t         = hitT;
    payload.hit       = true;
    payload.hitPos    = yPosRel - (gHs.curCam.camNeg - gHs.anchorCamNeg);
    payload.hitNormal = yNorm;
    payload.hitAlbedo = yAlbedo;
    ctx.SetHit(payload);

    PtSurf surfY = (PtSurf)0;
    surfY.p           = payload.hitPos;
    surfY.n           = yNorm;
    surfY.v           = -wi;
    surfY.linearDepth = length(yPosRel);
    surfY.roughness   = 1.0f;
    surfY.albedo      = yAlbedo;
    surfY.valid       = true;
    ctx.RecordHit(surfY);
}

// Include clean-room hybrid shift & temporal resampling (GRIS / ReSTIR PT).
#define PT_PATH_ENABLE_TEMPORAL
#include "penumbra_restir_pt.hlsli"

void HsAtomicAdd64(uint byteOff, uint64_t val)
{
    if (val == 0ul) return;
    uint64_t ignored;
    hsBuf.InterlockedAdd64(byteOff, val, ignored);
}

bool HsClose3(float3 a, float3 b, float relTol)
{
    return HsFinite3(a) && HsFinite3(b) && all(abs(a - b) <= 1e-6f + relTol * max(abs(a), abs(b)));
}

// ============================================================================
// Main Compute Pass: PtTemporalShiftCS
// ============================================================================
[WaveSize(32)]
[numthreads(8, 4, 1)]
void PtTemporalShiftCS(uint3 dtid : SV_DispatchThreadID)
{
    const uint2 tilePos = dtid.xy;
    if (any(tilePos >= cbTileDim)) return;

    const uint hsBase = cbHsBaseOffset;
    const uint epoch  = cbEpoch;

    // Gate 0: Canonical ABI guard (fail closed on legacy SHaRC-colliding bases < 0x17049800u).
    // Note: Do NOT call root-descriptor size queries (returns 0 on some D3D12 drivers);
    // the host verifies u247.Width >= HS_END before arming HS_ARM_BIT or dispatching.
    if (epoch == 0u || !HsValidBaseOffset(hsBase)) return;

    const uint statBase = hsBase + HS_OFF_STATS;
    const bool identityMode = (cbFlags & HS_FLAG_IDENTITY) != 0u;

    gHs = (HsThreadState)0;
    gHs.curSlot         = epoch & 1u;
    gHs.prevSlot        = identityMode ? gHs.curSlot : (gHs.curSlot ^ 1u);
    gHs.identityMode    = identityMode;
    gHs.enableVis       = (cbFlags & HS_FLAG_ENABLE_VISIBILITY) != 0u;
    gHs.enableLocal     = (cbFlags & HS_FLAG_ENABLE_LOCAL_LIGHT) != 0u;
    gHs.enablePlaneGate = (cbFlags & HS_FLAG_DISABLE_PLANE_GATE) == 0u;
    gHs.enableSymJGate  = (cbFlags & HS_FLAG_DISABLE_SYM_J_GATE) == 0u;
    gHs.curCam          = HsLoadCamStamp(hsBase, epoch);
    if (identityMode) gHs.prevCam = gHs.curCam;
    else gHs.prevCam = HsLoadCamStamp(hsBase, epoch - 1u);

    if ((cbFlags & HS_FLAG_USE_HOST_CAM) != 0u && HsFinite3(cbHostCamNeg))
    {
        gHs.curCam.camNeg = cbHostCamNeg;
    }

    float4 anchorW = asfloat(hsBuf.Load4(hsBase + HS_OFF_CAM_RING + 0x90u));
    gHs.anchorCamNeg = (asuint(anchorW.w) == HS_MAGIC_CAM && HsFinite3(anchorW.xyz))
        ? anchorW.xyz
        : gHs.curCam.camNeg;

    // Gate 1: Strict 1:1 (hmEpoch, frameIndex) continuity + camera teleport check (<= 3 m/frame).
    float3 camDelta = identityMode ? float3(0.0f, 0.0f, 0.0f) : (gHs.curCam.camNeg - gHs.prevCam.camNeg);
    float camDeltaSq = dot(camDelta, camDelta);
    gHs.continuityOk = gHs.curCam.valid && (identityMode || (
        epoch >= 2u
        && gHs.prevCam.valid
        && gHs.prevCam.epoch == (epoch - 1u)
        && gHs.prevCam.frame == (gHs.curCam.frame - 1u)
        && all(gHs.prevCam.dim == gHs.curCam.dim)
        && gHs.prevCam.mode == gHs.curCam.mode
        && HsFinite(camDeltaSq) && camDeltaSq <= 9.0f));

    if (tilePos.x == 0u && tilePos.y == 0u)
    {
        uint ignored0;
        hsBuf.Store4(statBase + HS_STAT_MAGIC, uint4(HS_MAGIC_SHIFT, epoch, cbFrameIndex, cbFlags));
        hsBuf.Store(statBase + HS_STAT_LAST_CAM_DELTA_MM, uint(round(sqrt(max(0.0f, camDeltaSq)) * 1000.0f)));
        hsBuf.InterlockedAdd(statBase + HS_STAT_FRAMES_DISPATCHED, 1u, ignored0);
    }

    // Load current surface (populates gHs.curSurfPos / curSurfNormal / curLinearZ for Gate 3b & Gate 5b).
    PtSurf curSurf = PtSurfLoadGBuffer(int2(tilePos), false);
    if (!curSurf.valid) return;

    PtResBufferParams bufParams = (PtResBufferParams)0;
    bufParams.blockRowPitch = HS_BLOCK_ROW_PITCH;
    bufParams.arrayPitch    = HS_ARRAY_PITCH;

    PtResSlotIndices bufIndices = (PtResSlotIndices)0;
    bufIndices.initialOutSlot  = gHs.curSlot;
    bufIndices.temporalInSlot  = gHs.prevSlot;
    bufIndices.temporalOutSlot = gHs.curSlot;

    PtPathReservoir curSample = PtResLoad(bufParams, tilePos, bufIndices.initialOutSlot);
    bool validCur = PtResIsValid(curSample)
                 && HsFinite3(curSample.targetFn)
                 && HsFinite(curSample.w)
                 && curSample.w >= 0.0f;

    uint ignored;
    uint wTotalTiles = WaveActiveCountBits(true);
    uint wValidCur   = WaveActiveCountBits(validCur);
    if (WaveIsFirstLane())
    {
        hsBuf.InterlockedAdd(statBase + HS_STAT_SHIFT_TOTAL_TILES, wTotalTiles, ignored);
        if (wValidCur > 0u) hsBuf.InterlockedAdd(statBase + HS_STAT_SHIFT_VALID_CUR, wValidCur, ignored);
    }

    if (!validCur) return;

    // Gate 2: Motion vector & screen bounds check.
    float3 motionVec = float3(0.0f, 0.0f, 0.0f);
    bool mvOk = true;
    if (!identityMode)
    {
        if (cbEnableReproj == 0u)
        {
            mvOk = false;
        }
        else
        {
            float2 curUV = saturate((float2(curSurf.fullPixel) + 0.5f) * cbInvFullDim);
            float2 mv = mvTex.SampleLevel(sPointClamp, curUV, 0.0f).xy;
            if (!all(isfinite(mv)))
            {
                mvOk = false;
            }
            else
            {
                float2 prevUV = mad(cbMvScale, mv, curUV);
                if (any(prevUV < 0.0f) || any(prevUV >= 1.0f))
                {
                    mvOk = false;
                }
                else
                {
                    float2 prevTileF = prevUV * float2(cbTileDim) - 0.5f;
                    motionVec.xy = prevTileF - float2(tilePos);

                    float3 posRelCur = curSurf.p + (gHs.curCam.camNeg - gHs.anchorCamNeg);
                    float4 clipPrev = posRelCur.x * cbPrevVP0 + posRelCur.y * cbPrevVP1 + posRelCur.z * cbPrevVP2 + cbPrevVP3;
                    float expectedPrevZ = (HsFinite(clipPrev.w) && clipPrev.w > 1e-4f) ? clipPrev.w : curSurf.linearDepth;
                    gHs.expectedPrevZ = expectedPrevZ;
                    motionVec.z = expectedPrevZ - curSurf.linearDepth;
                }
            }
        }
    }

    // Configure PtResTemporalResample parameters.
    uint effMaxHist = (cbMaxHistoryLength > 0u) ? clamp(cbMaxHistoryLength, 1u, 20u) : 12u;
    uint effMaxAge  = (cbMaxReservoirAge > 0u)  ? clamp(cbMaxReservoirAge, 1u, 31u)  : 20u;

    PtResTemporalParams tParams = (PtResTemporalParams)0;
    tParams.depthThreshold       = (cbDepthThreshold > 0.0f) ? cbDepthThreshold : 0.05f;
    tParams.normalThreshold      = (cbNormalThreshold > 0.0f) ? cbNormalThreshold : 0.90f;
    tParams.enablePermutation    = identityMode ? 0u : 1u;
    tParams.maxHistoryLength     = identityMode ? 2u : effMaxHist;
    tParams.maxReservoirAge      = effMaxAge;
    tParams.enableFallback       = 0u; // Gate 3: disabled (zero-MV fallback causes ghosting)
    tParams.enableVisibility     = gHs.enableVis ? 1u : 0u;
    tParams.permSalt             = identityMode ? 0u : cbUniformRandomNumber;
    tParams.enableDupReduction   = 0u;
    tParams.dupReductionStrength = 0.0f;
    tParams.enableAgeRejection   = 1u;

    PtResTemporalRuntime trrParams = PtResEmptyTemporalRuntime();
    trrParams.pixelPos          = tilePos;
    trrParams.resPos            = tilePos;
    trrParams.motionVec         = motionVec;
    float3 curCamAnchored  = -(gHs.curCam.camNeg  - gHs.anchorCamNeg);
    float3 prevCamAnchored = -(gHs.prevCam.camNeg - gHs.anchorCamNeg);
    trrParams.cameraPos         = curCamAnchored;
    trrParams.prevCameraPos     = prevCamAnchored;
    trrParams.prevPrevCameraPos = prevCamAnchored;

    PtPathShiftFrameParams hspfParams = (PtPathShiftFrameParams)0;
    hspfParams.maxBounceDepth = 3u;
    hspfParams.maxRcLen       = 5u;

    PtPathReconnParams rcParams = (PtPathReconnParams)0;
    rcParams.mode                 = PT_PATH_RECONN_FOOTPRINT;
    rcParams.minFootprint         = 0.02f;
    rcParams.minFootprintSigma    = 0.2f;
    rcParams.minPdfRoughness      = 0.1f;
    rcParams.minPdfRoughnessSigma = 0.01f;

    PtResRuntimeParams rParams = (PtResRuntimeParams)0;
    rParams.activeCheckerField = 0u;
    rParams.frameIndex         = cbFrameIndex;

    PtPathRng rng = PtPathRngInit(tilePos, cbFrameIndex, 1u);
    PtPathTraceState ptud = (PtPathTraceState)0;
    bool selectedPrev = false;

    PtPathReservoir targetReservoir = curSample;
    bool foundNeighbor = false;
    bool contFail = !gHs.continuityOk;
    bool mvFail   = gHs.continuityOk && !mvOk;
    bool nanRej   = false;

    bool idChecked  = false;
    bool idJacOk    = false;
    bool idInvOk    = false;
    bool idFwdOk    = false;
    bool idBiasOk   = false;
    bool idDisagree = false;

    if (gHs.continuityOk && mvOk)
    {
        if (identityMode)
        {
            idChecked = true;
            PtPathReservoir probeRes = curSample;
            PtSurf probeSurf = curSurf;
            float3 probeTf = float3(1.0f, 1.0f, 1.0f);
            float  probeJac = 1.0f;
            PtPathTraceState probeUd = (PtPathTraceState)0;
            PtPathShiftEval(probeSurf, probeRes, hspfParams, PtPathBuildShiftRuntime(trrParams), rcParams, probeTf, probeJac, probeUd);

            if (PtPathShouldEvalReconn(probeRes))
            {
                PtPathEvalReconnection(hspfParams, probeTf, probeSurf, probeRes, gHs.enableVis, false, probeUd);
            }

            idJacOk = HsFinite(probeJac) && (abs(probeJac - 1.0f) <= 1e-5f);
            idInvOk = HsFinite(probeJac) && (probeJac > 0.0f);
            idFwdOk = HsClose3(probeTf, curSample.targetFn, 2e-5f);
        }

        // Execute clean-room PtResTemporalResample.
        targetReservoir = PtResTemporalResample(
            tParams, trrParams, hspfParams, rcParams, rParams, bufParams, rng, bufIndices, selectedPrev, ptud);

        foundNeighbor = (targetReservoir.confM > curSample.confM + 0.5f);

        // Gate 7: Finite / non-negative fail-closed NaN guard.
        float3 tempEst = targetReservoir.targetFn * targetReservoir.w;
        if (!HsFinite3(targetReservoir.targetFn) || !HsFinite(targetReservoir.w)
            || targetReservoir.w < 0.0f || !HsFinite3(tempEst) || any(tempEst < 0.0f))
        {
            nanRej = true;
            targetReservoir = curSample;
            foundNeighbor = false;
            selectedPrev = false;
        }

        if (identityMode && idChecked)
        {
            float3 curEst = curSample.targetFn * curSample.w;
            float3 outEst = targetReservoir.targetFn * targetReservoir.w;
            idBiasOk   = HsClose3(outEst, curEst, 2e-5f) && foundNeighbor && !nanRej;
            idDisagree = !(idJacOk && idInvOk && idFwdOk && idBiasOk);
        }
    }

    // Store updated reservoir back to curSlot (disjoint from prevSlot; safe after curSample load).
    if ((cbFlags & HS_FLAG_SKIP_RES_STORE) == 0u)
    {
        PtResStore(targetReservoir, bufParams, tilePos, bufIndices.temporalOutSlot);
    }

    // ========================================================================
    // Wave-Coalesced Diagnostic Telemetry & Opt-In Pre-H Display Apply
    // ========================================================================
    float3 initEst = curSample.targetFn * curSample.w;
    float3 outEst  = targetReservoir.targetFn * targetReservoir.w;

    bool applyWritten = false;
    bool applyNegClip = false;
    [branch] if ((cbFlags & HS_FLAG_APPLY_DIFFUSE) != 0u && foundNeighbor && !nanRej)
    {
        float expX = gHs.curCam.expCur.x;
        if (HsFinite(expX) && expX > 0.0f && HsFinite3(initEst) && HsFinite3(outEst)
            && all(curSurf.fullPixel < cbFullDim))
        {
            // In G's ptLab (PJ_TEMPORAL=1, PJ_SPATIAL=1, PJ_RESOLVE=1), the fresh passNo==0
            // sample that produced initEst enters the displayed average with weight
            // 1 / pjDisplayStreams (0.5 in steady state when 2 streams run; 1.0 on isolated
            // 1-stream tiles). Applying delta = 0.5 * (outEst - initEst) on curSurf.fullPixel
            // ONLY (strictly 1:1 per tile, zero data races):
            //   - cancels 0.5 * initEst -> 0.5 * outEst on 2-stream tiles (no overshoot),
            //   - yields 0.5 * initEst + 0.5 * outEst on 1-stream tiles (no overshoot),
            //   - preserves terminal (SHaRC/multi-bounce), emissiveNee, and pjTrans,
            //   - avoids adding uncorrelated initEst variance to the other 3 subpixels,
            //   - remains unbiased in expectation (E[0.5 * (outEst - initEst)] = 0).
            float3 curDisplay   = HsUnpackRgb9e5(preHDiffTex[curSurf.fullPixel]);
            float3 deltaDisplay = (0.5f * (outEst - initEst)) / expX;
            float3 rawDisplay   = curDisplay + deltaDisplay;
            if (HsFinite3(rawDisplay))
            {
                applyNegClip = any(rawDisplay < 0.0f);
                preHDiffTex[curSurf.fullPixel] = HsPackRgb9e5(rawDisplay);
                applyWritten = true;
            }
        }
    }

    float rawInitLuma = HsFinite3(initEst) ? max(0.0f, PtResLuma(initEst)) : 0.0f;
    float rawTempLuma = HsFinite3(outEst)  ? max(0.0f, PtResLuma(outEst))  : 0.0f;
    bool initClipped  = (rawInitLuma > 65536.0f);
    bool tempClipped  = (rawTempLuma > 65536.0f);
    float initLuma    = min(rawInitLuma, 65536.0f);
    float tempLuma    = min(rawTempLuma, 65536.0f);

    bool isSky = (curSample.pathLen == 2u && curSample.rcLen == 2u);
    bool isRc2 = (!isSky && curSample.rcLen == 2u);
    bool isRc3 = (!isSky && curSample.rcLen == 3u);

    uint wContFail   = WaveActiveCountBits(contFail);
    uint wMvFail     = WaveActiveCountBits(mvFail);
    uint wFound      = WaveActiveCountBits(foundNeighbor);
    uint wDisocc     = WaveActiveCountBits(gHs.continuityOk && mvOk && !foundNeighbor && !nanRej);
    uint wPlaneRej   = WaveActiveCountBits(gHs.planeRejected);
    uint wSymJRej    = WaveActiveCountBits(gHs.symJRejected);
    uint wSelPrev    = WaveActiveCountBits(selectedPrev);
    uint wNanRej     = WaveActiveCountBits(nanRej);
    uint wReplayFail = WaveActiveCountBits(ptud.replayFailed);
    uint wVisOcc     = WaveActiveCountBits(gHs.visOccluded);
    uint wLocTrans   = WaveActiveCountBits(gHs.localTranslated);
    uint wLocUnmap   = WaveActiveCountBits(gHs.localUnmapped);
    uint wRc2        = WaveActiveCountBits(foundNeighbor && isRc2);
    uint wRc3        = WaveActiveCountBits(foundNeighbor && isRc3);
    uint wSky        = WaveActiveCountBits(foundNeighbor && isSky);

    uint wIdChk  = WaveActiveCountBits(idChecked);
    uint wIdJac  = WaveActiveCountBits(idJacOk);
    uint wIdInv  = WaveActiveCountBits(idInvOk);
    uint wIdFwd  = WaveActiveCountBits(idFwdOk);
    uint wIdBias = WaveActiveCountBits(idBiasOk);
    uint wIdDis  = WaveActiveCountBits(idDisagree);

    uint64_t wInitLumaFp  = uint64_t(round(WaveActiveSum(initLuma) * HS_LUMA_FP_SCALE));
    uint64_t wTempLumaFp  = uint64_t(round(WaveActiveSum(tempLuma) * HS_LUMA_FP_SCALE));
    uint64_t wInitLuma2Fp = uint64_t(round(WaveActiveSum(initLuma * initLuma) * HS_LUMA2_FP_SCALE));
    uint64_t wTempLuma2Fp = uint64_t(round(WaveActiveSum(tempLuma * tempLuma) * HS_LUMA2_FP_SCALE));
    uint64_t wMFp         = uint64_t(round(WaveActiveSum(targetReservoir.confM) * HS_M_FP_SCALE));
    uint     wLumaCnt     = WaveActiveCountBits(true);
    uint     wInitClip    = WaveActiveCountBits(initClipped);
    uint     wTempClip    = WaveActiveCountBits(tempClipped);
    uint     wApplyWr     = WaveActiveCountBits(applyWritten);
    uint     wApplyNeg    = WaveActiveCountBits(applyNegClip);

    if (WaveIsFirstLane())
    {
        if (wContFail > 0u)   hsBuf.InterlockedAdd(statBase + HS_STAT_GATE1_CONTINUITY_FAIL, wContFail, ignored);
        if (wMvFail > 0u)     hsBuf.InterlockedAdd(statBase + HS_STAT_GATE2_MV_BOUNDS_FAIL,  wMvFail, ignored);
        if (wDisocc > 0u)     hsBuf.InterlockedAdd(statBase + HS_STAT_GATE3_DISOCCLUDED,     wDisocc, ignored);
        if (wPlaneRej > 0u)   hsBuf.InterlockedAdd(statBase + HS_STAT_GATE3_PLANE_REJECT,    wPlaneRej, ignored);
        if (wSymJRej > 0u)    hsBuf.InterlockedAdd(statBase + HS_STAT_GATE5_SYM_J_REJECT,    wSymJRej, ignored);
        if (wVisOcc > 0u)     hsBuf.InterlockedAdd(statBase + HS_STAT_GATE6_VIS_OCCLUDED,    wVisOcc, ignored);
        if (wReplayFail > 0u) hsBuf.InterlockedAdd(statBase + HS_STAT_GATE8_REPLAY_FAIL,     wReplayFail, ignored);
        if (wLocTrans > 0u)   hsBuf.InterlockedAdd(statBase + HS_STAT_LOCAL_TRANSLATED,      wLocTrans, ignored);
        if (wLocUnmap > 0u)   hsBuf.InterlockedAdd(statBase + HS_STAT_LOCAL_UNMAPPED,        wLocUnmap, ignored);
        if (wFound > 0u)      hsBuf.InterlockedAdd(statBase + HS_STAT_FOUND_NEIGHBOR,        wFound, ignored);
        if (wSelPrev > 0u)    hsBuf.InterlockedAdd(statBase + HS_STAT_SELECTED_PREV,         wSelPrev, ignored);
        if (wNanRej > 0u)     hsBuf.InterlockedAdd(statBase + HS_STAT_NANS_REJECTED,         wNanRej, ignored);
        if (wRc2 > 0u)        hsBuf.InterlockedAdd(statBase + HS_STAT_RC2_SHIFTED,           wRc2, ignored);
        if (wRc3 > 0u)        hsBuf.InterlockedAdd(statBase + HS_STAT_RC3_SHIFTED,           wRc3, ignored);
        if (wSky > 0u)        hsBuf.InterlockedAdd(statBase + HS_STAT_SKY_SHIFTED,           wSky, ignored);

        if (wIdChk > 0u)      hsBuf.InterlockedAdd(statBase + HS_STAT_IDENTITY_CHECKED,       wIdChk, ignored);
        if (wIdJac > 0u)      hsBuf.InterlockedAdd(statBase + HS_STAT_IDENTITY_JACOBIAN_OK,   wIdJac, ignored);
        if (wIdInv > 0u)      hsBuf.InterlockedAdd(statBase + HS_STAT_IDENTITY_INVERT_OK,     wIdInv, ignored);
        if (wIdFwd > 0u)      hsBuf.InterlockedAdd(statBase + HS_STAT_IDENTITY_FWD_TARGET_OK, wIdFwd, ignored);
        if (wIdBias > 0u)     hsBuf.InterlockedAdd(statBase + HS_STAT_IDENTITY_INV_BIAS_OK,   wIdBias, ignored);
        if (wIdDis > 0u)      hsBuf.InterlockedAdd(statBase + HS_STAT_IDENTITY_DISAGREE,      wIdDis, ignored);

        hsBuf.InterlockedAdd(statBase + HS_STAT_LUMA_SAMPLES, wLumaCnt, ignored);
        if (wInitClip > 0u)   hsBuf.InterlockedAdd(statBase + HS_STAT_INIT_LUMA_CLIPPED, wInitClip, ignored);
        if (wTempClip > 0u)   hsBuf.InterlockedAdd(statBase + HS_STAT_TEMP_LUMA_CLIPPED, wTempClip, ignored);
        if (wApplyWr > 0u)    hsBuf.InterlockedAdd(statBase + HS_STAT_APPLY_WRITTEN,     wApplyWr, ignored);
        if (wApplyNeg > 0u)   hsBuf.InterlockedAdd(statBase + HS_STAT_APPLY_NEG_CLIPPED, wApplyNeg, ignored);

        HsAtomicAdd64(statBase + HS_STAT_SUM_M_FP_LO,       wMFp);
        HsAtomicAdd64(statBase + HS_STAT_SUM_INIT_LUMA_LO,  wInitLumaFp);
        HsAtomicAdd64(statBase + HS_STAT_SUM_TEMP_LUMA_LO,  wTempLumaFp);
        HsAtomicAdd64(statBase + HS_STAT_SUM_INIT_LUMA2_LO, wInitLuma2Fp);
        HsAtomicAdd64(statBase + HS_STAT_SUM_TEMP_LUMA2_LO, wTempLuma2Fp);
    }
}
