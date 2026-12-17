// Unified Primary Direct Lighting PT -- shared ABI (job-20261216-direct01).
//
// This header is the single source of truth for the compute-side contract. The Rust host crate
// (pt_direct_di_crate) mirrors every constant and the PtDirectDiCB layout byte for byte, and
// host_direct_di_spec.json records the same numbers next to the compiled DXIL hashes.
//
// Nothing here touches u247 (SHaRC v3 / HybridShift v2) or the G shaders 2dc364df / 940c2635.
// All buffers below are dedicated to this subsystem.
#ifndef PT_DIRECT_ABI_HLSLI
#define PT_DIRECT_ABI_HLSLI

// ---------------------------------------------------------------------------------------------
// Resolution and reservoir addressing (16x16 block-linear tile layout).
// ---------------------------------------------------------------------------------------------
#define PT_DIRECT_WIDTH                   1920u
#define PT_DIRECT_HEIGHT                  1088u
#define PT_DIRECT_PIXELS                  2088960u       // 1920 * 1088
#define PT_DIRECT_RESERVOIR_BLOCK         16u            // == PT_DI_RESERVOIR_BLOCK_SIZE
#define PT_DIRECT_RESERVOIR_ROW_PITCH     30720u         // ceil(1920 / 16) * 256
#define PT_DIRECT_RESERVOIR_ARRAY_PITCH   2088960u       // row pitch * ceil(1088 / 16)
#define PT_DIRECT_RESERVOIR_STRIDE        24u            // sizeof(PtDiPackedReservoir)
#define PT_DIRECT_RESERVOIR_ARRAYS        3u             // 0 = initial, 1 = temporal, 2 = spatial (= next frame's history)
#define PT_DIRECT_RESERVOIR_BYTES         150405120u     // 3 * 2088960 * 24
#define PT_DIRECT_SURFACE_STRIDE          16u            // sizeof(PtDirectPackedSurface)
#define PT_DIRECT_SURFACE_ARRAYS          2u             // ping-pong: current / previous frame
#define PT_DIRECT_SURFACE_BYTES           66846720u      // 2 * 2088960 * 16
#define PT_DIRECT_OUTPUT_BYTES            16711680u      // one 1920x1088 R16G16B16A16_FLOAT texture
#define PT_DIRECT_NEIGHBOR_OFFSET_COUNT   8192u          // R8G8_SNORM, Vogel-disk / Van der Corput sequence
#define PT_DIRECT_NEIGHBOR_OFFSET_MASK    8191u
#define PT_DIRECT_TELEMETRY_BYTES         256u           // 64 u32 counters

// Fixed reservoir array roles (no per-frame rotation is needed: the spatial pass overwrites array 2
// only after the temporal pass has finished reading last frame's copy of it).
#define PT_DIRECT_RESERVOIR_INIT          0u
#define PT_DIRECT_RESERVOIR_TEMPORAL      1u
#define PT_DIRECT_RESERVOIR_SPATIAL       2u

// ---------------------------------------------------------------------------------------------
// Lights (live plRecords, guest t47; palette, guest t55).
// ---------------------------------------------------------------------------------------------
#define PT_DIRECT_PL_RECORDS              248u
#define PT_DIRECT_PL_STRIDE               512u
#define PT_DIRECT_PL_PALETTE_ENTRIES      384u
#define PT_DIRECT_PL_KIND_POINT           0u
#define PT_DIRECT_PL_KIND_SPOT            1u
#define PT_DIRECT_PL_KIND_CAPSULE         2u
#define PT_DIRECT_PL_FLAG_CHAR_ONLY       (1u << 17u)    // load(+24) bit 17: native character fill light
#define PT_DIRECT_PL_FLAG_REGION_FADE     (1u << 20u)    // multiplied by the region mask (interior: 1 - regionFade)
#define PT_DIRECT_PL_FLAG_INV_REGION_FADE (1u << 21u)    // multiplied by 1 - region mask (= regionFade)
#define PT_DIRECT_SUN_LIGHT_ID            0x01000001u    // disjoint from local ids 0..247 (bridge_emitters_proto PIE_SUN)

// ---------------------------------------------------------------------------------------------
// PtDirectDiCB.flags
//
// Bits 0..2 are the lead's canonical reservation (larp-pt-contract, P:\status\lead-contract-reservations.md):
// ENABLE_SUN = bit 0, ENABLE_LOCAL = bit 1, CHAR_ONLY_LIGHTS = bit 2. Bits 3.. are private to this subsystem.
// ---------------------------------------------------------------------------------------------
#define DIRECT_FLAG_ENABLE_SUN            (1u << 0u)     // direct sun disk shadow ray + sun BRDF
#define DIRECT_FLAG_ENABLE_LOCAL          (1u << 1u)     // ReSTIR DI local lights
#define DIRECT_FLAG_CHAR_ONLY_LIGHTS      (1u << 2u)     // 1 = character-only lights ON (shipped look), 0 = skipped
#define DIRECT_FLAG_TEMPORAL              (1u << 3u)     // temporal resampling
#define DIRECT_FLAG_SPATIAL               (1u << 4u)     // spatial resampling
#define DIRECT_FLAG_BOILING_FILTER        (1u << 5u)     // ReSTIR DI boiling filter in the temporal pass
#define DIRECT_FLAG_USE_MOTION_VECTORS    (1u << 6u)     // t8 motion vectors instead of camera reprojection
#define DIRECT_FLAG_LOCAL_FAR_TLAS        (1u << 7u)     // local-light shadow rays also test the far TLAS
#define DIRECT_FLAG_TELEMETRY             (1u << 8u)     // write u4 counters
#define DIRECT_FLAG_HISTORY_VALID         (1u << 9u)     // previous-frame reservoirs and surfaces are usable
#define DIRECT_FLAG_SKIN_WRAP             (1u << 10u)    // skin/SSS wrap term for matIds in skinMatIdMask
#define DIRECT_FLAG_SPOT_CONE             (1u << 11u)    // apply the spot cone decode (kind == 1)
#define DIRECT_FLAG_F0_TEXTURE            (1u << 12u)    // t9 specular-colour G-buffer is bound (else defaultF0)
#define DIRECT_FLAG_PROJECTOR             (1u << 13u)    // t10 projector remap is bound (bindless ResourceDescriptorHeap)
#define DIRECT_FLAG_REGION_TABLE          (1u << 14u)    // t11/t12 per-pixel interior mask textures are bound (else sunIrradianceAndFade.w)
#define DIRECT_FLAG_KNOWN_MASK            0x7FFFu
#define DIRECT_FLAG_DEFAULT               0x0C3Fu        // bits 0..5, 10 and 11; HISTORY_VALID, F0_TEXTURE, PROJECTOR and REGION_TABLE are set per frame when bound

// ---------------------------------------------------------------------------------------------
// Character-only lights (plRecords +24 bit 17) -- end-user toggle, default ON (the shipped look).
//
// These lights are never sampled by the path tracer: they only light characters, which a world-space
// light sampler cannot reproduce. With the toggle ON the replaced TL_PS keeps evaluating them natively;
// with the toggle OFF the replaced TL_PS skips them, so they contribute nothing.
//
// The switch is a RUNTIME flag, not a shader variant. Its bits were reserved by the lead:
//   hmArgs.y / CANONICAL_FEATURE_BITS : DIRECT_CHAR_ONLY_LIGHTS = bit 16 (mask 0x0001_0000)
//   PtDirectDiCB.flags                : DIRECT_FLAG_CHAR_ONLY_LIGHTS = bit 2 (above)
// Polarity in both words: 1 = ON, 0 = OFF. The host sets both from one option
//   settings.ini  pt_char_only_lights = on | off   (default on)
//   environment   LARP_PT_CHAR_ONLY_LIGHTS = 1 | 0 (alias PT_CHAR_ONLY_LIGHTS; overrides the setting)
// The shade pass forwards the decision to TL_PS in ptDirectDiffuse.a (see "Output domain"), which costs
// no extra binding or root DWORD. The alpha encoding adds 2 when the lights are OFF, so a texture the
// compute pass never wrote (cleared to zero) reads as ON, the shipped look.
// ---------------------------------------------------------------------------------------------
#define PT_DIRECT_HMARGS_CHAR_ONLY_LIGHTS_BIT 16u        // lead reservation; documented here, not read by these shaders
#define PT_DIRECT_ALPHA_VALID             1.0f           // added to ptDirectDiffuse.a for a shaded surface pixel
#define PT_DIRECT_ALPHA_CHAR_LIGHTS_OFF   2.0f           // added to ptDirectDiffuse.a when character-only lights are OFF
#define PT_DIRECT_ALPHA_CHAR_OFF_THRESHOLD 1.5f          // TL_PS: charLightsOff = ptDirectDiffuse.a >= 1.5
// ptDirectDiffuse.a therefore takes the values 0, 1, 2, 3: decode  off = a >= 1.5;  valid = (a - (off ? 2 : 0)) >= 0.5.

// ---------------------------------------------------------------------------------------------
// Telemetry counter slots (u4, 4 bytes each, InterlockedAdd; cleared by the host when it wants).
// ---------------------------------------------------------------------------------------------
#define PT_DIRECT_TM_MAGIC                0u             // 'PDT1' = 0x31544450 (plain store by pixel 0,0 of the init pass)
#define PT_DIRECT_TM_FRAME                1u             // last frame index written (plain store)
#define PT_DIRECT_TM_VALID_PIXELS         2u
#define PT_DIRECT_TM_SUN_RAYS_NEAR        3u
#define PT_DIRECT_TM_SUN_RAYS_FAR         4u
#define PT_DIRECT_TM_SUN_NEAR_HITS        5u
#define PT_DIRECT_TM_SUN_FAR_HITS         6u             // near missed, far blocked
#define PT_DIRECT_TM_SUN_LIT              7u             // both missed
#define PT_DIRECT_TM_LOCAL_CANDIDATES     8u             // light-table census: valid records the passes may sample (+ once per frame)
#define PT_DIRECT_TM_LOCAL_INIT_VALID     9u             // pixels with a valid initial reservoir
#define PT_DIRECT_TM_LOCAL_INIT_OCCLUDED  10u
#define PT_DIRECT_TM_TEMPORAL_REUSED      11u            // pixels whose temporal neighbor was accepted
#define PT_DIRECT_TM_SPATIAL_VALID        12u            // pixels with a valid reservoir after spatial reuse
#define PT_DIRECT_TM_LOCAL_SHADE_RAYS     13u
#define PT_DIRECT_TM_LOCAL_SHADE_LIT      14u
#define PT_DIRECT_TM_CHAR_ONLY_SKIPPED    15u            // light-table census: valid CHAR_ONLY records, never sampled here (+ once per frame)
#define PT_DIRECT_TM_NAN_REJECTED         16u            // non-finite outputs replaced by zero
#define PT_DIRECT_TM_SUN_PIXELS           17u            // pixels that evaluated the sun
#define PT_DIRECT_TM_SLOTS                64u
#define PT_DIRECT_TM_MAGIC_VALUE          0x31544450u

// ---------------------------------------------------------------------------------------------
// Constant buffer (b0, space0). 448 bytes = 28 rows of 16 bytes; bind as a 512-byte CBV.
// All positions are camera-relative (the space plRecords positions are stored in).
// ---------------------------------------------------------------------------------------------
struct PtDirectDiCB
{
    // Current camera, same packing as the host words the G shaders already use:
    //   linearZ  = camA.x / ((camA.y + 1) - depth)
    //   rayDir.x = camA.z * ndc.x + camA.w * ndc.y + camB.x
    //   rayDir.y = camB.y * ndc.x + camB.z * ndc.y + camB.w
    //   rayDir.z = camC.x * ndc.x + camC.y * ndc.y + camC.z
    //   posRel   = rayDir * linearZ;  ndc = (2 * (px + 0.5) / w - 1, 1 - 2 * (py + 0.5) / h)
    float4 camA;                  //   0
    float4 camB;                  //  16
    float4 camC;                  //  32  (w unused)
    float4 camD;                  //  48  x,y = width,height (1920,1088); z,w = 1/width,1/height
    // Previous camera, same packing; prevCamDelta.xyz = prevCamPos - curCamPos (adds to a previous
    // camera-relative position to express it in the current camera-relative frame).
    float4 prevCamA;              //  64
    float4 prevCamB;              //  80
    float4 prevCamC;              //  96
    float4 prevCamDelta;          // 112  (w unused)
    // Camera reprojection (used when DIRECT_FLAG_USE_MOTION_VECTORS is clear):
    //   c = (dot(prevFromCur0, float4(p,1)), dot(prevFromCur1, float4(p,1)), dot(prevFromCur2, float4(p,1)))
    //   prevNdc = c.xy / c.z;  c.z = previous linear view depth of p.
    float4 prevFromCur0;          // 128
    float4 prevFromCur1;          // 144
    float4 prevFromCur2;          // 160
    float4 tlasOriginOffset;      // 176  xyz: added to camera-relative positions to get TLAS-space origins; w unused
    float4 sunDirAndRadius;       // 192  xyz: unit direction TO the sun; w: solar disk angular radius (rad), default 0.00465
    float4 sunIrradianceAndFade;  // 208  rgb: scene-linear sun irradiance on a sun-facing surface; w: regionFade (1 exterior .. 0 interior)
    uint   frameIndex;            // 224
    uint   flags;                 // 228  DIRECT_FLAG_*
    uint   sunSampleCount;        // 232  1..8 solar disk samples per pixel (default 1; pairs when even)
    uint   localInitialSamples;   // 236  1..32 uniform local-light candidates per pixel (default 16)
    uint   reservoirBlockRowPitch;// 240  PT_DIRECT_RESERVOIR_ROW_PITCH
    uint   reservoirArrayPitch;   // 244  PT_DIRECT_RESERVOIR_ARRAY_PITCH
    uint   neighborOffsetMask;    // 248  PT_DIRECT_NEIGHBOR_OFFSET_MASK
    uint   lightCount;            // 252  PT_DIRECT_PL_RECORDS
    uint   surfaceCurIndex;       // 256  0/1, swaps every frame
    uint   surfacePrevIndex;      // 260  1 - surfaceCurIndex
    uint   numSpatialSamples;     // 264  default 4
    uint   numDisocclusionBoostSamples; // 268 default 8
    uint   maxHistoryLength;      // 272  default 20
    uint   temporalBiasCorrection;// 276  PT_DI_BIAS_CORRECTION_* (default 3 = RAY_TRACED, unbiased)
    uint   spatialBiasCorrection; // 280  PT_DI_BIAS_CORRECTION_* (default 3 = RAY_TRACED, unbiased)
    uint   skinMatIdMask;         // 284  bit i set: gb0 matId i uses the skin wrap term (no default: 0 = wrap term off until the host fills it)
    float  temporalDepthThreshold;  // 288 default 0.1
    float  temporalNormalThreshold; // 292 default 0.5
    float  spatialDepthThreshold;   // 296 default 0.1
    float  spatialNormalThreshold;  // 300 default 0.5
    float  spatialSamplingRadius;   // 304 default 32 pixels
    float  boilingFilterStrength;   // 308 default 0.2
    float  rayBias;                 // 312 default 0.01 (scaled by distance, see PtDirectRayOrigin)
    float  defaultF0;               // 316 default 0.04
    float  sunTMaxNear;             // 320 extent of the near TLAS along a sun ray (default 1000)
    float  sunTMaxFar;              // 324 default 10000
    float  localIntensityScale;     // 328 default 1
    float  sunIntensityScale;       // 332 default 1
    uint   nearMaskSun;             // 336 default 0xE5 (stricter alternative 0xC0)
    uint   farMaskSun;              // 340 default 0xA0 (stricter alternative 0xFF)
    uint   nearMaskLocal;           // 344 default 0xE5
    uint   farMaskLocal;            // 348 default 0xA0 (used with DIRECT_FLAG_LOCAL_FAR_TLAS)
    float  skinWrap;                // 352 default 0.5
    float  skinScatterWeight;       // 356 default 0.25
    uint   skipMatIdMask;           // 360 bit i set: matId i gets no direct lighting (default: 4, 23, 24 emissive)
    uint   regionCount;             // 364 count of bound per-pixel region mask textures (0..2; used with DIRECT_FLAG_REGION_TABLE)
    float4 reserved1;               // 368
    float4 reserved2;               // 384
    float4 reserved3;               // 400
    float4 reserved4;               // 416
    float4 reserved5;               // 432
};                                  // 448

// ---------------------------------------------------------------------------------------------
// Bindings (space0). One root signature serves all three passes:
//   flags  : CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED (for bindless projector textures)
//   param 0: root CBV b0
//   param 1: SRV descriptor table t0..t12
//   param 2: UAV descriptor table u0..u4
//   static samplers: s0 (cube clamp, mip point), s1 (2D border transparent black)
// = 2 + 1 + 1 = 4 root DWORDs.
//
//   t0 Texture2D<float>   depth        (97612ada, R24_UNORM_X8_TYPELESS, 1920x1088)
//   t1 Texture2D<float4>  diffNorm     (60016d51, R8G8B8A8_UNORM, oct24 normal + roughness)
//   t2 Texture2D<float4>  gb0          (e9e9744b, R8G8B8A8_UNORM_SRGB, linear albedo + matId)
//   t3 ByteAddressBuffer  plRecords    (guest t47, 248 x 512 B)
//   t4 ByteAddressBuffer  plPalette    (guest t55, 384 x 16 B)
//   t5 RaytracingAccelerationStructure ptSceneNear
//   t6 RaytracingAccelerationStructure ptSceneFar
//   t7 Buffer<float2>     neighborOffsets (R8G8_SNORM, 8192 entries)
//   t8 Texture2D<float2>  motionVectors (optional, DIRECT_FLAG_USE_MOTION_VECTORS; pixels, previous = current + mv)
//   t9 Texture2D<float4>  specF0       (optional, DIRECT_FLAG_F0_TEXTURE; the texture TL_PS reads as t26 space2,
//                                       F0 = x^2 * (2 - x^2) per channel)
//   t10 ByteAddressBuffer projSlots    (optional, DIRECT_FLAG_PROJECTOR; 248 x uint2: (shape<<24)|projId, heapSlot)
//   t11 Texture2D<uint4>  flagsTex     (optional, DIRECT_FLAG_REGION_TABLE; TL_PS 0/54 guest t120, .y bit 3 = interior)
//   t12 Texture2D<float4> regionFadeTex (optional, DIRECT_FLAG_REGION_TABLE; TL_PS 0/160 guest t49, .x = interior fade)
//   u0 RWStructuredBuffer<PtDiPackedReservoir> reservoirs (3 arrays, 150,405,120 B)
//   u1 RWStructuredBuffer<PtDirectPackedSurface>   surfaces   (2 arrays,  66,846,720 B)
//   u2 RWTexture2D<float4> ptDirectDiffuse  (R16G16B16A16_FLOAT; TL_PS t244 space1)
//   u3 RWTexture2D<float4> ptDirectSpecular (R16G16B16A16_FLOAT; TL_PS t245 space1)
//   u4 RWByteAddressBuffer telemetry (256 B)
//
// Output domain (matches the TL_PS accumulators the rewriter replaces):
//   ptDirectDiffuse.rgb  = demodulated direct diffuse  sum_l  L_l * V_l * (1 - F_l) * NdotL / pi   (TL_PS multiplies by albedo)
//   ptDirectDiffuse.a    = (shaded surface pixel ? 1 : 0) + (character-only lights OFF ? 2 : 0), written for every pixel
//   ptDirectSpecular.rgb = direct specular radiance    sum_l  L_l * V_l * D * G * F / (4 NdotV NdotL) * NdotL
//   ptDirectSpecular.a   = sun visibility in [0,1] (1 when the sun is disabled)
// ---------------------------------------------------------------------------------------------

// The compute root signature, in the syntax dxc -T rootsig_1_1 accepts (compile_direct_di.py compiles it
// as a check and records the blob in host_direct_di_spec.json). Cost: 2 + 1 + 1 = 4 of 64 root DWORDs.
#define PT_DIRECT_ROOTSIG "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), " \
                          "CBV(b0, space = 0), " \
                          "DescriptorTable(SRV(t0, space = 0, numDescriptors = 13)), " \
                          "DescriptorTable(UAV(u0, space = 0, numDescriptors = 5)), " \
                          "StaticSampler(s0, space = 0, filter = FILTER_MIN_MAG_LINEAR_MIP_POINT, " \
                          "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP, " \
                          "minLOD = 0.0f, maxLOD = 12.0f), " \
                          "StaticSampler(s1, space = 0, filter = FILTER_MIN_MAG_MIP_LINEAR, " \
                          "addressU = TEXTURE_ADDRESS_BORDER, addressV = TEXTURE_ADDRESS_BORDER, addressW = TEXTURE_ADDRESS_BORDER, " \
                          "borderColor = STATIC_BORDER_COLOR_TRANSPARENT_BLACK, minLOD = 0.0f, maxLOD = 12.0f)"

struct PtDirectPackedSurface      // 16 bytes
{
    float viewDepth;              // linear view depth; <= 0 marks sky / invalid
    uint  normalOct;              // 16-bit octahedral x | y << 16
    uint  f0Mat;                  // F0 R8 | G8 << 8 | B8 << 16 (UNORM, sqrt-encoded) | matId << 24
    uint  roughFlags;             // bits 0..7 roughness UNORM8 | 8..15 albedo luma UNORM8 (sqrt) | 16 skin | 17 skip | 18..25 regionFade UNORM8 (1 exterior .. 0 interior)
};

#endif // PT_DIRECT_ABI_HLSLI
