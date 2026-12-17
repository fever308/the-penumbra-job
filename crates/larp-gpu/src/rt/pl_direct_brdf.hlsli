// Unified Primary Direct Lighting PT -- surface model and PBR BRDF (GGX specular, Lambert diffuse,
// skin/SSS wrap term). Pure functions, no resources: test_direct_di.py mirrors every formula here.
//
// Output split (see pt_direct_abi.hlsli, "Output domain"):
//   diffuse  : DEMODULATED, (1 - F) * cosTerm / pi          (TL_PS multiplies by albedo afterwards)
//   specular : D * Vis * F * NdotL                            (final radiance factor)
// Both already contain the cosine term, so   radiance_out = L_i * { diffuse, specular } * visibility.
//
// Fresnel follows the native TL_PS: Schlick with F90 = saturate(16.5 * (F0.r + F0.g + F0.b)).
#ifndef PL_DIRECT_BRDF_HLSLI
#define PL_DIRECT_BRDF_HLSLI

static const float PT_PI      = 3.14159265358979323846f;
static const float PT_INV_PI  = 0.31830988618379067154f;
static const float PT_TWO_PI  = 6.28318530717958647692f;
static const float PT_MIN_ROUGHNESS = 0.045f;      // alpha floor 0.002: keeps D finite for small emitters

struct PtDirectSurface
{
    float3 P;            // camera-relative position
    float  viewDepth;    // linear view depth, <= 0 when invalid
    float3 N;            // shading normal
    float  roughness;    // perceptual (linear) roughness, alpha = roughness^2
    float3 V;            // unit vector to the camera
    float  albedoLuma;   // luminance of the linear albedo (target function weighting only; outputs stay demodulated)
    float3 F0;           // specular reflectance at normal incidence
    uint   matId;
    float  regionFade;   // per-pixel exterior weight: 1 exterior .. 0 interior (unpacked from roughFlags bits 18..25)
    bool   skin;         // skin/SSS wrap term enabled for this pixel
    bool   skip;         // matId excluded from direct lighting (emissive etc.)
};

struct PtBrdfEval
{
    float3 diffuse;      // demodulated, includes cosine (or wrapped cosine for skin)
    float3 specular;     // includes NdotL
};

float PtLuminance(float3 c)
{
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

float PtPow5(float x)
{
    float x2 = x * x;
    return x2 * x2 * x;
}

float PtAlphaFromRoughness(float roughness)
{
    float r = max(roughness, PT_MIN_ROUGHNESS);
    return r * r;
}

// GGX / Trowbridge-Reitz normal distribution.
float PtGgxD(float NoH, float alpha)
{
    float a2 = alpha * alpha;
    float d = (NoH * a2 - NoH) * NoH + 1.0f;
    return a2 / (PT_PI * d * d);
}

// Height-correlated Smith visibility, V = G / (4 NoV NoL).
float PtGgxVis(float NoV, float NoL, float alpha)
{
    float a2 = alpha * alpha;
    float gv = NoL * sqrt(NoV * NoV * (1.0f - a2) + a2);
    float gl = NoV * sqrt(NoL * NoL * (1.0f - a2) + a2);
    return 0.5f / max(gv + gl, 1.0e-6f);
}

float3 PtFresnelSchlick(float3 F0, float VoH)
{
    float F90 = saturate(16.5f * (F0.x + F0.y + F0.z));
    return F0 + (F90 - F0) * PtPow5(saturate(1.0f - VoH));
}

// Energy-normalised wrap lighting: integrates to pi over the sphere exactly like max(0, NdotL).
float PtWrapCosine(float NoL, float wrap)
{
    float w1 = 1.0f + wrap;
    return saturate((NoL + wrap) / (w1 * w1));
}

// Cosine term of the diffuse lobe: Lambert, or a blend of Lambert and the wrapped cosine for skin.
float PtDiffuseCosine(float NoL, bool skin, float skinWrap, float skinScatterWeight)
{
    float lambert = saturate(NoL);
    if (!skin)
        return lambert;
    return lerp(lambert, PtWrapCosine(NoL, skinWrap), saturate(skinScatterWeight));
}

// True when the light direction can contribute at all (front side, or the skin wrap region).
bool PtDirectionContributes(PtDirectSurface s, float3 L, float skinWrap, float skinScatterWeight)
{
    float NoL = dot(s.N, L);
    if (NoL > 0.0f)
        return true;
    return s.skin && skinScatterWeight > 0.0f && NoL > -skinWrap;
}

// alphaFloor widens the NDF for emitters with a finite angular size (the sun passes its disk radius).
PtBrdfEval PtEvalBrdf(PtDirectSurface s, float3 L, float skinWrap, float skinScatterWeight, float alphaFloor)
{
    PtBrdfEval r;
    r.diffuse = 0.0f;
    r.specular = 0.0f;

    float NoLraw = dot(s.N, L);
    float NoV = max(abs(dot(s.N, s.V)), 1.0e-4f);
    float3 H = normalize(s.V + L);
    float VoH = saturate(dot(s.V, H));
    float3 F = PtFresnelSchlick(s.F0, VoH);

    r.diffuse = (1.0f - F) * (PtDiffuseCosine(NoLraw, s.skin, skinWrap, skinScatterWeight) * PT_INV_PI);

    if (NoLraw > 0.0f)
    {
        float NoH = saturate(dot(s.N, H));
        float alpha = max(PtAlphaFromRoughness(s.roughness), alphaFloor);
        r.specular = F * (PtGgxD(NoH, alpha) * PtGgxVis(NoV, NoLraw, alpha) * NoLraw);
    }
    return r;
}

// Scalar importance of a BRDF evaluation for resampling. The albedo luminance is floored so that a
// G-buffer albedo of zero can never zero a contribution TL_PS would still show.
float PtBrdfImportance(PtDirectSurface s, PtBrdfEval e)
{
    return max(s.albedoLuma, 0.05f) * PtLuminance(e.diffuse) + PtLuminance(e.specular);
}

// Octahedral normal packing, 16 bits per axis (PtDirectPackedSurface.normalOct).
uint PtEncodeOct16(float3 n)
{
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = n.xy / max(l1, 1.0e-20f);
    if (n.z < 0.0f)
    {
        float2 sgn = float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
        p = (1.0f - abs(p.yx)) * sgn;
    }
    uint2 q = uint2(round(saturate(p * 0.5f + 0.5f) * 65535.0f));
    return q.x | (q.y << 16u);
}

float3 PtDecodeOct16(uint packed)
{
    float2 p = float2(float(packed & 0xffffu), float(packed >> 16u)) * (2.0f / 65535.0f) - 1.0f;
    float nz = 1.0f - abs(p.x) - abs(p.y);
    float t = saturate(-nz);
    float2 xy = p + select(p >= 0.0f, -t, t);
    return normalize(float3(xy, nz));
}

// Host G-buffer normal: 24-bit octahedral in diffNorm.xyz (12 bits per axis), same decode as the G shaders.
float3 PtDecodeOct24(float3 enc)
{
    uint3 b = uint3(255.0f * enc);
    uint packed = b.x | (b.y << 8u) | (b.z << 16u);
    float2 p = mad(0.000488400517f, float2(float(packed & 4095u), float((packed >> 12u) & 4095u)), -1.0f);
    float nz = 1.0f - abs(p.x) - abs(p.y);
    float t = saturate(-nz);
    float2 xy = p + select(p >= 0.0f, -t, t);
    return normalize(float3(xy, nz));
}

// Orthonormal basis around a unit vector (Duff et al. 2017).
void PtBasis(float3 n, out float3 t, out float3 b)
{
    float sgn = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (sgn + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0f + sgn * n.x * n.x * a, sgn * c, -sgn * n.x);
    b = float3(c, sgn + n.y * n.y * a, -n.y);
}

#endif // PL_DIRECT_BRDF_HLSLI
