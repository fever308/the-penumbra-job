
#define RS "RootConstants(num32BitConstants=16, b0), DescriptorTable(SRV(t0, numDescriptors=6), UAV(u0, numDescriptors=5)), UAV(u5), UAV(u6), RootConstants(num32BitConstants=1, b1)"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float nov;
    uint camera;
    float3 right;
    float scale_x;
    float3 up;
    float scale_y;
    float3 back;
    uint flags;
};
Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normals_in : register(t1);
Texture2D<float4> rough_in : register(t2);
Texture2D<float4> specular_in : register(t3);
Texture2D<float> hit_in : register(t4);
Texture2D<float4> color_in : register(t5);
RWTexture2D<float4> albedo_out : register(u0);
RWTexture2D<float4> specular_out : register(u1);
RWTexture2D<float4> normals_out : register(u2);
RWTexture2D<float> hit_out : register(u3);
RWTexture2D<unorm float> reactive_out : register(u4);

float3 oct24(float3 gba) {
    uint3 b = (uint3)round(saturate(gba) * 255.0);
    uint p = b.x | (b.y << 8) | (b.z << 16);
    float2 e = float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff)) / 2047.5 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x -= n.x >= 0.0 ? t : -t;
    n.y -= n.y >= 0.0 ? t : -t;
    return n;
}

float3 EnvBRDFApprox2(float3 SpecularColor, float alpha, float NoV) {
    NoV = saturate(abs(NoV));
    float4 X;
    X.x = 1.f;
    X.y = NoV;
    X.z = NoV * NoV;
    X.w = NoV * X.z;
    float4 Y;
    Y.x = 1.f;
    Y.y = alpha;
    Y.z = alpha * alpha;
    Y.w = alpha * Y.z;
    float2x2 M1 = float2x2(0.99044f, -1.28514f, 1.29678f, -0.755907f);
    float3x3 M2 = float3x3(1.f, 2.92338f, 59.4188f, 20.3225f, -27.0302f, 222.592f, 121.563f, 626.13f, 316.627f);
    float2x2 M3 = float2x2(0.0365463f, 3.32707f, 9.0632f, -9.04756f);
    float3x3 M4 = float3x3(1.f, 3.59685f, -1.36772f, 9.04401f, -16.3174f, 9.22949f, 5.56589f, 19.7886f, -20.2123f);
    float bias = dot(mul(M1, X.xy), Y.xy) * rcp(dot(mul(M2, X.xyw), Y.xyw));
    float scale = dot(mul(M3, X.xy), Y.xy) * rcp(dot(mul(M4, X.xzw), Y.xyw));
    bias *= saturate(SpecularColor.g * 50);
    return mad(SpecularColor, max(0, scale), max(0, bias));
}

// Source is inserted only into the private converter permutation.
// The guest spatial target stores signed travel in RGBA16F.x.
RWByteAddressBuffer rrWitness : register(u5);
RWByteAddressBuffer rrCounts : register(u6);
cbuffer RrTicket : register(b1) { uint rrToken; }

uint2 rrRead(uint2 p) { return rrWitness.Load2(((p.y << 12u) | p.x) << 3u); }
void rrInc(uint i) { uint old; rrCounts.InterlockedAdd(4u*i, 1u, old); }
void rrMax(uint i, float x) { uint old; rrCounts.InterlockedMax(4u*i,asuint(x),old); }

// Convert to the storage precision that the temporal consumer actually reads.
// Negative spatial values carry a filter flag. -1 here can mean a real hit.
float rrDistance(uint2 q, out uint reason) {
    uint mag = q.y & 0x7fffffffu;
    bool present = q.x == rrToken;
    bool numeric = mag != 0u && mag <= asuint(65504.0f);
    float t=f16tof32(f32tof16(asfloat(numeric ? mag : 0u)));
    bool hit=present && t>0.0 && t<10000.0;
    reason=present ? (hit ? 13u : (t==10000.0 ? 14u : 15u)) : 16u;
    return hit ? t : 65504.0;
}

#if RR_METRICS
void rrCheck(uint2 p, float d, uint2 q, float h, uint reason) {
    rrInc(0);
    rrInc(reason);
    if (reason!=16 && (q.y>>31)!=0) rrInc(17);
#if !RR_APPLY
    uint a=asuint(d)&0x7fffffffu;
    uint cls=0;
    if (a>0x7f800000u) cls=1;
    else if (a==0x7f800000u) cls=2;
    else if (a==0u) cls=3;
    else if (d<0.0) cls=4;
    else if (d>65504.0) cls=5;
    else if (d==65504.0) cls=6;
    else if (d==10000.0) cls=7;
    else cls=8;
    rrInc(cls);
    if (d==-1.0) rrInc(9);
    if (a==0x7f7fffffu) rrInc(10);
    if (cls>=6u) {
        float v=f16tof32(f32tof16(d));
        rrMax(11,abs(v-d));
        if (a>=0x00800000u) rrMax(12,abs(v-d)/d);
        if (v==0.0) rrInc(31);
        if (v!=d) rrInc(32);
        if (reason==13) {
            rrInc(26);
            if (abs(v-h)>max(0.01,0.01*h)) rrInc(27);
            if (v==h) rrInc(28);
        }
    }
#endif
    if (reason==13) {
        rrInc(h<0.01 ? 18u : h<0.1 ? 19u : h<1.0 ? 20u : h<10.0 ? 21u :
              h<100.0 ? 22u : h<1000.0 ? 23u : 24u);
        rrMax(25,abs(asfloat(q.y&0x7fffffffu)-h));
    }
    if (reason==15 && (q.y&0x7fffffffu)==0) rrInc(29);
    if (reason==15 && (q.y&0x7fffffffu)>=0x7f800000u) rrInc(30);
    // Compare within the 2x2 footprint of the stock half-resolution sample.
    // A normal/roughness discontinuity is an edge proxy, not a depth test.
    uint2 p2=p^(((rrToken>>8)&1u)!=0 ? uint2(1,0) : uint2(0,1));
    if (any(p2>=uint2(width,height))) return;
    uint other;
    float h2=rrDistance(rrRead(p2),other);
    if (reason!=13 || other!=13) return;
    float4 m=normals_in[p], n=normals_in[p2];
    if (!any(m.rgb) || !any(n.rgb)) return;
    float3 a0=normalize(oct24(m.gba)), a1=normalize(oct24(n.gba));
    bool edge=dot(a0,a1)<0.95 || abs(m.r-n.r)>0.125;
    bool jump=abs(h-h2)>max(0.1,0.1*min(h,h2));
    rrInc(33u+2u*uint(edge)+uint(jump));
    if (reason==13 && abs(h-h2)>max(1.0,0.5*min(h,h2))) rrInc(37);
}
#endif

float rrChoose(uint2 p) {
#if RR_APPLY
    float old=0.0;
#else
    uint2 hit_size;
    hit_in.GetDimensions(hit_size.x,hit_size.y);
    float old=hit_in[min(p*hit_size/uint2(width,height),hit_size-1)];
#endif
#if RR_METRICS
    uint phase=(p.x & 15u) | ((p.y & 15u)<<4u);
    bool probe=(phase==((rrToken*157u)&255u));
#else
    bool probe=false;
#endif
    [branch] if (probe || RR_APPLY) {
        uint2 q=rrRead(p);
        uint reason;
        float h=rrDistance(q,reason);
#if RR_METRICS
        [branch] if (probe) rrCheck(p,old,q,h,reason);
#endif
#if RR_APPLY
        return h;
#endif
    }
    return old;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) {
        return;
    }
    if ((flags & 1u) != 0u) {
        hit_out[id.xy] = rrChoose(id.xy);
    }
    if ((flags & 2u) != 0u) {
        float3 c = color_in[id.xy].rgb;
        float3 safe = all(isfinite(c)) ? max(c, 0.0) : float3(0.0, 0.0, 0.0);
        float luma = dot(safe, float3(0.2126, 0.7152, 0.0722));
        reactive_out[id.xy] = saturate((luma - 4.0) / 12.0) * 0.85;
    }
    float4 normal_texel = normals_in[id.xy];
    float3 albedo = albedo_in[id.xy].rgb;
    float3 specular = specular_in[id.xy].rgb;
    if (!any(normal_texel.rgb) && !any(albedo) && !any(specular)) {
        albedo_out[id.xy] = float4(UNWRITTEN, UNWRITTEN, UNWRITTEN, 1.0);
        specular_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        normals_out[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
#if OCT24
    float3 n = oct24(normal_texel.gba);
#else
    float3 n = normal_texel.rgb;
#endif
    float length_squared = dot(n, n);
    n = length_squared > 1e-12 ? n * rsqrt(length_squared) : float3(0.0, 0.0, 1.0);
    float roughness = saturate(rough_in[id.xy][ROUGH_CHANNEL]);
#if GLOSS
    roughness = 1.0 - roughness;
#endif
#if SPECULAR == 2
    float3 x2 = specular * specular;
    specular = x2 * (2.0 - x2);
#endif
    float n_dot_v = nov;
    if (camera != 0) {
        float2 ndc = float2(((float)id.x + 0.5) / width * 2.0 - 1.0, 1.0 - ((float)id.y + 0.5) / height * 2.0);
        float3 ray = normalize(ndc.x / scale_x * right + ndc.y / scale_y * up - back);
        n_dot_v = dot(n, -ray);
    }
#if SPECULAR != 0
    specular = EnvBRDFApprox2(specular, roughness * roughness, n_dot_v);
#endif
    albedo_out[id.xy] = float4(albedo, 1.0);
    specular_out[id.xy] = float4(specular, 1.0);
    normals_out[id.xy] = float4(n, roughness);
}
