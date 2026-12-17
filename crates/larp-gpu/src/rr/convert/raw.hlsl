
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

// Half-resolution raw pair from current opaque SSR and mixed +far stores.
// Observe only. The legacy scalar is returned unchanged on every lane.
RWByteAddressBuffer rrWitness : register(u5);
RWByteAddressBuffer rrCounts : register(u6);
cbuffer RrTicket : register(b1) { uint rrToken; }
void rrInc(uint i) { uint old; rrCounts.InterlockedAdd(4u*i,1u,old); }

bool positive(uint word) {return word>0u && word<0x7f800000u;}
bool travel(uint word) {return positive(word) && word<asuint(10000.0f) && f16tof32(f32tof16(asfloat(word)))>0.0f;}
void rrCheck(uint2 p,float inputDepth) {
    uint2 c=p>>1;
    uint at=((c.y<<11u)|c.x)<<5u;
    uint4 a=rrWitness.Load4(at), b=rrWitness.Load4(at+16u);
    bool pre=a.x==rrToken, ray=b.x==rrToken;
    bool paired=pre&&ray;
    rrInc(0);
    if (pre) {
        rrInc(1);
        rrInc(travel(a.y)?2u:a.y==0xbf800000u?3u:a.y==0xc0000000u?4u:5u);
        if (positive(a.w)) rrInc(26);
    }
    if (ray) {
        rrInc(6);
        rrInc(travel(b.y)?7u:b.y==0xbf800000u?8u:9u);
        if (!pre) rrInc(10);
    }
    if (paired) {
        if (a.w!=b.w) rrInc(11);
        if (((a.z^b.z)&0x03000000u)!=0u) rrInc(12);
        if (travel(a.y)&&travel(b.y)) rrInc(25);
    }
    if (positive(asuint(inputDepth))) {
        rrInc(27);
        if (pre && asuint(inputDepth)==a.w) rrInc(28);
    }
    if (!pre && a.x!=0u) rrInc(35);
    if (!ray && b.x!=0u) rrInc(36);
    if (!pre && !ray) {rrInc(16);return;}
    uint4 q=ray?b:a;
    bool pmatch=(!paired || (a.w==b.w && ((a.z^b.z)&0x03000000u)==0u));
    bool usable=(q.z & 0x20000000u)==0u && q.z!=0xffffffffu;
    if (travel(q.y)) {
        rrInc(33);
        if (!usable) rrInc(34);
        if (!pmatch || !positive(q.w) || !pre) rrInc(39);
    }
    if (q.y==0xbf800000u) {rrInc(14);return;}
    if (!pre || !pmatch || !positive(q.w) || !usable || !travel(q.y)) {rrInc(15);return;}
    rrInc(13);
    rrInc(ray?32u:17u);
    float h=f16tof32(f32tof16(asfloat(q.y)));
    rrInc(h<0.01 ? 18u : h<0.1 ? 19u : h<1.0 ? 20u : h<10.0 ? 21u :
          h<100.0 ? 22u : h<1000.0 ? 23u : 24u);
    if (positive(asuint(inputDepth)) && abs(h-inputDepth)>max(.01,.01*h)) rrInc(37);
    if (!ray && a.y!=0xc0000000u) rrInc(38);
    uint2 chosen=c*2u+uint2((q.z>>24u)&1u,(q.z>>25u)&1u);
    if (all(chosen==p)) rrInc(29);
    if (any(chosen>=uint2(width,height))) return;
    float4 m=normals_in[p],n=normals_in[chosen];
    if (!any(m.rgb) || !any(n.rgb)) return;
    rrInc(30);
    if (dot(normalize(oct24(m.gba)),normalize(oct24(n.gba)))<.95 || abs(m.r-n.r)>.125) rrInc(31);
}

float rrChoose(uint2 p) {
    uint2 hitSize;
    hit_in.GetDimensions(hitSize.x,hitSize.y);
    float d=hit_in[min(p*hitSize/uint2(width,height),hitSize-1)];
    uint phase=(p.x&15u)|((p.y&15u)<<4u);
    [branch] if (phase==((rrToken*157u)&255u)) rrCheck(p,d);
    return d;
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
