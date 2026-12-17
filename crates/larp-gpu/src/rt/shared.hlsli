#ifndef NP_PROOF
#define NP_PROOF
// Existing private u247 binding is the entire cache. The reserved address
// range falls after v4 NS_COUNT and before NR_PENDING. No material writes.
static const uint NP_BASE=0x0D600600u+0x02414200u;
static const uint NP_RAW=NP_BASE+512u;
static const uint NP_DATA=NP_RAW+256u;
static const uint NP_MAGIC=0x3152504eu;
static const uint NP_STRIDE=128u;
static const uint NP_CAMERA=0x0D600600u+0x02414050u;
uint NpStats(uint e) { return NP_BASE+((e&1u)<<8u); }

// Sixteen rows, eight horizontal cells, two neighboring pixels per cell.
// Their two parities expose the real checkerboard phase at FinalGather.
uint2 NpShift(uint2 dim)
{
    uint2 span=(max(dim,1u.xx)-1u.xx)>>uint2(3u,4u);
    return max(uint2(1u,0u),(uint2)(firstbithigh(span)+1));
}
uint2 NpPhase(uint2 shift,uint f)
{
    uint2 mask=(1u.xx<<shift)-1u.xx;
    return mask&uint2((f*0xd168aaadu)>>8u,(f*0xaf723597u)>>8u)&uint2(0xfffffffeu,0xffffffffu);
}
uint2 NpPixel(uint id,uint2 dim,uint f)
{
    uint2 shift=NpShift(dim);
    return (uint2((id>>1u)&7u,id>>4u)<<shift)+NpPhase(shift,f)+uint2(id&1u,0u);
}
bool NpIndex(uint2 pix,uint2 dim,uint f,out uint id)
{
    id=0u;
    if(any(dim==0u) || any(dim>16384u) || any(pix>=dim))return false;
    uint2 shift=NpShift(dim);
    uint2 lowMask=((1u.xx<<shift)-1u.xx)&uint2(0xfffffffeu,0xffffffffu);
    if(any((pix&lowMask)!=NpPhase(shift,f)))return false;
    uint2 cell=pix>>shift;
    id=(cell.y<<4u)+(cell.x<<1u)+(pix.x&1u);
    return id<256u;
}
#endif
