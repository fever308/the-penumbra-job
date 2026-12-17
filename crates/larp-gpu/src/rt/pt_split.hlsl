// Private kernel for the dual queue profile. Bind u247 at A's tail.
// The producer capture, this pass, both Clears and both primary-only
// Revalidate/Classify pipelines require UAV ordering on the whole buffer.
RWByteAddressBuffer queue : register(u247,space1);
cbuffer Params : register(b247,space1)
{
    uint nrCount;
    uint nrRecordBias;
    uint nrRecords;
    uint nrEpoch;
}
static const uint STEP=0x03520000u;
static const uint CAP=262144u;
static const uint HITS=0x00c14000u;
static const uint CAPTURE=0x02414040u;
static const uint CAMERA=0x02414050u;
static const uint PAIR=0x02414060u;
static const uint SEAL=0x02414100u;
static const uint HEADER=0x02414200u;
static const uint META=0x02414400u;
static const uint PENDING=0x02420000u;
static const uint CLAIMS=0x03420000u;
static const uint BANK=131072u;
static const uint MAGIC=0x31505342u; // BSP1
static const uint NPR=0x3152504eu;
groupshared uint4 proof;    // epoch or zero, frame, mode, source
groupshared uint2 extent;

// Invert the native CaptureRetry permutation. The epoch rotation uses
// the same bounded split as NfWindow at 16384x16384.
uint Mix(uint x)
{
    x^=x>>16u;x*=0x7feb352du;x^=x>>15u;x*=0x846ca68bu;
    return x^(x>>16u);
}
uint Couple(uint2 p){return (p.x&1u)|((p.y&1u)<<1u);}
uint Rank(uint2 p,uint2 grid,uint checker,uint start,uint size)
{
    uint2 b=p>>3u;
    uint packed=b.x|(b.y<<16u);
    uint h=Mix(packed^0x977e19e7u);
    uint j=Couple(p>>2u),k=Couple(p>>1u);
    uint tail=(checker!=0u)?p.y:Couple(p);
    uint q=(tail^(Mix(packed^0x1c2f86bdu)>>(2u*(j+4u*k))))&((1u<<(2u-checker))-1u);
    uint layer=((j^h)&3u)|(((k^(h>>(2u+2u*j)))&3u)<<2u)|(q<<4u);
    uint u=(b.x+grid.x-Mix(b.y^0xbd3f21a9u)%grid.x)%grid.x;
    uint v=(b.y+grid.y-Mix(u^0x617e087bu)%grid.y)%grid.y;
    uint rank=layer*(grid.x*grid.y)+v*grid.x+u;
    return rank>=start?rank-start:rank+size-start;
}
bool Owners(uint i,uint a,uint b,uint e,uint mode,uint2 dim)
{
    uint2 x=uint2(a&65535u,a>>16u),y=uint2(b&65535u,b>>16u);
    if(a==b||any(x>=dim)||any(y>=dim))return false;
    uint checker=mode!=0u?1u:0u;
    if(checker!=0u && (((x.x^x.y)|(y.x^y.y))&1u)!=0u)return false;
    uint2 grid=(dim+7u)>>3u;
    uint blocks=grid.x*grid.y;
    uint size=blocks<<(6u-checker),windows=size>>18u;
    if(windows==0u)return false;
    uint start=((((e%blocks)<<6u)%blocks)<<(6u+checker))%blocks;
    start<<=6u-checker;
    uint r=Rank(x,grid,checker,start,size),s=Rank(y,grid,checker,start,size);
    uint off=(windows<=2u?1u:windows/3u)<<18u;
    uint alt=off+(i^(Mix(e^0xf6295891u)&(CAP-1u)));
    if(r==i)return s==alt;
    // A moved to another window only when NuPick had two complete
    // windows. The complementary B request must then be the direct rank.
    if(s!=i || windows<2u)return false;
    if(r==alt)return true;
    uint alt2=(((2u*windows)/3u)<<18u)+(i^(Mix(e^0x359df9b3u)&(CAP-1u)));
    return windows>2u && r==alt2;
}

void Prepare(uint e,uint stat,bool first)
{
    uint4 curr=queue.Load4(CAPTURE);
    uint4 prev=queue.Load4(CAMERA);
    uint4 tag=queue.Load4(stat);
    uint4 latch=queue.Load4(META);
    uint4 info=queue.Load4(META+16u);
    uint4 camera=queue.Load4(META+32u);
    float4 screen=asfloat(queue.Load4(META+48u));
    float3 a=asfloat(curr.xyz),b=asfloat(prev.xyz);
    float3 delta=a-b;
    bool ok=nrCount==CAP && nrRecordBias<4u && nrRecords>0u && nrRecords<=16384u
        && e>=2u && e<0x7fffffffu && curr.w==e && prev.w==e-1u
        && all(isfinite(a)) && all(abs(a)<1.0e7f)
        && all(isfinite(b)) && all(abs(b)<1.0e7f)
        && all(isfinite(delta)) && dot(delta,delta)<=64.0f
        && all(tag==uint4(NPR,e,e,63u)) && all(latch==uint4(0u,e,0u,e-1u))
        && all(curr.xyz==camera.xyz) && camera.w!=0u && info.z<=1u
        && all(isfinite(screen)) && all(screen.xy>=1.0f) && all(screen.xy<=16384.0f)
        && all(screen.zw>0.0f) && all(floor(screen.xy)==screen.xy);
    proof=ok?uint4(e,info.x,info.y,camera.w):0u.xxxx;
    extent=ok?uint2(screen.xy):uint2(1u,1u);
    if(first)
    {
        // The old B camera, pair and phase markers carry no authority.
        // Clear(B) will consume CAPTURE, regenerate CAMERA/PAIR and reset
        // every result and hit validity flag before Revalidate can run.
        queue.Store4(STEP+CAPTURE,ok?curr:0u.xxxx);
        queue.Store4(STEP+CAMERA,ok?prev:0u.xxxx);
        queue.Store4(STEP+PAIR,0u.xxxx);
        queue.Store4(STEP+SEAL,ok?uint4(MAGIC,e,info.x,camera.w):0u.xxxx);
    }
}
[numthreads(64,1,1)]
void Split(uint i:SV_DispatchThreadID,uint lane:SV_GroupIndex)
{
    uint e=nrEpoch;
    uint stat=HEADER+((e&1u)<<8u);
    if(lane==0u)Prepare(e,stat,i==0u);
    GroupMemoryBarrierWithGroupSync();
    if(i>=CAP)return;
    bool valid=proof.x!=0u;
    if(i<32u)
    {
        uint where=HEADER+16u*i;
        // Clear both old phase banks, including +76/+80/+84. Only the W
        // stamp on the active bank survives. Primary kernels write 64..72.
        queue.Store4(STEP+where,(valid && where==stat)?uint4(NPR,e,e,63u):0u.xxxx);
    }
    if(i<8u)
    {
        uint at=META+16u*i;
        queue.Store4(STEP+at,valid?queue.Load4(at):0u.xxxx);
    }
    uint tile=CLAIMS+4u*i;
    uint stamp=0u;
    if(valid && i/BANK==((e-1u)&1u))
    {
        uint2 count=(extent+15u)>>4u;
        uint cells=count.x*count.y;
        if(cells<=BANK && i%BANK<cells && queue.Load(tile)==e-1u) stamp=e-1u;
    }
    queue.Store(STEP+tile,stamp);
    uint4 token=0u.xxxx,position=0u.xxxx,normal=0u.xxxx,direction=0u.xxxx;
    uint src=HITS+64u*i;
    uint inputA=PENDING+64u*i;
    [branch] if(valid)
    {
        uint4 second=queue.Load4(src);
        [branch] if(second.x==e && second.w==proof.y)
        {
            uint4 first=queue.Load4(inputA);
            uint4 n=queue.Load4(src+32u);
            [branch] if(first.x==e && first.w==proof.y && n.w==0u &&
                         Owners(i,first.y,second.y,e,proof.z,extent))
            {
                uint4 x=queue.Load4(src+16u);
                uint4 d=queue.Load4(src+48u);
                float3 N=asfloat(n.xyz),wi=asfloat(d.xyz);
                float4 X=asfloat(x);
                float za=asfloat(queue.Load(inputA+28u));
                if(isfinite(za) && za>0.0f && all(isfinite(X)) && X.w>0.0f
                    && all(isfinite(N)) && all(isfinite(wi)) && dot(N,-X.xyz)>0.0f && dot(N,wi)>0.0f
                    && abs(dot(N,N)-1.0f)<=0.01f && abs(dot(wi,wi)-1.0f)<=0.005f)
                {
                    token=second;position=x;normal=n;direction=d;
                }
            }
        }
    }
    uint dst=STEP+inputA;
    queue.Store4(dst,token);
    queue.Store4(dst+16u,position);
    queue.Store4(dst+32u,normal);
    queue.Store4(dst+48u,direction);
}
