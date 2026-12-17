//! Opt-in RR camera sampled on the same thread as the current FFX dispatch.
//! The title's shadow and material passes still own their own cameras.
//! Retain their observations for provenance, without using them for RR.
use crate::dlssfg::{self, Camera};
use super::View;

#[derive(Clone,Copy,Debug)]
pub(crate) struct Current {
    pub guide:View,
    pub world_to_view:[[f32;4];4],
    pub jitter:[f32;2],
    pub render:[u32;2],
}

impl Current {
    // The stock BRDF conversion shader uses unjittered pixel-centre NDC.
    // Fold the actual raster displacement into that shader's *local* ray
    // center exactly once. Never use this non-unit offset for NGX or DXR.
    pub fn for_brdf(self)->View {
        let mut v=self.guide;
        let [sx,sy]=v.scale;
        let [x,y]=self.jitter;
        let [w,h]=self.render;
        for i in 0..3 {
            v.view_to_world[2][i] += 2.0*x*v.view_to_world[0][i]/(w as f32*sx)
                                    -2.0*y*v.view_to_world[1][i]/(h as f32*sy);
        }
        v
    }
}

pub(super) fn from_dispatch(c:Camera,planes:[f32;2],fov:f32,inverted:bool, render:[u32;2],
                 output:[u32;2],jitter:[f32;2])->Option<Current> {
    if render.contains(&0) || output.contains(&0) ||
        !planes.into_iter().chain([c.near,c.far,c.aspect,c.fov_degrees,fov]).all(|x|x>0. && x.is_finite()) ||
        !jitter.iter().all(|x|x.abs()<=0.5001) {return None;}
    let ra=render[0] as f32/render[1] as f32;
    let oa=output[0] as f32/output[1] as f32;
    if (ra/oa-1.).abs()>0.025 || (c.aspect/oa-1.).abs()>8e-5 {return None;}
    let a=dlssfg::View::from_parameters(&c,planes,fov,inverted)?;
    if (a.fov/fov-1.).abs()>4e-5 {return None;}
    let [r,u,b,_]=a.to_world;
    let dot=|p:[f64;4],q:[f64;4]|p[0]*q[0]+p[1]*q[1]+p[2]*q[2];
    let det=(r[1]*u[2]-r[2]*u[1])*b[0]+(r[2]*u[0]-r[0]*u[2])*b[1]+(r[0]*u[1]-r[1]*u[0])*b[2];
    if (det-1.).abs()>0.0005 || [dot(r,u),dot(b,u),dot(r,b),dot(r,r)-1.,dot(u,u)-1.,dot(b,b)-1.]
          .iter().any(|d|d.abs()>0.0005) {return None;}
    let world_to_view=a.from_world.map(|r|r.map(|x|x as f32));
    if !world_to_view.iter().flatten().all(|v|v.is_finite()) {return None;}
    // View's stock CB representation stores the *negative* camera position
    // and the pre-sign-correction translation. NGX gets the validated
    // from_world matrix directly, never a second sign correction.
    let mut guide=View{
        world_to_view,view_to_world:a.to_world.map(|r|r.map(|x|x as f32)),
        position:[-c.matrix[3][0],-c.matrix[3][1],-c.matrix[3][2]],
        scale:[a.to_clip[0][0] as f32,a.to_clip[1][1] as f32],
    };
    guide.view_to_world[3]=[0.,0.,0.,1.];
    for x in &mut guide.world_to_view[3][..3]{*x= -*x;}
    Some(Current{guide,world_to_view,jitter,render})
}

pub(crate) fn enabled()->bool {
    static FLAG:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        let rr = &crate::pt_config::get().ray_reconstruction;
        super::mirror::raster_enabled() && super::pt::camera_enabled()
            && !super::camera_off() && !super::translation_off()
            && rr.viewport.is_on()
            && rr.camera_sign.is_on()
    })
}

pub(crate) fn read(planes:[f32;2],fov:f32,inverted:bool, render:[u32;2],
                   output:[u32;2],jitter:[f32;2])->Option<Current>{
    if !enabled(){return None;}
    from_dispatch(dlssfg::pt_viewport()?,planes,fov,inverted,render,output,jitter)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn camera() -> Camera {
        Camera {
            matrix:[[0.,1.,0.,0.],[-1.,0.,0.,0.],[0.,0.,1.,0.],[121.,33.,4.,1.]],
            near:0.1,far:2500.,fov_degrees:61.,aspect:16./9.,
        }
    }
    fn sample(c: Camera, jitter:[f32;2]) -> Option<Current> {
        let fov=61_f32.to_radians();
        from_dispatch(c, [2500.,0.1], fov,true, [1920,1088],[3840,2160],jitter)
    }
    #[test]
    fn viewport_maps_camera_to_origin_and_matches_unjittered_lens(){
        let c=camera();
        let curr=sample(c,[0.2,-0.3]).unwrap();
        let guide=curr.guide;
        assert_eq!(guide.position,[-121.,-33.,-4.]);
        assert_eq!(guide.submission_matrix(true),curr.world_to_view);
        for j in 0..3 {
            let pos=c.matrix[3];
            let tx:f32=(0..4).map(|k|pos[k]*curr.world_to_view[k][j]).sum();
            assert!(tx.abs()<1e-5);
        }
        assert_eq!(curr.world_to_view,sample(c,[0.,0.]).unwrap().world_to_view);
        assert!((guide.scale[1]/guide.scale[0]-c.aspect).abs()<1e-6);
        let adapted=curr.for_brdf();
        for [x,y] in [[0.,0.],[1204.,784.],[1919.,1087.]]{
            for k in 0..3 {
                let ray=|v:View,j:[f32;2]|{
                    let [r,u,b,_]=v.view_to_world;
                    let ux=(x+0.5-j[0])*2./1920.-1.;
                    let uy=1.-(y+0.5-j[1])*2./1088.;
                    ux*r[k]/v.scale[0]+uy*u[k]/v.scale[1]-b[k]
                };
                assert!((ray(guide,curr.jitter)-ray(adapted,[0.;2])).abs()<2e-6);
            }
        }
    }
    #[test]
    fn viewport_rejects_malformed_reflected_and_wrong_camera(){
        for (row,i,x) in [(0,1,-1.),(0,0,0.003),(1,2,0.3),(3,1,f32::NAN),(3,2,f32::INFINITY)] {
            let mut c=camera();c.matrix[row][i]=x;
            assert!(sample(c,[0.;2]).is_none());
        }
        for c in [Camera{near:0.3,..camera()}, Camera{far:2490.,..camera()},
                  Camera{aspect:1.32,..camera()},Camera{fov_degrees:60.0,..camera()},
                  Camera{near:f32::NAN,..camera()}] {
            assert!(sample(c,[0.;2]).is_none());
        }
        for j in [[0.51,0.],[0.,-0.51],[0.,f32::NAN]]{assert!(sample(camera(),j).is_none());}
        let fov=61_f32.to_radians();
        for (render,out) in [([0,1080],[1920,1080]),([1120,624],[0,0]),([1200,1088],[3840,2160])] {
            assert!(from_dispatch(camera(),[0.1,2500.],fov,false,render,out,[0.;2]).is_none());
        }
        assert!(from_dispatch(camera(),[0.1,2500.],fov,false,[2224,1248],[3840,2160],[0.50,-0.5]).is_some());
    }
}
