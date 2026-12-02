// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
layout(push_constant) uniform View {vec4 fov;vec4 orientation;vec4 origin;vec4 model_q;vec4 model_p;vec4 controls;vec4 hit_normal;}view;
layout(location=0) out vec2 texture_uv;
layout(location=1) out vec3 world_normal;
vec3 rotate_q(vec4 q,vec3 p){return p+2.*cross(q.xyz,cross(q.xyz,p)+q.w*p);}
#ifdef DIRECT_OPTICS
layout(set=0,binding=1) uniform sampler2D inverse_optics;
#endif
layout(location=2) out vec2 optical_edge;
void main(){
 vec3 local=position;
 if(view.model_p.w>.5&&view.model_p.w<1.5){
  local.z*=view.controls.y;
  local.xy*=mix(1.5,.25,clamp(-position.z,0.,1.));
 }
 vec3 world=rotate_q(view.model_q,local)+view.model_p.xyz;
 if(view.model_p.w>1.5){
  vec3 n=normalize(view.hit_normal.xyz);
  vec3 right=normalize(cross(abs(n.y)<.95?vec3(0,1,0):vec3(1,0,0),n));
  vec3 up=cross(n,right);
  world=view.model_p.xyz+rotate_q(view.model_q,vec3(0,0,-view.controls.y));
  world+=n*.0015+(right*position.x+up*position.y)*view.controls.z;
 }
 vec3 eye=rotate_q(vec4(-view.orientation.xyz,view.orientation.w),world-view.origin.xyz);
 float depth=-eye.z;
 optical_edge=vec2(.5);
 float divisor=abs(depth)>.00001?depth:.00001;
 float x=(2.*eye.x/divisor-view.fov.y-view.fov.x)/(view.fov.y-view.fov.x);
 float y=(-2.*eye.y/divisor+view.fov.z+view.fov.w)/(view.fov.z-view.fov.w);
#ifdef DIRECT_OPTICS
 // Each slice maps one optical colour ray back to its calibrated panel position.
 vec2 uv_eye=(vec2(x,y)+1.)*.5;
 optical_edge=uv_eye;
 float dim=float(textureSize(inverse_optics,0).x);
 vec2 safe_uv=clamp(uv_eye,vec2(.5/dim),vec2(1.-.5/dim));
 vec2 native=textureLod(inverse_optics,vec2(safe_uv.x,(safe_uv.y+view.origin.w)/6.),0.).rg;
 // Extrapolate across the calibrated boundary for triangles crossing the FOV.
 vec2 delta=uv_eye-safe_uv;
 if(any(notEqual(delta,vec2(0.)))) {
  vec2 dx=textureLod(inverse_optics,vec2((safe_uv.x<.5?safe_uv.x+1./dim:safe_uv.x-1./dim),(safe_uv.y+view.origin.w)/6.),0.).rg-native;
  vec2 dy=textureLod(inverse_optics,vec2(safe_uv.x,((safe_uv.y<.5?safe_uv.y+1./dim:safe_uv.y-1./dim)+view.origin.w)/6.),0.).rg-native;
  native+=dim*(delta.x*(safe_uv.x<.5?dx:-dx)+delta.y*(safe_uv.y<.5?dy:-dy));
 }
 x=2.*native.x-1.; y=2.*native.y-1.;
#endif
 gl_Position=vec4(x*depth,y*depth,(100./99.95)*depth-(5./99.95),depth);
 texture_uv=view.model_p.w>1.5?position.xy:uv;world_normal=rotate_q(view.model_q,normal);
}
