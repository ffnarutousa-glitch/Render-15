import bpy, sys, time
a=sys.argv[sys.argv.index('--')+1:]
s,e,out,spp,pct=int(a[0]),int(a[1]),a[2],int(a[3]),int(a[4])
sc=bpy.context.scene; c=sc.cycles
c.samples=spp; c.adaptive_threshold=0.05; c.adaptive_min_samples=8
c.use_light_tree=False; sc.render.use_motion_blur=False
c.max_bounces=4; c.diffuse_bounces=2; c.glossy_bounces=1; c.transmission_bounces=2; c.transparent_max_bounces=8
c.use_denoising=True
try: c.denoiser='OPENIMAGEDENOISE'
except Exception as ex: print('denoiser?',ex)
try: c.denoising_input_passes='RGB_ALBEDO_NORMAL'; c.denoising_prefilter='ACCURATE'; c.denoising_quality='HIGH'
except Exception as ex: print('dn opts',ex)
sc.render.resolution_percentage=pct
sc.frame_start=s; sc.frame_end=e
sc.render.filepath=out+'/f_####'
t=time.time()
bpy.ops.render.render(animation=True)
print(f'SEGMENT {s}-{e} took {time.time()-t:.1f}s  ({(time.time()-t)/(e-s+1):.1f}s/frame)')
