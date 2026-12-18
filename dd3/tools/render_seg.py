import bpy, sys, time
a=sys.argv[sys.argv.index('--')+1:]
s,e,out,spp,pct=int(a[0]),int(a[1]),a[2],int(a[3]),int(a[4])
sc=bpy.context.scene; c=sc.cycles
c.samples=spp; c.adaptive_threshold=0.02; c.adaptive_min_samples=24
c.use_light_tree=False; sc.render.use_motion_blur=True; sc.render.motion_blur_shutter=0.5
c.use_denoising=True
try: c.denoiser='OPENIMAGEDENOISE'
except Exception as ex: print('denoiser?',ex)
try: c.denoising_input_passes='RGB_ALBEDO_NORMAL'; c.denoising_prefilter='ACCURATE'; c.denoising_quality='HIGH'
except Exception as ex: print('dn opts',ex)
try: c.denoising_use_gpu=False
except Exception: pass
sc.render.resolution_percentage=pct
sc.frame_start=s; sc.frame_end=e
sc.render.filepath=out+'/f_####'
t=time.time()
bpy.ops.render.render(animation=True)
print(f'SEGMENT {s}-{e} took {time.time()-t:.1f}s  ({(time.time()-t)/(e-s+1):.1f}s/frame)')
