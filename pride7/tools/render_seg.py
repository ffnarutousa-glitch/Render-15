import bpy, sys, time
a = sys.argv[sys.argv.index('--') + 1:]
s, e, out, spp, pct = int(a[0]), int(a[1]), a[2], int(a[3]), int(a[4])
sc = bpy.context.scene; c = sc.cycles
c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = 0.01; c.adaptive_min_samples = 32
c.use_light_tree = False
c.use_denoising = True
try: c.denoiser = 'OPENIMAGEDENOISE'
except Exception as ex: print('denoiser?', ex)
try: c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'ACCURATE'; c.denoising_quality = 'HIGH'
except Exception as ex: print('dn opts', ex)
try: c.denoising_use_gpu = False
except Exception: pass
print('SEGMENT cfg', sc.render.resolution_x, sc.render.resolution_y, pct, spp, sc.render.fps, sc.render.motion_blur_shutter, c.glossy_bounces)
sc.render.resolution_percentage = pct
sc.render.image_settings.file_format = 'OPEN_EXR'; sc.render.image_settings.color_depth = '32'; sc.render.image_settings.exr_codec = 'ZIP'
sc.frame_start = s; sc.frame_end = e
sc.render.filepath = out + '/f_####'
t = time.time()
bpy.ops.render.render(animation=True)
print(f'SEGMENT {s}-{e} took {time.time()-t:.1f}s  ({(time.time()-t)/(e-s+1):.1f}s/frame)')
