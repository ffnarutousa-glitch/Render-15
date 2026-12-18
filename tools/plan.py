import json, sys
man=json.load(open(sys.argv[1])); N=int(sys.argv[2]); c=int(sys.argv[3])
if 'chunks' in man and len(man['chunks'])==N:
    k=man['chunks'][c]; print(k['blend'],k['s'],k['e']); sys.exit(0)
frames=[]
for seg in man['segments']:
    for f in range(seg['s'],seg['e']+1): frames.append((seg['blend'],f))
n=len(frames); a=c*n//N; b=(c+1)*n//N
mine=frames[a:b]
out=[]
for bl,f in mine:
    if out and out[-1][0]==bl and out[-1][2]==f-1: out[-1][2]=f
    else: out.append([bl,f,f])
for bl,s,e in out: print(bl,s,e)
