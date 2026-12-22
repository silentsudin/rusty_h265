#!/usr/bin/env python3
"""rd.py x265 TAG [extra x265 params]  |  rd.py ours TAG BIN [args...]  |  rd.py cmp REF TAG..."""
import sys,os,subprocess,json,re,time
from concurrent.futures import ThreadPoolExecutor
W=os.environ.get('RD_DIR','.'); FF=os.environ.get('FFMPEG','ffmpeg')
CL={}
for f in sorted(os.listdir(W+'/clips')):
    n=f[:-4]
    if n.startswith('who'): CL[n]=(1024,576,25)
    elif n=='ped': CL[n]=(1920,1080,25)
    else: CL[n]=(1280,720,{'tree':50,'shields':50,'town':50,'vidyo':60,'sintel':24}[n])
if os.environ.get('CLIPS'): CL={k:v for k,v in CL.items() if k in os.environ['CLIPS'].split(',')}
def run(c):
    r=subprocess.run(c,capture_output=True,text=True)
    if r.returncode: raise SystemExit(' '.join(c)+'\n'+r.stdout[-1500:]+r.stderr[-1500:])
    return r
def score(n,hevc):
    w,h,f=CL[n]; js=hevc+'.json'
    run([FF,'-hide_banner','-v','error','-y','-r',str(f),'-i',hevc,'-f','rawvideo','-pix_fmt','yuv420p10le','-s',f'{w}x{h}','-r',str(f),'-i',f'{W}/clips/{n}.yuv',
      '-lavfi',f"[0:v]setpts=N,format=yuv420p10le[a];[1:v]setpts=N[b];[a][b]libvmaf=n_threads=8:log_fmt=json:log_path={js}:feature='name=psnr|name=float_ssim'",'-f','null','-'])
    d=json.load(open(js)); os.remove(js); p=d['pooled_metrics']; nf=len(d['frames'])
    exp=os.path.getsize(f'{W}/clips/{n}.yuv')//(w*h*3)
    assert nf==exp,(hevc,nf,exp)
    g=lambda k:p[k]['mean']
    return dict(y=g('psnr_y'),c=(g('psnr_cb')+g('psnr_cr'))/2,ssim=g('float_ssim'),vmaf=g('vmaf'))
def job(a):
    kind,tag,n,q,rest=a; w,h,f=CL[n]; o=f'{W}/out/{tag}_{n}_{q}.hevc'; t=time.time(); u0=os.times()
    if kind=='x265':
        p='keyint=250:min-keyint=250:info=0'+(':'+rest[0] if rest else '')
        run([FF,'-v','error','-y','-f','rawvideo','-pix_fmt','yuv420p10le','-s',f'{w}x{h}','-r',str(f),'-i',f'{W}/clips/{n}.yuv','-c:v','libx265','-preset','medium',*(['-tune','psnr'] if rest and rest[0]=='tune=psnr' else []),'-crf',str(q),'-x265-params',p.replace(':tune=psnr',''),'-f','hevc',o])
    else:
        if n=='ped': rest=['2' if i and rest[i-1]=='--refs' else v for i,v in enumerate(rest)]
        run([rest[0],f'{W}/clips/{n}.yuv',o,'--width',str(w),'--height',str(h),'--input-format','yuv420p10le','--qp',str(q),'--threads',os.environ.get('T','16')]+rest[1:])
    t=time.time()-t; r=score(n,o); r.update(clip=n,q=q,bytes=os.path.getsize(o),t=t); os.remove(o); return r
def pchip(x,y,n=400):
    k=len(x); h=[x[i+1]-x[i] for i in range(k-1)]; d=[(y[i+1]-y[i])/h[i] for i in range(k-1)]; m=[0]*k
    for i in range(1,k-1):
        if d[i-1]*d[i]>0: w1=2*h[i]+h[i-1]; w2=h[i]+2*h[i-1]; m[i]=(w1+w2)/(w1/d[i-1]+w2/d[i])
    def e(h0,h1,d0,d1):
        v=((2*h0+h1)*d0-h0*d1)/(h0+h1)
        if v*d0<=0: return 0
        if d0*d1<=0 and abs(v)>3*abs(d0): return 3*d0
        return v
    m[0]=e(h[0],h[1],d[0],d[1]); m[-1]=e(h[-1],h[-2],d[-1],d[-2])
    def f(v):
        i=0
        while i<k-2 and v>x[i+1]: i+=1
        t=(v-x[i])/h[i]; return (1+2*t)*(1-t)**2*y[i]+t*(1-t)**2*h[i]*m[i]+t*t*(3-2*t)*y[i+1]+t*t*(t-1)*h[i]*m[i+1]
    return f
import math
def bd(a,b,key):
    def cur(r):
        tr=(lambda v:-10*math.log10(max(1e-9,1-v))) if key=='ssim' else (lambda v:v)
        pts=sorted((tr(z[key]),math.log(z['bytes'])) for z in r); out=[pts[0]]
        for p in pts[1:]:
            if p[0]>out[-1][0]+1e-6: out.append(p)
        return [p[0] for p in out],[p[1] for p in out]
    (xa,ya),(xb,yb)=cur(a),cur(b); lo=max(xa[0],xb[0]); hi=min(xa[-1],xb[-1])
    if hi<=lo or len(xa)<3 or len(xb)<3: return float('nan')
    fa,fb=pchip(xa,ya),pchip(xb,yb); N=200; s=sum(fb(lo+(hi-lo)*(i+.5)/N)-fa(lo+(hi-lo)*(i+.5)/N) for i in range(N))/N
    return (math.exp(s)-1)*100
def load(t): return json.load(open(f'{W}/out/{t}.res'))
def cmp(ref,tags):
    R=load(ref)
    for t in tags:
        T=load(t); print(f'== {t} vs {ref}: BD-rate % (negative = smaller than {ref})'); tot={}
        for n in CL:
            a=[z for z in R if z['clip']==n]; b=[z for z in T if z['clip']==n]
            if not b: continue
            v={k:bd(a,b,k) for k in('y','c','ssim','vmaf')}
            for k in v: tot.setdefault(k,[]).append(v[k])
            print(f"{n:8s} "+' '.join(f'{k}={v[k]:+7.2f}' for k in v)+f"  t={sum(z['t'] for z in b):6.1f}s")
        print('MEAN     '+' '.join(f'{k}={sum(tot[k])/len(tot[k]):+7.2f}' for k in tot),flush=True)
if __name__=='__main__':
    m=sys.argv[1]
    if m=='cmp': cmp(sys.argv[2],sys.argv[3:]); sys.exit()
    tag=sys.argv[2]; rest=sys.argv[3:]; qs=[int(v) for v in os.environ.get('QS','19 24 29 34' if m=='x265' else '22 27 32 37').split()]
    jobs=[(m,tag,n,q,rest) for n in CL for q in qs]
    with ThreadPoolExecutor(int(os.environ.get('J','5'))) as ex: res=list(ex.map(job,jobs))
    json.dump(res,open(f'{W}/out/{tag}.res','w'))
    if m!='x265' and os.path.exists(W+'/out/x265.res'): cmp('x265',[tag])
