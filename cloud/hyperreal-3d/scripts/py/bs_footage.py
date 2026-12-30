"""The filmed picture that turns into the 3D mountain, for Bloodshot (shot.from_footage), called by bs_prepare.py.
The film is a surface with its own depth, seen from the filming camera. It has its own light, so it is worked out here and laid over the
rendered 3D: the first picture keeps the exact colours of the clip. One rough edge runs out from the summit, flakes of the film blow away."""
import os,json,math
import numpy as np,cv2
def ss(x,a,b):t=np.clip((np.asarray(x,float)-a)/(b-a),0,1);return t*t*(3-2*t)
def read(p):
    if not os.path.exists(p):raise SystemExit('Missing '+p+' : run  node h3d.mjs footage  first.')
    return cv2.imdecode(np.fromfile(p,'u1'),cv2.IMREAD_COLOR)

def exposure(job):  # the 3D starts as bright as the filmed snow and rock, and is normal again on the way up
    im=read(os.path.join(job['project'],'footage','frame.png'));e=float(np.clip((np.percentile(im[::6,::6].max(-1)/255,90)/.93)**2.2,.38,1.05));h=hold(job)
    return [e+(1-e)*float(ss(f/job['fps'],h+1,h+4)) for f in job['frames']]
def hold(job):return float((job['shot'].get('params') or {}).get('hold',2.2))

def snow(job):  # how much of the filmed land is white -> how steep a face may be and still hold snow
    F=os.path.join(job['project'],'footage');im=read(os.path.join(F,'frame.png'));sky=np.load(os.path.join(F,'land.npz'))['sky'];g=cv2.resize(im,sky.shape[::-1],interpolation=cv2.INTER_AREA)[sky==0].astype(float)
    if len(g)<100:return 0.
    lum=g.mean(1);return float(np.clip(((lum>.52*np.percentile(lum,96)).mean()-.25)*1.1,-.1,.6))

class Film:
    def __init__(s,job):
        s.W,s.H,s.fps,s.hold=job['w'],job['h'],job['fps'],hold(job);W,H=s.W,s.H;F=os.path.join(job['project'],'footage');cl=json.load(open(os.path.join(F,'clip.json'),encoding='utf-8'));L=np.load(os.path.join(F,'land.npz'))
        D=np.load(os.path.join(job['project'],'world',job['shot']['id']+'.npz'));s.cam=np.asarray(D['cam'],float).reshape(-1,10)
        s.film=cv2.resize(read(os.path.join(F,'frame.png')),(W,H),interpolation=cv2.INTER_AREA).astype('f4');s.p0,s.f0,s.r0,s.u0,s.ln=s.pose(0)
        ny=300;nx=int(ny*W/H);sky=(L['sky']>0).astype('f4');s.keep=cv2.GaussianBlur(cv2.resize(1-sky,(W,H),interpolation=cv2.INTER_LINEAR),(0,0),max(.6,W/1600))
        pick=lambda a:cv2.resize(a.astype('f4'),(nx,ny),interpolation=cv2.INTER_NEAREST);d=pick(L['depth']);sk=pick(sky)>.5;lo=float(np.percentile(d[~sk],3)) if (~sk).any() else 0.
        zn,zf=float(D['near'])*.16,float(D['near'])*.95;z=1/(np.clip((d-lo)/max(1-lo,1e-3),0,1)**1.25*(1/zn-1/zf)+1/zf);z=np.where(sk,zf*1.02,z)
        for _ in range(3):p=np.pad(z,1,'edge');z=np.where(sk,(p[:-2,1:-1]+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:])/4,z)  # the land runs on a little behind the skyline
        s.zf=zf;s.u,s.v=np.meshgrid(np.linspace(0,1,nx),np.linspace(0,1,ny));s.P=s.put(s.u,s.v,z);i=np.arange(nx*ny).reshape(ny,nx);a,b,c,e=(q.ravel() for q in(i[:-1,:-1],i[:-1,1:],i[1:,:-1],i[1:,1:]));s.T=np.concatenate([np.stack([a,c,e],1),np.stack([a,e,b],1)])
        # when each point of the film goes: distance from the summit, torn in small cells and large bays
        rng=np.random.default_rng(4);X,Y=np.meshgrid((np.arange(W)+.5)/H,(np.arange(H)+.5)/H);c=1/70;gx,gy=X/c,Y/c;ix,iy=np.floor(gx).astype(int),np.floor(gy).astype(int);best=np.full((H,W),9.);cell=np.zeros((H,W));R=rng.random((3,90,256))
        for j in(-1,0,1):
            for i in(-1,0,1):a,b=(iy+j)%90,(ix+i)%256;q=(ix+i+R[0][a,b]-gx)**2+(iy+j+R[1][a,b]-gy)**2;k=q<best;best[k]=q[k];cell[k]=R[2][a,b][k]
        n=0
        for o in range(7):m=int(5*2**o)+3;n=n+.6**o*cv2.resize(rng.standard_normal((m,int(m*W/H)+1)).astype('f4'),(W,H),interpolation=cv2.INTER_CUBIC)
        sx,sy=cl['summit'][0]*W/H,cl['summit'][1];s.go=(np.hypot(X-sx,Y-sy)+(cell-.5)*.12+n/n.std()*.045).astype('f4')
        h=s.hold;s.kt,s.kv=[0,h-.75,h-.35,h+.15,h+.7,h+1.2,h+2.6],[-.6,-.35,.12,.52,1.1,2.4,5.];N=9000;s.fu,s.fv=rng.random(N),rng.random(N);a=(s.fv*(ny-1)).astype(int);b=(s.fu*(nx-1)).astype(int);off=sk[a,b];s.fz=np.where(off,zf*.9,z[a,b]*.985)
        s.F=s.put(s.fu,s.fv,s.fz);x,y=(s.fu*W).astype(int).clip(0,W-1),(s.fv*H).astype(int).clip(0,H-1);s.fc=s.film[y,x]*1.05;s.fb=np.interp(s.go[y,x]+rng.normal(0,.03,N),s.kv,s.kt);s.fk=~off|(rng.random(N)<.35);s.fs=s.fz*36/s.ln/W*rng.uniform(1.4,4.2,N)*(H/900);s.ph=rng.uniform(0,6.28,(N,3))
    def pose(s,i):
        k=int(np.clip(math.floor(i),0,len(s.cam)-2));c=s.cam[k]+(s.cam[k+1]-s.cam[k])*(max(i,0)-k);f=c[3:6]/np.linalg.norm(c[3:6]);r=np.cross(f,c[6:9]);r/=np.linalg.norm(r);return c[:3],f,r,np.cross(r,f),c[9]
    def put(s,u,v,z):a=(u-.5)*36/s.ln;b=(.5-v)*36/s.ln*s.H/s.W;return s.p0+(s.f0+s.r0*a[...,None]+s.u0*b[...,None])*np.asarray(z)[...,None]
    def shot(s,P,c):p,f,r,u,ln=c;q=P-p;z=q@f;k=ln/36*s.W/np.maximum(z,1.);return s.W/2-.5+(q@r)*k,s.H/2-.5-(q@u)*k,z
    def look(s,c):  # for every pixel: which point of the film it sees on the land surface (u, v), -1 = none
        W,H=s.W,s.H;x,y,z=(a.ravel() for a in s.shot(s.P,c));U=np.stack([s.u.ravel(),s.v.ravel()],1);T=s.T;X,Y,Z=x[T],y[T],z[T];ok=(Z.min(1)>5)&(X.max(1)>=0)&(Y.max(1)>=0)&(X.min(1)<=W-1)&(Y.min(1)<=H-1)
        x0,y0=np.ceil(X.min(1)).clip(0,W),np.ceil(Y.min(1)).clip(0,H);w,h=np.floor(X.max(1)).clip(-1,W-1)-x0+1,np.floor(Y.max(1)).clip(-1,H-1)-y0+1;d=(X[:,1]-X[:,0])*(Y[:,2]-Y[:,0])-(X[:,2]-X[:,0])*(Y[:,1]-Y[:,0]);k=np.where(ok&(w>0)&(h>0)&(np.abs(d)>1e-9))[0]
        best=np.zeros(H*W);out=np.full((H*W,2),-1.);step=16
        X,Y,Z,x0,y0,w,h,d,T=X[k],Y[k],Z[k],x0[k].astype(int),y0[k].astype(int),w[k].astype(int),h[k].astype(int),d[k],T[k];big=(w>step)|(h>step)
        def lay(q,px,py):
            a=((px-X[q,0])*(Y[q,2]-Y[q,0])-(X[q,2]-X[q,0])*(py-Y[q,0]))/d[q];b=((X[q,1]-X[q,0])*(py-Y[q,0])-(px-X[q,0])*(Y[q,1]-Y[q,0]))/d[q];m=(a>=-1e-6)&(b>=-1e-6)&(a+b<=1+1e-6);q,a,b,px,py=q[m],a[m],b[m],px[m],py[m]
            wa,wb,wc=(1-a-b)/Z[q,0],a/Z[q,1],b/Z[q,2];n=wa+wb+wc;i=py*W+px;np.maximum.at(best,i,n);m=best[i]<=n;uv=(U[T[q,0]]*wa[:,None]+U[T[q,1]]*wb[:,None]+U[T[q,2]]*wc[:,None])/n[:,None];out[i[m]]=uv[m]
        S=np.where(~big)[0]
        for j in range(int(h[S].max()) if len(S) else 0):
            A=S[h[S]>j]
            for i in range(int(w[A].max()) if len(A) else 0):q=A[w[A]>i];lay(q,x0[q]+i,y0[q]+j)
        for q in np.where(big)[0]:px,py=np.meshgrid(np.arange(x0[q],x0[q]+w[q]),np.arange(y0[q],y0[q]+h[q]));px,py=px.ravel(),py.ravel();lay(np.full(len(px),q),px,py)
        return out.reshape(H,W,2)
    def layer(s,uv,edge,keep):  # colour and cover of the film at these points
        W,H=s.W,s.H;mx,my=(uv[...,0]*W-.5).astype('f4'),(uv[...,1]*H-.5).astype('f4');g=lambda a:cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        a=np.clip((g(s.go)-edge)*H/2+.5,0,1)*((uv[...,0]>=0)&(uv[...,0]<=1)&(uv[...,1]>=0)&(uv[...,1]<=1));return g(s.film),(a*g(s.keep) if keep else a)[...,None]
    def one(s,im,t):
        W,H=s.W,s.H;c=s.pose(t*s.fps);p,f,r,u,ln=c;edge=float(np.interp(t,s.kt,s.kv))
        if t<s.hold+1.6:
            x,y=np.meshgrid((np.arange(W)+.5)/W-.5,.5-(np.arange(H)+.5)/H);d=f+r*(x*36/ln)[...,None]+u*(y*36/ln*H/W)[...,None];zs=s.zf*1.35;k=(zs-(p-s.p0)@s.f0)/np.maximum(d@s.f0,1e-3);q=p-s.p0+d*k[...,None];uv=np.stack([.5+q@s.r0/zs*s.ln/36,.5-q@s.u0/zs*s.ln/36*W/H],-1)
            for uv,keep in((uv,0),(s.look(c),1)):col,a=s.layer(uv,edge,keep);im=im+(col-im)*a
        if s.hold-.8<t<s.hold+2.4:
            u_=np.clip(t-s.fb,0,None);life=np.clip(u_/.05,0,1)*(1-ss(u_,.5,1.5))*s.fk;d=s.fz*.055;C=s.F+(s.r0*.9+s.u0*.35)*(d*(u_*.9+u_*u_*1.3))[:,None]+s.u0*(d*.35*np.sin(s.ph[:,0]+u_*4))[:,None];a,b=np.cos(s.ph[:,1]+u_*5)[:,None],np.sin(s.ph[:,2]+u_*4)[:,None];z=(s.fs*life)[:,None]
            e1,e2=s.r0*a+s.f0*np.sqrt(1-a*a),s.u0*b+s.f0*np.sqrt(1-b*b);Q=np.stack([C-e1*z,C-e2*z*.7,C+e1*z*.8,C+e2*z*.6],1);x,y,zz=s.shot(Q,c);im=np.ascontiguousarray(im);go=(life>.02)&(zz.min(1)>5)&(np.abs(x-W/2).max(1)<W)&(np.abs(y-H/2).max(1)<H);pt=np.round(np.stack([x,y],-1)*16).astype('i4');by=np.clip(im,0,255).astype('u1')
            for i in np.where(go)[0]:cv2.fillConvexPoly(by,pt[i],tuple(map(float,np.minimum(s.fc[i],255))),cv2.LINE_AA,4)
            im=np.where(by!=np.clip(im,0,255).astype('u1'),by,im).astype('f4')
        return im
    def over(s,im,f):
        t=f/s.fps
        if t>=s.hold+2.5:return im
        im=im.astype('f4');k=(0,) if f==0 else (-.17,0,.17);return np.clip(sum(s.one(im,max(0,t+a/s.fps)) for a in k)/len(k)+.5,0,255).astype('u1')
