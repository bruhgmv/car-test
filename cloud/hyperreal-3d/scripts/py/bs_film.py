"""The film hand -> snow -> mountains -> eye -> stars for Bloodshot, called by bs_prepare.py. Everything is worked out here with numpy
from kit/arm/arm.glb, kit/tex and one rock texture; no Blender. generate(t) gives everything one frame needs, t = film time in seconds.
Concept of the hand and eye after ryles.aep (TikTok): credit him when you publish this film as it is."""
import cv2,json,math,os,struct,sys
import numpy as np
from functools import lru_cache
JOB=json.load(open(sys.argv[2],encoding='utf-8'));SHOT=JOB['shot'];PRM=SHOT.get('params') or {};SKILL=JOB['skill'];KIT=os.path.join(SKILL,'kit');T0=float(SHOT.get('_t0',0));DUR=JOB['dur']
sys.path.insert(0,os.path.join(SKILL,'scenes'))
def picture(p):  # RGB; also works with accents in the path on Windows
    i=cv2.imdecode(np.fromfile(p,'u1'),cv2.IMREAD_COLOR)
    if i is None:sys.exit('Cannot read '+p)
    return i[:,:,::-1]
cv2.setNumThreads(3)
cache=lru_cache(None)
np.seterr(all='ignore')
vec=lambda *x:np.stack(np.broadcast_arrays(*x),-1)
def unit(x):
 d=np.sqrt(np.sum(x*x,-1,keepdims=True));return x/np.maximum(d,1.e-12)
def tri(r,c):
 i=np.arange(r*c,dtype='u4').reshape(r,c)[:-1,:-1]
 return vec(i,i+1,i+1+c,i,i+1+c,i+c).ravel()
def norms(p):return unit(np.cross(np.gradient(p,axis=1),np.gradient(p,axis=0)))
def uvgrid(p):
 h,w=p.shape[:2];return vec(*np.meshgrid(np.linspace(0,1,w),np.linspace(0,1,h)))
def mesh(p,idx=None,n=None,uv=None,close=None):
 if idx is None:idx=tri(*p.shape[:2])
 if uv is None:uv=uvgrid(p) if p.ndim==3 else np.zeros((len(p),2))
 if n is None:n=norms(p)
 v=np.concatenate([p,n,uv],-1).reshape(-1,8)
 if close is not None:v=np.vstack([v,np.concatenate([*close,uv],-1).reshape(-1,8)])
 assert np.isfinite(v).all() and idx.max()<v.shape[0]//(1+(close is not None))
 return u(close is not None,len(v)//(1+(close is not None)),idx.size)+fl(v)+u(idx)
def balls(p,r):return u(2,len(p),0)+fl(vec(*p.T,r))
def u(*x):return np.asarray(x,dtype='<u4').tobytes()
def fl(*x):return np.asarray(x,dtype='<f4').tobytes()
def mat(base=1,glow=0,rough=.6,ior=0,sss=0,coat=0,strength=1,color=0,normal=0,light=0,alpha=0,finish=0):
 return fl(*np.broadcast_to(base,3),*np.broadcast_to(glow,3),rough,ior,sss,coat,strength)+u(color,normal,light,alpha,finish)
bank={}
def shared(o):
 if o[:4]==u(2):return o
 k=hash(o)
 if k in bank:return u(3,bank[k],0)+o[-64:]
 bank[k]=len(bank)+1;return o
def frame(f,t,cam,env,key,gain,objs):  # f = picture number, t = film time; two cameras for the motion blur
 a=.02025/(.036*JOB['h']/JOB['w'])   # the film reads a 16:9 sensor: other shapes change the lens instead
 def c(t):p=list(map(float,cam(t)));p[7]*=a;p[9]*=a;return p
 return u(f)+fl(t,*c(t-.25/24),*c(t+.25/24),*env,key,gain)+u(len(objs))+b''.join(map(shared,objs))
maps=[]
def tex(a):
 if a.dtype!=np.uint8:a=np.clip(a*255+.5,0,255).astype('u1')
 if a.ndim==2:a=cv2.cvtColor(a,cv2.COLOR_GRAY2RGB)
 maps.append(u(a.shape[1],a.shape[0])+cv2.cvtColor(a,cv2.COLOR_RGB2RGBA).tobytes())
 return len(maps)
def rgb(a):return tex(np.maximum(a,0)**(1/2.2))
def bump(h,s):
 y,x=np.gradient(h);return tex(unit(vec(-x*s,y*s,1))*.5+.5)
def noise(x,y,seed=10,n=5):
 rng=np.random.default_rng(seed);a=0
 for i in range(n):
  a+=cv2.remap(rng.standard_normal((256,256)).astype('f4'),(x*2**i).astype('f4'),(y*2**i).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)*(.55**i)
 return a
def ramp(q,k,c):return np.stack([np.interp(q,k,a) for a in np.array(c).T],-1).astype('f4')
def mix(a,b,x):return np.asarray(a)+(np.asarray(b)-a)*np.asarray(x)[...,None]
def sat(x):return np.clip(x,0,1)
def ss(x,a,b):t=np.clip((np.asarray(x,float)-a)/(b-a),0,1);return t*t*(3-2*t)
def curve(keys):  # smooth monotone interpolation through (t, value...) keys
    K=np.array(keys,float);x=K[:,0];Y=K[:,1:];h=np.diff(x);d=np.diff(Y,axis=0)/h[:,None];m=np.zeros_like(Y);m[0]=d[0]*0;m[-1]=0
    for i in range(1,len(x)-1):
        w1=2*h[i]+h[i-1];w2=h[i]+2*h[i-1];s=d[i-1]*d[i]>0;m[i]=np.where(s,(w1+w2)/(w1/np.where(s,d[i-1],1)+w2/np.where(s,d[i],1)),0)
    def f(t):
        t=min(max(t,x[0]),x[-1]);i=min(int(np.searchsorted(x,t,side='right'))-1,len(x)-2);u=(t-x[i])/h[i];r=(1+2*u)*(1-u)**2*Y[i]+u*(1-u)**2*h[i]*m[i]+u*u*(3-2*u)*Y[i+1]+u*u*(u-1)*h[i]*m[i+1];return r if len(r)>1 else float(r[0])
    return f

V=lambda p:np.asarray(p,float)
class P3:pass

def kept(name,make):  # slow parts are worked out once per computer: <home>/assets/bloodshot (about 100 MB)
    p=os.path.join(JOB['home'],'assets','bloodshot',name+'_v1.npz')
    try:
        with np.load(p) as z:return {k:z[k] for k in z.files}
    except (OSError,ValueError,KeyError,EOFError):pass
    d=make();os.makedirs(os.path.dirname(p),exist_ok=True);q=p+'.%d.npz'%os.getpid();
    try:np.savez_compressed(q,**d);os.replace(q,p)
    except OSError:  # disk full: go on without keeping it
        if os.path.exists(q):os.remove(q)
    return d

# ================= hand =================
def load_arm():
    """The scan at render density: welded, long edges split until none is longer than 12 mm, new points rounded off."""
    b=open(os.path.join(KIT,'arm','arm.glb'),'rb').read();n=struct.unpack('<I',b[12:16])[0];j=json.loads(b[20:20+n]);B=b[28+n:]
    def acc(i):a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];w={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']];return np.frombuffer(B,{5126:'<f4',5125:'<u4',5123:'<u2'}[a['componentType']],a['count']*w,v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,w)
    p=j['meshes'][0]['primitives'][0];v=j['bufferViews'][j['images'][0]['bufferView']];img=cv2.imdecode(np.frombuffer(B,'u1',v['byteLength'],v.get('byteOffset',0)),cv2.IMREAD_COLOR)[:,:,::-1]
    X=acc(p['attributes']['POSITION']).astype(float);X=np.stack([X[:,2],X[:,0],-X[:,1]],1);UV=acc(p['attributes']['TEXCOORD_0']).astype(float);F=acc(p['indices']).reshape(-1,3).astype(int)[:,::-1]
    _,first,inv=np.unique(np.round(X/2e-5).astype(int),axis=0,return_index=True,return_inverse=True);inv=inv.ravel();C=UV[F];F=inv[F];X=X[first];k=(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2]);F=F[k];C=C[k]
    def edges(F):e=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1);q,i=np.unique(e[:,0]*(len(X)+1)+e[:,1],return_inverse=True);return np.stack([q//(len(X)+1),q%(len(X)+1)],1),i.reshape(3,-1).T
    for L in(.05,.028,.018,.012):
        E,I=edges(F);s=np.linalg.norm(X[E[:,0]]-X[E[:,1]],axis=1)>L;num=np.full(len(E),-1);num[s]=len(X)+np.arange(s.sum());X=np.concatenate([X,(X[E[s,0]]+X[E[s,1]])/2]);M=num[I];c=(M>=0).sum(1);nf=[F[c==0]];nc=[C[c==0]]
        for r in range(3):  # turn every triangle so that its split edges come first
            q=np.roll(np.arange(3),-r);f,m,uv=F[:,q],M[:,q],C[:,q];h=(uv+np.roll(uv,-1,1))/2
            def put(k,T):
                A=np.concatenate([f,m],1)[k];U=np.concatenate([uv,h],1)[k]
                for t in T:nf.append(A[:,t]);nc.append(U[:,t])
            put((c==1)&(m[:,0]>=0),([0,3,2],[3,1,2]));put((c==2)&(m[:,2]<0),([3,1,4],[0,3,4],[0,4,2]))
            if r==0:put(c==3,([0,3,5],[3,1,4],[5,4,2],[3,4,5]))
        F=np.concatenate(nf);C=np.concatenate(nc)
    E,_=edges(F);n=np.bincount(E.ravel(),minlength=len(X));go=(X[:,0]<.40)[:,None]
    for _ in range(4):A=np.stack([np.bincount(E[:,0],X[E[:,1],i],len(X))+np.bincount(E[:,1],X[E[:,0],i],len(X)) for i in range(3)],1)/np.maximum(n,1)[:,None];X=np.where(go,X+(A-X)*.35,X)
    return X,F,C,img
@cache
def arm():
    a=P3();z=kept('arm',lambda:dict(zip('QTCI',load_arm())));a.Q,a.tri,C,a.img=(z[k] for k in 'QTCI');key=np.concatenate([a.tri.reshape(-1,1),np.round(C.reshape(-1,2)*65536)],1);_,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True)
    a.src=a.tri.ravel()[first];a.uv=C.reshape(-1,2)[first];a.idx=inv.ravel().astype('u4')
    from hand_rig import Rig
    a.rig=Rig(a.Q);a.Q1=a.rig.sculpt();a.Q1[:,0]=np.where(a.Q1[:,0]<-.6,-.6+(a.Q1[:,0]+.6)*1.8,a.Q1[:,0]);J=a.rig.J;a.KN=(J['i'][0]+J['m'][0])/2+np.array([-.085,-.05,.0]);return a
def handR(*k):
    from hand_rig import handR as h
    return h(*k)
fit=json.load(open(os.path.join(KIT,'arm','moves.json'),encoding='utf-8'))
HK={int(k):np.array(v) for k,v in fit['hand'].items()};h20=HK[25]+(HK[25]-HK[28])*1.5;h20[6]=.70;h20[7]=1.08
hoff=h20.copy();hoff[3]-=.30;hk=curve([(0,*hoff),(14/24,*hoff),(21/24,*h20)]+[(k/24,*HK[k]) for k in sorted(HK)]+[(9,*HK[58])])
@cache
def posed(t):
    h=np.array(hk(t));c={}
    for q,k,lag in((-1,'i',.0),(-.35,'m',.035),(.35,'r',.075),(1,'p',.12)):
        g=np.array(hk(t-lag*float(1-ss(t,2.2,2.42))));w_=math.exp(-((t-1.72-lag)/.16)**2)*.07;c[k]=(g[6]+g[9]*q-w_,g[7]-w_*.5,g[7]*.62)
    st_=math.exp(-((t-1.80)/.17)**2)*.030-math.exp(-((t-2.12)/.16)**2)*.010;h[13]+=st_*2.2;h[5]-=st_*.55;h[1]+=st_*.8
    return arm().rig.pose(arm().Q1,curl=c,spread=h[8],thumb=(h[10],h[11],h[12]),wrist=(h[13],h[14]),R=handR(h[0],h[1],h[2]),T=h[3:6])[0]
@cache
def final():return posed(9.)
def point_normals(p,tri):
    x,y,z=p[tri].transpose(1,0,2);n=np.cross(y-x,z-x);return unit(vec(*(np.bincount(tri.ravel(),np.repeat(a,3),minlength=len(p)) for a in n.T)))
rr_=curve([(0,-1),(2.30,-.08),(2.42,.0),(2.6,.05),(2.92,.14),(3.25,.25),(3.58,.48),(3.92,.95),(4.25,1.9),(9,6)]);rw=curve([(0,.03),(2.4,.06),(2.92,.17),(3.25,.27),(3.58,.46),(4.0,.8),(9,.8)])
@cache
def chip_set():
    a=arm();Q,tri,KN,FIN=a.Q,a.tri,a.KN,final();VN=point_normals(FIN,tri);rng=np.random.default_rng(11)
    nc=5200;cf=tri[rng.integers(0,len(tri),nc)];cw=rng.dirichlet((1,1,1),nc);cp=(FIN[cf]*cw[...,None]).sum(1);cr=(Q[cf]*cw[...,None]).sum(1);cn=(VN[cf]*cw[...,None]).sum(1);cd=np.linalg.norm((cr-np.array(KN))*[1,1,1.25],axis=1)+rng.uniform(-.09,.05,nc)
    tt_=np.linspace(2.3,4.4,300);rt_=np.array([rr_(x) for x in tt_]);birth=np.interp(cd,rt_,tt_);cs=rng.uniform(.0022,.0058,nc);ca=rng.uniform(0,6.28,(nc,3));cv=cn*rng.uniform(.03,.16,(nc,1))+np.array([.10,-.05,.05])*rng.uniform(.3,1.4,(nc,1))
    return cp,cn,cv,birth,cs,ca
def chips(t):
    cp,cn,cv,birth,cs,ca=chip_set()
    u=np.clip(t-birth,0,None);life=np.clip(u/.06,0,1)*(1-ss(u,.45,1.2));c=cp+cn*.003+cv*u[:,None]+np.array([.05,-.02,-.10])*(u**2)[:,None]+.012*np.sin(ca+u[:,None]*5);sp=ca+u[:,None]*np.array([7.,5.,6.]);a=np.stack([np.cos(sp[:,0]),np.sin(sp[:,0])*np.cos(sp[:,1]),np.sin(sp[:,1])],1);a/=np.linalg.norm(a,axis=1)[:,None];b_=np.cross(a,cn+.01);b_/=np.linalg.norm(b_,axis=1)[:,None]+1e-6;s_=(cs*life)[:,None];return np.stack([c-a*s_,c-b_*s_*.7,c+a*s_*.9,c+b_*s_*.6],1).reshape(-1,3)
CK={int(k):v for k,v in fit['cam'].items()};c0=CK[58];ck=curve([(0,c0[0]-.02,c0[1]-.05,c0[2]+.02,c0[3],c0[4]),(1.5,*c0)]+[(k/24,*CK[k]) for k in sorted(CK)]+[(5.1,.03,-1.505,.465,-.258,.0),(5.8,.03,-1.485,.495,-.236,.0),(6.5,.03,-1.475,.505,-.208,.0),(7.0,.03,-1.47,.505,-.165,.0),(7.5,.03,-1.465,.505,-.03,.0),(8.0,.03,-1.46,.51,.28,.0),(8.45,.03,-1.45,.52,.62,.0),(9.0,.03,-1.42,.55,1.0,.0)])
def camf(t):x,y,z,pi,ya=ck(t);return V((x,y,z)),V((math.sin(ya)*math.cos(pi),math.cos(ya)*math.cos(pi),math.sin(pi))),V((0,0,1)),34
def yu(p):return np.stack([p[...,0],p[...,2],-p[...,1]],-1)
def height_from_above(P,tri,GX,GY):  # highest surface under every grid point, NaN beside the arm
    B=np.full((len(GY),len(GX)),-9.);dx,dy=GX[1]-GX[0],GY[1]-GY[0];T=P[tri];u_,v_=(T[...,0]-GX[0])/dx,(T[...,1]-GY[0])/dy;d=(u_[:,1]-u_[:,0])*(v_[:,2]-v_[:,0])-(u_[:,2]-u_[:,0])*(v_[:,1]-v_[:,0]);k=np.abs(d)>1e-12;T,u_,v_,d=T[k],u_[k],v_[k],d[k]
    i0,j0=np.ceil(u_.min(1)).astype(int),np.ceil(v_.min(1)).astype(int);nx,ny=np.floor(u_.max(1)).astype(int)-i0+1,np.floor(v_.max(1)).astype(int)-j0+1
    for j in range(max(0,ny.max())):
        for i in range(max(0,nx.max())):
            k=np.where((nx>i)&(ny>j))[0]
            if not len(k):continue
            x,y=i0[k]+i,j0[k]+j;a=((x-u_[k,0])*(v_[k,2]-v_[k,0])-(u_[k,2]-u_[k,0])*(y-v_[k,0]))/d[k];b=((u_[k,1]-u_[k,0])*(y-v_[k,0])-(x-u_[k,0])*(v_[k,1]-v_[k,0]))/d[k];ok=(a>=-1e-6)&(b>=-1e-6)&(a+b<=1+1e-6)&(x>=0)&(y>=0)&(x<len(GX))&(y<len(GY));z=T[k,0,2]+a*(T[k,1,2]-T[k,0,2])+b*(T[k,2,2]-T[k,0,2]);np.maximum.at(B,(y[ok],x[ok]),z[ok])
    return np.where(B<-8,np.nan,B)
def hit_mesh(P,tri,o,d):  # nearest crossing of one line of sight
    a,b,c=P[tri].transpose(1,0,2);e1,e2=b-a,c-a;h=np.cross(d,e2);q=(e1*h).sum(1);s=o-a;U_=(s*h).sum(1)/q;k=np.cross(s,e1);W_=(k@d)/q;t=(e2*k).sum(1)/q;ok=(U_>=0)&(W_>=0)&(U_+W_<=1)&(t>1e-6);return o+d*t[ok].min() if ok.any() else None
@cache
def landscape():
    z=kept('land',grow);return [z[k] for k in('x','y','hl','h0','hf','mt','bt')],[(d,b) for d,b in zip(z['D'],z['b'])]
def grow():
    """One surface that starts as the hand itself and grows 21 mountains."""
    FIN,tri=final(),arm().tri;NX,NY=760,600;GX=np.linspace(-2.6,2.6,NX);GY=np.linspace(-1.5,2.6,NY);B=height_from_above(FIN,tri,GX,GY)
    def sight(t,u,v):p,fw,up,_=camf(t);r=unit(np.cross(fw,up));q=np.cross(r,fw);return p,unit(fw+r*((u-.5)*36/34)+q*((.5-v)*20.25/34))
    hit=~np.isnan(B);X_,Y_=np.meshgrid(GX,GY)
    top=np.array([Y_[hit[:,q],q].max() if hit[:,q].any() else np.nan for q in range(NX)]);bot=np.array([Y_[hit[:,q],q].min() if hit[:,q].any() else np.nan for q in range(NX)]);xi=np.arange(NX);ok=~np.isnan(top);top=np.interp(xi,xi[ok],top[ok]);bot=np.interp(xi,xi[ok],bot[ok]);md=np.array([np.nanmax(B[:,q]) if hit[:,q].any() else np.nan for q in range(NX)]);md=np.interp(xi,xi[~np.isnan(md)],md[~np.isnan(md)])
    kk_=np.ones(15)/15;sm=lambda v:np.convolve(np.pad(v,7,'edge'),kk_,'valid');top,bot,md=sm(top),sm(bot),sm(md)
    tgt=md[None]-.05-np.maximum(0,Y_-top[None])*.16-np.maximum(0,bot[None]-Y_)*.22;Z=np.where(hit,B,tgt)
    def nb(Z):E_=np.pad(Z,1,'edge');return (E_[:-2,1:-1]+E_[2:,1:-1]+E_[1:-1,:-2]+E_[1:-1,2:])
    for _ in range(900):
        N_=nb(Z)/4;Z=np.where(hit,B,N_*.985+tgt*.015)
    for _ in range(3):Z=(Z*2+nb(Z))/6
    zc=float(np.interp(-.12,GX,md));LV=zc-.03;ins=np.exp(-(np.maximum(0,np.maximum(Y_-top[None],bot[None]+.10-Y_))/.13)**2)*np.exp(-((X_-.13)/.30)**2);FL_=LV+.012*np.sin(X_*9+Y_*5)*np.sin(Y_*8-X_*3)-1.3*ss(Y_,-.42,.7)+(Z-LV)*ins
    LO=Z-.55-.25*np.maximum(0,Y_-top[None])  # waits below the hand, then rises to meet it
    def samp(G,x,y):u=np.clip((x+2.6)/5.2*(NX-1),0,NX-1.01);v=np.clip((y+1.5)/4.1*(NY-1),0,NY-1.01);i,j=v.astype(int),u.astype(int);f,g=v-i,u-j;return (G[i,j]*(1-f)+G[i+1,j]*f)*(1-g)+(G[i,j+1]*(1-f)+G[i+1,j+1]*f)*g
    def vnoise(x,y,f,sd):
        g_=np.random.default_rng(sd).random((64,64));x=x*f+31.7;y=y*f+17.3;i=np.floor(x).astype(int);j=np.floor(y).astype(int);u=x-i;v=y-j;u=u*u*(3-2*u);v=v*v*(3-2*v);G=lambda a,b:g_[a%64,b%64];return (G(i,j)*(1-u)+G(i+1,j)*u)*(1-v)+(G(i,j+1)*(1-u)+G(i+1,j+1)*u)*v
    def ridged(x,y,f,sd,oc=7,ga=.5):
        o=0;a=1;w=1;n_=0
        for q in range(oc):c__,s__=math.cos(q*1.1+sd),math.sin(q*1.1+sd);r__=(1-np.abs(2*vnoise(c__*x-s__*y,s__*x+c__*y,f*2.03**q,sd+q)-1))**2;o=o+a*w*r__;n_+=a;w=np.clip(r__*1.6,0,1);a*=ga
        return o/n_
    na,nr=1300,900;A_,Rr=np.meshgrid(np.linspace(-math.radians(41),math.radians(41),na),np.geomspace(.24,4.4,nr));AX,AY=.03,-1.62;gx,gy=AX+Rr*np.sin(A_),AY+Rr*np.cos(A_);HF=samp(FL_,gx,gy);H0=samp(Z,gx,gy);HL=samp(LO,gx,gy)
    # x, y, half width, half depth, height, birth second, sharpness
    def on(u,v,t=110/24):  # a place given by where it sits in the picture
        p,d=sight(t,u,v);h_=hit_mesh(FIN,tri,p,d);return (h_[0],h_[1]) if h_ is not None else (0,0)
    O1,O2,O3,O4,O5,O6=on(.15,.42),on(.29,.44),on(.34,.62),on(.22,.84),on(.52,.56),on(.70,.52)
    def pl(u,v,t=6.3):  # a place on the level ground, from the picture at 6.3 s, and how far it is
        p,d=sight(t,u,v);k_=(LV-p[2])/d[2];return p[0]+d[0]*k_,p[1]+d[1]*k_,k_
    def pk(u,top,foot,w,b,dp=.65):x,y,d=pl(u,foot);return (x,y+w*d*1.06*dp*.25,w*d*1.06*.86,w*d*1.06*.86*dp,(foot-top)*.596*d*(1.0+.35*(foot<.8)),b,1)
    MT=[(*O1,.052,.022,.026,4.52,1),(*O2,.034,.022,.022,4.62,1),(*O3,.060,.032,.042,4.38,1),(*O4,.050,.040,.052,4.70,1),(*O5,.085,.05,.07,4.95,1),
        pk(.14,.72,.97,.30,4.86),pk(.36,.80,1.06,.30,5.02),pk(.70,.74,1.02,.42,5.14),pk(.47,.60,.88,.34,5.12),pk(.13,.52,.76,.38,5.05),pk(-.12,.42,.80,.36,5.0),pk(.92,.62,.88,.36,5.35),pk(.37,.44,.66,.20,5.25),pk(.60,.47,.68,.26,5.5),pk(.88,.44,.70,.34,5.75),pk(1.14,.46,.80,.36,5.6),pk(.24,.50,.62,.22,5.4),pk(.50,.50,.60,.30,5.65),pk(.75,.49,.60,.24,5.85),pk(.05,.46,.58,.4,5.6),pk(1.05,.48,.60,.3,5.95)]
    HH=HF.copy();DEL=[]
    for q,(x,y,wx,wy,h,b_,_) in enumerate(MT):
        wxp=gx+.10*wx*(vnoise(gx,gy,1.6/wx,q)-.5)*4;wyp=gy+.10*wy*(vnoise(gx,gy,1.6/wx,q+50)-.5)*4;an=(q*2.4)%.9-.45;dx,dy=wxp-x,wyp-y;u=(dx*math.cos(an)+dy*math.sin(an))/wx;v=(-dx*math.sin(an)+dy*math.cos(an))/wy
        v=np.where(v<0,v*1.25,v*.85);rd=np.sqrt(u*u+v*v);cap=np.clip(1-rd,0,1);pf=cap**.92;rg_=ridged(gx,gy,1.5/wx,q*5+2,7,.47);gul=ridged(gx*1.0+.35*gy,gy*.35,4.6/wx,q*3+9,4,.5);z=h*1.25*(pf*(.50+.78*rg_)+ss(cap,0,.35)*.22*(gul-.45)*np.clip(1-cap,.2,1));z=np.maximum(z,0)*ss(cap,0,.12);Hm=HF+z;k_=.10*h;d_=np.clip(.5+.5*(Hm-HH)/k_,0,1);nw=HH*(1-d_)+Hm*d_+k_*d_*(1-d_);nw=HH+np.maximum(nw-HH,0)*ss(cap,0,.22);DEL.append((nw-HH,b_));HH=nw
    sd_=sum(np.maximum(d,0) for d,_ in DEL);sb_=sum(np.maximum(d,0)*b_ for d,b_ in DEL);wb_=ss(sd_,.002,.016);bt_=wb_*sb_/np.maximum(sd_,1e-6)+(1-wb_)*(5.1+.8*vnoise(gx,gy,3.,77));c=np.s_[:,88:1212];f=lambda a:a[c].astype('f4')
    return dict(zip(('x','y','hl','h0','hf','mt','bt'),(f(a) for a in(gx,gy,HL,H0,HF,ss(HH-HF,.002,.016),bt_))),D=np.stack([f(d) for d,_ in DEL]).astype('f2'),b=np.array([b for _,b in DEL]))
@cache
def skin():return kept('skin',grain)
def grain():
    a=arm();N=2048;pm=np.full((N,N,3),np.nan,'f4');uv=a.uv;rest=a.Q[a.src];pq=uv*N-.5  # where on the resting hand every texel lies, so that the grain sticks to the skin
    for t in a.idx.reshape(-1,3):
        p=pq[t];lo=np.maximum(np.floor(p.min(0)-1),0).astype(int);hi=np.minimum(np.ceil(p.max(0)+1),N-1).astype(int);d=(p[1,0]-p[0,0])*(p[2,1]-p[0,1])-(p[2,0]-p[0,0])*(p[1,1]-p[0,1])
        if (hi<lo).any() or abs(d)<1e-9:continue
        X=np.arange(lo[0],hi[0]+1)[None];Y=np.arange(lo[1],hi[1]+1)[:,None];i=((X-p[0,0])*(p[2,1]-p[0,1])-(p[2,0]-p[0,0])*(Y-p[0,1]))/d;j=((p[1,0]-p[0,0])*(Y-p[0,1])-(X-p[0,0])*(p[1,1]-p[0,1]))/d
        m=(i>=-.25)&(j>=-.25)&(i+j<=1.25);r=rest[t];s=pm[lo[1]:hi[1]+1,lo[0]:hi[0]+1];k=m&(np.isnan(s[...,0])|((i>=0)&(j>=0)&(i+j<=1)));s[k]=(r[0]+i[...,None]*(r[1]-r[0])+j[...,None]*(r[2]-r[0]))[k]
    p=np.where(np.isnan(pm),np.float32(9),pm);KN=a.KN
    d=np.linalg.norm((p-KN.astype('f4'))*[1,1,1.25],axis=2)
    # Worley noise in the hand's rest coordinates
    rng=np.random.default_rng(42)
    g=rng.random((64,64,64,4),dtype='f4')
    D=np.full(d.shape,4,'f4');C=D.copy()
    P=p*np.float32([.8,1,1.2])*185
    for i in range(0,2048,64):
     s=np.s_[i:i+64]
     j=np.floor(P[s]).astype('i4')
     for o in np.ndindex(3,3,3):
      b=j+o-1;v=g[tuple((b%64).transpose(2,0,1))]
      r=np.sum((b+v[:,:,:3]-P[s])**2,axis=2)
      C[s]=np.where(r<D[s],v[:,:,3],C[s]);D[s]=np.minimum(D[s],r)
    def noise(n):
     return cv2.resize(rng.standard_normal((n,n)).astype('f4'),d.shape,interpolation=cv2.INTER_CUBIC)
    dist=d+.013*noise(28)+.006*noise(52)+.004*noise(110)
    t=np.full(d.shape,110,'u1')
    for f in reversed(range(56,106)):
     r,w=rr_(f/24),rw(f/24);t[dist+(C-.5)*.78*w<r]=f
    sk=cv2.resize(a.img,(2048,2048),interpolation=cv2.INTER_AREA).astype('f4')/255
    sk=sk**2.2*[.56,.49,.42]
    sk=sk*.74+sk.max(-1,keepdims=True)*.26
    snow=.78+.037*noise(155)+.033*noise(460)+.032*noise(1800)
    ht=.24*np.sqrt(D)+.24*noise(230)+.12*noise(850)+.09*noise(1700)+1.4*sk.mean(-1)
    sn=.56*noise(24)+.3*noise(85)+.22*noise(170)+.14*noise(470)+.09*noise(1500)
    def byte(x):return np.clip(x*255,0,255).astype('u1')
    return dict(skin=byte(sk**(1/2.2)),snow=byte((snow[...,None]*[1,.98,.955])**(1/2.2)),birth=t,h=ht.astype('f2'),sh=sn.astype('f2'))
def yu_n(p,tri):return point_normals(p,tri)
@cache
def stone():
    q=os.path.join(JOB['home'],'assets','tex','rock_face_03_col.jpg')
    if not os.path.exists(q):sys.exit('Missing texture '+q+' : run  node h3d.mjs setup')
    return cv2.resize(picture(q),(1024,1024),interpolation=cv2.INTER_AREA)
def cam(t):
    p,fw,_,l=camf(t);p,fw=yu(p),yu(fw);return *p,*fw,0,l,max(.5,np.linalg.norm(p-[.15,0,.95])) if t<4.6 else 1.2,1.4 if t<4 else 16
@cache
def dermis(f):
 a=skin();m=a['birth']<=f
 col=tex(np.where(m[:,:,None],a['snow'],a['skin']))
 nm=bump(np.where(m,a['sh'].astype('f4')+1.6,a['h'].astype('f4')*.73),1.25)
 return mat(color=col,normal=nm,rough=.405+.43*ss(f,70,95),sss=.001*(1-ss(f,69,87)))
def hand(f):
 t=f/24
 A=arm();src=A.src
 def pose(dt):p=yu(posed(min(t+dt,2.46)));return p[src],yu_n(p,A.tri)[src]
 p,n=pose(-.25/24)
 return mesh(p,A.idx,n,vec(A.uv[:,0],1-A.uv[:,1]),pose(.25/24) if f<59 else None)+dermis(max(f,55))
def flakes(f):
 p=yu(chips(f/24)).reshape(-1,4,3);p=p[np.linalg.norm(p[:,0]-p[:,2],axis=1)>.00015]
 if not len(p):return None
 d=unit(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]))
 return mesh(p.reshape(-1,3),np.arange(p.size//3).reshape(-1,4)[:,[0,1,2,0,2,3]],np.repeat(d,4,axis=0))+mat(.84)
def field(f):
 t=f/24
 (x,y,h,h0,hf,mt,bt),D=landscape()
 z=h+(h0-h+.003)*ss(t,3.3,4.36)+(hf-h0)*ss(t,4.5,6.1)
 for delta,b in D:
  q=max(0,(t-b)/1.45)**1.25
  z=z+delta*min(1,1-math.exp(-4.3*q)*(math.cos(3.2*q)+.9*math.sin(3.2*q)))
 p=vec(x,z,-y).astype('f4');n=norms(p)
 gr=noise(x*42,y*42,13);stv=noise(x*80,y*58,33)
 lay=(1-sat((t-bt+gr*.09)/1.25))*.72+1.6*(1-mt)+n[:,:,1]*mt+.093*gr+.037*stv
 st=sat((lay-.53)*10)
 rock=stone()
 r=cv2.remap(rock,x*8192,y*8192,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')/255
 col=mix((.01+r**2.2*.36)*[.47,.79,1.02],vec(.78+.038*gr,.765+.038*gr,.75+.038*gr),st)
 nm=bump((gr*.22+noise(x*150,y*150,41,3)*.10+noise(x*8,y*8,6)*.38)[::-1],1.2)
 return mesh(p,n=n)+mat(color=rgb(col[::-1]),rough=.85,normal=nm)
def sky(f):
 ceiling=.65+.56*ss(f,189,204)
 t=f/24
 ang,el=np.meshgrid(np.linspace(-.75,.75,720,dtype='f4'),np.linspace(ceiling,-.85,640,dtype='f4'))
 tilt=-.12+.10*ss(t,.4,1.7)+.02*ss(t,2.5,4.6)
 z=np.sin(el+tilt);a=np.abs(z);dx=np.cos(el)*np.sin(ang)
 x=dx/(a+.17)+.9-.1*t;y=np.cos(el+tilt)*np.cos(ang)/(a+.17)+.4-.05*t
 blue=ramp(a,[0,.10,.30,.58,1],[(.56,.68,.71),(.36,.50,.56),(.215,.32,.37),(.10,.165,.255),(.03,.06,.14)])
 c1=noise(x*1.15,y*1.15,18);c2=noise(x*2.5,y*2.2,30)
 den=.5+.071*c1+.034*c2+.11*(1-ss(z,.15,.42))*np.exp(-((dx-.14)/.24)**2)
 cov=.462-.034*ss(t,1.4,3.4)+.065*ss(t,5,6.8)
 den-=.27*np.exp(-((dx-.37)/.24)**2-((z+.46)/.24)**2)*(1-ss(t,3.8,5.6))
 shade=mix([.7,.72,.73],[.98,.97,.955],sat(.5+c2*.32))
 col=mix(blue,shade,sat((den-cov)*7.5))
 storm=sat((z*1.15+noise(x*1.1,y*2,53)*.098-.47)*6.5)
 col=mix(col,mix([.1,.135,.145],[.31,.36,.36],sat(.5+c1*.28)),storm)
 a,b=np.meshgrid(np.linspace(-.75,.75,60),np.linspace(-.85,ceiling,80))
 p=vec(np.sin(a)*np.cos(b),np.sin(b),-np.cos(a)*np.cos(b))
 return mesh(p*65+np.array(cam(t)[:3]),n=-p)+mat(0,1.42,light=rgb(col))
def hand_film(t):
 f=t*24;objs=[sky(f)]
 if 13<=f<=105:objs.append(hand(f))
 if 56<=f<128:
  chip=flakes(f)
  if chip:objs.append(chip)
 if 93<=f<=195:objs.append(field(f))
 rng=np.random.default_rng(16)
 if t>=2.2:
  for i,N in enumerate([1500,1100]):
   if i and t<5.2:break
   q=t-6 if i else t-2.2
   p=rng.uniform([-1.6,.2,-1.6] if i else [-1.6,-.7,-1.4],[1.6,6.5,.7] if i else [1.9,1.6,1.5],(N,3))
   p+=np.array([-.10*q,-.45*q-2.2*max(0,t-7.2)**1.6,0] if i else [.16*q,-.10*q,.05*q])
   shift=np.array([-.10,-.45-3.52*max(0,t-7.2)**.6,0] if i else [.16,-.10,.05])/48;objs.append(snowfall(p,rng.uniform(.00072,.0023,N)*(2 if i else 1),shift)+mat(.9,.68))
 amb=.34+.12*ss(t,3,4.4)+.16*ss(t,4.6,5.6)
 return cam,(np.array([.34,.59,.78])+np.array([.095,-.025,-.112])*ss(t,2.7,3.8))*amb,10.5-2.6*ss(t,3.6,4.8),1,objs
def snowfall(p,r,shift):
 # Smooth octahedra with a matched closing pose for flakes crossing the lens
 v=np.vstack((np.eye(3),-np.eye(3)))
 idx=np.array([[0,1,2],[0,2,4],[0,4,5],[0,5,1],[3,2,1],[3,4,2],[3,5,4],[3,1,5]])
 q=(p[:,None]+v*r[:,None,None]*1.48).reshape(-1,3)
 n=np.tile(v,(len(p),1))
 return mesh(q-shift/2,idx+np.arange(len(p))[:,None,None]*6,n,close=(q+shift/2,n))

# ================= eye =================
# the eye, real geometry: eyeball, cornea, iris with depth, two lids that slide over the ball, lashes that ride on the lids. Units: eyeball radius = 1, looks at +Z
RW=16.;ZT=1.12
def W3(p):p=np.asarray(p,float);return np.stack([p[...,0]*RW,p[...,1]*RW,(p[...,2]-ZT)*RW],-1)
def smax(a,b,k):h=np.clip(.5+.5*(a-b)/k,0,1);return b*(1-h)+a*h+k*h*(1-h)
def half(x):return np.where(x<0,1.17,1.10)
def arch(x,p,sh=.0):q=np.clip(1-np.abs(x/half(x))**2,0,1);return q**p*(1+sh*x)
def edge(x,b,up):
    o=.47*arch(x,.72,-.10) if up else -.43*arch(x,.80,.12);c=-.235*arch(x,.9,.10)+.05*x*0;return o*(1-b)+c*b if up else o*(1-b*.92)+c*(b*.92)-.004*b*arch(x,.5)
def skinz(x,y):
    q=(x/1.15)**2+y**2;sh=np.where(q<.62,np.sqrt(np.clip(1.055**2-q,.01,None)),.702-1.12*(np.sqrt(q)-.787));r2=x*x+y*y;co_=np.where(r2<.80**2,.307+np.sqrt(np.clip(.80**2-r2,0,None)),0);z=smax(sh,co_,.05);f=.36-.05*x*x+.20*ss(y,.75,1.7)+.05*ss(-y,.8,1.8);return smax(z,f,.36)-.03
NX,NV=341,150;XS=np.linspace(-2.9,2.9,NX);VS=np.linspace(0,1,NV)**1.9
def lid(b,up):
    x,v=np.meshgrid(XS,VS);e=edge(x,b,up);far=2.6 if up else -2.6;y=e+(far-e)*v;z=skinz(x,y);d=np.abs(y-e);w=arch(x,.35)
    if up:
        cr=.27+.10*b+.04*x;op=1-.8*b;z=z-.045*op*w*np.exp(-((d-cr)/.050)**2)+.085*op*w*np.exp(-((d-cr-.16)/.13)**2)-.018*w*np.exp(-((d-cr-.42)/.03)**2)
    else:z=z-.022*w*np.exp(-((d-.17-.03*x)/.035)**2)-.03*w*np.exp(-((d-.46)/.05)**2)+.035*w*np.exp(-((d-.30)/.09)**2)
    z=z+.018*np.exp(-(d/.03)**2)*w                      # soft rounded rim
    P_=np.stack([x,y,z],-1);n=6;row=[]                       # lid thickness: the rim turns in and meets the ball
    for i in range(n,0,-1):k=i/n;q=P_[0].copy();q[:,2]-=.115*(1-math.cos(k*1.5708))**.9*w[0];q[:,1]+=(.030 if up else -.030)*0-(1 if up else -1)*.026*math.sin(k*1.5708)*(1-.9*b)*w[0];row.append(q)
    return np.concatenate([np.stack(row),P_])
hr=np.random.default_rng(12);SG=12;SD=5
def tubes(C,rad):  # C n,SG,3 ; tapered tubes
    T=np.gradient(C,axis=1);T/=np.linalg.norm(T,axis=-1,keepdims=True)+1e-9;A=np.cross(T,np.array([1.,.13,.07]));A/=np.linalg.norm(A,axis=-1,keepdims=True)+1e-9;B_=np.cross(T,A);tp=(1-np.linspace(0,1,SG)**1.7*.93)[None,:,None];an=np.arange(SD)*2*np.pi/SD;return np.stack([C+(A*math.cos(a)+B_*math.sin(a))*tp*rad[:,None,None] for a in an],2)
def tf(n):return [(h*SG*SD+j*SD+k,h*SG*SD+j*SD+(k+1)%SD,h*SG*SD+(j+1)*SD+(k+1)%SD,h*SG*SD+(j+1)*SD+k) for h in range(n) for j in range(SG-1) for k in range(SD)]
def lashset(n,up):
    x=np.sort(hr.uniform(-1.02,1.03,n));cl=np.round(x/.072)*.072;L=(hr.uniform(.30,.60,n) if up else hr.uniform(.16,.30,n))*(.62+.38*np.clip(1-(np.abs(x-.15)/1.2)**2,0,1))*(1+.22*x*(1 if up else .5));off=hr.uniform(0,.035,n);fan=x*.62+hr.normal(0,.06,n);jj=hr.normal(0,.10,(n,2));r=hr.uniform(.0050,.0085,n)*(1 if up else .72);s=np.linspace(0,1,SG)[None,:,None]
    def fn(b):
        e=edge(x,b,up);y=e+(off if up else -off);z=skinz(x,y)-.004;root=np.stack([x,y,z],-1)[:,None];ph=(-.95*b if up else .10*b)
        if up:d0=np.stack([fan*.30,-.12+jj[:,0],.95+0*x],-1);d1=np.stack([fan*.55+(cl-x)*1.5,1.02+jj[:,1],-.22+0*x],-1)
        else:d0=np.stack([fan*.35,-.30+jj[:,0],.75+0*x],-1);d1=np.stack([fan*.55+(cl-x)*1.6,-.72+jj[:,1],-.30+0*x],-1)
        c_,s_=math.cos(ph),math.sin(ph);rot=lambda d:np.stack([d[:,0],d[:,1]*c_+d[:,2]*s_,-d[:,1]*s_+d[:,2]*c_],-1)[:,None];l_=L[:,None,None];return tubes(root+l_*(rot(d0)*s+rot(d1)*s**2.1),r)
    return fn,n
def fuzz(n,up):
    x=hr.uniform(-2.3,2.3,n);v=hr.uniform(.012,.75,n);L=hr.uniform(.05,.12,n);d=np.stack([.5*np.sign(x)*np.abs(x)**.5+hr.normal(0,.25,n),(.35 if up else -.45)+hr.normal(0,.25,n),hr.uniform(.35,.7,n)],-1);s=np.linspace(0,1,SG)[None,:,None];r=np.full(n,.0016)
    def fn(b):e=edge(x,b,up);far=2.6 if up else -2.6;y=e+(far-e)*v;z=skinz(x,y)-.004;return tubes(np.stack([x,y,z],-1)[:,None]+L[:,None,None]*(d[:,None]*s+np.array([0,0,-.45])*s**2),r)
    return fn
bk=curve([(8.4,.04),(11.96,.05),(12.06,.32),(12.15,.86),(12.20,1.),(12.26,1.),(12.36,.72),(12.48,.26),(12.62,.05),(12.80,.02),(13.2,.05),(14.2,.0),(15.9,.0)])
gx_=curve([(8.4,-2.2),(11.95,-2.2),(12.2,.6),(12.50,1.7),(12.72,1.6),(12.79,.1),(13.0,0),(16,0)]);gy_=curve([(8.4,1.2),(11.95,1.2),(12.2,5.0),(12.5,1.0),(12.72,.7),(12.79,.05),(13.0,0),(16,0)])
RS=[(12.62,.058,.5,.2,0),(12.76,.066,.6,.5,0),(12.95,.078,.7,.9,0),(13.12,.098,.8,1.5,0),(13.28,.128,1.0,2.4,0),(13.42,.165,1.3,3.6,.25),(13.40,.62,1.7,5.0,1.0)]
k_=10;a_=np.arange(k_)*2*np.pi/k_;dv=[(math.cos(a),math.sin(a),0) for a in a_]+[(.58*math.cos(a+.31),.58*math.sin(a+.31),.34) for a in a_]+[(math.cos(a),math.sin(a),-.05) for a in a_]+[(0,0,-.82)];df=[tuple(range(k_,2*k_))]
for q_ in range(k_):n_=(q_+1)%k_;df+=[(q_,n_,k_+q_),(n_,k_+n_,k_+q_),(2*k_+q_,2*k_+n_,n_,q_),(3*k_,2*k_+n_,2*k_+q_)]
wv=curve([(8.4,45),(13.4,46),(14.0,42),(14.5,34),(15.0,23),(15.33,14.5),(15.6,6.5),(15.9,1.6)])
cw=curve([(8.4,.34),(8.9,.44),(9.4,.66),(10.0,.84),(10.6,.96),(11.2,1.08),(11.8,1.2),(12.5,1.3)])
cx=curve([(8.4,-.24),(8.9,-.19),(9.6,-.02),(10.4,.03),(11.1,.02),(12,0),(16,0)]);cy=curve([(8.4,-.20),(8.9,-.10),(9.6,-.01),(10.6,0),(16,0)])
rl=curve([(8.4,0),(10.5,0),(11.8,-9),(13.45,-6),(14.0,16),(14.4,46),(14.75,80),(15.1,102),(15.5,130),(15.9,175)])
cg=curve([(8.4,.95),(9.2,1.12),(10.3,1.22),(10.7,1.05),(11.2,.85),(11.8,.7),(16,0)]);ce=curve([(8.4,1.6),(10.05,1.45),(10.46,.86),(10.69,.63),(10.93,.38),(11.16,.19),(11.39,.09),(11.62,.045),(11.8,.0),(16,0)]);cst=curve([(8.4,1),(8.7,.9),(9.35,.18),(9.9,0),(16,0)])
eg=curve([(8.4,0),(10.4,0),(10.85,.20),(11.2,.08),(11.55,.10),(11.86,.34),(12.02,.62),(12.2,.85),(12.5,1.05),(12.8,1.15),(15.0,1.25),(15.9,1.0)]);dg_=curve([(8.4,0),(11.35,0),(11.62,.35),(11.84,1.0),(11.95,.5),(12.05,0),(16,0)]);fd=curve([(8.4,10),(11.6,10),(11.86,12),(12.1,18),(12.4,34),(12.75,37.6),(16,37.6)])
pp=curve([(8.4,.052),(12.4,.052),(13.4,.056),(14.6,.055),(15.3,.075),(15.9,.09)]);we=curve([(8.4,1),(10.4,1),(10.9,.35),(11.4,0),(16,0)])
def camera(t):
 p=wv(t)*30/36
 k=ss(t,11.72,12.05);focus=fd(min(t,11.75))*(1-k)+(p+4*ss(t,12,12.4)+1)*k
 stop=.055-.033*ss(t,11.75,12.05)+.1*ss(t,14.2,15.4)
 return 0,0,p,0,0,-1,-rl(t),30,focus,stop
def turn3(x,y,z):
 a,b,c=np.cos([x,y,z]);d,e,f=np.sin([x,y,z])
 return np.array([[b*c,b*f,-e],[d*e*c-a*f,d*e*f+a*c,d*b],[a*e*c+d*f,a*e*f-d*c,a*b]])
def panel(x,y,sx,sy,z):
 X,Y=np.meshgrid([-1,1],[-1,1]);return mesh(vec(X*sx+x,Y*sy+y,z))
@cache
def clouds():
 im=picture(os.path.join(KIT,'tex','cloud.jpg'))
 # uv on the cloud plane, mirrored outside the source texture
 x,y=np.meshgrid(np.linspace(-.75,.75,2400,dtype='f4'),np.linspace(.48,-.48,1350,dtype='f4'))
 i=(cv2.remap(im,(x/1.6+.5)*im.shape[1],(.5-y/.9)*im.shape[0],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype('f4')/255)**2.2
 hz=i@np.float32([.213,.715,.072])
 warm=mix([.66,.76,.76],[1.10,1.05,1],sat((hz-.10)/.65))
 sky=mix([.05,.235,.33],[.86,.88,.97],sat((.42-np.hypot(x-.4,y-.06))/.36)**1.3)
 base=mix(i*warm,sky,sat((i[:,:,2]-i[:,:,0]-.07)*6)).astype('f4')
 return base,np.hypot(x-.03,1.25*y+.02),noise(x*15,y*15,13,7)*.07
rng=np.random.default_rng(11);drops=[]
for _ in range(300):
 z=rng.uniform(.03,.85);s=1-z*.75
 drops.append((rng.uniform(-.62,.62)*s,rng.uniform(-.36,.36)*s,z,rng.choice([.0045,.0065,.009,.013],p=[.45,.33,.17,.05]),rng.uniform(0,6.28),rng.uniform(8.95,9.9),rng.uniform(.02,.10)))
faces=np.array([(f[0],f[j],f[j+1]) for f in df for j in range(1,len(f)-1)])
def atmosphere(t,objs):
 sc=12/cw(t);p=np.array([-cx(t)*sc,-cy(t)*sc,camera(t)[2]-10])
 if ce(t)>.00001:
  i,r,ns=clouds();storm=cst(t);cd=ce(t)
  base=i*np.float32(1-storm)+(i*.45+np.float32([.55,.58,.57])*.55)*np.float32([.4,.47,.47])*np.float32(storm)
  f=cd*(1+((base@np.float32([.213,.715,.072]))-.55)*.95+ns*.55)-r
  night=base*mix(np.float32([.055,.13,.34]),np.ones(3,'f4'),sat(f/.2))
  alpha=tex(sat((f+.16)/.19)*sat(cd/.05)) if cd<1.38 else 0
  objs.append(panel(*p[:2],sc*.75,sc*.48,p[2])+mat(0,cg(t),light=rgb(night),alpha=alpha))
 pts=[]
 for x,y,z,s,ph,b,vel in drops:
  a=ss(t,b,b+.5)*(1-ss(t,11,11.45))
  if a<.002:continue
  q=np.asarray(dv)@turn3(ph+t*1.3,ph*2+t*.9,t*.7)*s*a+[x+.01*math.sin(t*1.7+ph),y-vel*(t-10)*.5,z*.05]
  pts.append(p+sc*q[faces])
 if pts:
  if t<11:objs.append(panel(0,0,85,85,p[2]+12)+mat(0,np.array([.34,.57,.67])*(1-ss(t,10.45,11.0))))
  v=np.vstack(pts);n=unit(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]))
  objs.append(mesh(v.reshape(-1,3),np.arange(v.size//3),n.repeat(3,0))+mat(1,np.float32([.25,.43,.48])*we(t),rough=.008,ior=1.52))
 if dg_(t)>0:
  x,y=np.meshgrid(*[np.linspace(-1.6,1.6,256)]*2)
  fade=np.exp(-(np.hypot(x,y)/.17)**1.1)
  objs.append(panel(0,0,1.6,1.6,p[2]-.5)+mat(0,np.array([.6,.62,1])*1.55*dg_(t)**2,light=rgb(np.minimum(1,fade/.84)),alpha=tex(sat(fade*60)*.94)))
lashes=[lashset(165,True)[0],lashset(95,False)[0]]
vellus=[fuzz(520,k) for k in (True,False)]
def hairs(v,last=None):
 p=W3(v);n=unit(p-p.mean(2,keepdims=True))
 m=np.arange(p.size//3).reshape(p.shape[:-1])
 i=m[:,:-1];j=np.roll(i,-1,axis=2)
 return mesh(p.reshape(-1,3),vec(i,j,i+SD,j,j+SD,i+SD),n.reshape(-1,3),close=(W3(last).reshape(-1,3),n.reshape(-1,3)) if last is not None else None)
@cache
def lidskin():
 x,y=np.meshgrid(np.linspace(-2,2,1600,dtype='f4'),np.linspace(1.35,-1.35,1080,dtype='f4'))
 n=noise(x*32,y*32);g=noise(x*5,y*5,52)
 sk=mix([.40,.235,.175],[.60,.40,.32],sat(.50+n*.27))
 sk=mix(sk,[.36,.17,.14],sat(.47+g*.3)*.5)
 c1=noise((x+y*.6)*26,(y-x*.6)*110,32)
 c2=noise((x-y*.6)*26,(y+x*.6)*110,16)
 h=(.5+c1*.14)*(.5+c2*.14)*3.4+noise(x*5,y*55,84)*.115+noise(x*160,y*160,92)*.056+n*.14
 return mat(color=rgb(sk),normal=bump(h,1.12),rough=.48,sss=.14)
@cache
def fibers():
 a,q=np.meshgrid(np.linspace(0,2*np.pi,2048,dtype='f4'),np.linspace(1,0,480,dtype='f4'))
 w=noise(a*16,q*5,2,3)*.004
 h=noise((a+w)*53,q*5,11,6)
 n=.53+h*.079+noise((a+w)*105,q*17,22)*.051
 c=ramp(n,[0,.40,.52,.64,.85],[(.004,.01,.016),(.03,.08,.11),(.12,.27,.33),(.38,.60,.64),(.80,.92,.92)])
 cc=sat(noise(a*12,q*12,56)*.75-.55)
 c=mix(c,[.010,.022,.030],.55*cc)
 c=mix(c,[.62,.70,.62],sat(1-abs(q+h*.024-.24)/.10)*.45)
 c=mix(c,[.004,.008,.012],sat((q-.74)/.26)*.93)
 c=mix(c,[.003,.004,.005],sat(1-q/.055))
 return mat(color=rgb(c*[.78,1,1.1]),normal=bump(n-cc*.24,1.9),rough=.52)
@cache
def whites():
 a,r=np.meshgrid(np.linspace(-1,1,1024,dtype='f4'),np.linspace(1,-1,1024,dtype='f4'))
 d=np.hypot(a,r);n=noise(a*12,r*12);vein=sat(1-abs(noise(a*4,r*8,42,4)+n*.16)*30)*sat((d-.55)*2.5)
 c=mix([.70,.65,.60],[.42,.07,.05],vein*.8)
 c=mix(c,[.045,.05,.055],sat((.512-d)/.044))
 return mat(color=rgb(c),normal=bump(n,.07),rough=.15,coat=.6,sss=.12)
def eyeball(t,objs):
 b=bk(t);R0=turn3(*np.radians([gy_(t),gx_(t),0]))
 def ball(r,z,material,sx=1,polar=False):
  a,r=np.meshgrid(np.linspace(0,2*np.pi,321),r)
  x,y=r*np.cos(a)*sx,r*np.sin(a)
  p=W3(vec(x,y,z(r))@R0)
  uv=vec(a/(2*np.pi),(r-r.min())/np.ptp(r)) if polar else vec(x*.45+.5,y*.45+.5)
  objs.append(mesh(p[::-1],uv=uv[::-1])+material)
 if t<15.86:
  for i,up in enumerate([True,False]):
   blink=11.94<t<12.64;l=lid(bk(t-.25/24) if blink else b,up);p=W3(l);uv=lid(0,up)[:,:,:2]/[4,2.7]+.5
   if not up:p=p[::-1];uv=uv[::-1]
   end=W3(lid(bk(t+.25/24),up))[::1 if up else -1] if blink else None
   objs.append(mesh(p,uv=uv,close=(end,norms(end)) if blink else None)+lidskin())
   objs.append(hairs(lashes[i](bk(t-.25/24) if blink else b),lashes[i](bk(t+.25/24)) if blink else None)+mat([.03,.022,.02],rough=.4))
   if t<14.4:objs.append(hairs(vellus[i](b))+mat([.45,.36,.30]))
  x=np.linspace(-1,.98,160);y=edge(x,b,False)+.022;z=np.sqrt(np.clip(1.-(x/1.10)**2-y*y,.02,None))+.012
  a=np.linspace(0,2*np.pi,9);p=vec(x,y,z)[:,None]+vec(0,np.cos(a),np.sin(a))*.019
  objs.append(mesh(W3(p))+mat(1,rough=.008,ior=1.33))
  objs.append(balls(W3(np.array([[-1.05,-.02,.30]])),2.12)+mat([.52,.20,.17],rough=.14))
  rr=np.linspace(.47,1,80);ball(rr,lambda r:np.sqrt(1-r*r),whites(),1+.14*ss(rr,.6,1)[:,None])
 pupil=pp(t)*50/16*1.12
 ball(np.linspace(.00001,pupil+.0001,12),lambda r:.80,mat(0,rough=1))
 ball(np.linspace(pupil,.545,88),lambda r:.79+.035*np.exp(-((r-.27)/.10)**2)-.03*ss(r,.36,.5)-.02*(1-ss(r,.12,.22)),fibers(),polar=True)
 # Fine wet shell, concentric inner surface to avoid a thick refractor
 if t<15.25:
  for i in [0]:
   rr=np.linspace(.00001,.505,50)
   ball(rr[::-1] if i else rr,lambda r:.307+np.sqrt(.75**2-r*r)-i*.004,mat(0.001,rough=.032,coat=.8,alpha=tex(np.full((4,4),.065*(1-ss(t,14.,15.25))))))
 for birth,rad,st,z,wob in RS:
  if t<=birth:continue
  q=(t-birth)/st
  rr=50*(.05+(rad-.05)*(1-math.exp(-3.2*q) if rad<.5 else q**1.5))
  end=2*np.pi*(min(1,1.1*ss(t,birth,birth+.42)) if birth<12.8 else 1)
  a,h=np.meshgrid(np.linspace(-np.pi/2,-np.pi/2-end,261),np.linspace(0,np.pi*2,9))
  rad1=1+wob*(.06*np.sin(3*a+1)+.045*np.sin(7*a+2)+.03*np.sin(12*a)+.02*np.sin(19*a+.6))
  th=.00185*(1-.63*ss(t,14.,15.1));ang=a+t*(.5 if wob else .25)
  r=rr*(rad1+th*np.cos(h))
  p=vec(r*np.cos(ang),r*np.sin(ang),z+.8+th*5*np.sin(h))
  glow=np.array([.66,.90,1])*3.55*min(1,q*4)*(1 if rad<.5 else max(0,1-q*.55))
  objs.append(mesh(p)+mat(0,glow))
def eye_film(t):
 objs=[]
 if t<12.05:atmosphere(t,objs)
 if t>=11:eyeball(t,objs)
 return camera,[0,0,0],eg(t)*.83*(1-.66*ss(t,14.7,15.65)),1,objs

# ================= stars =================
def turn(p):  # looking straight down has no "up" in Bloodshot: the whole scene is tipped 45 degrees
 x,y,z=np.moveaxis(np.asarray(p,float),-1,0)
 return vec(x,(y+z)*.70710678,(z-y)*.70710678)
rate=float(PRM.get('roll',250));nb_=float(PRM.get('nebula',1));warm=float(PRM.get('warm',0))
hz=curve([(0,300),(.25,225),(.55,130),(.8,75),(1,48)]);nf=curve([(0,.05),(.12,.09),(.35,.17),(.6,.36),(.8,.65),(1,.95)]);roll=curve([(0,rate),(.3,rate*.6),(.65,rate*.24),(1,0)])
def part(t):return min(1,max(0,t/max(DUR,.1)))
def fall(t):
 a=math.radians(roll(part(t)));f=unit(turn([0,0,-1.]));up=turn([-math.cos(a),math.sin(a),0]);right=unit(np.cross(f,[0,1,0]));v=np.cross(right,f)
 return *turn([0,14,hz(part(t))]),*f,math.degrees(math.atan2(up@right,up@v)),30,10,0
@cache
def stars():
 rng=np.random.default_rng(11)
 n=11000;a=rng.uniform(0,6.283,n);z=np.where(rng.random(n)<.85,rng.uniform(-2600,-900,n),rng.uniform(-700,-60,n));r=np.sqrt(rng.random(n))*(420-z)*.92
 pts=np.stack([r*np.cos(a),r*np.sin(a)+10,z],1);sz=(420-z)*np.where(rng.random(n)<.03,rng.uniform(.0022,.0036,n),rng.uniform(.0006,.0016,n))*.42
 return balls(turn(pts),sz*.48)+mat(0,[6.16,6.3,7])
@cache
def nebula():
 im=np.ascontiguousarray(picture(os.path.join(KIT,'tex','nebula.jpg')))
 color=tex(im)
 alpha=tex(sat((((im.astype('f4')/255)**2.2*np.float32([.213,.715,.072])).sum(2)-.004)/.046))
 return color,alpha
def stars_film(t):
 objs=[stars()];x,y=np.meshgrid([-1.,1],[-1.,1]);d=235*.5625*.8333/nf(part(t));p=np.array([0,14,hz(part(t))]);color,alpha=nebula()
 for i,(size,st,off) in enumerate([(235,.68,(0,0)),(420,.20,(-30,-20))]):
  c=p+[.05*d+off[0],off[1],-d*(1+.12*i)];q=turn(c+vec(x*size*.5625,y*size,0));objs.append(mesh(q,uv=vec(.5+y*.5,.5-x*.5))+mat(0,np.array([.455+.5*warm,.535,1.18-.6*warm])*st*nb_,light=color,alpha=alpha))
 return fall,[0,0,0],0,1.07,objs

def write(path):
 scene=SHOT['scene'];film,kind={'hand':(hand_film,0),'eye':(eye_film,1),'stars':(stars_film,2)}[scene];pics=[]
 for f in JOB['frames']:t=f/JOB['fps']+(T0 if scene!='stars' else 0);cam_,env,key,gain,objs=film(t);pics.append(frame(f,t,cam_,env,key,gain*float(PRM.get('exposure',1)),objs))
 with open(path+'.part','wb') as o:
  o.write(u(JOB['fps'],math.ceil(DUR*JOB['fps'])+2,kind,len(maps)))
  for m in maps:o.write(m)
  o.write(u(len(pics)))
  for m in pics:o.write(m)
 os.replace(path+'.part',path)
