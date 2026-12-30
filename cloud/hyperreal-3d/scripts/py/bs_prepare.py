"""Data for the Bloodshot scenes, called by scripts/bloodshot.mjs:
  bs_prepare.py prepare  job.json take.bin    world, camera and textures -> one little-endian file the film reads
  bs_prepare.py pictures job.json folder      fN.png -> OUT/NNNN.jpg
Axes: Blender (x, y, z up) -> Bloodshot (x, z, -y). Needs numpy and opencv."""
import sys;sys.dont_write_bytecode=True
import os,json,math,time
import numpy as np,cv2
cv2.setNumThreads(4);np.seterr(all='ignore')  # numpy on Macs warns about matrix products that are fine; Take.add checks the results
MODE,JOBF,PATH=sys.argv[1:4]
JOB=json.load(open(JOBF,encoding='utf-8'));SHOT=JOB['shot'];PRM=SHOT.get('params') or {};FPS=JOB['fps'];W,H=JOB['w'],JOB['h']
fl=lambda *a:np.concatenate([np.ravel(np.asarray(x,'<f4')) for x in a]).astype('<f4').tobytes()
u=lambda *a:np.asarray(a,'<u4').tobytes()
yu=lambda p:np.stack([p[...,0],p[...,2],-p[...,1]],-1)
def ss(x,a,b):t=np.clip((np.asarray(x,'f4')-a)/(b-a),0,1);return t*t*(3-2*t)
def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def mix(a,b,t):return a+(b-a)*t

def place():  # the shot's own place, or the one worked out for its world, or for the mountain shot before it
    pl=dict(SHOT.get('place') or {})
    for i in(SHOT['id'],SHOT.get('_after')):
        q=os.path.join(JOB['project'],'world',str(i)+'.json')
        if i and os.path.exists(q):
            w=json.load(open(q,encoding='utf-8'));[pl.setdefault(k,w[k]) for k in('lat','lon','heading_deg') if k in w]
    return pl

# ---------- take file ----------
class Take:
    """maps, then meshes, then the drawn objects, then one camera pair per frame, then the scene's own numbers"""
    def __init__(s):s.maps=[];s.mesh=[];s.obj=[]
    def rgb8(s,a):  # float 0..1 or uint8, RGB or RGBA; the numbers are stored as they are (sRGB for colour, raw for normals)
        if a.dtype!=np.uint8:a=np.clip(a*255+.5,0,255).astype('u1')
        if a.ndim==2:a=np.repeat(a[...,None],3,2)
        if a.shape[2]==3:a=np.dstack([a,np.full(a.shape[:2],255,'u1')])
        s.maps.append(u(a.shape[1],a.shape[0])+a.tobytes());return len(s.maps)
    def add(s,P,N,UV,idx):  # already in Bloodshot axes and units; uv as in a picture, v down (Bloodshot counts v up); returns the mesh number
        UV=np.stack([UV[...,0],1-UV[...,1]],-1);v=np.concatenate([P,N,UV],-1).reshape(-1,8).astype('<f4');assert np.isfinite(v).all() and idx.max()<len(v)
        s.mesh.append(u(len(v),idx.size)+v.tobytes()+idx.astype('<u4').tobytes());return len(s.mesh)-1
    def draw(s,mesh,albedo=(1,1,1),glow=(0,0,0),rough=.6,coat=0,color=0,normal=0,light=0,alpha=0,finish=0,seen=1):
        s.obj.append(u(mesh)+fl(albedo,glow,rough,coat)+u(color,normal,light,alpha,finish,seen))
    def write(s,path,frames,cams,extra,numbers):  # extra(f) = numbers per frame
        with open(path+'.part','wb') as o:
            o.write(u(0x33443348,FPS,max(1,int(math.ceil(JOB['dur']*FPS))+2),len(s.maps)));[o.write(m) for m in s.maps]
            o.write(u(len(s.mesh)));[o.write(m) for m in s.mesh]
            o.write(u(len(numbers))+fl(numbers));o.write(u(len(frames)))
            for f in frames:
                o.write(u(f)+cams(f-.25)+cams(f+.25))
                ob=s.obj if extra is None else extra(f);o.write(u(len(ob)));[o.write(x) for x in ob]
        os.replace(path+'.part',path)
def camera(p,f,up,lens):  # Blender-style camera -> eye, target, fov y, roll
    p,f,up=(yu(np.asarray(a,'f8')) for a in(p,f,up));f=unit(f);r=unit(np.cross(f,[0,1,0]));w=np.cross(r,f)
    return fl(p,p+f,2*math.degrees(math.atan(18*H/W/lens)),math.degrees(math.atan2(up@r,up@w)))
def between(cam,i):  # camera rows are per frame: straight line between two of them, also just past the ends
    n=len(cam)
    if n==1:return cam[0]
    k=int(np.clip(math.floor(i),0,n-2));return cam[k]+(cam[k+1]-cam[k])*(i-k)
def tri(r,c):
    i=np.arange(r*c,dtype='u4').reshape(r,c)[:-1,:-1];return np.stack([i,i+c,i+1+c,i,i+1+c,i+1],-1).ravel()

# ---------- noise fixed to the ground ----------
_r=np.random.default_rng(7);_LAT=[cv2.GaussianBlur(np.tile(_r.standard_normal((256,256)).astype('f4'),(1,1)),(0,0),.01) for _ in range(6)]
def noise(x,y,wave,k=0):  # about -1..1, one feature per `wave` metres
    a=_LAT[k%6];fx=np.mod(x/wave+17.3*k,256);fy=np.mod(y/wave+41.7*k,256);s=fx.shape
    return cv2.remap(a,fx.astype('f4').reshape(s[0],-1),fy.astype('f4').reshape(s[0],-1),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP).reshape(s)*.62
def fbm(x,y,wave,n,k=0,gain=.5):return sum(noise(x,y,wave/2**i,k+i)*gain**i for i in range(n))

def gullies(h,d,x0,y0):
    """Couloirs and ribs that run down the steep faces: waves turned along the slope, one patch per cell, five sizes."""
    rng=np.random.default_rng(3);ny,nx=h.shape;out=h.copy();X,Y=np.meshgrid(x0+np.arange(nx,dtype='f4')*d,y0+np.arange(ny,dtype='f4')*d)
    for wave,amp in((520,.115),(270,.105),(140,.10),(72,.09),(38,.075)):
        if wave<2.6*d:continue
        g=cv2.GaussianBlur(out,(0,0),max(.6,wave*.22/d));gy,gx=np.gradient(g,d);s=np.hypot(gx,gy)+1e-6;tx,ty=-gy/s,gx/s
        c=wave*1.15;cx,cy=np.floor(X/c),np.floor(Y/c);num=np.zeros_like(h);den=np.zeros_like(h)+1e-6;R=rng.random((3,64,64)).astype('f4')
        for j in(-1,0,1):
            for i in(-1,0,1):
                a=((cx+i)%64).astype(int);b=((cy+j)%64).astype(int);dx=X-(cx+i+R[0][b,a])*c;dy=Y-(cy+j+R[1][b,a])*c
                w=np.exp(-(dx*dx+dy*dy)/(c*c*.36));num+=w*np.cos(6.2832*((dx*tx+dy*ty)/wave+R[2][b,a]));den+=w
        q=num/den;out=out+(1-1.6*np.abs(q))*wave*amp*ss(s,.45,1.25)*.5
    return out.astype('f4')

def mountain():
    wf=os.path.join(JOB['project'],'world',SHOT['id']+'.npz')
    if not os.path.exists(wf):sys.exit('Missing '+wf+' : the world data of this shot has not been made yet.')
    D=np.load(wf);h=D['h'].astype('f4');cam=np.asarray(D['cam'],'f8').reshape(-1,10);sun=unit(np.asarray(D['sun'],'f8'))
    if 'ax' in D.files:AX=AY=D['ax'].astype('f8')  # fine around the summit, coarser outwards
    else:AX=float(D['x0'])+float(D['dx'])*np.arange(h.shape[1]);AY=float(D['y0'])+float(D['dy'])*np.arange(h.shape[0])
    x0,y0=float(AX[0]),float(AY[0]);LX,LY=float(AX[-1]-x0),float(AY[-1]-y0);IX,IY=np.arange(len(AX)),np.arange(len(AY))
    U=.01  # one Bloodshot unit is 100 m, so that floats stay precise over a whole massif
    Z0=float(D['summit']) if 'summit' in D.files else float(h.max())
    def source(A,x,y):return cv2.remap(A,np.interp(x,AX,IX).astype('f4'),np.interp(y,AY,IY).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    cf=(JOB.get('cache') or PATH)+'_terrain.npz';T=Take()
    # the middle of the map on one finer even grid with carved faces, shared by every batch of this render
    CR=min(LX/2,LY/2,9200.);cx,cy=(0.,0.) if x0<-CR and y0<-CR and x0+LX>CR and y0+LY>CR else (x0+LX/2,y0+LY/2);n=int(min(3000,2*CR/6));bd=2*CR/(n-1);bx,by=cx-CR,cy-CR;fine=float(np.diff(AX).min())
    if os.path.exists(cf):B=np.load(cf)['b']
    else:
        g=np.arange(n)*bd;B=gullies(cv2.GaussianBlur(source(h,*np.meshgrid(bx+g,by+g)),(0,0),max(.5,fine*1.25/bd)),bd,bx,by);np.savez(cf,b=B)
    def steep(z,ay,ax):gy,gx=np.gradient(z,ay,ax);return np.hypot(gx,gy).astype('f4')
    q=np.arange(n)*bd;STEEP=steep(cv2.GaussianBlur(B,(0,0),25/bd),q,q);FSTEEP=steep(h,AY,AX);CURV=(cv2.GaussianBlur(B,(0,0),45/bd)-cv2.GaussianBlur(B,(0,0),12/bd)).astype('f4');ZERO=np.zeros_like(h)
    def at(A,x,y,F=None):
        d=np.maximum(np.abs(x-cx),np.abs(y-cy));w=ss(d,CR*.86,CR*.985);o=0
        if w.min()<1:o=cv2.remap(A,((x-bx)/bd).astype('f4'),((y-by)/bd).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)*(1-w)
        if w.max()>0 and F is not None:o=o+source(F,x,y)*w
        return o*np.ones_like(x)
    def wide(x,y,step):  # far mountains: sizes the coarse map cannot hold
        d=np.maximum(np.abs(x-cx),np.abs(y-cy));w=ss(d,CR*.86,CR*1.1)
        if w.max()<=0:return 0
        st=source(FSTEEP,x,y);sp=np.interp(d,np.abs(AX[len(AX)//2:]),np.gradient(AX)[len(AX)//2:]) if len(AX)==len(AY) else fine;o=0
        for i,v in enumerate((3600,1800,900,450,225,110)):
            if v>2*step:o=o+v*.10*(1-2.2*np.abs(noise(x+.3*y,y-.2*x,v,i)))*ss(3.2*sp/v,.6,1.4)
        return o*w*ss(st,.03,.35)
    # the same snow line as the Blender scene: by latitude, but the top of the mountain always keeps snow
    lat=abs(float(place().get('lat',50)));line=PRM.get('snowline_m');top=float(D['summit']) if 'summit' in D.files else float(h.max());low_=float(np.percentile(h,20))
    if line is None:line=max(0,(5200-(lat/45)**1.6*2500 if lat<62 else 1100)-(1500 if PRM.get('season')=='winter' else 0))
    line=min(float(line),top-.22*(top-low_))
    dry=float(ss(-lat,-39,-31));GRASS=mix(np.array([.085,.095,.042]),np.array([.150,.122,.085]),dry).astype('f4');WOOD=mix(np.array([.020,.031,.017]),np.array([.085,.070,.050]),dry).astype('f4')
    def ground(x,y,step):  # height, and how rocky, down to details of about two steps
        z=at(B,x,y,h)+wide(x,y,step);st=at(STEEP,x,y,FSTEEP);wx=x+fbm(x,y,60,2,2)*9;wy=y+fbm(x,y,60,2,4)*9
        rk=ss(st+.16*fbm(x,y,90,3,1),.78,1.22);wave=max(24,2.6*bd);i=0;e=0
        while wave>2*step and wave>.12:
            q=noise(wx,wy,wave,i);e=e+wave*((.13*(1-2.2*np.abs(q)))*rk+.010*q*(1-rk));wave*=.5;i+=1
        # rock breaks in ledges
        L=23.;zz=(z+e+26*fbm(x,y,210,4,5)+.25*x)/L;led=(ss(zz-np.floor(zz),.1,.9)-(zz-np.floor(zz)))*L*.16;return z+e+led*rk*ss(L/step,3,9)*ss(fbm(x,y,120,2,1),-.2,.5),rk
    # which tiles, and how fine: distance to the nearest point of the whole camera path, so nothing pops between frames
    cp=cam[::max(1,len(cam)//60),:3];tiles=[];kpx=36/float(cam[:,9].max())/max(W,960);TN=512 if W>1000 else 256;MN=129
    fw=unit(cam[::max(1,len(cam)//60),3:6]);half=math.atan(math.hypot(1,H/W)*18/float(cam[:,9].min()))
    def look(x,y,s):
        zc=float(source(h,np.array([[x+s/2]]),np.array([[y+s/2]]))[0,0]);d=np.array([x+s/2,y+s/2,zc])-cp;l=np.linalg.norm(d,axis=1);R=s*1.05
        ang=np.arccos(np.clip((d*fw).sum(1)/np.maximum(l,1e-6),-1,1))-np.arcsin(np.clip(R/np.maximum(l,1e-6),0,1));return max(float((l-s*.75).min()),s*.05),bool(((ang<half+.15)|(l<R)).any())
    q=float(PRM.get('detail',1.));cap=int(PRM.get('max_tiles',150));S0=max(LX,LY)/4
    def split(q):
        todo=[(x0+i*S0,y0+j*S0,S0) for i in range(4) for j in range(4) if x0+i*S0<x0+LX-1 and y0+j*S0<y0+LY-1];out=[]
        while todo:
            x,y,s=todo.pop();d,v=look(x,y,s)
            if v and s>24 and s/TN>d*kpx*1.6/q:todo+=[(x+a*s/2,y+b*s/2,s/2) for a in(0,1) for b in(0,1)]
            else:out.append((x,y,s,v))
        return out
    tiles=split(q)
    while sum(t[3] for t in tiles)>cap:q*=.85;tiles=split(q)
    more=float(PRM.get('snow',0));FT=bool(SHOT.get('from_footage'))  # snow on steep faces: -0.3 bare to 0.6 plastered; with footage as much as was filmed
    if FT:import bs_footage;more=float(PRM.get('snow',bs_footage.snow(JOB)));print('snow like the clip',round(more,2))
    warm=np.array(PRM.get('rock',(.138,.132,.126) if FT else (.150,.136,.122)),'f4');idx=tri(MN+2,MN+2)
    for x,y,s,v in tiles:
        x1,y1=min(x+s,x0+LX),min(y+s,y0+LY);n=MN if v else 65;ax=np.linspace(x,x1,n,dtype='f8');ay=np.linspace(y1,y,n,dtype='f8')
        px=(x1-x)/(n-1);ex=np.r_[x-px,ax,x1+px];py=(y1-y)/(n-1);ey=np.r_[y1+py,ay,y-py];X,Y=np.meshgrid(ex,ey);X,Y=X.astype('f4'),Y.astype('f4')
        Z,_=ground(X,Y,px);dzx=np.gradient(Z,px,axis=1);dzy=-np.gradient(Z,py,axis=0);N=unit(np.stack([-dzx,-dzy,np.ones_like(Z)],-1))
        P=np.stack([X,Y,Z],-1)
        # the outer ring becomes a skirt that hides the seams between fine and coarse tiles
        for a in(np.s_[0,:],np.s_[-1,:],np.s_[:,0],np.s_[:,-1]):P[a+(2,)]-=px*2.5
        P[...,0]=np.clip(P[...,0],x,x1);P[...,1]=np.clip(P[...,1],y,y1);UV=np.stack([(P[...,0]-x)/(x1-x),(y1-P[...,1])/(y1-y)],-1)
        P[...,2]-=Z0
        t=TN if v else 128;tx=(x1-x)/t;ty=(y1-y)/t;gx_=(x+(np.arange(-1,t+1)+.5)*tx);gy_=(y1-(np.arange(-1,t+1)+.5)*ty);TX,TY=(a.astype('f4') for a in np.meshgrid(gx_,gy_))
        tz,rk=ground(TX,TY,tx);ax_=np.gradient(tz,tx,axis=1);ay_=-np.gradient(tz,ty,axis=0);n3=unit(np.stack([-ax_,-ay_,np.ones_like(tz)],-1))
        m1=fbm(TX,TY,38,5,1,.6);m2=noise(TX,TY,max(2.2,3*tx),5);sl=np.hypot(ax_,ay_);cv=at(CURV,TX,TY);w=fbm(TX,TY,130,4,3)
        # snow stays on what is flat enough, collects in hollows, and leaves wind-blown ribs bare
        snow=1-ss(sl-.012*np.clip(cv,-25,25)+.20*w+(.45*m1+.3*m2)*(more>0)-more-.22*ss(tz,line+600,line+1700),.98,1.24);low=tz+260*w-500*np.clip(sl-.5,-.4,.6);snow*=ss(low,line-160,line+160)
        band=.5+.5*np.sin((tz+.22*TX+14*fbm(TX,TY,170,3,2))/7.5)
        rock=warm*(1+.34*m1+.16*m2+.20*(band-.5))[...,None]*mix(np.array([.90,.98,1.08],'f4'),np.array([1.09,1.0,.90],'f4'),ss(w,-.5,.6)[...,None])
        veg=(1-ss(low,line-700,line-250))*(1-ss(sl,.75,1.1));wood=(1-ss(tz+220*m1,line-1100,line-700))*ss(fbm(TX,TY,420,4,1),-.35,.1);green=mix(GRASS,WOOD,wood[...,None])*(1+.3*m1)[...,None]
        rock=mix(np.clip(rock,.02,.5),np.clip(green,.008,.4),veg[...,None]);ice=np.array([.845,.875,.905],'f4')*(1+.035*fbm(TX,TY,55,4,4))[...,None];col=mix(rock,ice,snow[...,None])
        c=slice(1,-1);col=col[c,c];n3=n3[c,c];snow=snow[c,c]
        mm=np.linspace(0,n-1,t,dtype='f4');MX,MY=np.meshgrid(1+(np.arange(t,dtype='f4')+.5)*(n-1)/t,1+(np.arange(t,dtype='f4')+.5)*(n-1)/t);NN=unit(cv2.remap(N.astype('f4'),MX,MY,cv2.INTER_LINEAR))
        tt=unit(np.stack([NN[...,2],0*NN[...,2],-NN[...,0]],-1));bb=np.cross(NN,tt);ts=np.stack([(n3*tt).sum(-1),(n3*bb).sum(-1),np.maximum((n3*NN).sum(-1),.05)],-1)
        mesh=T.add(yu(P)*U,yu(N),UV,idx if v else tri(n+2,n+2));T.draw(mesh,rough=1,color=T.rgb8(np.clip(col,0,1)**(1/2.2)),normal=T.rgb8(unit(ts)*.5+.5),finish=T.rgb8(cv2.resize(.86-.24*snow,(t//2,t//2),interpolation=cv2.INTER_AREA)))
    # beyond the map: the edge carried far out and down into the haze
    a=np.linspace(0,1,257);ex=np.concatenate([x0+a*LX,np.full(257,x0+LX),x0+LX-a*LX,np.full(257,x0)]);ey=np.concatenate([np.full(257,y0),y0+a*LY,np.full(257,y0+LY),y0+LY-a*LY]);mx,my=x0+LX/2,y0+LY/2
    k=np.array([.999,1.15,1.5,2.4,5.])[:,None];lo=float(np.percentile(h,4));EX=mx+(ex-mx)*k;EY=my+(ey-my)*k;ez=source(h,ex[None],ey[None]);f=np.array([0,.35,.7,1,1.])[:,None]
    EZ=mix(ez,lo,f)+fbm(EX.astype('f4'),EY.astype('f4'),2600,4,2)*420*np.array([0,.8,1,1,.3])[:,None]-np.array([30,0,0,0,0])[:,None];EP=np.stack([EX,EY,EZ-Z0],-1);EN=np.zeros_like(EP);EN[...,2]=1
    T.draw(T.add(yu(EP)*U,yu(EN),np.zeros(EP.shape[:2]+(2,)),np.concatenate([tri(*EP.shape[:2]),tri(*EP.shape[:2]).reshape(-1,3)[:,::-1].ravel()])),albedo=(.16,.18,.17),rough=.9)
    print('tiles',len(tiles),'fine',sum(t[3] for t in tiles),'smallest',min(t[2] for t in tiles),'m')
    gains=[1.]*len(JOB['frames'])
    if FT:gains=bs_footage.exposure(JOB)
    C=lambda i:(lambda r:camera(np.array([r[0],r[1],r[2]-Z0])*U,r[3:6],r[6:9],r[9]))(between(cam,i))
    el=math.degrees(math.asin(np.clip(sun[2],-1,1)));am=1/max(math.sin(math.radians(max(el,1.5))),.03);tr=np.exp(-np.array([.040,.088,.205])*am*.62)  # thin high air: warmer when low
    T.write(PATH,JOB['frames'],C,None,[*yu(sun),*(tr*float(PRM.get('sun',1.))),float(PRM.get('exposure',1.)),55/max(1,float(PRM.get('haze_km',55))),float(PRM.get('cirrus',0.)),max(0,float(cam[0,2])),float((np.percentile(B,12)-Z0)*U),JOB['spp'],float(PRM.get('mist',.5)),0.,*gains])

# ---------- the Earth from space ----------
def air(cam,D,sun):  # light scattered towards the lens and how much the air hides, Earth radius 1; D = view rays (n,3)
    HR,HM,TOP=.0016,.0006,1.0125;BR=np.array([5.8,13.5,33.1],'f4')*5.1*.80;BM=4.*1.6  # air a little deeper than real, so that it reads at video size
    D=D.astype('f4');c=cam.astype('f4');b=(D@c);cc=float(c@c);q=b*b-(cc-TOP*TOP);hit=(q>0)&(b<0);L=np.zeros((len(D),3),'f4');A=np.zeros(len(D),'f4')
    if not hit.any():return L,A
    d=D[hit];b=b[hit];q=np.sqrt(q[hit]);t0=np.maximum(-b-q,0);t1=-b+q;g=b*b-(cc-1);t1=np.where((g>0),-b-np.sqrt(np.maximum(g,0)),t1);n=28;tr=np.zeros((len(d),2),'f4');S=np.zeros((len(d),2,3),'f4');dt=(t1-t0)/n
    for i in range(n):
        P=c+d*(t0+(i+.5)*dt)[:,None];r=np.sqrt((P*P).sum(1));h=np.maximum(r-1,0);dr,dm=np.exp(-h/HR)*dt,np.exp(-h/HM)*dt
        mu=(P@sun.astype('f4'))/r;o=0;l=np.where(mu>0,.13/(mu+.13)*.35,.30)  # way out towards the sun
        shade=np.sqrt(np.maximum(1-mu*mu,0))*r;dark=np.where(mu<0,ss(shade,1-.0025,1+.0025),1.)
        for j in range(6):
            Q=P+sun.astype('f4')*(l*((j+.5)/6)**2)[:,None];w=l*(2*j+1)/36;o=o+np.exp(-np.maximum(np.sqrt((Q*Q).sum(1))-1,0)/HR)*w
        tau=(tr[:,:1]+dr[:,None]/2+o[:,None])*BR+(tr[:,1:]+dm[:,None]/2+o[:,None]*.2)*BM;T=np.exp(-tau)*dark[:,None];S[:,0]+=T*dr[:,None];S[:,1]+=T*dm[:,None];tr[:,0]+=dr;tr[:,1]+=dm
    m=d@sun.astype('f4');pr=.0597*(1+m*m);pm=.0796*(1-.58)/(1+.58-1.52*m)**1.5
    L[hit]=S[:,0]*BR*pr[:,None]+S[:,1]*BM*pm[:,None];A[hit]=1-np.exp(-(tr[:,0]*BR[1]+tr[:,1]*BM));return L,A

def earth():
    kit=os.path.join(JOB['skill'],'kit','earth');T=Take();pl=place();lat,lon=math.radians(float(pl.get('lat',28))),math.radians(float(pl.get('lon',87)));R=10.
    big=W>1000;ew=8192 if big else 4096
    def load(n,flag,w):
        im=cv2.imdecode(np.fromfile(os.path.join(kit,n),'u1'),flag);return cv2.resize(im,(w,w//2),interpolation=cv2.INTER_CUBIC if im.shape[1]<w else cv2.INTER_AREA)
    cf=(JOB.get('cache') or PATH)+'_earth.npz'
    if os.path.exists(cf):Z=np.load(cf);col,fin,cl=Z['a'],Z['b'],Z['c']
    else:
        e=load('earth.jpg',cv2.IMREAD_COLOR,ew)[...,::-1].astype('f4')/255;c=load('clouds.jpg',cv2.IMREAD_GRAYSCALE,ew).astype('f4')/255
        # grain below the size of the source pictures: torn cloud edges, uneven ground. px = pixels at the equator
        X,Y=np.meshgrid(np.arange(ew,dtype='f4'),np.arange(ew//2,dtype='f4'));k=ew/8192;n1=fbm(X,Y,46*k,5,1,.62);warpx=cv2.remap(c,X+9*k*n1,Y+9*k*fbm(X,Y,40*k,4,3,.6),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        c=np.clip(warpx+(.55*n1)*np.sqrt(np.clip(warpx,0,1))*(1-.75*warpx),0,1);c=np.clip((c-.10)/.80,0,1)**1.25*.96
        sea=ss(e[...,2]-np.maximum(e[...,0],e[...,1]*.92),.015,.07);e=e*(1+(1-sea)*.10*n1)[...,None]
        lin=e**2.2;g=lin@np.array([.3,.6,.1],'f4');lin=mix(g[...,None],lin,mix(1.05,.82,sea)[...,None])*mix(1.15,.85,sea)[...,None];col=(np.clip(lin,0,1)**(1/2.2)*255+.5).astype('u1')
        fin=cv2.resize(((.92-.50*sea)*255).astype('u1'),(ew//4,ew//8),interpolation=cv2.INTER_AREA);c=c*min(1,float(PRM.get('clouds',.85))/.85);cl=(c*255+.5).astype('u1');np.savez(cf,a=col,b=fin,c=cl)
    nu,nv=721,361;lo,la=np.meshgrid(np.linspace(-math.pi,math.pi,nu),np.linspace(math.pi/2,-math.pi/2,nv));N=np.stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)],-1);UV=np.stack([(lo+math.pi)/6.283185307,(math.pi/2-la)/math.pi],-1);ix=tri(nv,nu)
    T.draw(T.add(yu(N)*R,yu(N),UV,ix),color=T.rgb8(col),finish=T.rgb8(fin),rough=1);T.draw(T.add(yu(N)*R*1.0014,yu(N),UV,ix),albedo=(.86,.87,.88),rough=.95,alpha=T.rgb8(cl))
    rng=np.random.default_rng(5);px=36/30/W
    for k,(cnt,b,tint) in enumerate(((1500,.10,(1,.95,.9)),(1100,.22,(.85,.92,1)),(420,.55,(1,.9,.78)),(170,1.3,(.8,.9,1)),(45,3.5,(1,1,1)))):  # faint stars, one or two pixels each
        c=unit(rng.standard_normal((cnt,3)));a=unit(np.cross(c,[.3,.5,.81]));e=np.cross(c,a);w=(1.0+.12*k)*px*.8;P=np.stack([c+w*(i*a+j*e) for i,j in((-1,-1),(1,-1),(1,1),(-1,1))],1)*4000;i=np.arange(cnt)[:,None]*4
        T.draw(T.add(yu(P),yu(np.repeat(-c[:,None],4,1)),np.zeros((cnt,4,2)),np.concatenate([i,i+2,i+1,i,i+3,i+2],1).ravel()),albedo=(0,0,0),glow=np.array(tint)*b*float(PRM.get('stars',1.)))
    # the same camera and sun as the Blender scene: leaves from the place, tilts up to the edge, hangs in space
    dur=max(JOB['dur'],.1);RE=6.371;hd=PRM.get('heading_deg');hd=math.radians(float(pl.get('heading_deg',0) if hd is None else hd));a0,a1=float(PRM.get('start_km',1500))/1000,float(PRM.get('end_km',24000))/1000;dr=float(PRM.get('drift',.5))
    P0=np.array([math.cos(lat)*math.cos(lon),math.cos(lat)*math.sin(lon),math.sin(lat)]);N0=np.array([-math.sin(lat)*math.cos(lon),-math.sin(lat)*math.sin(lon),math.cos(lat)]);E0=unit(np.cross(N0,P0));UP=unit(N0*math.cos(hd)+E0*math.sin(hd));RT=unit(np.cross(-P0,UP))
    sa=math.radians(float(PRM.get('sun_side_deg',52)));sun=unit(P0*math.cos(sa)+(RT*-.82+UP*.57)*math.sin(sa))
    def pose(f):
        q=min(1,max(0,f/FPS/dur));e=1-(1-q)**1.7;alt=a0*(a1/a0)**e;tilt=float(ss(q,0,.75));p=P0*(RE+alt)+RT*(alt*.10*tilt)-UP*(alt*.42*tilt*(1-.55*float(ss(q,.5,1))))
        aim=UP*(RE*(.95*tilt*(1-float(ss(q,.35,1))))+(RE+alt)*.10*dr*float(ss(q,.5,1)))+RT*((RE+alt)*.10*dr*float(ss(q,.45,1)));fw=unit(aim-p);rt=unit(np.cross(fw,UP));return p/RE,fw,np.cross(rt,fw),26+6*float(ss(q,.3,1))
    cards={}
    for f in JOB['frames']:
        p,fw,up,lens=pose(f);r=np.cross(fw,up);tx=18/lens*1.02;ty=tx*H/W
        def rays(w,h):gx,gy=np.meshgrid(((np.arange(w)+.5)/w*2-1)*tx,(1-(np.arange(h)+.5)/h*2)*ty);return unit((fw+gx[...,None]*r+gy[...,None]*up).reshape(-1,3))
        w,h=W//4,H//4;L,A=air(p,rays(w,h),sun);L=cv2.resize(L.reshape(h,w,3),(W,H),interpolation=cv2.INTER_LINEAR);A=cv2.resize(A.reshape(h,w),(W,H),interpolation=cv2.INTER_LINEAR)
        D=rays(W,H);b=D@p;c=np.sqrt(np.maximum(p@p-b*b,0)).reshape(H,W);o=(c>=1.02)|(D@p>0).reshape(H,W);L[o]=0;A[o]=0;m=(c>.93)&~o;l,a=air(p,D[m.ravel()],sun);L[m]=l;A[m]=a
        a=np.maximum(np.clip(A,0,1),np.clip(L.max(-1)/6,0,1));E=L/np.maximum(a,1/255)[...,None]*10.;pk=max(float(E.max()),1e-6);q=.02;C=p*R
        cr=[C+q*(fw+i*tx*r+j*ty*up) for j,i in((1,-1),(1,1),(-1,-1),(-1,1))];mesh=T.add(yu(np.array(cr)),yu(np.repeat(-fw[None],4,0)),np.array([[0,0],[1,0],[0,1],[1,1.]]),np.array([0,2,3,0,3,1]))
        k=len(T.obj);T.draw(mesh,albedo=(0,0,0),glow=(pk,)*3,light=T.rgb8((E/pk)**(1/2.2)),alpha=T.rgb8(a));cards[f]=T.obj.pop(k)
    def C(i):p,fw,up,lens=pose(math.floor(i+.5));return camera(p*R,fw,up,lens)
    T.write(PATH,JOB['frames'],C,lambda f:T.obj+[cards[f]],[*yu(sun),float(PRM.get('exposure',1.)),JOB['spp']])

if MODE=='prepare':
    def film():import bs_film;bs_film.write(PATH)
    t=time.time();{'hand':film,'eye':film,'stars':film,'mountain':mountain,'earth':earth}.get(SHOT['scene'],lambda:open(PATH,'wb').close())()  # other scenes need no data file
    print('prepared',len(JOB['frames']),'frames,',round(os.path.getsize(PATH)/1e6),'MB in',round(time.time()-t,1),'s')
elif MODE=='pictures':
    film=None
    if SHOT.get('from_footage') and SHOT['scene']=='mountain':import bs_footage;film=bs_footage.Film(JOB)
    for f in JOB['frames']:
        a=np.fromfile(os.path.join(PATH,'f%d.png'%f),'u1');im=cv2.imdecode(a,cv2.IMREAD_COLOR)
        if im is None:sys.exit('No picture for frame %d'%f)
        if film:im=film.over(im,f)
        done,b=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,95]);o=os.path.join(JOB['out'],'%04d.jpg'%f);b.tofile(o+'.part');os.replace(o+'.part',o)
