# scenes/car.py - moody wet night highway, 1970 Nova SS (models/car.glb), one 10 s tracking shot.
# params (film.json "params", all optional):
#   paint      [r,g,b] linear RGB body paint colour (default deep candy red)
#   lamp_w     streetlamp point-light power in watts (default 2400)
#   fog        world haze density (default 0.0024)
# Everything is a pure function of time t: any frame can be drawn alone, in any order.
import os,sys;sys.dont_write_bytecode=True;exec(open(os.environ.get('H3D_COMMON') or os.path.join(os.path.dirname(os.path.abspath(__file__)),'common.py'),encoding='utf-8').read())
import bmesh
MODEL=os.path.join(PROJ,'models','car.glb');PTEX=os.path.join(PROJ,'tex')
PAINT=tuple(PRM.get('paint',(0.23,0.014,0.020)));LAMP_W=float(PRM.get('lamp_w',2400.0));FOG=float(PRM.get('fog',0.0024))

# ------------------------------------------------------------------ helpers
def setin(m,k,v):
    if k in m.B.inputs:m.put(m.B.inputs[k],v)
def grey(m,v):
    c=m.n('CombineColor')
    for i in ('Red','Green','Blue'):m.L.new(v,c.inputs[i])
    return c.outputs[0]
def mesh_new(name,Vv,Ff,Mm,mats,smooth=True):
    me=bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float,p)) for p in Vv],[],[tuple(f) for f in Ff]);me.update()
    for mt in mats:me.materials.append(getattr(mt,'m',mt))
    if Mm:me.polygons.foreach_set('material_index',np.asarray(Mm,dtype=np.int32))
    if smooth:me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool))
    me.update();return me
def add_box(Vv,Ff,Mm,c,s,mi=0):
    b=len(Vv);cx,cy,cz=c;sx,sy,sz=s
    for dz in (-.5,.5):
        for dy in (-.5,.5):
            for dx in (-.5,.5):Vv.append((cx+dx*sx,cy+dy*sy,cz+dz*sz))
    for q in ((0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)):Ff.append(tuple(b+i for i in q));Mm.append(mi)
def add_cyl(Vv,Ff,Mm,p0,p1,r,n=10,mi=0,r1=None):
    p0=np.array(p0,float);p1=np.array(p1,float);ax=p1-p0;ax/=np.linalg.norm(ax)
    ref=np.array([0,0,1.0]) if abs(ax[2])<0.9 else np.array([1.0,0,0])
    e1=np.cross(ax,ref);e1/=np.linalg.norm(e1);e2=np.cross(ax,e1);r1=r if r1 is None else r1
    b=len(Vv)
    for k in range(n):
        a=2*np.pi*k/n;d=np.cos(a)*e1+np.sin(a)*e2
        Vv.append(tuple(p0+r*d));Vv.append(tuple(p1+r1*d))
    for k in range(n):
        a=b+2*k;c=b+2*((k+1)%n);Ff.append((a,c,c+1,a+1));Mm.append(mi)
    Ff.append(tuple(b+2*k for k in range(n))[::-1]);Mm.append(mi)
    Ff.append(tuple(b+2*k+1 for k in range(n)));Mm.append(mi)
def add_cone(Vv,Ff,Mm,z0,z1,r,n=7,mi=0):
    b=len(Vv);Vv.append((0,0,z1))
    for k in range(n):
        a=2*np.pi*k/n;Vv.append((r*np.cos(a),r*np.sin(a),z0))
    for k in range(n):Ff.append((b,b+1+k,b+1+(k+1)%n));Mm.append(mi)
def inst(mesh,name,loc,rz_rot=0.0):
    o=bpy.data.objects.new(name,mesh);link(o);o.location=loc;o.rotation_euler=(0,0,rz_rot);return o

# ------------------------------------------------------------------ road geometry
LANE_X=1.8;WHEEL_R=0.3895;HALF=6.4
def road_wave(y):return 0.006*np.sin(y*0.07)+0.004*np.sin(y*0.19+0.7)
def rz(x,y):return -0.036*(np.asarray(x)/HALF)**2+road_wave(y)+0.0012*np.sin(np.asarray(x)*2.3+np.asarray(y)*1.7)
def gz(x,y):
    d=np.clip(np.abs(x)-HALF,0,None)
    return rz(np.sign(x)*HALF,y)+np.minimum(0.075*d,1.3)+0.22*np.sin(x*0.33)*np.cos(y*0.085)*ss(d,0,8)
def gnd(x,y):return np.where(np.abs(x)<=HALF,rz(np.clip(x,-HALF,HALF),y),gz(x,y))

# ------------------------------------------------------------------ materials: environment
def mat_road():
    m=M_('wet_asphalt');co=m.n('NewGeometry').outputs['Position']
    ca=m.img(os.path.join(PTEX,'asphalt_02_col.jpg'),m.vec(co,(1/7.5,1/7.5,0))).outputs[0]
    cb=m.img(os.path.join(PTEX,'asphalt_04_col.jpg'),m.vec(co,(1/2.3,1/2.3,0),(3.1,7.7,0))).outputs[0]
    base=m.mix(m.rng(m.noise(co,0.11,4,0.6),0.36,0.64,0.0,1.0),ca,cb)
    sep=m.n('SeparateXYZ');m.L.new(co,sep.inputs[0]);xs=sep.outputs[0]
    # standing water: noise stretched along Y -> long puddles
    puddle=m.rng(m.noise(m.vec(co,(0.20,0.052,0)),1.0,4,0.55,0.35),0.50,0.62,0.0,1.0)
    ruts=None
    for xc in (0.95,2.65,-0.95,-2.65):
        r=m.rng(m.math('ABSOLUTE',m.math('SUBTRACT',xs,xc)),0.0,0.36,1.0,0.0)
        ruts=r if ruts is None else m.math('ADD',ruts,r)
    streak=m.rng(m.noise(m.vec(co,(0.33,0.03,0)),1.0,3,0.5),0.40,0.62,0.0,0.32)
    wet=m.math('MINIMUM',m.math('ADD',m.math('ADD',puddle,m.math('MULTIPLY',ruts,0.40)),streak),1.0)
    g=m.n('SeparateColor');m.L.new(m.img(os.path.join(PTEX,'asphalt_02_rgh.jpg'),m.vec(co,(1/5.0,1/5.0,0)),data=True).outputs[0],g.inputs[0])
    dry=m.math('ADD',m.math('MULTIPLY',g.outputs[1],0.50),0.30)
    rough=m.math('ADD',m.math('MULTIPLY',m.math('SUBTRACT',1.0,wet),dry),m.math('MULTIPLY',wet,0.035))
    m.L.new(rough,m.B.inputs['Roughness'])
    tone=m.math('MULTIPLY',m.rng(wet,0.0,1.0,1.0,0.40),0.44)
    m.L.new(m.mix(1.0,base,grey(m,tone),'MULTIPLY'),m.B.inputs['Base Color'])
    m.B.inputs['Metallic'].default_value=0.0;m.B.inputs['IOR'].default_value=1.45
    setin(m,'Specular IOR Level',0.6);m.L.new(m.math('MULTIPLY',wet,0.85),m.B.inputs['Coat Weight']);setin(m,'Coat Roughness',0.03);setin(m,'Coat IOR',1.33)
    dsp=m.img(os.path.join(PTEX,'asphalt_02_dsp.jpg'),m.vec(co,(1/5.0,1/5.0,0)),data=True).outputs[0]
    h=m.math('ADD',dsp,m.math('MULTIPLY',m.noise(co,38.0,3,0.55),0.22))
    b=m.n('Bump');m.L.new(m.math('MULTIPLY',h,m.math('SUBTRACT',1.0,m.math('MULTIPLY',wet,0.92))),b.inputs['Height']);b.inputs['Distance'].default_value=0.022;b.inputs['Strength'].default_value=0.55
    m.L.new(b.outputs['Normal'],m.B.inputs['Normal']);return m

def mat_verge():
    m=M_('verge');co=m.n('NewGeometry').outputs['Position']
    col=m.mix(m.rng(m.noise(co,0.25,5,0.6),0.38,0.62,0,1),(0.018,0.022,0.011,1),(0.040,0.036,0.022,1))
    col=m.mix(m.rng(m.noise(co,6.5,4,0.65),0.42,0.7,0,1),col,(0.009,0.013,0.008,1))
    m.L.new(col,m.B.inputs['Base Color']);setin(m,'Roughness',0.86);setin(m,'Specular IOR Level',0.35)
    m.bump(m.noise(co,9.0,4,0.6),0.035,0.6);return m

def mat_paint(colr):
    m=M_(f'paint_{len(colr)}');co=m.n('NewGeometry').outputs['Position']
    wear=m.rng(m.noise(co,1.15,6,0.68,0.2),0.30,0.60,0.0,1.0)
    m.L.new(m.mix(wear,(*colr,1),(0.030,0.030,0.028,1)),m.B.inputs['Base Color'])
    m.L.new(m.rng(m.noise(co,2.6,4,0.6),0.35,0.65,0.20,0.50),m.B.inputs['Roughness'])
    setin(m,'Specular IOR Level',0.5);m.L.new(m.math('MULTIPLY',wear,0.55),m.B.inputs['Coat Weight']);setin(m,'Coat Roughness',0.04);return m

def mat_rail():
    m=M_('galvanized');co=m.n('NewGeometry').outputs['Position']
    streak=m.noise(m.vec(co,(3.0,0.15,3.0)),1.0,5,0.6)
    m.L.new(m.mix(m.rng(streak,0.35,0.65,0,1),(0.30,0.32,0.35,1),(0.16,0.16,0.17,1)),m.B.inputs['Base Color'])
    setin(m,'Metallic',0.95);m.L.new(m.rng(streak,0.3,0.7,0.26,0.5),m.B.inputs['Roughness']);m.bump(streak,0.004,0.4);return m

def mat_simple(name,col,rough,metal=0.0,coat=0.0,cr=0.1):
    m=M_(name);m.B.inputs['Base Color'].default_value=(*col,1);setin(m,'Roughness',rough);setin(m,'Metallic',metal)
    if coat:setin(m,'Coat Weight',coat);setin(m,'Coat Roughness',cr)
    return m

def mat_pine():
    m=M_('pine');co=m.n('NewGeometry').outputs['Position']
    col=m.mix(m.rng(m.noise(co,0.6,5,0.6),0.35,0.65,0,1),(0.007,0.015,0.008,1),(0.022,0.038,0.016,1))
    m.L.new(col,m.B.inputs['Base Color']);setin(m,'Roughness',0.82);setin(m,'Specular IOR Level',0.3);m.bump(m.noise(co,7.0,4,0.65),0.05,0.7);return m

# ------------------------------------------------------------------ world, shaft of light, haze
def build_world():
    w=bpy.data.worlds.new('night');S.world=w;w.use_nodes=True;nt=w.node_tree
    bg=nt.nodes['Background'];out=nt.nodes['World Output']
    tc=nt.nodes.new('ShaderNodeTexCoord');sp=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(tc.outputs['Generated'],sp.inputs[0])
    mr=nt.nodes.new('ShaderNodeMapRange');mr.inputs[1].default_value=0.0;mr.inputs[2].default_value=0.55;nt.links.new(sp.outputs[2],mr.inputs[0])
    rp=nt.nodes.new('ShaderNodeValToRGB');e=rp.color_ramp.elements
    e[0].position=0.0;e[0].color=(0.070,0.046,0.030,1);e[1].position=1.0;e[1].color=(0.004,0.006,0.014,1)
    for p,c in ((0.10,(0.030,0.028,0.032,1)),(0.42,(0.011,0.014,0.026,1))):
        q=e.new(p);q.color=c
    nt.links.new(mr.outputs[0],rp.inputs[0]);nt.links.new(rp.outputs[0],bg.inputs['Color']);bg.inputs['Strength'].default_value=1.0
    vs=nt.nodes.new('ShaderNodeVolumeScatter');vs.inputs['Color'].default_value=(0.72,0.80,0.95,1);vs.inputs['Density'].default_value=FOG;vs.inputs['Anisotropy'].default_value=0.42
    nt.links.new(vs.outputs[0],out.inputs['Volume'])

build_world()
m_road=mat_road();m_verge=mat_verge();m_rail=mat_rail();m_pine=mat_pine()
m_yellow=mat_paint((0.62,0.40,0.045));m_white=mat_paint((0.58,0.58,0.55))
m_post=mat_simple('post',(0.05,0.043,0.035),0.72)
m_pole=mat_simple('pole_steel',(0.14,0.15,0.16),0.42,0.9)
m_lens=M_('lamp_lens').emit((1.0,0.60,0.30,1),90.0)
m_amber=M_('stud_amber').emit((1.0,0.52,0.12,1),9.0)
m_tuft=mat_simple('tuft',(0.024,0.034,0.014),0.7)

# ------------------------------------------------------------------ road, lines, studs
ys=np.arange(-296.0,52.4,0.5);xs=np.linspace(-HALF,HALF,53);X,Y=np.meshgrid(xs,ys);grid('road',X,Y,rz(X,Y),m_road.m)
def strip(name,x0,x1,mat):
    yy=np.arange(-296.0,52.4,1.0);xx=np.array([x0,x1]);XX,YY=np.meshgrid(xx,yy);return grid(name,XX,YY,rz(XX,YY)+0.007,mat.m)
strip('line_yl',-0.16,-0.05,m_yellow);strip('line_yr',0.05,0.16,m_yellow)
strip('line_wl',-3.64,-3.50,m_white);strip('line_wr',3.50,3.64,m_white)

def stud_mesh():
    Vv=[];Ff=[];Mm=[];add_box(Vv,Ff,Mm,(0,0,0.14),(1.0,1.0,0.28))
    return mesh_new('stud',Vv,Ff,Mm,[m_amber],False)
ys_st=np.arange(46.0,-290.0,-13.0)
scatter(stud_mesh(),np.stack([np.zeros(len(ys_st)),ys_st,rz(np.zeros(len(ys_st)),ys_st)+0.004],1),np.full(len(ys_st),0.12),lean=0.0)
scatter(stud_mesh(),np.stack([np.full(len(ys_st),4.05),ys_st+5,rz(np.full(len(ys_st),4.05),ys_st+5)+0.004],1),np.full(len(ys_st),0.11),lean=0.0)

# ------------------------------------------------------------------ verges, grass tufts, trees
gy=np.arange(-298.0,52.4,2.5);gx=np.r_[np.linspace(HALF,13,14),np.linspace(15,80,24)]
for sgn,nm in ((1,'R'),(-1,'L')):
    sxg=gx if sgn>0 else (-gx)[::-1]
    GX,GY=np.meshgrid(sxg,gy);grid('verge'+nm,GX,GY,gz(GX,GY)-0.01,m_verge.m)

def tuft_mesh():
    Vv=[];Ff=[];Mm=[]
    for k in range(3):
        a=math.radians(k*60);d=np.array([math.cos(a),math.sin(a),0]);p=np.array([-math.sin(a),math.cos(a),0]);lean=np.array([0.25*math.cos(a*2.1),0.25*math.sin(a*2.1),0]);b=len(Vv)
        for z,wd,o in ((0,0.20,0),(0.55,0.15,lean*0.5),(1.0,0.0,lean)):
            Vv.append(tuple(-wd*p+np.array([0,0,z])+o));Vv.append(tuple(wd*p+np.array([0,0,z])+o))
        Ff.append((b,b+1,b+3,b+2));Mm.append(0);Ff.append((b+2,b+3,b+5,b+4));Mm.append(0)
    return mesh_new('tuft',Vv,Ff,Mm,[m_tuft],False)
rn=np.random.default_rng(23)
nt_=520;side=rn.choice([-1,1],nt_,p=[0.42,0.58]);tx=side*rn.uniform(5.95,9.4,nt_);ty=rn.uniform(-292,46,nt_)
scatter(tuft_mesh(),np.stack([tx,ty,gnd(tx,ty)-0.01],1),rn.uniform(0.24,0.48,nt_),lean=0.22)

def tree_mesh():
    Vv=[];Ff=[];Mm=[];add_cyl(Vv,Ff,Mm,(0,0,0.0),(0,0,0.26),0.024,6);add_cone(Vv,Ff,Mm,0.13,0.52,0.25,7);add_cone(Vv,Ff,Mm,0.32,0.71,0.19,7);add_cone(Vv,Ff,Mm,0.50,0.87,0.135,7);add_cone(Vv,Ff,Mm,0.68,1.0,0.08,7)
    return mesh_new('pine_unit',Vv,Ff,Mm,[m_pine],True)
tm=tree_mesh()
def plant_trees(rng_,n,xr,yr,sr,seed_shift=0):
    sd=rn.choice([-1,1],n);px=sd*rng_.uniform(xr[0],xr[1],n);py=rng_.uniform(yr[0],yr[1],n)
    return scatter(tm,np.stack([px,py,gz(px,py)-0.08],1),rng_.uniform(sr[0],sr[1],n),lean=0.045)
plant_trees(np.random.default_rng(41),120,(14.0,42.0),(-288,44),(5.5,11.0))
plant_trees(np.random.default_rng(42),150,(-46.0,-9.2),(-288,44),(5.5,12.0))
plant_trees(np.random.default_rng(43),110,(-95.0,-48.0),(-288,30),(9.0,17.0))
plant_trees(np.random.default_rng(44),70,(48.0,95.0),(-288,30),(9.0,16.0))

# ------------------------------------------------------------------ left guardrail + posts
def build_rail():
    prof=np.array([(0.0,0.39),(0.065,0.44),(0.022,0.495),(0.092,0.55),(0.022,0.605),(0.065,0.66),(0.0,0.71)])
    yy=np.arange(-292.0,48.4,1.0);DX=prof[:,0][None,:];DZ=prof[:,1][None,:];YY=np.repeat(yy[:,None],len(prof),1)
    XX=-5.80+DX+0*YY;grid('guardrail',XX,YY,rz(-HALF,YY)+DZ,m_rail.m)
    py=np.arange(-290.0,46.4,4.0);n=len(py)
    Vv=[];Ff=[];Mm=[];add_box(Vv,Ff,Mm,(0,0,0.5),(0.15,0.15,1.0))
    post=mesh_new('post_unit',Vv,Ff,Mm,[m_post],False)
    scatter(post,np.stack([np.full(n,-5.86),py,rz(-HALF,py)-0.02],1),np.full(n,0.80),lean=0.006)
build_rail()

# ------------------------------------------------------------------ streetlamps (14, staggered) + sodium point lights
def lamp_mesh():
    Vv=[];Ff=[];Mm=[]
    add_cyl(Vv,Ff,Mm,(0,0,0),(0,0,0.55),0.19,10,0);add_cyl(Vv,Ff,Mm,(0,0,0.5),(0,0,9.35),0.095,10,0)
    add_cyl(Vv,Ff,Mm,(0,0,9.30),(2.75,0,9.95),0.07,8,0);add_box(Vv,Ff,Mm,(2.75,0,9.94),(0.98,0.40,0.16),0);add_box(Vv,Ff,Mm,(2.75,0,9.84),(0.74,0.30,0.04),1)
    return mesh_new('lamp_unit',Vv,Ff,Mm,[m_pole,m_lens],True)
lm=lamp_mesh()
def point_light(name,loc,energy,color,radius):
    l=bpy.data.lights.new(name,'POINT');l.energy=energy;l.color=color;l.shadow_soft_size=radius
    o=bpy.data.objects.new(name,l);link(o);o.location=loc;return o
LAMPS=[(-7.0,y,0.0) for y in (34,-12,-58,-104,-150,-196,-242)]+[(7.0,y,math.pi) for y in (20,-26,-72,-118,-164,-210,-256)]
for i,(lx,ly,rot) in enumerate(LAMPS):
    inst(lm,f'lamp_{i}',(lx,ly,gz(lx,ly)-0.05),rot)
    hx=lx+(2.75 if rot==0.0 else -2.75)
    point_light(f'lampL_{i}',(hx,ly,9.62),LAMP_W,(1.0,0.60,0.32),0.30)

# ------------------------------------------------------------------ sun/moon rim + ambient
sun=bpy.data.lights.new('sky_rim','SUN');sun.energy=0.07;sun.color=(0.52,0.66,1.0);sun.angle=math.radians(6.0)
so=link(bpy.data.objects.new('sky_rim',sun));so.rotation_euler=V((0.30,0.55,-0.78)).to_track_quat('-Z','Y').to_euler()

# ------------------------------------------------------------------ car: import, materials, dressing
def imgnode(m,im,vec):
    n=m.n('TexImage');n.image=im;n.extension='REPEAT';m.L.new(vec,n.inputs[0]);return n
def tex_uv(m):
    tc=m.n('TexCoord');s=m.n('SeparateXYZ');m.L.new(tc.outputs['UV'],s.inputs[0]);return tc.outputs['UV'],s
def car_materials(IMC,IMR):
    M={}
    # body: deep metallic candy paint + clearcoat (Object coords so the flake stays glued to the panels)
    m=M_('car_paint');tco=m.n('TexCoord');co=tco.outputs['Object']
    flake=m.noise(co,3.2,3,0.55);m.L.new(m.mix(m.rng(flake,0.3,0.7,0,1),(*PAINT,1),(PAINT[0]*1.45,PAINT[1]*1.6+0.004,PAINT[2]*1.5,1)),m.B.inputs['Base Color'])
    m.L.new(m.rng(m.noise(co,55.0,2,0.5),0.3,0.7,0.24,0.33),m.B.inputs['Roughness'])
    m.L.new(m.rng(flake,0.3,0.7,0.80,0.92),m.B.inputs['Metallic']);setin(m,'IOR',1.5);setin(m,'Specular IOR Level',0.55)
    setin(m,'Coat Weight',1.0);setin(m,'Coat Roughness',0.022);setin(m,'Coat IOR',1.5);M['paint']=m
    # dark tinted glass: near-black dielectric, razor sharp reflections
    m=M_('car_glass');m.B.inputs['Base Color'].default_value=(0.006,0.008,0.012,1);setin(m,'Metallic',0.0);setin(m,'Roughness',0.022);setin(m,'IOR',1.55);setin(m,'Specular IOR Level',0.85);setin(m,'Coat Weight',1.0);setin(m,'Coat Roughness',0.012);M['glass']=m
    # chrome trim, bumpers, hubcaps
    m=M_('car_chrome');tco=m.n('TexCoord');co=tco.outputs['Object'];m.B.inputs['Base Color'].default_value=(0.86,0.88,0.91,1);setin(m,'Metallic',1.0)
    m.L.new(m.rng(m.noise(co,9.0,3,0.5),0.3,0.7,0.045,0.14),m.B.inputs['Roughness']);M['chrome']=m
    # steel wheels / dark inner parts: dark candy steel
    m=M_('car_rim');tco=m.n('TexCoord');co=tco.outputs['Object'];m.B.inputs['Base Color'].default_value=(0.13,0.016,0.018,1);setin(m,'Metallic',0.8)
    m.L.new(m.rng(m.noise(co,4.0,3,0.5),0.3,0.7,0.28,0.42),m.B.inputs['Roughness']);setin(m,'Coat Weight',0.7);setin(m,'Coat Roughness',0.06);M['rim']=m
    # tyres: wet rubber
    m=M_('car_tire');tco=m.n('TexCoord');co=tco.outputs['Object'];m.B.inputs['Base Color'].default_value=(0.012,0.012,0.013,1);setin(m,'Roughness',0.58);setin(m,'Specular IOR Level',0.5);setin(m,'Coat Weight',0.22);setin(m,'Coat Roughness',0.18)
    m.bump(m.noise(co,26.0,4,0.6),0.0018,0.5);M['tire']=m
    # underside / inner panels
    m=M_('car_under');m.B.inputs['Base Color'].default_value=(0.032,0.032,0.036,1);setin(m,'Metallic',0.5);setin(m,'Roughness',0.58);M['lgrey']=m
    # front fascia photo + emissive headlight lenses (UV discs)
    m=M_('car_front');uv,sp=tex_uv(m);tx=imgnode(m,IMC,uv);m.L.new(tx.outputs[0],m.B.inputs['Base Color']);setin(m,'Metallic',0.55);setin(m,'Roughness',0.30)
    def disc(cu,cv):
        dx=m.math('DIVIDE',m.math('SUBTRACT',sp.outputs[0],cu),0.060);dy=m.math('DIVIDE',m.math('SUBTRACT',sp.outputs[1],cv),0.052)
        return m.rng(m.math('SQRT',m.math('ADD',m.math('MULTIPLY',dx,dx),m.math('MULTIPLY',dy,dy))),0.58,1.0,1.0,0.0)
    hmask=m.math('MAXIMUM',disc(0.146,0.305),disc(0.845,0.305))
    m.B.inputs['Emission Color'].default_value=(1.0,0.90,0.78,1);m.L.new(m.math('MULTIPLY',hmask,48.0),m.B.inputs['Emission Strength']);M['front']=m
    # rear fascia photo + emissive red taillight lenses
    m=M_('car_rear');uv,sp=tex_uv(m);tx=imgnode(m,IMC,uv);m.L.new(tx.outputs[0],m.B.inputs['Base Color']);setin(m,'Metallic',0.45);setin(m,'Roughness',0.28)
    sc=m.n('SeparateColor');m.L.new(tx.outputs[0],sc.inputs[0])
    red=m.rng(m.math('SUBTRACT',sc.outputs[0],m.math('MAXIMUM',sc.outputs[1],sc.outputs[2])),0.10,0.34,0.0,1.0)
    # tail-lamp lenses live at UV v 0.052..0.108 in the atlas (image rows 0.892..0.948)
    band=m.math('MULTIPLY',m.rng(sp.outputs[1],0.045,0.054,0.0,1.0),m.rng(sp.outputs[1],0.106,0.115,1.0,0.0))
    m.B.inputs['Emission Color'].default_value=(1.0,0.045,0.02,1);m.L.new(m.math('MULTIPLY',m.math('MULTIPLY',red,band),26.0),m.B.inputs['Emission Strength']);M['rear']=m
    # licence plate: keep the baked photo
    m=M_('car_plate');uv,sp=tex_uv(m);tx=imgnode(m,IMC,uv);m.L.new(tx.outputs[0],m.B.inputs['Base Color']);setin(m,'Metallic',0.1);setin(m,'Roughness',0.38);setin(m,'Coat Weight',0.6);setin(m,'Coat Roughness',0.05);M['plate']=m
    return M

KEYS=['paint','glass','chrome','rim','tire','lgrey','front','rear','plate']
def classify(u,y,is_body):
    if is_body and u<0.35 and 0.415<y<0.595:return 'plate'
    if u<0.515 and y<0.61:return 'paint'
    if y<0.135:return 'glass'
    if y<0.26:return 'lgrey' if u<0.775 else 'chrome'
    if y<0.39:return 'rim' if u<0.775 else 'chrome'
    if y<0.61:return 'tire'
    if y<0.81:return 'front'
    return 'rear'

def dress(me,CM,is_body):
    uvl=me.uv_layers.active
    if uvl is None:return False
    dat=uvl.data;me.materials.clear()
    for k in KEYS:me.materials.append(CM[k].m)
    idx=np.zeros(len(me.polygons),dtype=np.int32)
    for p in me.polygons:
        us=vs=0.0
        for li in p.loop_indices:
            uv_=dat[li].uv;us+=uv_.x;vs+=uv_.y
        n=max(1,len(p.loop_indices));idx[p.index]=KEYS.index(classify(us/n,1.0-vs/n,is_body))
    me.polygons.foreach_set('material_index',idx);me.update();return True

def sharpen(me,ang=0.62):
    a=me.attributes.get('custom_normal')
    if a:
        try:me.attributes.remove(a)
        except Exception:pass
    bm=bmesh.new();bm.from_mesh(me)
    for f in bm.faces:f.smooth=True
    for e in bm.edges:
        if len(e.link_faces)==2:
            try:a=e.calc_face_angle()
            except ValueError:a=0.0
            e.smooth=a<ang
    bm.to_mesh(me);bm.free();me.update()

before=set(bpy.data.objects)
if not os.path.exists(MODEL):raise RuntimeError('missing car model: '+MODEL)
bpy.ops.import_scene.gltf(filepath=MODEL)
bpy.context.view_layer.update()
new=[o for o in bpy.data.objects if o not in before]
IMC=bpy.data.images.get('Color');IMR=bpy.data.images.get('Metalness-Roughness')
if IMC is None:IMC=next(i for i in bpy.data.images if i.size[0]==1024 and i.colorspace_settings.name!='Non-Color')
if IMR is None:IMR=next(i for i in bpy.data.images if i.size[0]==1024 and i.colorspace_settings.name=='Non-Color')
CM=car_materials(IMC,IMR)
root=bpy.data.objects.new('CAR_ROOT',None);link(root);root.empty_display_size=0.6
wheels=[];car_parts=[]
nova=next(o for o in new if o.type=='EMPTY' and o.parent is None)
nova.name='CHASSIS';nova.rotation_mode='XYZ'
for o in new:
    if o.type!='MESH':continue
    me=o.data;dress(me,CM,o.name=='Body');sharpen(me);car_parts.append(o)
    if o.name.startswith('Wheel'):
        mw=o.matrix_world.copy();o.parent=root;o.matrix_parent_inverse=Matrix.Identity(4);o.matrix_world=mw
        o.rotation_mode='XYZ';o.rotation_euler=(0.0,0.0,0.0);wheels.append(o)
nova.parent=root;nova.matrix_parent_inverse=Matrix.Identity(4);nova.location=(0,0,0);nova.rotation_euler=(0,0,0)
if len(wheels)!=4:raise RuntimeError(f'expected 4 wheel objects, found {len(wheels)}: {[w.name for w in wheels]}')
LOG('car loaded',len(car_parts),'parts, wheels',[w.name for w in wheels],'mats',[k for k in KEYS])

# ------------------------------------------------------------------ car lights (children of CAR_ROOT -> travel with the car)
def spot_light(name,loc,target,energy,color,size_deg,blend,radius):
    l=bpy.data.lights.new(name,'SPOT');l.energy=energy;l.color=color;l.spot_size=math.radians(size_deg);l.spot_blend=blend;l.shadow_soft_size=radius
    o=bpy.data.objects.new(name,l);link(o);o.location=loc;o.rotation_euler=(V(target)-V(loc)).to_track_quat('-Z','Y').to_euler();return o
def child(o):
    o.parent=root;o.matrix_parent_inverse=Matrix.Identity(4);return o
child(spot_light('head_L',(0.86,-3.02,0.80),(0.86,-15.5,0.05),1500.0,(1.0,0.90,0.76),62.0,0.65,0.05))
child(spot_light('head_R',(-0.86,-3.02,0.80),(-0.86,-15.5,0.05),1500.0,(1.0,0.90,0.76),62.0,0.65,0.05))
child(point_light('tail_L',(0.80,3.30,0.88),16.0,(1.0,0.045,0.02),0.14))
child(point_light('tail_R',(-0.80,3.30,0.88),16.0,(1.0,0.045,0.02),0.14))

# ------------------------------------------------------------------ motion: car path, wheel spin, suspension
V0=24.5
_tt=np.linspace(-1.0,DUR+2.0,4001)
_vv=V0*ss(_tt,0.05,2.8)*(1.0+0.045*np.sin(_tt*1.1+0.4))
_SS=np.concatenate([[0.0],np.cumsum((_vv[1:]+_vv[:-1])*0.5*np.diff(_tt))]);_SS-=np.interp(0.0,_tt,_SS)
def travel(t):return float(np.interp(t,_tt,_SS))
def weave(t):return 0.05*math.sin(t*0.7+0.3)*float(ss(t,0.4,2.6))

# camera rides with the car: (t, dx, dy, dz, lens mm) offsets from the car origin; dy<0 = ahead of the car
CAMC=curve([(0.0,2.7,-9.4,0.58,40.0),(2.0,3.9,-8.9,0.70,40.0),(2.9,5.2,-8.2,0.90,40.0),(5.0,7.6,-5.6,0.78,38.0),(6.4,9.2,-0.6,0.74,38.0),(8.0,7.8,6.8,0.82,44.0),(10.0,4.6,10.6,0.96,48.0)])
TGTC=curve([(0.0,-1.0,0.86),(3.0,-0.6,0.88),(6.4,0.0,0.92),(8.0,0.6,0.94),(10.0,1.4,0.98)])
def cam_state(t):
    s=travel(t);cx=LANE_X+weave(t);cy=-s;g0=float(rz(LANE_X,cy))
    d=CAMC(t);ty=TGTC(t)
    p=V((cx+float(d[0]),cy+float(d[1]),g0+float(d[2])))
    tg=V((LANE_X-0.15,cy+float(ty[0]),g0+float(ty[1])))
    return p,tg,float(d[3])
def camf(t):
    p,tg,lens=cam_state(t);return p,tg-p,V((0,0,1)),lens

cam=setup(bounces=5,clip=900,look='AgX - Medium High Contrast',exp=0.0,blur=.5)
S.cycles.volume_bounces=1
cam.data.dof.use_dof=True;cam.data.dof.aperture_fstop=2.8;cam.data.dof.aperture_blades=7

def each(t,f):
    s=travel(t);cy=-s;cx=LANE_X+weave(t);g0=float(rz(LANE_X,cy))
    root.location=(cx,cy,g0);root.keyframe_insert('location',frame=f)
    bounce=0.005*math.sin(6.9*t)+0.003*math.sin(17.3*t+0.8)+0.004*float(ss(t,0.0,1.2))
    pitch=0.004*math.sin(2*math.pi*1.05*t+0.4)+0.0025*math.sin(2*math.pi*2.3*t)
    roll=0.005*math.sin(2*math.pi*0.62*t+1.1)
    nova.location=(0.0,0.0,bounce);nova.rotation_euler=(pitch,roll,0.0)
    nova.keyframe_insert('location',frame=f);nova.keyframe_insert('rotation_euler',frame=f)
    a=s/WHEEL_R
    for w in wheels:
        w.rotation_euler=(a,0.0,0.0);w.keyframe_insert('rotation_euler',frame=f)
    p,tg,_=cam_state(t)
    cam.data.dof.focus_distance=(tg-p).length;cam.data.dof.keyframe_insert('focus_distance',frame=f)

LOG('scene ready: road',len(ys),'x',len(xs),'| lamps',len(LAMPS),'| travel',round(travel(DUR),1),'m')
render('car',frames(),camf,cam,each)
