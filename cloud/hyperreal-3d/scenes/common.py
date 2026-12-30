# Toolkit shared by every Blender scene in this skill. A scene starts with:
#   import os,sys;sys.dont_write_bytecode=True;exec(open(os.environ.get('H3D_COMMON') or os.path.join(os.path.dirname(os.path.abspath(__file__)),'common.py'),encoding='utf-8').read())
# and is run by the CLI as:  blender -b --factory-startup --python-exit-code 1 -P scenes/NAME.py -- job.json
# job.json: {skill, home, project, out, w, h, spp, fps, dur, frames:[local frame numbers], shot:{the shot from film.json}}
# Pictures land in OUT/NNNN.jpg (NNNN = local frame of the shot). Existing pictures are skipped, so a stopped render resumes.
import bpy,sys,os,math,json,time,random
import numpy as np
from mathutils import Vector as V,Matrix
JOB=json.load(open(sys.argv[sys.argv.index('--')+1],encoding='utf-8'))
SKILL,HOME3D,PROJ,OUT=JOB['skill'],JOB['home'],JOB['project'],JOB['out']
W,H,SPP,FPS,DUR=JOB['w'],JOB['h'],JOB['spp'],JOB['fps'],JOB['dur'];SHOT=JOB['shot'];PRM=SHOT.get('params') or {}
KIT=os.path.join(SKILL,'kit');TEX=os.path.join(HOME3D,'assets','tex')
TOFF=float(SHOT.get('_t0',0))   # scenes ported from one long film count time from the start of that film
os.makedirs(OUT,exist_ok=True);T0=time.time()
def LOG(*a):print('STEP',*a,round(time.time()-T0,1),flush=True)
bpy.ops.wm.read_factory_settings(use_empty=True);S=bpy.context.scene;rng=np.random.default_rng(11)
def link(o):S.collection.objects.link(o);return o
def ss(x,a,b):t=np.clip((np.asarray(x,float)-a)/(b-a),0,1);return t*t*(3-2*t)
def curve(keys):  # smooth monotone interpolation through (t, value...) keys
    K=np.array(keys,float);x=K[:,0];Y=K[:,1:];h=np.diff(x);d=np.diff(Y,axis=0)/h[:,None];m=np.zeros_like(Y);m[0]=d[0]*0;m[-1]=0
    for i in range(1,len(x)-1):
        w1=2*h[i]+h[i-1];w2=h[i]+2*h[i-1];s=d[i-1]*d[i]>0;m[i]=np.where(s,(w1+w2)/(w1/np.where(s,d[i-1],1)+w2/np.where(s,d[i],1)),0)
    def f(t):
        t=min(max(t,x[0]),x[-1]);i=min(int(np.searchsorted(x,t,side='right'))-1,len(x)-2);u=(t-x[i])/h[i];r=(1+2*u)*(1-u)**2*Y[i]+u*(1-u)**2*h[i]*m[i]+u*u*(3-2*u)*Y[i+1]+u*u*(u-1)*h[i]*m[i+1];return r if len(r)>1 else float(r[0])
    return f
def grid(name,X,Y,Z,mat=None,uv=None):
    r,c=X.shape;me=bpy.data.meshes.new(name);i=np.arange(r*c).reshape(r,c);F=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4)
    me.vertices.add(r*c);me.vertices.foreach_set('co',np.stack([X,Y,Z],-1).astype('f4').ravel());me.loops.add(len(F)*4);me.loops.foreach_set('vertex_index',F.ravel());me.polygons.add(len(F));me.polygons.foreach_set('loop_start',np.arange(len(F))*4);me.polygons.foreach_set('use_smooth',np.ones(len(F),bool))
    if uv is not None:l=me.uv_layers.new(name='UVMap');l.data.foreach_set('uv',np.stack(uv,-1).reshape(-1,2)[F.ravel()].astype('f4').ravel())
    me.update();me.validate()
    if mat:me.materials.append(mat)
    return link(bpy.data.objects.new(name,me))
class M_:
    def __init__(s,name):s.m=bpy.data.materials.new(name);s.m.use_nodes=True;s.N=s.m.node_tree.nodes;s.L=s.m.node_tree.links;s.B=s.N['Principled BSDF'];s.O=s.N['Material Output']
    def n(s,t,**k):
        o=s.N.new('ShaderNode'+t);[setattr(o,a,b) for a,b in k.items()];return o
    def put(s,k,v):
        if hasattr(v,'links'):s.L.new(v,k)
        else:k.default_value=v
    def math(s,op,a,b=0,c=0):
        o=s.n('Math',operation=op);[s.put(o.inputs[i],v) for i,v in enumerate((a,b,c))];return o.outputs[0]
    def mix(s,f,a,b,bt='MIX'):
        o=s.n('Mix',data_type='RGBA',blend_type=bt);s.put(o.inputs[0],f);s.put(o.inputs[6],a);s.put(o.inputs[7],b);return o.outputs[2]
    def rng(s,v,a,b,c=0,d=1):
        o=s.n('MapRange');s.put(o.inputs[0],v);[setattr(o.inputs[i+1],'default_value',q) for i,q in enumerate((a,b,c,d))];return o.outputs[0]
    def vec(s,co,sc=(1,1,1),off=(0,0,0)):
        o=s.n('Mapping');o.inputs['Scale'].default_value=sc;o.inputs['Location'].default_value=off;s.L.new(co,o.inputs[0]);return o.outputs[0]
    def noise(s,co,sc,det=5,ro=.6,dis=0):
        o=s.n('TexNoise');s.L.new(co,o.inputs['Vector']);o.inputs['Scale'].default_value=sc;o.inputs['Detail'].default_value=det;o.inputs['Roughness'].default_value=ro;o.inputs['Distortion'].default_value=dis;return o.outputs[0]
    def img(s,path,co,box=False,ext='REPEAT',data=False):
        i=s.n('TexImage');i.image=bpy.data.images.load(path,check_existing=True);i.extension=ext
        if box:i.projection='BOX';i.projection_blend=.3
        if data:i.image.colorspace_settings.name='Non-Color'
        s.L.new(co,i.inputs[0]);return i
    def ramp(s,f,stops):
        o=s.n('ValToRGB');e=o.color_ramp.elements
        while len(e)<len(stops):e.new(.5)
        for q,(p,c) in zip(e,stops):q.position=p;q.color=(*c,1)
        s.L.new(f,o.inputs[0]);return o.outputs[0]
    def bump(s,h,dist,st=1):o=s.n('Bump');s.L.new(h,o.inputs['Height']);o.inputs['Distance'].default_value=dist;o.inputs['Strength'].default_value=st;s.L.new(o.outputs[0],s.B.inputs['Normal'])
    def emit(s,col,strength=1,alpha=None):  # replaces the surface by light, optional transparency
        e=s.n('Emission');s.put(e.inputs[0],col);s.put(e.inputs[1],strength);out=e.outputs[0]
        if alpha is not None:t=s.n('BsdfTransparent');x=s.n('MixShader');s.put(x.inputs[0],alpha);s.L.new(t.outputs[0],x.inputs[1]);s.L.new(out,x.inputs[2]);out=x.outputs[0]
        s.L.new(out,s.O.inputs[0]);return s
def scan(name,sub=None):  # a downloaded scan as centred unit-size meshes
    bf=set(bpy.data.objects);bpy.ops.import_scene.gltf(filepath=os.path.join(HOME3D,'assets','models',name,name+'.gltf'));nw=[o for o in bpy.data.objects if o not in bf];bpy.context.view_layer.update();out=[]
    for o in nw:
        if o.type=='MESH':
            d=o.data.copy();d.transform(o.matrix_world);co=np.empty(len(d.vertices)*3,'f4');d.vertices.foreach_get('co',co);co=co.reshape(-1,3);co-=np.array([(co[:,0].min()+co[:,0].max())/2,(co[:,1].min()+co[:,1].max())/2,co[:,2].min()]);co/=np.ptp(co,axis=0).max();d.vertices.foreach_set('co',co.ravel());d.update();out.append(d)
    for o in nw:bpy.data.objects.remove(o)
    return out[:sub] if sub else out
def scatter(d,pts,sizes,lean=.12):
    n=len(pts)
    if not n:return
    yaw=rng.uniform(0,6.283,n);h=np.asarray(sizes)/2;ax=np.stack([np.cos(yaw),np.sin(yaw),rng.normal(0,lean,n)],1);ay=np.stack([-np.sin(yaw),np.cos(yaw),rng.normal(0,lean,n)],1);c=np.asarray(pts);v=np.stack([c-ax*h[:,None]-ay*h[:,None],c+ax*h[:,None]-ay*h[:,None],c+ax*h[:,None]+ay*h[:,None],c-ax*h[:,None]+ay*h[:,None]],1).reshape(-1,3)
    me=bpy.data.meshes.new('car');me.from_pydata(v.tolist(),[],np.arange(4*n).reshape(-1,4).tolist());o=link(bpy.data.objects.new('carrier',me));o.instance_type='FACES';o.use_instance_faces_scale=True;o.show_instancer_for_render=False;o.show_instancer_for_viewport=False;k=link(bpy.data.objects.new('inst',d));k.parent=o;return o
def pick_device():
    if os.environ.get('H3D_CPU'):return 'CPU'
    pr=bpy.context.preferences.addons['cycles'].preferences
    for k in('METAL','OPTIX','CUDA','HIP','ONEAPI'):
        try:pr.compute_device_type=k
        except TypeError:continue
        pr.get_devices();on=[d for d in pr.devices if d.type==k]
        if on:
            for d in pr.devices:d.use=d.type==k
            try:pr.kernel_optimization_level='FULL' if len(JOB['frames'])>150 and SPP>=32 else 'OFF'
            except(AttributeError,TypeError):pass
            LOG('device',k,on[0].name);return k
    LOG('device CPU (slow)');return 'CPU'
# Apple graphics cards: Blender can rebuild its shaders for each scene. That costs minutes before the first picture, so only long renders do it.
def setup(bounces=5,clip=5000,look='AgX - Medium High Contrast',exp=0,blur=.5):
    if not JOB.get('blur',True):blur=0   # test pictures and drafts: no motion blur, much faster to start
    R=S.render;R.engine='CYCLES';R.resolution_x,R.resolution_y=W,H;R.fps=FPS;c=S.cycles;c.samples=SPP;c.use_adaptive_sampling=True;c.adaptive_threshold=.04;c.use_denoising=True;c.max_bounces=bounces;c.transparent_max_bounces=24;c.sample_clamp_indirect=4;DEV=pick_device();c.device='GPU' if DEV!='CPU' else 'CPU';R.threads_mode='FIXED' if DEV=='CPU' else 'AUTO';R.threads=max(1,(os.cpu_count() or 4)-2)
    S.view_settings.view_transform='AgX';S.view_settings.look=look;S.view_settings.exposure=exp;R.image_settings.file_format='JPEG';R.image_settings.quality=95;R.use_persistent_data=True;R.use_motion_blur=blur>0;R.motion_blur_shutter=blur
    cam=link(bpy.data.objects.new('cam',bpy.data.cameras.new('cam')));S.camera=cam;cam.data.clip_end=clip;cam.data.clip_start=.01;cam.rotation_mode='QUATERNION';return cam
def world(col,st=1):
    w=bpy.data.worlds.new('w');S.world=w;w.use_nodes=True;b=w.node_tree.nodes['Background'];b.inputs[0].default_value=(*col,1);b.inputs[1].default_value=st;return w
def frames():return [int(f) for f in JOB['frames']]
def render(name,fr,camf,cam,each=None,pad=1):  # camf(t)-> pos, forward, up, lens ; t = seconds, local frame/FPS + TOFF
    # Everything animated is keyed on whole film frames (local frame + offset), then only the asked frames are rendered.
    o0=int(round(TOFF*FPS));al=sorted({f+o0+k for f in fr for k in range(-pad,pad+1)});pq=None
    for f in al:
        p,fw,up,ln=camf(f/FPS);fw=V(fw).normalized();r=fw.cross(V(up)).normalized();u=r.cross(fw);q=Matrix((r,u,-fw)).transposed().to_quaternion()
        if pq and pq.dot(q)<0:q=-q
        pq=q;cam.location=p;cam.rotation_quaternion=q;cam.data.lens=ln;cam.keyframe_insert('location',frame=f);cam.keyframe_insert('rotation_quaternion',frame=f);cam.data.keyframe_insert('lens',frame=f)
        if each:each(f/FPS,f)
    for f in fr:
        o=os.path.join(OUT,f'{f:04d}.jpg')
        if os.path.exists(o) and os.path.getsize(o)>0:continue
        t=time.time();S.frame_set(f+o0);tmp=os.path.join(OUT,f'_{f:04d}.jpg');S.render.filepath=tmp;bpy.ops.render.render(write_still=True);os.replace(tmp,o);print('FRAME',name,f,round(time.time()-t,1),flush=True)
