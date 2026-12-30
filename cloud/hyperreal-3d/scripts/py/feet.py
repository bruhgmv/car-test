# The "no sliding feet" check:  python feet.py <project> [shot id]
# Looks at 120 poses a second of every runner shot and prints PASS or FAIL per person with film frame numbers. Exit code 1 on a fail.
# Uses <project>/shots/<id>/motion.npz (written when the shot renders) or solves the shot itself when that file is missing or older than film.json's params.
import sys,os,json
sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__));SKILL=os.path.dirname(os.path.dirname(HERE));sys.path.insert(0,os.path.join(SKILL,'scenes'))
for s in(sys.stdout,sys.stderr):
    try:s.reconfigure(encoding='utf-8')
    except AttributeError:pass
import runner_core as rc
def main(a):
    if not a:print('Use: python feet.py <project> [shot id]');return 2
    proj=os.path.abspath(a[0]);ff=os.path.join(proj,'film.json')
    if not os.path.isfile(ff):print('No film.json in '+proj);return 2
    with open(ff,encoding='utf-8') as f:film=json.load(f)
    fps=film.get('fps',24);own=lambda s:os.path.isfile(os.path.join(proj,'scenes',str(s.get('scene'))+'.py'));shots=[s for s in film.get('shots',[]) if (str(s.get('id'))==a[1] if len(a)>1 else s.get('scene')=='runner' and not own(s))]
    if not shots:print('There is no '+('shot "'+a[1]+'"' if len(a)>1 else 'runner shot')+' in film.json.');return 2 if len(a)>1 else 0
    bad=False
    for s in shots:
        sid=str(s['id']);prm=s.get('params') or {};dur=float(s.get('dur',4));f=os.path.join(proj,'shots',sid,'motion.npz');key=json.dumps([prm.get('people'),prm.get('ball',True),prm.get('ball_with',0),dur],sort_keys=True);ms=None
        try:
            if os.path.isfile(f):
                ms,k=rc.load_motion(f);src='the rendered movement'
                if k!=key:
                    ms=None;print('Note: shot '+sid+' changed in film.json after its last render. Checking the new version; render it again.')
            if ms is None:
                if s.get('scene')!='runner':print('Shot '+sid+' has no movement file.');bad=True;continue
                ms=rc.solve_shot(prm,dur,os.path.join(SKILL,'kit'));src='solved now, not rendered yet'
            out=dict(shot=sid,fps=fps,source=src,people=[])
            for i,m in enumerate(ms):
                r=rc.check(m,fps,0,dur*fps);out['people'].append(r);bad|=not r['ok'];print('%s  shot %s  person %d (%s)  %.1f to %.1f m/s, %.2f steps/s'%('PASS' if r['ok'] else 'FAIL',sid,i+1,m['body']['name'],r['speed'][0],r['speed'][1],r['steps_per_second']))
                for t in r['tests']:
                    print('   %s %-24s %8s %-34s limit %s%s'%('ok  ' if t['ok'] else 'FAIL',t['test'],t['value'],t['unit'],t['limit'],'' if t['ok'] else '  frames '+', '.join(map(str,t['frames']))))
                    if not t['ok']:print('        fix: '+t['fix'])
            out['ok']=all(p['ok'] for p in out['people'])
        except rc.RunnerError as e:print('FAIL  shot '+sid+'  '+str(e));out=dict(shot=sid,fps=fps,ok=False,error=str(e),people=[]);bad=True
        os.makedirs(os.path.join(proj,'checks'),exist_ok=True);o=os.path.join(proj,'checks','feet_'+sid+'.json')
        with open(o,'w',encoding='utf-8') as g:json.dump(out,g,indent=1)
        print('   written: '+o)
    return 1 if bad else 0
if __name__=='__main__':sys.exit(main(sys.argv[1:]))
