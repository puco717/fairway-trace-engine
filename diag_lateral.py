import sys, math, json, numpy as np
sys.path.insert(0, '.')
import run as R
from fairway import config as C, terrain as TR
from fairway.trajectory3d import Fit3D, simulate
from fairway.tracker import find_tee_and_impact, BallTracker, DETECTED
from fairway.detector import BallDetector
import csv
rows=[r for r in csv.DictReader(open('output/track_log.csv')) if r['state']=='DETECTED' and int(r['frame'])>218]
fr=np.array([float(r['frame']) for r in rows]); uv=np.array([(float(r['x']),float(r['y'])) for r in rows])
cfg=C.Config(); cfg.carry_yds=148
tee=(467.5,576.5); W,H=1280,720; fps=30.0; imp=218
ter,hz,rep=TR.fit_slope(lambda h: R.make_cam(cfg,tee,W,H,horizon_row=h)); cfg.camera.horizon_row=hz
cam=R.make_cam(cfg,tee,W,H)
B=TR.ground_point(cam,(506.5,375),ter); print('bunker world',np.round(B,2),'az from tee %.2f deg'%math.degrees(math.atan2(B[0],B[1])),'dist %.1f yd'%(np.hypot(*B[:2])/0.9144))
print('cam C',cam.C,'target_az(cam-tee line) %.2f'%math.degrees(cam.target_az))
d=np.linalg.norm(B-cam.C); print('lateral scale at bunker: %.3f m/px = %.3f yd/px'%(d/cam.f,d/cam.f/0.9144))
P2=TR.ground_point(cam,(506.5+33.4,375),ter); print('33.4px right on terrain: %.2f m'%np.linalg.norm(P2-B))
fit=Fit3D(cam,cfg.ball,fps,imp,cfg.carry_m,cfg.carry_weight_px_per_m,terrain=ter)
def report(name,res):
    p=fit.image_path(res,fr); e=p-uv
    L=res['landing_world_m']
    print(f"{name}: land px {np.round(res['landing_px'],1)} az {math.degrees(math.atan2(L[0],L[1])):.2f} launch_hd_rel {res['heading_rel_target_deg']:.2f} tilt {res['tilt_deg']:.1f} v0 {res['v0_mps']:.1f} el {res['elev_deg']:.1f} apex {res['apex_m']:.1f} hang {res['hang_s']:.2f} rms {np.sqrt((e**2).mean()):.2f} rmsx {np.sqrt((e[:,0]**2).mean()):.2f} rmsy {np.sqrt((e[:,1]**2).mean()):.2f}")
    return e
a=fit.fit(fr,uv,fit_tilt=True); e=report('auto',a)
print('frame dx dy:'); [print(int(f),round(x,2),round(y,2)) for f,(x,y) in zip(fr,e)]
print('dx trend slope px/frame %.3f'%np.polyfit(fr,e[:,0],1)[0])
an=fit.fit(fr,uv,landing_px=(506.5,375),fit_tilt=True); report('anchored-to-bunker',an)
fit.tilt_prior=0.0; n=fit.fit(fr,uv,fit_tilt=True); report('no tilt prior',n)
fit.tilt_prior=0.2
for tl in (0,15,25,33,40,50,60):
    cfg.ball.tilt_deg=tl; r=fit.fit(fr,uv); report(f'tilt fixed {tl}',r)
