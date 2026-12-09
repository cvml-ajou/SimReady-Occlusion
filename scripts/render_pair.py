import sys, numpy as np, trimesh, pybullet as p, pybullet_data, imageio.v2 as imageio
def load(path,t=0.2):
    m=trimesh.load(path,force='mesh')
    if isinstance(m,trimesh.Scene): m=trimesh.util.concatenate(tuple(m.geometry.values()))
    m.apply_translation(-m.bounds.mean(axis=0)); m.apply_scale(t/max(m.extents)); return m
def settle_render(path,outpng):
    p.connect(p.DIRECT); p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0,0,-9.81); p.loadURDF('plane.urdf')
    m=load(path); tmp=path+'.n.obj'; m.export(tmp)
    col=p.createCollisionShape(p.GEOM_MESH,fileName=tmp)
    vis=p.createVisualShape(p.GEOM_MESH,fileName=tmp,rgbaColor=[0.55,0.4,0.3,1])
    minz=float(m.bounds[0][2]); h=float(m.extents[2])
    p.createMultiBody(0.2,col,vis,[0,0,-minz+0.02])
    for _ in range(240): p.stepSimulation()
    view=p.computeViewMatrixFromYawPitchRoll([0,0,h*0.5],0.7,50,-12,0,2)
    proj=p.computeProjectionMatrixFOV(45,1.0,0.01,10)
    img=p.getCameraImage(512,512,view,proj,renderer=p.ER_TINY_RENDERER)[2]
    imageio.imwrite(outpng,np.reshape(img,(512,512,4))[:,:,:3].astype(np.uint8)); p.disconnect()
settle_render('runs/recon_horse/0/mesh.obj','runs/cmp_horse/A_settled.png')
settle_render('runs/recon_horse/1/mesh.obj','runs/cmp_horse/B_settled.png')
a=imageio.imread('runs/cmp_horse/A_settled.png'); b=imageio.imread('runs/cmp_horse/B_settled.png')
imageio.imwrite('runs/cmp_horse/AB_settled.png',np.concatenate([a,b],axis=1))
print('saved runs/cmp_horse/AB_settled.png')
