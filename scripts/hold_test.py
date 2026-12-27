"""Test statyczny: ile razy silniejsze musiałyby być mięśnie, żeby utrzymać poza podciągania na danej wysokości.

Pozy pochodzą z udanego ruchu starego modelu (1 kg, siła x3). x1.00 = mięśnie pracują na 100%.
Trzy warianty sterowania: każdy mięsień osobno, mięśnie rąk osobno (lewa = prawa), obecne 39 grup.
Kręgosłup, nogi, palce i łopatka są zablokowane, a rozpęd pominięty, więc to wskazówka, nie dowód.
Użycie: MUJOCO_GL=disable .venv/bin/python scripts/hold_test.py new   (old = ciało sprzed kalibracji)
"""
from pathlib import Path
import sys, numpy as np, mujoco
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from gym_sim.chinup_env import ChinUpEnv, BAR, ARM
P=str(ROOT/'models/chinup_nadchwyt')+'/'
old=ChinUpEnv(knee_kg=1,calibrated=False); new=ChinUpEnv(knee_kg=1,split_upper=False)
n=VecNormalize.load(P+'best_1kg_norm.pkl',DummyVecEnv([lambda:old])); pi=SAC.load(P+'best_1kg.zip',device='cpu')
old.reset(seed=0); old._reset_data(0.0); o=old._obs(); traj=[old.data.qpos.copy()]
for i in range(250):
    o,_,done,_,info=old.step(pi.predict(n.normalize_obs(o),deterministic=True)[0]); traj.append(old.data.qpos.copy())
    if done: break
print('ruch wzorcowy',len(traj),'klatek, zaliczony',info['is_success'])
SH=['elv_angle','shoulder_elv','shoulder_rot']; EL=['elbow_flexion']; WR=['pro_sup','flexion','deviation']
def names(l): return l+['shoulder_lot' if x=='shoulder_rot' else x+'_l' for x in l]
def equality(m,d):
    J=np.zeros((d.nefc,m.nv))
    if mujoco.mj_isSparse(m): mujoco.mju_sparse2dense(J,d.efc_J,d.efc_J_rownnz,d.efc_J_rowadr,d.efc_J_colind)
    else: J[:]=d.efc_J[:d.nefc*m.nv].reshape(d.nefc,m.nv)
    return J
def settle(env,q):
    """dłonie na drążku i środek ciężkości pod drążkiem"""
    m,d=env.model,env.data; d.qvel[:]=0; d.act[:]=0; d.ctrl[:]=0; d.qpos[:]=q
    root=m.body('Full Body').id
    for it in range(60):
        mujoco.mj_forward(m,d); J=equality(m,d); e=d.efc_type[:d.nefc]==0
        Jc=np.zeros((3,m.nv)); mujoco.mj_jacSubtreeCom(m,d,Jc,root)
        A=np.vstack([J[e],Jc[:1]]); r=np.r_[d.efc_pos[:d.nefc][e],d.subtree_com[root][0]-BAR[0]]
        if np.abs(r).max()<1e-5: break
        w=np.ones(m.nv); w[:6]=30; dq=-(w[:,None]*A.T)@np.linalg.lstsq((A*w)@A.T+1e-9*np.eye(len(A)),r,rcond=None)[0]
        mujoco.mj_integratePos(m,d.qpos,dq,1.0)
    mujoco.mj_forward(m,d); return np.abs(r).max()
def need(env,free=(),grouped=False,boost={}):
    """najmniejszy pułap pobudzenia c (1 = 100%), przy którym poza się utrzyma; free = stawy z darmową pomocą"""
    m,d=env.model,env.data
    mom=np.zeros((m.nu,m.nv)); mujoco.mju_sparse2dense(mom,d.actuator_moment,d.moment_rownnz,d.moment_rowadr,d.moment_colind)
    q=d.qpos.copy(); d.act[:]=0; mujoco.mj_forward(m,d); f0=d.actuator_force.copy(); J=equality(m,d); typ=d.efc_type[:d.nefc].copy()
    base=d.qfrc_actuator+d.qfrc_passive-d.qfrc_bias
    base=base.copy(); d.act[:]=1; mujoco.mj_forward(m,d); f1=d.actuator_force.copy(); d.act[:]=0; mujoco.mj_forward(m,d)
    F=(mom*(f1-f0)[:,None]).T
    if grouped is not False:
        g=env.group if grouped is True else grouped; G=np.zeros((m.nu,g.max()+1)); G[np.arange(m.nu),g]=1; F=F@G
    hard=[m.joint(x).dofadr[0] for x in names(SH+EL+WR) if x not in names(list(free))]; hard=set(int(h) for h in hard)|set(range(6))|{int(m.jnt_dofadr[j]) for j in range(m.njnt) if any(s in (m.joint(j).name or '') for s in ('clavic','unrotscap'))}
    soft=[i for i in range(m.nv) if i not in hard]   # kręgosłup, nogi, palce, łopatka: zablokowane
    R=np.zeros((m.nv,len(soft))); R[soft,range(len(soft))]=1
    X=np.hstack([J[typ==0].T,R]); X=X/np.maximum(np.linalg.norm(X,axis=0),1e-12)
    U,sv,_=np.linalg.svd(X); N=U[:,(sv>1e-6).sum():]           # kierunki, których więzy nie przeniosą
    L=J[typ==3].T; L=L/np.maximum(np.linalg.norm(L,axis=0),1e-12) if L.size else np.zeros((m.nv,0))
    A=N.T@np.hstack([F,L]); y=-N.T@base; na=F.shape[1]; k=A.shape[0]
    # najpierw najmniejszy błąd równowagi, potem najmniejszy pułap; reszta wyrażona jako zapas w Nm
    A2=np.hstack([A,np.eye(k),-np.eye(k),np.zeros((k,1))]); c=np.r_[np.full(na,1e-7),np.zeros(L.shape[1]),np.full(2*k,10.0),1.0]
    ub=np.hstack([np.eye(na),np.zeros((na,A2.shape[1]-na-1)),-np.ones((na,1))])
    s=linprog(c,A_ub=ub,b_ub=np.zeros(na),A_eq=A2,b_eq=y,bounds=(0,None),method='highs-ipm')
    if not s.success: return np.nan,None
    need.res=max(getattr(need,'res',0),float(s.x[na+L.shape[1]:-1].sum()))
    return s.x[-1],s.x[:na]
idx=[0]+[int(np.argmin([abs(z-t) for z in Z])) for Z in [[ (lambda: (old.data.qpos.__setitem__(slice(None),q),mujoco.mj_kinematics(old.model,old.data),float(old.chin()[2]))[2])() for q in traj]] for t in (1.8,1.9,2.0,2.1,2.2,2.3,2.36)]
mt=mujoco.mjtJoint
for tag,env in ((('STARY x3',old),) if sys.argv[1]=='old' else (('SKALIBROWANY',new),)):
    print('==',tag)
    for i in idx:
        q=traj[i].copy()
        if env is new:
            for j in range(old.model.njnt):
                if old.model.jnt_type[j]==mt.mjJNT_SLIDE: q[old.model.jnt_qposadr[j]]*=1.0835
        need.res=0; err=settle(env,q); z=float(env.chin()[2]); el=np.degrees(env.data.qpos[env.model.joint('elbow_flexion').qposadr[0]])
        if i==idx[0]:
            nm=[mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_ACTUATOR,k) for k in range(env.model.nu)]
            hinge=int(nm.index('DELT1')); arm={x for x in nm if x+'_l' in nm}
            lab=[x[:-2] if x.endswith('_l') and x[:-2] in arm else x if x in arm else 'G%d'%env.group[k] for k,x in enumerate(nm)]
            sym=np.unique(lab,return_inverse=True)[1]; print('sterowań: grupy',env.group.max()+1,'ręce osobno, lewa=prawa',sym.max()+1)
        print(f"broda {z:.2f} | osobno x{need(env)[0]:.2f} | ręce osobno L=P x{need(env,grouped=sym)[0]:.2f} | obecne grupy x{need(env,grouped=True)[0]:.2f}",flush=True)
