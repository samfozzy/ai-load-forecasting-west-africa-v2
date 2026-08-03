import numpy as np, pandas as pd, pickle, os, time, sys
import lightgbm as lgb
np.random.seed(42)
d=pd.read_csv('p2_panel_final.csv')
FEATS=['T_dev','T_dev_l1','T_base_adj','abslat','lgdppc_l1']
X=d[FEATS].values; y=d.g_res.values
anchor=pickle.load(open('p2_anchor.pkl','rb')); b1,b2=anchor['b1'],anchor['b2']

class BurkeHybrid:
    def fit(self,Xtr,ytr,n_est=250):
        Td,Tb=Xtr[:,0],Xtr[:,2]
        A=np.column_stack([np.ones(len(Xtr)),Td,Td**2,Td*Tb])
        self.coef=np.linalg.lstsq(A,ytr,rcond=None)[0]
        self.g=lgb.LGBMRegressor(n_estimators=n_est,learning_rate=0.04,num_leaves=15,
              min_child_samples=40,subsample=0.8,reg_lambda=2,random_state=42,verbose=-1
              ).fit(Xtr,ytr-A@self.coef)
        return self
    def predict(self,Xq):
        Td,Tb=Xq[:,0],Xq[:,2]
        return np.column_stack([np.ones(len(Xq)),Td,Td**2,Td*Tb])@self.coef + self.g.predict(Xq)

rngS=np.random.RandomState(7)
SUB=rngS.choice(len(X), size=1500, replace=False)   # evaluation subsample for curve means
TG=np.linspace(0,30,16)

def curve(m, Xs, tg=TG, h=0.5):
    out=[]
    base=Xs[SUB] if Xs is X else Xs[rngS.choice(len(Xs),min(1500,len(Xs)),False)]
    for Tb in tg:
        Xp=base.copy();Xm=base.copy();Xp[:,2]=Tb;Xm[:,2]=Tb;Xp[:,0]+=h;Xm[:,0]-=h
        out.append(np.mean(m.predict(Xp)-m.predict(Xm))/(2*h))
    return np.array(out)

# main curves (cheap) - save immediately
if not os.path.exists('p2_curves_main.npz'):
    hyb=BurkeHybrid().fit(X,y,n_est=300)
    c_h=curve(hyb,X)
    lgf=lgb.LGBMRegressor(n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=40,
        subsample=0.8,colsample_bytree=0.8,reg_lambda=2,random_state=42,verbose=-1).fit(X,y)
    c_l=curve(lgf,X)
    np.savez('p2_curves_main.npz',tgrid=TG,hyb=c_h,lgbc=c_l,burke=b1+2*b2*TG)
    pickle.dump(hyb,open('p2_hybrid.pkl','wb'))
    # +2C damages now (cheap)
    rec=d[d.year>=2013].copy(); Xr=rec[FEATS].values; X2=Xr.copy(); X2[:,0]+=2
    rec['dmg2C']=hyb.predict(X2)-hyb.predict(Xr)
    rec.groupby(['iso_code','country']).dmg2C.mean().reset_index().sort_values('dmg2C').to_csv('p2_damages2C.csv',index=False)
    print('main curves + damages saved')

# resumable bootstrap
B=40
isos=d.iso_code.unique(); gidx={i:d.index[d.iso_code==i].values for i in isos}
done=[]
if os.path.exists('p2_boot.pkl'): done=pickle.load(open('p2_boot.pkl','rb'))
t0=time.time(); rng=np.random.RandomState(1000+len(done))
while len(done)<B:
    if time.time()-t0>170:
        print('PAUSE at %d/%d'%(len(done),B)); sys.exit(0)
    ii=np.concatenate([gidx[i] for i in rng.choice(isos,len(isos),True)])
    hb=BurkeHybrid().fit(X[ii],y[ii],n_est=200)
    c=curve(hb,X)   # evaluate on common subsample for comparability
    done.append(c); pickle.dump(done,open('p2_boot.pkl','wb'))
print('BOOT COMPLETE %d reps'%len(done))
bc=np.array(done); lo,hi=np.percentile(bc,[5,95],axis=0)
bo=[]
for c in bc:
    sg=np.where(np.diff(np.sign(c))<0)[0]
    if len(sg): bo.append(TG[sg[0]]+1.0)
np.savez('p2_boot_final.npz',lo=lo,hi=hi,boot_opt=np.array(bo))
z=np.load('p2_curves_main.npz'); c=z['hyb']
sg=np.where(np.diff(np.sign(c))<0)[0]
print('Hybrid crossing %.1fC | boot CI [%.1f,%.1f] (n=%d)'%(TG[sg[0]]+1.0 if len(sg) else float('nan'),np.percentile(bo,5),np.percentile(bo,95),len(bo)))
