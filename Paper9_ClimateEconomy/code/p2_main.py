import numpy as np, pandas as pd, json, pickle
import statsmodels.formula.api as smf
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb, lightgbm as lgb
np.random.seed(42)

d = pd.read_csv('panel_burke2.csv').sort_values(['iso_code','year']).reset_index(drop=True)
d['t_trend'] = d.year - d.year.min()
d['lgdppc_l1'] = d.groupby('iso_code')['lgdppc'].shift(1)
d['temp_anom_l1'] = d.groupby('iso_code')['temp_anom'].shift(1)
d = d.dropna(subset=['growth','Ta','lgdppc_l1','temp_anom_l1','abslat']).reset_index(drop=True)
print('ML panel:', d.shape, '| countries:', d.iso_code.nunique())

# ---- FWL residualization: partial out country FE, year FE, country trends ----
fe = smf.ols('growth ~ C(iso_code) + C(year) + C(iso_code):t_trend', data=d).fit()
d['g_res'] = fe.resid
feT = smf.ols('Ta ~ C(iso_code) + C(year) + C(iso_code):t_trend', data=d).fit()
d['T_dev'] = feT.resid
feTl = smf.ols('temp_anom_l1 ~ C(iso_code) + C(year) + C(iso_code):t_trend', data=d).fit()
d['T_dev_l1'] = feTl.resid
print('sd(g_res)=%.2f  sd(T_dev)=%.3f' % (d.g_res.std(), d.T_dev.std()))

FEATS = ['T_dev','T_dev_l1','T_base_adj','abslat','lgdppc_l1']
CLIM = ['T_dev','T_dev_l1']
X = d[FEATS].values; y = d.g_res.values; grp = d.iso_code.values
gkf = GroupKFold(5); folds = list(gkf.split(X,y,grp))

# ---- Burke quadratic anchor (already established): marginal effect line ----
mB = smf.ols('growth ~ Ta + Ta2 + C(iso_code) + C(year) + C(iso_code):t_trend', data=d).fit(
     cov_type='cluster', cov_kwds={'groups': d.iso_code})
b1,b2 = mB.params['Ta'], mB.params['Ta2']
Topt = -b1/(2*b2)
print('Burke anchor: b1=%+.3f b2=%+.4f T*=%.2f (p2=%.3f)' % (b1,b2,Topt,mB.pvalues['Ta2']))

def mk_models():
    return {
      'Ridge': Ridge(1.0),
      'RF': RandomForestRegressor(n_estimators=500, max_depth=8, min_samples_leaf=20, n_jobs=-1, random_state=42),
      'XGBoost': xgb.XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.8, reg_lambda=2, random_state=42, n_jobs=-1),
      'LightGBM': lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2, random_state=42, verbose=-1),
      'MLP': MLPRegressor(hidden_layer_sizes=(64,32), alpha=1e-2, max_iter=800, random_state=42),
    }

class BurkeHybrid:
    """Theory-guided: quadratic-in-Ta backbone + LightGBM residual learner (analogue of Paper 1's Kaya head)."""
    def fit(self, Xtr, ytr):
        Td, Tb = Xtr[:,0], Xtr[:,2]
        A = np.column_stack([Td, Td**2, Td*Tb])
        from numpy.linalg import lstsq
        self.coef,_ ,_,_ = lstsq(np.column_stack([np.ones(len(A)),A]), ytr, rcond=None)
        r = ytr - self._lin(Xtr)
        self.gbm = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, reg_lambda=2, random_state=42, verbose=-1).fit(Xtr, r)
        return self
    def _lin(self, X):
        Td, Tb = X[:,0], X[:,2]
        A = np.column_stack([np.ones(len(X)), Td, Td**2, Td*Tb])
        return A @ self.coef
    def predict(self, X): return self._lin(X) + self.gbm.predict(X)

def cv_scores(feats):
    idx = [FEATS.index(f) for f in feats]
    out = {}
    preds = {}
    models = list(mk_models().items()) + [('BurkeHybrid', None)]
    for name,_ in models:
        oof = np.full(len(y), np.nan)
        for trn,tst in folds:
            sc = StandardScaler().fit(X[trn][:,idx])
            m = BurkeHybrid() if name=='BurkeHybrid' else mk_models()[name]
            if name=='BurkeHybrid':
                m.fit(X[trn], y[trn]); oof[tst] = m.predict(X[tst])
            else:
                m.fit(sc.transform(X[trn][:,idx]), y[trn]); oof[tst] = m.predict(sc.transform(X[tst][:,idx]))
        ss = 1 - np.sum((y-oof)**2)/np.sum((y-y.mean())**2)
        out[name] = float(ss); preds[name] = oof
    return out, preds

r2_full, oof_full = cv_scores(FEATS)
r2_noclim, _ = cv_scores([f for f in FEATS if f not in CLIM])
oof_full['Ensemble'] = (oof_full['LightGBM']+oof_full['BurkeHybrid']+oof_full['RF'])/3
r2_full['Ensemble'] = float(1-np.sum((y-oof_full['Ensemble'])**2)/np.sum((y-y.mean())**2))
res = {m: dict(R2_full=r2_full[m], R2_noclim=r2_noclim.get(m,np.nan),
               dR2=r2_full[m]-r2_noclim.get(m,np.nan)) for m in r2_full}
for m,v in res.items(): print('%-12s R2=%.4f  noclim=%.4f  dR2=%.4f' % (m, v['R2_full'], v['R2_noclim'], v['dR2']))
json.dump(res, open('p2_cv.json','w'), indent=1)
np.savez('p2_oof.npz', y=y, **oof_full)

# ---- ML damage curve: marginal effect of T_dev as function of baseline climate ----
def marginal_curve(model, Xs, tgrid, h=0.5, use_scaler=None, idx=None):
    out=[]
    for Tb in tgrid:
        Xp = Xs.copy(); Xm = Xs.copy()
        Xp[:,2]=Tb; Xm[:,2]=Tb
        Xp[:,0]=Xs[:,0]+h; Xm[:,0]=Xs[:,0]-h
        if use_scaler is not None:
            p=model.predict(use_scaler.transform(Xp[:,idx])); m_=model.predict(use_scaler.transform(Xm[:,idx]))
        else:
            p=model.predict(Xp); m_=model.predict(Xm)
        out.append(np.mean(p-m_)/(2*h))
    return np.array(out)

tgrid = np.linspace(0,30,31)
hyb = BurkeHybrid().fit(X,y)
curve_hyb = marginal_curve(hyb, X, tgrid)
lgb_full = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2, random_state=42, verbose=-1).fit(X,y)
curve_lgb = marginal_curve(lgb_full, X, tgrid)
curve_burke = b1 + 2*b2*tgrid

# ---- Block bootstrap (by country) for hybrid curve + optimum ----
isos = d.iso_code.unique(); B=150
boot_curves=np.zeros((B,len(tgrid))); boot_opt=[]
rng=np.random.RandomState(42)
for b in range(B):
    bs = rng.choice(isos, size=len(isos), replace=True)
    parts = [d[d.iso_code==i] for i in bs]
    db = pd.concat(parts)
    Xb = db[FEATS].values; yb = db.g_res.values
    hb = BurkeHybrid().fit(Xb,yb)
    c = marginal_curve(hb, Xb, tgrid)
    boot_curves[b]=c
    sg = np.where(np.diff(np.sign(c))<0)[0]
    boot_opt.append(tgrid[sg[0]]+0.5 if len(sg) else np.nan)
lo,hi = np.nanpercentile(boot_curves,[5,95],axis=0)
opt_arr=np.array([o for o in boot_opt if not np.isnan(o)])
print('Hybrid optimum: %.1fC  boot 90%% CI [%.1f, %.1f]  (n=%d/%d crossings)' %
      (tgrid[np.where(np.diff(np.sign(curve_hyb))<0)[0][0]]+0.5 if (np.diff(np.sign(curve_hyb))<0).any() else np.nan,
       np.percentile(opt_arr,5), np.percentile(opt_arr,95), len(opt_arr), B))
np.savez('p2_curves.npz', tgrid=tgrid, hyb=curve_hyb, lgbc=curve_lgb, burke=curve_burke, lo=lo, hi=hi, boot_opt=opt_arr)

# ---- +2C uniform warming: per-country growth impact (last decade) ----
rec = d[d.year>=2013].copy()
Xr = rec[FEATS].values
X2 = Xr.copy(); X2[:,0]=X2[:,0]+2.0
rec['dmg2C'] = hyb.predict(X2) - hyb.predict(Xr)
dmg = rec.groupby(['iso_code','country']).dmg2C.mean().reset_index().sort_values('dmg2C')
dmg.to_csv('p2_damages2C.csv', index=False)
print('\n+2C growth impact (pp/yr), selected:')
for iso in ['GHA','NGA','IND','USA','DEU','NOR','CAN','RUS']:
    row=dmg[dmg.iso_code==iso]
    if len(row): print('  %s %+0.2f' % (iso, row.dmg2C.values[0]))
d.to_csv('p2_panel_final.csv', index=False)
pickle.dump(dict(b1=b1,b2=b2,Topt=Topt), open('p2_anchor.pkl','wb'))
