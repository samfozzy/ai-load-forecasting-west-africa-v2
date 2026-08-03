import os, json
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import layers as L, Model, callbacks, optimizers
import random

def set_seed(s=42):
    np.random.seed(s); random.seed(s); tf.random.set_seed(s)
set_seed()

en=pd.read_csv('owid-energy-data.csv')
syn=pd.read_csv('global_climate_impact_1990_2025.csv')[['ISO3','Continent']].drop_duplicates()
world=en[en.iso_code.notna()&~en.iso_code.astype(str).str.startswith('OWID')&(en.year.between(2000,2024))].copy()
world['gdppc']=world.gdp/world.population
gc=['coal_electricity','gas_electricity','oil_electricity','hydro_electricity','solar_electricity','wind_electricity','nuclear_electricity','biofuel_electricity','other_renewable_electricity']
world['total_gen']=world[gc].sum(axis=1)
for c in ['coal','gas','oil','hydro']:
    world[c+'_sh']=world[c+'_electricity']/world.total_gen.replace(0,np.nan)
world['sw_sh']=(world.solar_electricity+world.wind_electricity)/world.total_gen.replace(0,np.nan)
world=world.dropna(subset=['per_capita_electricity'])
world=world[world.per_capita_electricity>0]
world['lp']=np.log(world.per_capita_electricity)
world['lg']=np.log(world.gdppc.where(world.gdppc>0))
world=world.sort_values(['iso_code','year'])
world['lg']=world.groupby('iso_code')['lg'].transform(lambda s: s.ffill().bfill())
FE=['lp','lg','hydro_sh','gas_sh','oil_sh','coal_sh','sw_sh']
world[FE]=world.groupby('iso_code')[FE].transform(lambda s: s.interpolate(limit=3).ffill().bfill())
afr=set(syn[syn.Continent=='Africa'].ISO3)

W=8; HORIZONS=[1,3,5]
def build(df):
    X,y,meta=[],[],[]
    for iso,g in df.groupby('iso_code'):
        g=g.sort_values('year').reset_index(drop=True)
        if g[FE].isna().any().any() or len(g)<W+1: continue
        for h in HORIZONS:
            for i in range(W-1,len(g)-h):
                X.append((h,g[FE].iloc[i-W+1:i+1].values))
                y.append(g.lp.iloc[i+h]-g.lp.iloc[i])
                meta.append((iso,int(g.year.iloc[i+h]),h,float(g.per_capita_electricity.iloc[i+h]),float(g.per_capita_electricity.iloc[i]),float(g.lp.iloc[i])))
    meta=pd.DataFrame(meta,columns=['iso','year','h','y_raw','y_last','lp_last'])
    Xa=np.array([x[1] for x in X],np.float32); ha=np.array([x[0] for x in X],np.float32)
    return Xa,ha,np.array(y,np.float32),meta

Xa,ha,y,meta=build(world)
print('samples:',Xa.shape,'| African test rows (2020-24):',((meta.iso.isin(afr))&(meta.year>=2020)).sum())

def mase_den(h):
    d={}
    for iso,g in world[world.iso_code.isin(afr)].groupby('iso_code'):
        tr=g[g.year<=2019].per_capita_electricity.values
        if len(tr)>h: d[iso]=max(np.mean(np.abs(tr[h:]-tr[:-h])),1e-6)
    return d
DEN={h:mase_den(h) for h in HORIZONS}

def ev(m_te,p_raw):
    t=m_te.y_raw.values; e=t-p_raw
    mase=float(np.mean([abs(ee)/DEN[hh][ii] for ee,hh,ii in zip(e,m_te.h,m_te.iso) if ii in DEN[hh]]))
    return dict(MAE=float(np.mean(np.abs(e))),MAPE=float(np.mean(np.abs(e/t))*100),
                MdAPE=float(np.median(np.abs(e/t))*100),MASE=mase)

results={}
for regime in ['africa','global']:
    tr=(meta.year<=2019)&(meta.iso.isin(afr) if regime=='africa' else True)
    te=(meta.year>=2020)&meta.iso.isin(afr)
    tr=tr.values; te=te.values
    Xf=np.concatenate([Xa.reshape(len(Xa),-1),ha[:,None]],1)
    out={}
    # baselines (regime-independent, compute once under 'africa')
    if regime=='africa':
        out['Persistence']=ev(meta[te],meta[te].y_last.values)
        drift=Xa[:,-3:,0]  # last three lp values
        g3=(drift[:,2]-drift[:,0])/2.0
        p=np.exp(meta.lp_last.values+g3*ha)[te]
        out['Drift']=ev(meta[te],p)
    for name,mk in {'Ridge':lambda:Ridge(1.0),
        'LightGBM':lambda:lgb.LGBMRegressor(n_estimators=600,learning_rate=0.03,num_leaves=31,min_child_samples=30,subsample=0.85,reg_lambda=2,random_state=42,verbose=-1)}.items():
        sc=StandardScaler().fit(Xf[tr]); m=mk().fit(sc.transform(Xf[tr]),y[tr])
        out[name]=ev(meta[te],np.exp(meta[te].lp_last.values+m.predict(sc.transform(Xf[te]))))
    # Trend-guided hybrid: drift backbone + LGBM residual
    g3=(Xa[:,-1,0]-Xa[:,-3,0])/2.0
    back=g3*ha
    r=lgb.LGBMRegressor(n_estimators=500,learning_rate=0.03,num_leaves=31,min_child_samples=30,subsample=0.85,reg_lambda=2,random_state=42,verbose=-1)
    sc=StandardScaler().fit(Xf[tr]); r.fit(sc.transform(Xf[tr]),y[tr]-back[tr])
    out['TrendHybrid']=ev(meta[te],np.exp(meta[te].lp_last.values+back[te]+r.predict(sc.transform(Xf[te]))))
    # GRU
    set_seed(42)
    mu=Xa[tr].mean((0,1)); sd=Xa[tr].std((0,1))+1e-8
    inp=L.Input((W,len(FE))); hin=L.Input((1,))
    z=L.GRU(48)(inp); z=L.Dropout(0.2)(z)
    z=L.Concatenate()([z,hin]); z=L.Dense(32,activation='relu')(z); o=L.Dense(1)(z)
    gm=Model([inp,hin],o); gm.compile(optimizers.Adam(1e-3),'mse')
    iv=np.random.RandomState(0).rand(tr.sum())<0.15
    idx=np.where(tr)[0]
    gm.fit([ (Xa[idx[~iv]]-mu)/sd, ha[idx[~iv],None]], y[idx[~iv]],
           validation_data=([(Xa[idx[iv]]-mu)/sd,ha[idx[iv],None]],y[idx[iv]]),
           epochs=70,batch_size=96,verbose=0,callbacks=[callbacks.EarlyStopping(patience=8,restore_best_weights=True)])
    pg=gm.predict([(Xa[te]-mu)/sd,ha[te,None]],verbose=0).ravel()
    out['GRU']=ev(meta[te],np.exp(meta[te].lp_last.values+pg))
    results[regime]=out
    for k,v in out.items(): print(regime,f'{k:12s}',{a:round(b,3) for a,b in v.items()})

json.dump(results,open('p3_forecast.json','w'),indent=1)
np.savez('p3_forecast_data.npz', Xf_shape=Xa.shape)
meta.to_csv('p3_meta.csv',index=False)
