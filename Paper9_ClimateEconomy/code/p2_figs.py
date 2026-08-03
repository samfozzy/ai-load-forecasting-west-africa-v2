import os, json, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import lightgbm as lgb, shap
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110,'savefig.dpi':300,'savefig.bbox':'tight'})
C=['#0173B2','#DE8F05','#029E73','#D55E00','#CC78BC','#949494','#56B4E9','#7A4FA3']
os.makedirs('figs_p2',exist_ok=True)
d=pd.read_csv('p2_panel_final.csv')

# F01 trends
fig,ax=plt.subplots(1,2,figsize=(9,3.2))
gm=d.groupby('year')[['growth']].mean(); tm=d.groupby('year')[['Ta']].mean()
ax[0].plot(gm.index,gm.growth,color=C[0],lw=1.5); ax[0].axhline(0,ls=':',c='gray',lw=.8)
ax[0].set(title='(a) Mean GDP per-capita growth',xlabel='Year',ylabel='% per year')
ax[1].plot(tm.index,tm.Ta,color=C[3],lw=1.5)
ax[1].set(title='(b) Mean population-adjusted temperature',xlabel='Year',ylabel='deg C')
plt.tight_layout(); plt.savefig('figs_p2/P2F01_trends.png'); plt.close()

# F02 attenuation scatter
u=d.drop_duplicates('iso_code')
fig,ax=plt.subplots(figsize=(4.8,4))
ax.scatter(u.T_base,u.T_base_adj,s=14,alpha=.6,color=C[0])
big=u[u.iso_code.isin(['CAN','RUS','CHN','USA','NOR','FIN','KAZ','MNG'])]
ax.scatter(big.T_base,big.T_base_adj,s=26,color=C[3])
for _,r in big.iterrows(): ax.annotate(r.iso_code,(r.T_base,r.T_base_adj),fontsize=7,xytext=(3,3),textcoords='offset points')
lims=[-8,30]; ax.plot(lims,lims,'k--',lw=.8); ax.set(xlim=lims,ylim=lims,xlabel='Area-average baseline (deg C)',ylabel='Population-adjusted baseline (deg C)',title='Where people live is warmer than where land is')
plt.savefig('figs_p2/P2F02_attenuation.png'); plt.close()

# F03 specification chart
specs=[('Area-T, FE',-0.0015,0.835,-12.2),('Adj-T, FE',-0.0001,0.994,np.nan),('Adj-T, FE+trends',-0.0296,0.023,11.8),('Adj-T, trends, lag sample',-0.0258,0.014,8.95)]
fig,ax=plt.subplots(figsize=(6.4,3))
xp=np.arange(len(specs))
ax.bar(xp,[s[1] for s in specs],color=[C[5] if s[2]>0.05 else C[2] for s in specs])
for i,s in enumerate(specs):
    ax.text(i,s[1]-0.002,'p=%.3f'%s[2],ha='center',fontsize=7.5)
    if not np.isnan(s[3]) and s[2]<0.05: ax.text(i,0.001,'T*=%.1f'%s[3],ha='center',fontsize=7.5,color=C[3])
ax.axhline(0,c='k',lw=.8); ax.set_xticks(xp,[s[0] for s in specs],rotation=12,fontsize=7.5)
ax.set(ylabel='Quadratic coefficient on T',title='Specification sensitivity: measurement drives identification')
plt.savefig('figs_p2/P2F03_specs.png'); plt.close()

# F04 binned scatter by climate tercile
d['tb_terc']=pd.qcut(d.T_base_adj,3,labels=['Cold','Temperate','Hot'])
fig,axs=plt.subplots(1,3,figsize=(9.6,3),sharey=True)
for ax,(lab,g) in zip(axs,d.groupby('tb_terc',observed=True)):
    bins=pd.qcut(g.T_dev,12,duplicates='drop')
    m=g.groupby(bins,observed=True).agg(x=('T_dev','mean'),ym=('g_res','mean'))
    ax.scatter(m.x,m.ym,s=22,color=C[0])
    cf=np.polyfit(g.T_dev,g.g_res,1)
    xs=np.linspace(g.T_dev.min(),g.T_dev.max(),20)
    ax.plot(xs,np.polyval(cf,xs),color=C[3],lw=1.6)
    ax.axhline(0,ls=':',c='gray',lw=.8); ax.set(title='%s (slope %+.2f)'%(lab,cf[0]),xlabel='Temperature deviation (C)')
axs[0].set_ylabel('Residual growth (pp)')
fig.suptitle('Warming shocks help cold economies, hurt hot ones',y=1.03,fontsize=10)
plt.tight_layout(); plt.savefig('figs_p2/P2F04_binned.png'); plt.close()

# F05 flowchart
fig,ax=plt.subplots(figsize=(9.2,4)); ax.axis('off')
def box(x,y,w,h,t,fc='#EAF2F8'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012',fc=fc,ec='#34495E',lw=1)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7.4)
def arr(a,b,c_,dd): ax.add_patch(FancyArrowPatch((a,b),(c_,dd),arrowstyle='-|>',mutation_scale=10,color='#34495E'))
box(.01,.68,.18,.26,'FAOSTAT temp change\n+ Berkeley climatology\n(area & pop-adjusted)')
box(.01,.36,.18,.24,'OWID / Maddison\nGDP per capita\n135 countries 1962-2022')
box(.01,.05,.18,.24,'Synthetic testbed\n(documented drivers)\nground truth')
box(.24,.55,.18,.3,'FE residualization\ncountry+year FE\n+ country trends (FWL)')
box(.24,.13,.18,.3,'Fidelity experiment\npooled vs within\nSHAP vs truth')
box(.47,.55,.19,.3,'Models (7)\nQuad-FE anchor/Ridge/\nRF/XGB/LGBM/MLP/\nBurke-guided hybrid')
box(.47,.13,.19,.3,'Damage surface\nME(T) curves +\nblock bootstrap')
box(.71,.55,.13,.26,'Country-CV\nR2 & dR2\n(honesty)')
box(.71,.16,.13,.26,'+2C damages\nby country;\nGhana focus')
box(.87,.36,.12,.3,'SHAP +\ncurve overlay\n+ optimum CI')
arr(.19,.8,.24,.75); arr(.19,.48,.24,.65); arr(.19,.17,.24,.28); arr(.42,.7,.47,.7)
arr(.56,.55,.56,.43); arr(.66,.7,.71,.68); arr(.66,.28,.71,.29); arr(.84,.68,.87,.55); arr(.84,.29,.87,.45)
ax.set_title('Paper 2 framework: theory-anchored ML damage estimation with ground-truth-validated attribution',fontsize=9.5)
plt.savefig('figs_p2/P2F05_flowchart.png'); plt.close()

# F06 CV bars
cv=json.load(open('p2_cv.json'))
ms=[m for m in cv if m!='Ensemble']
fig,ax=plt.subplots(figsize=(7,3))
xp=np.arange(len(ms))
ax.bar(xp-.2,[cv[m]['R2_full']*100 for m in ms],.4,color=C[0],label='full features')
ax.bar(xp+.2,[cv[m]['R2_noclim']*100 for m in ms],.4,color=C[5],label='without climate')
ax.axhline(0,c='k',lw=.8); ax.set_xticks(xp,ms,rotation=15,fontsize=8)
ax.set(ylabel='Country-grouped CV R2 (%)',title='Out-of-sample honesty: climate explains <1% of annual growth variance')
ax.legend(frameon=False,fontsize=8)
plt.savefig('figs_p2/P2F06_cv.png'); plt.close()

# F07 damage curve (KEY)
zm=np.load('p2_curves_main.npz'); zb=np.load('p2_boot_final.npz')
tg=zm['tgrid']
fig,ax=plt.subplots(figsize=(6.6,3.8))
ax.fill_between(tg,zb['lo'],zb['hi'],color=C[0],alpha=.15,label='Hybrid 90% block-bootstrap band')
ax.plot(tg,zm['hyb'],color=C[0],lw=2,label='Burke-guided hybrid (ML)')
ax.plot(tg,zm['lgbc'],color=C[2],lw=1.4,ls='--',label='LightGBM (unguided)')
ax.plot(tg,zm['burke'],color=C[3],lw=1.4,ls='-.',label='Quadratic FE (econometric)')
ax.axhline(0,c='k',lw=.8)
for tb,lab in [(8.4,'DEU'),(11.8,'USA'),(27.2,'GHA')]:
    ax.axvline(tb,ls=':',c='gray',lw=.8); ax.text(tb,ax.get_ylim()[0]*0. -0.28,lab,fontsize=7,ha='center',color='gray')
ax.set(xlabel='Baseline climate (deg C)',ylabel='Marginal effect of +1C shock on growth (pp)',title='The temperature-growth damage surface')
ax.legend(frameon=False,fontsize=7.5)
plt.savefig('figs_p2/P2F07_damage_curve.png'); plt.close()

# F08 optimum histogram
fig,ax=plt.subplots(figsize=(4.6,2.8))
ax.hist(zb['boot_opt'],bins=np.arange(0,26,2),color=C[4],edgecolor='white')
ax.axvline(11.0,color=C[3],lw=1.6); ax.text(11.3,ax.get_ylim()[1]*.9,'point est. 11 C',fontsize=7.5,color=C[3])
ax.set(xlabel='Zero-crossing temperature (C)',ylabel='Bootstrap count',title='Distribution of the growth-optimal climate')
plt.savefig('figs_p2/P2F08_optimum.png'); plt.close()

# F09 damages bars
dm=pd.read_csv('p2_damages2C.csv')
sel=pd.concat([dm.head(10),dm.tail(6)])
fig,ax=plt.subplots(figsize=(7.4,3.6))
cols=[C[3] if v<0 else C[2] for v in sel.dmg2C]
cols=[C[1] if i=='GHA' else c for i,c in zip(sel.iso_code,cols)]
ax.barh(range(len(sel)),sel.dmg2C,color=cols)
ax.set_yticks(range(len(sel)),sel.iso_code,fontsize=7.5); ax.axvline(0,c='k',lw=.8)
gh=dm[dm.iso_code=='GHA'].dmg2C.values[0]
ax.set(xlabel='Predicted growth impact of +2C (pp per year)',title='Uniform +2C warming: most-harmed and most-insulated economies (Ghana %+.2f pp)'%gh)
plt.savefig('figs_p2/P2F09_damages.png'); plt.close()

# F10 Ghana panel
g=d[d.iso_code=='GHA']
fig,ax=plt.subplots(1,2,figsize=(8.6,3))
ax[0].plot(g.year,g.Ta,color=C[3],lw=1.4); ax[0].set(title='(a) Ghana annual temperature',xlabel='Year',ylabel='deg C')
ax[1].plot(g.year,g.growth,color=C[0],lw=1.2); ax[1].axhline(0,ls=':',c='gray',lw=.8)
ax[1].set(title='(b) Ghana GDP per-capita growth',xlabel='Year',ylabel='%')
fig.suptitle('Ghana: %.1fC above the estimated growth optimum'%(g.T_base_adj.iloc[0]+g.temp_anom.tail(10).mean()-11.0),y=1.04,fontsize=10)
plt.tight_layout(); plt.savefig('figs_p2/P2F10_ghana.png'); plt.close()

# F11-F13 fidelity: pooled vs within + dependence
z=np.load('p2_fidelity.npz',allow_pickle=True)
feats=list(z['feats']); imp=z['imp']; lab=z['lab']
s=pd.read_csv('global_climate_impact_1990_2025.csv')
dd=s.dropna(subset=feats+['GDP_Loss_Climate_Pct','ISO3']).copy()
# within-transform (remedy)
W=dd.groupby('ISO3')[feats+['GDP_Loss_Climate_Pct']].transform(lambda x: x-x.mean())
Xw=W[feats].values; yw=W['GDP_Loss_Climate_Pct'].values
mw=lgb.LGBMRegressor(n_estimators=500,learning_rate=0.03,num_leaves=31,random_state=42,verbose=-1).fit(Xw,yw)
svw=shap.TreeExplainer(mw).shap_values(Xw); impw=np.abs(svw).mean(0)
names=[f.replace('_0to100','').replace('_Index','').replace('_Deg','').replace('_SqKm','').replace('_Pct','').replace('_ug_m3','') for f in feats]
colmap={2:C[2],1:C[1],0:C[5]}
fig,ax=plt.subplots(1,2,figsize=(9.4,3.4))
o=np.argsort(imp); ax[0].barh(np.array(names)[o],imp[o],color=[colmap[l] for l in lab[o]])
ax[0].set_title('(a) Pooled panel: placebos outrank a true driver')
o2=np.argsort(impw); ax[1].barh(np.array(names)[o2],impw[o2],color=[colmap[l] for l in lab[o2]])
ax[1].set_title('(b) Within-transformed: truth restored')
import matplotlib.patches as mp
fig.legend(handles=[mp.Patch(color=C[2],label='documented driver'),mp.Patch(color=C[1],label='partial (via temperature)'),mp.Patch(color=C[5],label='placebo')],ncol=3,loc='lower center',frameon=False,fontsize=8)
fig.suptitle('Ground-truth attribution fidelity (mean |SHAP|)',fontsize=10)
plt.tight_layout(rect=[0,0.07,1,1]); plt.savefig('figs_p2/P2F11_fidelity.png'); plt.close()
# temperature dependence on synthetic (documented positive)
fig,ax=plt.subplots(figsize=(4.6,3))
ax.scatter(z['x_temp'],z['sv_temp'],s=3,alpha=.2,color=C[0])
cf=np.polyfit(z['x_temp'],z['sv_temp'],1)
xs=np.linspace(z['x_temp'].min(),z['x_temp'].max(),20)
ax.plot(xs,np.polyval(cf,xs),color=C[3],lw=1.8)
ax.set(xlabel='Temperature anomaly (C)',ylabel='SHAP value for GDP loss',title='Documented positive warming-loss link recovered (slope %+.3f)'%cf[0])
plt.savefig('figs_p2/P2F12_dependence.png'); plt.close()
# fidelity metrics after remedy
from scipy.stats import mannwhitneyu, spearmanr
u_,p_=mannwhitneyu(impw[lab==2],impw[lab==0],alternative='greater'); auc_w=u_/((lab==2).sum()*(lab==0).sum())
rho_w,_=spearmanr(lab,impw)
json.dump(dict(pooled=dict(auc=float(z['auc']),rho=float(z['rho'])),within=dict(auc=float(auc_w),rho=float(rho_w)),temp_rank_pooled=int(np.argsort(-imp).tolist().index(feats.index('Temperature_Anomaly_C'))+1),temp_rank_within=int(np.argsort(-impw).tolist().index(feats.index('Temperature_Anomaly_C'))+1)),open('p2_fidelity_summary.json','w'),indent=1)
print('fidelity within: AUC=%.2f rho=%.2f | temp rank pooled->within: %d -> %d'%(auc_w,rho_w,np.argsort(-imp).tolist().index(feats.index('Temperature_Anomaly_C'))+1,np.argsort(-impw).tolist().index(feats.index('Temperature_Anomaly_C'))+1))

# F14 heterogeneity by continent
cont=d.dropna(subset=['Continent']).groupby('Continent').T_base_adj.mean()
zm=np.load('p2_curves_main.npz')
me=np.interp(cont.values,zm['tgrid'],zm['hyb'])
fig,ax=plt.subplots(figsize=(5.6,3))
o=np.argsort(me)
ax.bar(np.array(cont.index)[o],me[o],color=[C[3] if v<0 else C[2] for v in me[o]])
ax.axhline(0,c='k',lw=.8); ax.tick_params(axis='x',rotation=20)
ax.set(ylabel='ME of +1C at continental mean climate (pp)',title='Continental incidence of marginal warming')
plt.savefig('figs_p2/P2F14_continent.png'); plt.close()
print('figs:',len(os.listdir('figs_p2')))
