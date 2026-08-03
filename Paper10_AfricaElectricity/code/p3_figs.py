import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110,'savefig.dpi':300,'savefig.bbox':'tight'})
C=['#0173B2','#DE8F05','#029E73','#D55E00','#CC78BC','#949494','#56B4E9','#7A4FA3','#117733']
os.makedirs('figs_p3',exist_ok=True)
e=pd.read_csv('p3_panel.csv'); rec=pd.read_csv('p3_archetypes.csv',index_col=0)
CN={0:'Oil/diesel-dependent',1:'Hydropower-dominant',2:'Renewable pioneers',3:'Gas-fired systems',4:'Coal-anchored'}

# F1 demand trends
fig,ax=plt.subplots(1,2,figsize=(9,3.2))
m=e.groupby('year').per_capita_electricity.mean()
ax[0].plot(m.index,m.values,color=C[0],lw=2); ax[0].axvspan(2020,2021,color='gray',alpha=.15)
ax[0].set(title='(a) African mean per-capita generation',xlabel='Year',ylabel='kWh person$^{-1}$')
for i,iso in enumerate(['GHA','KEN','ZAF','NGA','ETH','SEN']):
    g=e[e.iso_code==iso]; ax[1].plot(g.year,g.per_capita_electricity,color=C[i],lw=1.4,label=iso)
ax[1].set(title='(b) Selected countries',xlabel='Year',yscale='log'); ax[1].legend(ncol=3,fontsize=7,frameon=False)
plt.tight_layout(); plt.savefig('figs_p3/P3F01_trends.png'); plt.close()

# F2 continental mix stacked area
agg=e.groupby('year')[['coal_electricity','gas_electricity','oil_electricity','hydro_electricity','solar_electricity','wind_electricity','other_renewable_electricity','nuclear_electricity','biofuel_electricity']].sum()
labs=['Coal','Gas','Oil','Hydro','Solar','Wind','Geo/other RE','Nuclear','Bioenergy']
fig,ax=plt.subplots(figsize=(6.8,3.4))
ax.stackplot(agg.index,[agg[c] for c in agg.columns],labels=labs,colors=C[:9],alpha=.9)
ax.set(title='African electricity generation by source (TWh)',xlabel='Year',ylabel='TWh')
ax.legend(ncol=3,fontsize=6.8,frameon=False,loc='upper left')
plt.savefig('figs_p3/P3F02_mix.png'); plt.close()

# F3 model selection
sil=json.load(open('p3_sil.json'))
fig,ax=plt.subplots(figsize=(4.6,2.8))
ks=sorted(int(k) for k in sil); ax.plot(ks,[sil[str(k)] for k in ks],marker='o',color=C[0])
ax.axvline(5,ls=':',color=C[3]); ax.set(xlabel='k',ylabel='Mean silhouette',title='Cluster-count selection (k = 5 chosen)')
plt.savefig('figs_p3/P3F03_sil.png'); plt.close()

# F4 PCA scatter
from sklearn.decomposition import PCA
Z=np.load('p3_Z.npy'); P=PCA(2).fit(Z); Y=P.transform(Z)
fig,ax=plt.subplots(figsize=(6.4,4.4))
for c in range(5):
    m_=rec.cluster.values==c
    ax.scatter(Y[m_,0],Y[m_,1],s=34,color=C[c],label=f'{CN[c]}')
for i,iso in enumerate(rec.index):
    ax.annotate(iso,(Y[i,0],Y[i,1]),fontsize=5.6,xytext=(2,2),textcoords='offset points')
ax.set(xlabel='PC1 (%.0f%%)'%(P.explained_variance_ratio_[0]*100),ylabel='PC2 (%.0f%%)'%(P.explained_variance_ratio_[1]*100),title='African electricity-transition archetypes (k-means, k = 5)')
ax.legend(fontsize=7,frameon=False)
plt.savefig('figs_p3/P3F04_pca.png'); plt.close()

# F5 archetype profile heatmap
prof=rec.groupby('cluster')[['hydro','coal','gas','oil','solar','wind','geo','demand_g','ci']].mean()
prof['ci']=prof.ci/1000
fig,ax=plt.subplots(figsize=(6.6,3))
im=ax.imshow(prof.values,cmap='YlGnBu',aspect='auto')
ax.set_xticks(range(prof.shape[1]),['Hydro','Coal','Gas','Oil','Solar','Wind','Geo','Growth %','CI (kg/kWh)'],rotation=30,ha='right',fontsize=7.5)
ax.set_yticks(range(5),[f'{CN[c]} (n={int((rec.cluster==c).sum())})' for c in range(5)],fontsize=7.5)
for i in range(5):
    for j in range(prof.shape[1]):
        ax.text(j,i,f'{prof.values[i,j]:.2f}',ha='center',va='center',fontsize=6.6,color='black' if prof.values[i,j]<.5 else 'white')
ax.set_title('Archetype profiles (2020–2024 means)')
plt.savefig('figs_p3/P3F05_profiles.png'); plt.close()

# F6 membership composition
fig,ax=plt.subplots(figsize=(7,3.4))
bot=np.zeros(5)
for j,(col,lab) in enumerate(zip(['hydro','gas','oil','coal','solar','wind','geo'],['Hydro','Gas','Oil','Coal','Solar','Wind','Geo'])):
    v=prof[col].values; ax.bar(range(5),v,bottom=bot,color=C[j],label=lab); bot+=v
ax.set_xticks(range(5),[CN[c].replace(' ','\n') for c in range(5)],fontsize=7.5)
ax.set(ylabel='Generation share',title='Mean generation mix by archetype'); ax.legend(ncol=4,fontsize=7,frameon=False)
plt.savefig('figs_p3/P3F06_composition.png'); plt.close()

# F7 Ghana stacked mix
g=e[e.iso_code=='GHA'].sort_values('year')
cols=['hydro_electricity','gas_electricity','oil_electricity','solar_electricity']
fig,ax=plt.subplots(figsize=(6.4,3.2))
ax.stackplot(g.year,[g[c] for c in cols],labels=['Hydro','Gas','Oil','Solar'],colors=[C[3],C[1],C[5],C[2]],alpha=.92)
ax.set(title='Ghana: from Akosombo hydro to a gas-fired system (TWh)',xlabel='Year',ylabel='TWh')
ax.legend(fontsize=7.5,frameon=False,loc='upper left')
plt.savefig('figs_p3/P3F07_ghana.png'); plt.close()

# F8 flowchart
fig,ax=plt.subplots(figsize=(9,3.6)); ax.axis('off')
def box(x,y,w,h,t,fc='#EAF2F8'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012',fc=fc,ec='#34495E',lw=1)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7.4)
def arr(a,b,c_,d_): ax.add_patch(FancyArrowPatch((a,b),(c_,d_),arrowstyle='-|>',mutation_scale=10,color='#34495E'))
box(.01,.4,.2,.3,'Ember/OWID electricity\n53 African countries\n2000-2024, full mix')
box(.27,.66,.21,.28,'Experiment A\nk-means archetypes\nsilhouette-selected k=5')
box(.27,.34,.21,.28,'Experiment B\ndemand forecasting\nh=1/3/5, MASE, transfer')
box(.27,.02,.21,.28,'Experiment C\ntransition drivers\nwithin-SHAP (validated)')
box(.54,.66,.19,.28,'Archetype profiles\n+ policy mapping')
box(.54,.34,.19,.28,'Honest frontier:\npersistence <=3y;\npooling null')
box(.54,.02,.19,.28,'Adoption is\nprogrammatic;\ntakeoff timeline')
box(.79,.34,.2,.3,'Ghana / SREP\nsynthesis &\nrecommendations',fc='#D5F5E3')
arr(.21,.55,.27,.8); arr(.21,.55,.27,.48); arr(.21,.55,.27,.16)
arr(.48,.8,.54,.8); arr(.48,.48,.54,.48); arr(.48,.16,.54,.16)
arr(.73,.8,.79,.55); arr(.73,.48,.79,.49); arr(.73,.16,.79,.43)
ax.set_title('Paper 3 framework',fontsize=10)
plt.savefig('figs_p3/P3F08_flow.png'); plt.close()

# F9 forecast MASE by horizon
fh=json.load(open('p3_forecast_horizons.json'))
fig,axs=plt.subplots(1,2,figsize=(9,3),sharey=True)
for ax,tag,ttl in [(axs[0],'covid','(a) Test 2020–2024'),(axs[1],'precovid','(b) Test 2015–2019')]:
    ms=['Persist','Drift','Ridge','LGBM']; w=.2
    for i,m in enumerate(ms):
        ax.bar(np.arange(3)+(i-1.5)*w,[fh[f'{tag}_h{h}'][m]['MASE'] for h in [1,3,5]],w,color=C[i],label=m)
    ax.axhline(1,ls=':',c='k',lw=.9); ax.set_xticks(range(3),['h=1','h=3','h=5']); ax.set_title(ttl)
axs[0].set_ylabel('MASE (vs in-sample naive)'); axs[0].set_ylim(0,4); axs[1].legend(frameon=False,fontsize=8)
fig.suptitle('African demand forecasting: the persistence frontier',y=1.03,fontsize=10)
plt.tight_layout(); plt.savefig('figs_p3/P3F09_mase.png'); plt.close()

# F10 transfer comparison
fc=json.load(open('p3_forecast.json'))
ms=['Ridge','LightGBM','TrendHybrid','GRU']
fig,ax=plt.subplots(figsize=(5.6,3))
xp=np.arange(len(ms))
ax.bar(xp-.2,[fc['africa'][m]['MAPE'] for m in ms],.4,color=C[0],label='Africa-only training')
ax.bar(xp+.2,[fc['global'][m]['MAPE'] for m in ms],.4,color=C[2],label='Global pooling')
ax.axhline(fc['africa']['Persistence']['MAPE'],ls=':',c=C[3],lw=1.2)
ax.text(2.9,fc['africa']['Persistence']['MAPE']+.25,'persistence',fontsize=7,color=C[3])
ax.set_xticks(xp,ms,fontsize=8); ax.set(ylabel='MAPE (%)',title='Transfer test: global pooling does not rescue the learners')
ax.legend(frameon=False,fontsize=8)
plt.savefig('figs_p3/P3F10_transfer.png'); plt.close()

# F11 drivers SHAP
z=np.load('p3_drivers.npz',allow_pickle=True)
feats=list(z['feats']); imp=z['imp']; sv=z['sv']; Xw=z['X']
nice={'sw_sh':'current S+W share','hydro_sh':'hydro share','oil_sh':'oil share','coal_sh':'coal share','gas_sh':'gas share','carbon_intensity_elec':'carbon intensity','lp':'log demand p.c.','lg':'log GDP p.c.','year':'year (cost decline)'}
fig,ax=plt.subplots(1,3,figsize=(10.4,3))
o=np.argsort(imp)
ax[0].barh([nice[feats[i]] for i in o],imp[o],color=C[2]); ax[0].set_title('(a) Mean |SHAP|, Δ(S+W) 3y')
for k,(f,ttl) in enumerate([('year','(b) Year'),('sw_sh','(c) Current S+W share')]):
    i=feats.index(f)
    ax[k+1].scatter(Xw[:,i],sv[:,i],s=4,alpha=.3,color=C[0])
    cf=np.polyfit(Xw[:,i],sv[:,i],1); xs=np.linspace(Xw[:,i].min(),Xw[:,i].max(),20)
    ax[k+1].plot(xs,np.polyval(cf,xs),color=C[3],lw=1.6); ax[k+1].set_title(ttl); ax[k+1].axhline(0,ls=':',c='gray',lw=.7)
fig.suptitle('Transition drivers (within-transformed, audited protocol); grouped CV R² = −0.03',y=1.05,fontsize=9.5)
plt.tight_layout(); plt.savefig('figs_p3/P3F11_drivers.png'); plt.close()

# F12 takeoff timeline
tk=pd.read_csv('p3_takeoff.csv')
fig,ax=plt.subplots(figsize=(5.8,3))
yrs=np.arange(2010,2025); cum=[(tk.takeoff_year<=y).sum() for y in yrs]
ax.step(yrs,cum,where='post',color=C[2],lw=2)
ax.set(xlabel='Year',ylabel='Countries with solar >= 2% of generation',title='Solar takeoffs accelerate after 2015 (27 of 49 by 2024)')
plt.savefig('figs_p3/P3F12_takeoff.png'); plt.close()

# F13 takeoff by country
fig,ax=plt.subplots(figsize=(7.6,3.2))
tk2=tk.sort_values('takeoff_year')
ax.scatter(tk2.takeoff_year,range(len(tk2)),s=18,color=C[0])
ax.set_yticks(range(len(tk2)),tk2.iso,fontsize=5.6)
ax.set(xlabel='Takeoff year (solar >= 2%)',title='Takeoff sequence; Ghana (gas archetype) not yet crossed')
plt.savefig('figs_p3/P3F13_takeoff_seq.png'); plt.close()
print('figs:',len(os.listdir('figs_p3')))
