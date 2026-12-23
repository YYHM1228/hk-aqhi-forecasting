"""Figures for the English report. Run after report_diagnostics.py and report_boundary_check.py."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib-cache'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as dates
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

TAB=ROOT/'results'/'tables'
CK=ROOT/'report'/'checks'
OUT=ROOT/'report'/'draft_figures'
OUT.mkdir(exist_ok=True,parents=True)
blue, orange, grey, ink, teal='#174e82','#bd521a','#67737c','#162432','#06766e'
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.labelsize':9,
  'xtick.labelsize':8.6,'ytick.labelsize':8.6,'legend.fontsize':8.5,'text.color':ink,
  'axes.labelcolor':ink,'axes.edgecolor':grey,'xtick.color':ink,'ytick.color':ink,
  'axes.linewidth':.55,'axes.spines.top':False,'axes.spines.right':False,
  'axes.axisbelow':True,'lines.linewidth':1.4,'lines.markersize':4,
  'axes.grid':True,'axes.grid.axis':'y','grid.color':'#d9e0e5','grid.linewidth':.45,
  'xtick.major.size':2,'ytick.major.size':2,'xtick.major.pad':3,'ytick.major.pad':3,
  'legend.frameon':False,'legend.handlelength':1.7,'legend.columnspacing':1,
  'legend.handletextpad':.45,'legend.borderaxespad':.25,'axes.labelpad':3,
  'pdf.fonttype':42})
def new(height, width=3.2):
    fig,ax=plt.subplots(figsize=(width,height),layout='constrained')
    fig.get_layout_engine().set(w_pad=.025,h_pad=.025)
    return fig,ax
def done(name):
    plt.savefig(OUT/(name+'.png'),dpi=380,facecolor='white')
    plt.close()
def read(name,folder=TAB):
    return pd.read_csv(folder/(name+'.csv'))
hs=['1','3','6','12','24']
xs=np.arange(5)

f,a=new(1.85)
tr=read('transitions',CK)
bars=a.bar(xs,tr.unchanged*100,color=[blue,blue,blue,orange,blue],width=.62)
a.bar_label(bars,fmt='%.1f',fontsize=8.5,padding=2)
a.set(xticks=xs,xticklabels=hs,ylim=(0,101),yticks=[0,25,50,75,100],
      xlabel='Forecast horizon (hours)',ylabel='Same AQHI (%)')
done('01_persistence')

f,a=new(1.87)
hour=read('hours',CK)
for n,c,ls in [('general',blue,'-'),('roadside',orange,'--')]:
    a.plot(hour.hour,hour[n],ls,color=c,label=n.capitalize())
a.legend(loc='upper left',ncol=2)
a.set(xlim=(0,23),ylim=(2.45,4.75),yticks=[2.5,3,3.5,4,4.5],xticks=[0,4,8,12,16,20,23],
      xlabel='Hour in the processed data',ylabel='Mean AQHI')
done('02_diurnal')

f,a=new(3.46)
st=read('station_observed',CK)
a.grid(False);a.grid(axis='x')
a.barh(st.station,st.freq*100,color=np.where(st.station_type=='roadside',orange,blue),height=.65)
a.tick_params(axis='y',labelsize=8.2,length=0)
a.set(xlim=(0,3.21),xticks=[0,1,2,3],xlabel='Observed station-hours with AQHI ≥ 7 (%)')
done('03_stations')

# Two parallel prediction tasks with evaluation common to both.
f=plt.figure(figsize=(6.66,2.04))
a=f.add_axes([0,0,1,1])
a.set(xlim=(0,480),ylim=(0,147))
a.axis('off')
def box(x,y,w,h,title,detail=None,color=ink):
    a.add_patch(Rectangle((x,y),w,h,ec=color,fc='white',lw=.8))
    a.text(x+w/2,y+h/2+(5.8 if detail else 0),title,ha='center',va='center',size=9.3,weight='bold',color=color)
    if detail:
        a.text(x+w/2,y+h/2-6.2,detail,ha='center',va='center',size=8.7,color=ink)
def arrow(x,y,X,Y):
    a.annotate('',xy=(X,Y),xytext=(x,y),arrowprops={'arrowstyle':'-|>','color':ink,'lw':.75,'shrinkA':.3,'shrinkB':.5,'mutation_scale':8})
box(1,119,478,26,'Hourly AQHI from 18 stations, January 2021 to June 2026','Align hours, flag missing values and split by time')
box(1,74,265,31,'Regression at 1, 3, 6, 12 and 24 hours','Three baselines, Ridge, HGB, GRU, LSTM and TCN',blue)
box(282,74,197,31,'Classification at 24 hours','Persistence, logistic regression and HGB',teal)
box(1,30,131,30,'Model comparison','Select by validation MAE',blue)
box(141,30,125,30,'HGB ablation','Compare two input sets',blue)
box(282,30,197,30,'High-risk alerts','Select by average precision, set cutoff by F1',teal)
box(1,1,478,17,'Test results for January 2025 to June 2026')
for x in [133,380]: arrow(x,119,x,105)
for x in [66,203,380]: arrow(x,74,x,60);arrow(x,30,x,18)
done('04_design')

f,a=new(2.1)
for name,c,ls,mk in [('GRU',blue,'-','o'),('LSTM',orange,'--','s'),('TCN',teal,'-.','^')]:
    curve=read(name.lower()+'_training_history')
    vals=curve.validation_normalized_mae
    a.plot(curve.epoch,vals,ls,color=c,label=name)
    i=vals.idxmin()
    a.plot(curve.epoch[i],vals[i],marker=mk,color=c,ms=5,mec='white',mew=.5)
a.set(xlim=(.8,15.2),ylim=(.343,.394),xticks=[1,3,5,7,9,11,13,15],yticks=[.35,.36,.37,.38,.39],xlabel='Epoch',ylabel='Normalized validation MAE')
a.legend(ncol=3,loc='upper right')
done('05_training')

f,a=new(2.15)
res=read('final_selected_methods')
a.plot(xs,res.persistence_mae,'s--',color=grey,label='Persistence')
a.plot(xs,res.mae_test,'o-',color=blue,label='Validation choice',markerfacecolor='white')
a.set(xticks=xs,xticklabels=hs,ylim=(0,1.08),yticks=[0,.2,.4,.6,.8,1],
      xlabel='Forecast horizon (hours)',ylabel='Test MAE (AQHI points)')
a.legend(ncol=2,loc='upper left')
done('06_errors')

f,a=new(2.26)
b=read('hgb_spatial_gain_day_block_bootstrap')
for d,off,c,marker in [(1,-.11,grey,'s'),(3,.11,blue,'o')]:
    bb=b[b.block_length_days==d]
    mean=bb.relative_mae_reduction
    a.errorbar(xs+off,mean*100,yerr=[(mean-bb.ci95_relative_low)*100,(bb.ci95_relative_high-mean)*100],
               color=c,capsize=2,lw=1.1,label=f'{d}-day blocks',fmt=marker)
a.axhline(0,color=ink,lw=.8,ls='--')
a.set(xticks=xs,xticklabels=hs,ylim=(-.6,14.5),yticks=[0,3,6,9,12],
      xlabel='Forecast horizon (hours)',ylabel='MAE reduction (%)')
a.legend(ncol=2,loc='upper right')
done('07_gain')

f,a=new(2.31)
pr=read('high_risk_precision_recall')
a.plot(pr.recall,pr.precision,color=blue,lw=1.15,label='HGB curve')
a.axhline(.0136022,color=grey,ls=':',lw=1.2)
for values,c,mk,label in [(read('classification_test_metrics').iloc[0],orange,'o','HGB at 0.727'),(read('classification_baseline_metrics').iloc[1],teal,'s','Binary rule')]:
    a.scatter([values.recall],[values.precision],c=c,s=24,marker=mk,edgecolor='white',lw=.6,zorder=5,label=label)
a.set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall',ylabel='Precision')
a.legend(loc='upper right')
done('08_pr')

f,a=new(2.07,6.66)
ep=read('episode',CK)
ep.target_timestamp=pd.to_datetime(ep.target_timestamp)
ep=ep[ep.target_timestamp.between('2025-04-13','2025-04-16 23:00:00')]
for h,c,ls in [(6,blue,'-'),(12,teal,'--'),(24,orange,'-.')]:
    sub=ep[ep.horizon_hours==h]
    if h==6:
        a.plot(sub.target_timestamp,sub.actual,color=ink,label='Observed',lw=1.8)
    a.plot(sub.target_timestamp,sub.pred,color=c,ls=ls,label=str(h)+' h GRU',lw=1.3)
a.set(ylim=(0,12.8),yticks=[0,2,4,6,8,10],ylabel='Mean AQHI across stations')
a.set_xlim(pd.Timestamp('2025-04-13'),pd.Timestamp('2025-04-16 23:00:00'))
a.xaxis.set_major_locator(dates.HourLocator(byhour=[0,12]))
a.xaxis.set_major_formatter(dates.DateFormatter('%d Apr, %H:%M'))
a.legend(ncol=4,loc='upper center')
done('09_event')

f,a=new(1.96)
seasons=read('season',CK)
ss=seasons.query('horizon_hours == 24').set_index('season').loc[['Spring','Summer','Autumn','Winter']]
xx=np.arange(4)
a.bar(xx-.18,ss.baseline,width=.35,color=grey,label='Persistence')
a.bar(xx+.18,ss.mae,width=.35,color=blue,label='GRU')
a.set(xticks=xx,xticklabels=ss.index,ylim=(0,.95),yticks=[0,.2,.4,.6,.8],ylabel='24 h MAE (AQHI points)')
a.legend(ncol=2,loc='upper center')
done('10_season')

