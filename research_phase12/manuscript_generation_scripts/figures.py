from evidence import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'svg.fonttype':'none','pdf.fonttype':42,'axes.titleweight':'bold','axes.labelcolor':'#233247',
                     'text.color':'#233247','xtick.color':'#233247','ytick.color':'#233247'})
col={'R18':'#256b98','Mobile':'#b26017','Swin':'#654590'}
teal='#19836f'; ink='#233247'
def save(fig,name):
    for ext in ('pdf','svg','png'):
        fig.savefig(F/f'{name}.{ext}',dpi=320 if ext=='png' else None,facecolor='white')
    plt.close(fig)
def plot(title,xlabel,ylabel):
    fig,ax=plt.subplots(figsize=(7.35,3.7),layout='constrained')
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel);ax.grid(axis='y',alpha=.2)
    return fig,ax
def diagram(name,title,rows):
    fig,ax=plt.subplots(figsize=(8.0,1.65+len(rows)*.9),layout='constrained')
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');ax.set_title(title,loc='left',pad=10)
    for i,row in enumerate(rows):
        n=len(row); y=1-(i+.58)/len(rows); step=1/n
        for j,t in enumerate(row):
            x=(j+.5)*step
            box=FancyBboxPatch((x-step*.425,y-.14/len(rows)),step*.85,.33/len(rows),
                 boxstyle='round,pad=0.028,rounding_size=0.025',facecolor='#edf4f7' if i%2==0 else '#eee9f5',
                 edgecolor='#b7c8d1',linewidth=.8)
            ax.add_patch(box);ax.text(x,y+.025/len(rows),t,ha='center',va='center',fontsize=8.0,linespacing=1.4)
            if j+1<n:ax.annotate('',xy=(x+.56*step,y),xytext=(x+.43*step,y),arrowprops={'arrowstyle':'->','color':'#55707e','lw':.8})
    save(fig,name)
diagram('01_framework','Comparative study workflow',[
 ['Released extrusion\nimagery','Audit integrity and\nfreeze development cohorts','Compare spatial mixers\nand pretrained systems'],
 ['Scale fit sets and\nmatch source composition','Measure routing, latency\nand calibration','Freeze standalone Swin-Tiny\nand score the official test']])
diagram('02_partitions','Release partitions and research cohorts',[
 ['610,696 images\n12 domain–pattern–class groups','488,316 official train\n122,380 official test'],
 ['Train-origin research cohorts\n2,000 development; 600 validation; 600 calibration','Eligible fit catalogue\n480,725 unique images'],
 ['Released test benchmark\n122,380 images','Exact-group sensitivity\n122,290 images']])
diagram('03_swin','Swin-Tiny classification pipeline',[
 ['224 × 224 RGB','4 × 4 patches\n56 × 56 × 96','Stage 1\n2 blocks / 3 heads','Stage 2\n28² × 192\n2 blocks / 6 heads'],
 ['Stage 3\n14² × 384\n6 blocks / 12 heads','Stage 4\n7² × 768\n2 blocks / 24 heads','Layer norm and\nglobal average pooling','768 → 3 logits\nGood / Under / Over']])
fig,ax=plot('Matched attention minus static spatial mixing','Macro F1 difference (percentage points)','')
subset=[a for a in attention if a[0] in ('attention minus static fine','attention minus static coarse') and a[1]!='defect_accept']
for j,(n,g,v,ci,_) in enumerate(subset):
    lo,hi=map(float,ci.strip('[]').split(','));ax.errorbar(v,j,xerr=[[v-lo],[hi-v]],fmt='o',color=col['Swin'] if 'fine' in n else col['R18'],capsize=3)
ax.axvline(0,color='#89969b',lw=1);ax.set_yticks(range(len(subset)),[('Fine' if 'fine' in x[0] else 'Coarse')+' · '+x[1].replace('all','overall') for x in subset]);ax.invert_yaxis()
save(fig,'04_attention')
fig,ax=plot('Small-data comparison at 1,440 matched updates','Training images','Development macro F1')
for a in ('R18','Swin'):
    v=[x for x in small if x[1]==a];ax.plot([x[0] for x in v],[x[2] for x in v],marker='o',color=col[a],label=label[a])
ax.set_xscale('log',base=2);ax.set_xticks([500,1000,2000,4000],['500','1K','2K','4K']);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False)
save(fig,'05_small_data')
fig,axes=plt.subplots(1,2,figsize=(8.0,3.6),layout='constrained')
for a in models:
    v=[x for x in scale if x[1]==a];axes[0].plot([x[0] for x in v],[x[2] for x in v],marker='o',color=col[a],label=label[a])
    steps=(1440,2880,7512);axes[1].plot(steps,[D['exposure'][a][str(j)]['all'] for j in steps],marker='o',color=col[a])
axes[0].set(xscale='log',xticks=[4000,10000,25000,50000,100000],xticklabels=['4K','10K','25K','50K','100K'],
            title='Balanced cohorts',xlabel='Fit images',ylabel='Development macro F1')
axes[1].set(title='Full natural mixture',xlabel='Matched optimizer updates')
for ax in axes:ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2)
axes[0].legend(frameon=False,fontsize=8)
save(fig,'06_large_scale')
fig,ax=plot('Real-only minus matched real–synthetic mixture','Macro F1 difference (percentage points)','')
rows=[r for r in source if r[2] in ('all','infill')]
for j,(a,n,g,*v) in enumerate(rows):
    x=float(v[-2]);lo,hi=map(float,v[-1].strip('[]').split(','));ax.errorbar(x,j,xerr=[[x-lo],[hi-x]],fmt='o',capsize=3,color=col[a])
ax.set_yticks(range(len(rows)),[label[a]+' · '+str(int(n.split('/')[0])//1000)+'K '+g.replace('all','overall') for a,n,g,*_ in rows]);ax.invert_yaxis();ax.axvline(0,color='#89969b')
save(fig,'07_source')
fig,ax=plt.subplots(figsize=(8.0,3.1),layout='constrained')
ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');ax.set_title('Investigated confidence-adaptive classifier',loc='left')
def node(x,y,t,color):
    ax.add_patch(FancyBboxPatch((x-.093,y-.075),.186,.15,boxstyle='round,pad=.012,rounding_size=.02',
                               facecolor=color,edgecolor='#b7c8d1',linewidth=.8))
    ax.text(x,y,t,ha='center',va='center',fontsize=8.2)
def arrow(x,y,u,v):ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops={'arrowstyle':'->','color':'#55707e','lw':1.1})
node(.11,.50,'Native JPEG and\nnormalization','#edf4f7')
node(.36,.50,'ResNet18 and\ncalibrated entropy','#edf4f7')
node(.63,.74,'Low entropy\nretain CNN output','#edf4f7')
node(.63,.27,'High entropy\nrun Swin-Tiny','#eee9f5')
node(.88,.50,'Final class from\nselected output','#edf4f7')
arrow(.214,.50,.254,.50);arrow(.465,.53,.525,.69);arrow(.465,.47,.525,.31)
arrow(.734,.71,.775,.55);arrow(.734,.30,.775,.45)
save(fig,'08_cascade')
fig,axes=plt.subplots(1,2,figsize=(8.0,3.7),layout='constrained',sharey=True)
for ax,panel in zip(axes,('balanced','natural_proxy')):
    baseline=list(models)
    pfx=f'full/{panel}/'
    pts=[]
    for k,v in A['by_policy'].items():
        if not k.startswith(pfx):continue
        p=k[len(pfx):]; x=v['mean']; y=E[p]['metrics']['all']['f1']; pts.append((x,y))
        if p in baseline:ax.scatter(x,y,color=col[p],label=label[p],marker='o',s=40,zorder=3)
        elif p=='R18/entropy/20/replace':ax.scatter(x,y,color=teal,label='Primary cascade',marker='D',s=40,zorder=3)
        else:ax.scatter(x,y,color='#87939b',marker='x',s=28)
    frontier=[]; best=-1
    for x,y in sorted(pts):
        if y>best:frontier.append((x,y));best=y
    ax.step(*zip(*frontier),where='post',color='#adb8bf',lw=1,alpha=.85)
    ax.set(title=panel.replace('_',' ').title(),xlabel='Mean latency (ms)');ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('Development macro F1');axes[0].yaxis.set_major_formatter(PercentFormatter(1));axes[0].legend(frameon=False,fontsize=7)
save(fig,'09_pareto')
fig,axes=plt.subplots(1,2,figsize=(7.8,3.6),layout='constrained',sharey=True)
for ax,pan in zip(axes,('balanced','natural_proxy')):
    pos=np.arange(2)
    for offset,k,color,name in [(-.18,'Swin',col['Swin'],'Standalone Swin'),(.18,'R18/entropy/20/replace',teal,'Cascade')]:
        d=A['by_policy'][f'full/{pan}/{k}'];ax.bar(pos+offset,[d['mean'],d['p95']],width=.33,color=color,label=name)
    ax.set(xticks=pos,xticklabels=['Mean','95th percentile'],title=pan.replace('_',' ').title());ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('Latency (ms)');axes[0].legend(frameon=False,fontsize=8)
save(fig,'10_latency')
fig,axes=plt.subplots(1,3,figsize=(8.1,2.9),layout='constrained')
for ax,k in zip(axes,keys):
    z=np.asarray(C[k]['released']['all']['confusion']); y=z/z.sum(1)[:,None]
    ax.imshow(y,cmap='Blues',vmin=0,vmax=1)
    for i in range(3):
        for j in range(3):ax.text(j,i,f'{100*y[i,j]:.1f}%',ha='center',va='center',color='white' if y[i,j]>.52 else ink)
    ax.set(xticks=range(3),yticks=range(3),xticklabels=('Good','Under','Over'),yticklabels=('Good','Under','Over'),
           title=label[k.split('_')[0]],xlabel='Predicted')
axes[0].set_ylabel('Nominal label')
save(fig,'11_confusion')
fig,axes=plt.subplots(1,2,figsize=(8.0,3.6),layout='constrained')
for ax,groups,fun,title in [(axes[0],['Good','Under','Over'],lambda k,g:C[k]['released']['all']['f1'][['Good','Under','Over'].index(g)],'Class F1'),
    (axes[1],subgroups[2:],lambda k,g:f1(k,g),'Domain and pattern macro F1')]:
    y=np.arange(len(groups));ax.set_yticks(y,[g.replace('_',' ') for g in groups]);ax.invert_yaxis()
    for k,m in zip(keys,('o','s','^')):ax.scatter([fun(k,g) for g in groups],y,c=col[k.split('_')[0]],marker=m,label=label[k.split('_')[0]])
    ax.set(title=title,xlabel='F1',xlim=(.825,1));ax.xaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='x',alpha=.2)
axes[0].legend(frameon=False,fontsize=7)
save(fig,'12_subgroups')
for kind,name in [('calibration','13_calibration'),('risk','14_risk_coverage')]:
    fig,axes=plt.subplots(1,2,figsize=(7.8,3.4),layout='constrained')
    for ax,g in zip(axes,('all','real_infill')):
        if kind=='calibration':ax.plot([.33,1],[.33,1],':',c='#89969b')
        for k in keys:
            v=Q[k]['released'][g]; c=col[k.split('_')[0]]
            if kind=='calibration':
                ss=[j for j in v['bins'] if j['n']];x=[j['confidence'] for j in ss]; y=[j['accuracy'] for j in ss]
            else:x=v['coverage'];y=v['risk']
            ax.plot(x,y,color=c,marker='o' if kind=='calibration' else None,label=label[k.split('_')[0]],lw=1.4)
        ax.set(title='Released test' if g=='all' else 'Real infill',xlabel='Mean confidence' if kind=='calibration' else 'Automatic coverage',
               ylabel='Observed accuracy' if kind=='calibration' else 'Error among acted images')
        ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.2)
    axes[0].legend(frameon=False,fontsize=7)
    save(fig,name)
fig,ax=plot('Sensitivity to similarity exclusions','Benchmark','Macro F1')
for k in keys:
    a=k.split('_')[0];ax.plot(range(5),[f1(k,b=b) for b in masks],marker='o',color=col[a],label=label[a])
ax.set_xticks(range(5),[x+'\n'+f"{C[primary][b]['all']['n']:,}" for x,b in zip(['Released','Exact filtered','dHash > 3','dHash > 4','dHash > 6'],masks)])
ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False,fontsize=8)
save(fig,'15_leakage')
