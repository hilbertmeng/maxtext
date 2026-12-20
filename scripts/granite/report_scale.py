"""Aggregate the read-only forward probes. Run with the directory containing A/B/D/E.json."""
import csv
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def summarize(rows):
  # Equally long rows. Pool mean squares before taking the square root.
  means = ('residual_cos', 'residual_cos_tail', 'att_cos', 't_att_in_cos', 's_att_in_cos', 'route', 'feature')
  out = {}
  for key in rows[0]:
    if key in ('ce','kl','teacher_ce'):
      continue
    v = np.array([r[key] for r in rows])
    if key in means:
      out[key] = v.mean(axis=0)
    elif key.endswith('_peak'):
      out[key] = v.max(axis=0)
    else:
      out[key] = np.sqrt(np.mean(v*v, axis=0))
  return out


def table(path, rows):
  with path.open('w', newline='') as f:
    writer = csv.DictWriter(f, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def report(root):
  base = None
  summary, layers, plotted = [], [], {}
  bgain = root.parent/'bgain/bg.json'
  for name in ['A','B','D','E','B + gain']:
    path = bgain if name == 'B + gain' else root/(name+'.json')
    if not path.is_file():
      continue
    data = json.loads(path.read_text())
    if base is None:
      base = data
    for field in ('seed','data_sha256','ids','length','sha256'):
      assert data[field] == base[field]
    ref = np.array([r['ce'] for r in data['s0.22']])
    for scale in sorted(float(k[1:]) for k in data if k.startswith('s') and k[1].isdigit()):
      items = data['s'+str(scale)]
      assert len(items) == len(ref)
      q = summarize(items)
      if scale == .22:
        plotted[name] = q
      for j in range(24):
        layers.append(dict(exp=data['exp'], variant=name, scale=scale, layer=j+1, **{k:v[j] for k,v in q.items()}))
      ce, tce, kl, route = [np.array([r[k] for r in items]) for k in ('ce','teacher_ce','kl','route')]
      diff = ce - ref
      se = diff.std(ddof=1)/np.sqrt(len(diff))
      summary.append(dict(exp=data['exp'],variant=name,scale=scale,ce=ce.mean(),ce_delta=diff.mean(),paired_se=se,
                          teacher_ce=tce.mean(),kl=kl.mean(),route=route.mean(),feature=q['feature'].mean(),
                          residual_cos_tail=q['residual_cos_tail'].mean(),last_out_tail=q['s_out_tail'][-1],
                          early_out_tail=q['s_out_tail'][4],m_final=q['m_out'][-1],
                          att_write=np.median(q['m_att'][:-1]),ffn_write=np.median(q['m_ffn'][:-1]),
                          max_rounding=q['m_rounding'].max()))
      print(name,scale,*(f'{v:.5f}' for v in list(summary[-1].values())[2:]))
  table(root/'layers.csv',layers)
  table(root/'summary.csv',summary)
  for k in ('t_att','t_out','t_out_tail','s_att','s_out_tail','m_att','m_ffn','m_out','route'):
    print(k, np.array2string(plotted['A'][k],precision=4,max_line_width=180))
  mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                       'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
  fig, axes = plt.subplots(3,2,figsize=(13,10))
  colors = dict(Teacher='#142838',A='#2279c7',B='#ce7410',D='#198758',E='#9b55b7')
  if 'B + gain' in plotted:
    colors['B (unit RMS)'] = '#a7a7a7'
    plotted['B (unit RMS)'] = plotted['B']
    plotted['B'] = plotted.pop('B + gain')
  series = [('att','Attention output before residual scaling',True),
            ('out_tail','Block output, positions 17–4096',True),
            ('out','Block output, all positions',True),
            ('route','Top-8 overlap with teacher',False),
            ('m_att','Attention write to M',False),
            ('m_ffn','FFN write to M',True)]
  from matplotlib.ticker import FuncFormatter, PercentFormatter
  for ax,(k,title,log) in zip(axes.flat,series):
    lines = {}
    if k in ('att','out','out_tail'):
      lines['Teacher']=plotted['A']['t_'+k]
    for arm,q in plotted.items():
      lines[arm]=q[('s_' if 'Teacher' in lines else '')+k][:23 if k.startswith('m_') else 24]
    for i,(label,v) in enumerate(lines.items()):
      ax.plot(np.arange(1,len(v)+1),v,color=colors[label],label=label,linewidth=2.2 if i==0 else 1.5,
              linestyle={'Teacher':'-','A':'-','B':'--','D':'-.','E':':','B (unit RMS)':(0,(2,3))}[label],
              marker={'Teacher':'o','A':'o','B':'s','D':'^','E':'D','B (unit RMS)':'x'}[label],markersize=3.1,markevery=(i%3,3))
    if log:
      ax.set_yscale('log')
      ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x:g}'))
    if k=='route':
      ax.axhline(.25,ls=':',c='#8995a7',lw=1)
      ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(title,loc='left',weight='bold',fontsize=12,pad=10,color='#142838')
    ax.grid(axis='y',which='both',color='#dae2ea',alpha=.65)
    ax.set_xticks([1,4,8,12,16,20,23 if k.startswith('m_') else 24])
    ax.tick_params(which='both',length=0,pad=6)
    ax.set_ylabel('Overlap' if k=='route' else ('RMS (log)' if log else 'RMS'),color='#45566c')
  for ax in axes[2]: ax.set_xlabel('Layer')
  fig.suptitle('Granite 3.1 Base and Loom students at initialization',x=.068,y=.979,ha='left',weight='bold',fontsize=17)
  fig.text(.068,.94,f"Attention multiplier 0.22  /  {len(base['ids'])} × {base['length']} held-out tokens  /  seed {base['seed']}  /  BF16",color='#45566c')
  fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.984,.957),
             ncol=6,frameon=False,columnspacing=.85,fontsize=9)
  fig.subplots_adjust(top=.88,left=.072,right=.98,bottom=.066,hspace=.44,wspace=.19)
  output = 'granite-scale-a3270e5f.png' if bgain.exists() else 'granite-scale-77351b71.png'
  fig.savefig(root/output,dpi=165)
  plt.close(fig)


if __name__=='__main__':
  report(Path(sys.argv[1]))
