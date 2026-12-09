"""Compare post-anchor training logs; never compare pre/post checkpoint windows."""
import argparse,json,math,re,statistics
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('old',type=Path);p.add_argument('new',type=Path)
p.add_argument('--anchor',type=int,required=True);p.add_argument('--count',type=int,default=40)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
pattern=re.compile(r'completed step: (\d+), steps/s: ([.\d]+).*?total_weights: (\d+) loss: ([.\d]+)')
def parse(path):
    return {int(m[1]):dict(speed=float(m[2]),weights=int(m[3]),loss=float(m[4]))
            for line in path.read_text().splitlines() if (m:=pattern.search(line))}
old,new=parse(a.old),parse(a.new)
assert new and min(new)==a.anchor+1,('wrong FIRST_STEP',min(new) if new else None)
indices=range(a.anchor+1,a.anchor+a.count+1)
assert all(s in old and s in new for s in indices),'Incomplete post-anchor overlap'
pairs=[]
for s in indices:
    x,y=old[s],new[s]
    assert x['weights']==y['weights'],('Batch token weights differ',s,x,y)
    assert math.isfinite(x['loss']) and math.isfinite(y['loss'])
    pairs.append(dict(step=s,loss_old=x['loss'],loss_new=y['loss'],delta=y['loss']-x['loss'],
                      speed_old=x['speed'],speed_new=y['speed'],total_weights=x['weights']))
steady=pairs[20:] if len(pairs)>20 else pairs[-5:]
result=dict(anchor=a.anchor,first_new_step=min(new),samples=len(pairs),pairs=pairs,
            mean_loss_delta=statistics.mean(v['delta']for v in pairs),
            max_absolute_loss_delta=max(abs(v['delta'])for v in pairs),
            first5_max_absolute_loss_delta=max(abs(v['delta'])for v in pairs[:5]),
            steady_window=[steady[0]['step'],steady[-1]['step']],
            median_old_speed=statistics.median(v['speed_old']for v in steady),
            median_new_speed=statistics.median(v['speed_new']for v in steady))
result['speed_ratio']=result['median_new_speed']/result['median_old_speed']
a.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items()if k!='pairs'},indent=2))
