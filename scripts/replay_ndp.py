"""Controlled replay of NDP instances. No learned workload ranking."""
import ast,csv,json,random,statistics,itertools
from pathlib import Path
import argparse, hashlib
parser = argparse.ArgumentParser(description="Replay the original NDP numeric measurements.")
parser.add_argument("checkout", type=Path, help="Path to the NDP checkout referenced in data/rq3/README.md")
parser.add_argument("output", type=Path, help="Directory for the replay CSV")
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
out = args.output
out.mkdir(parents=True,exist_ok=True)
rates=json.loads((root/'data/rq2/runs/rates.json').read_text())['minutes_per_test']
records=[]
for system,count in [('mysql',10),('mariadb',5),('apache',3)]:
    d=args.checkout/'rq3'/system
    data={}
    for name,values in list(csv.reader((d/f'data_{system}_0.csv').open()))[1:]:
        data.setdefault(name,[]).append(ast.literal_eval(values))
    assert len(data)==count
    pred=[l.strip().split('\t') for l in (d/'ndp_predictions.txt').read_text(encoding='utf8').splitlines() if len(l.strip().split('\t'))==2]
    bounds={k:(d/(k+'.txt')).read_text(encoding='utf8').splitlines() for k in ['pre','fur','comp']}
    # Use the original GA, including its oracle and fitness cache. Only replace the
    # initial population for RAND_V, visiting shuffled unordered pairs until a hit.
    source=(d/'GA_n.py').read_text(encoding='utf8')
    expected = {'mysql': '2dafe1bf74fb39b4d6b42c58959843bb25ab5edd72ee8dba51c530de3420cdfa', 'mariadb': '495645da5026d03dfb975e88ac8e4a291ad9792597707597426052bf9d76b5a7', 'apache': '6546f27f95b64111ffb18a553d0bbacb4e68015207ce5775ed1ba0d628ef95c9'}
    if hashlib.sha256(source.encode()).hexdigest() != expected[system]:
        raise ValueError('GA source differs from the pinned NDP revision')
    ga=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='GA')
    body=ast.get_source_segment(source,ga)
    init='population = initialize_population_special(sample_list, se_type)'
    assert body.count(init)==1
    for method in ['NDP_GA','RAND_V_REPLAY']:
        env={'random':random,'print':lambda *a,**kw:None}
        code=body if method=='NDP_GA' else body.replace(init,'population = pairs')
        exec(code,env)
        for run in range(1,11):
            random.seed(42+run)
            total=0
            for name,(values,*perf) in data.items():
                assert all(len(row)==len(values) for row in perf)
                cp=next((v for k,v in reversed(pred) if k.lower() in name.lower()),'')
                se=next((k for k,items in bounds.items() if any(t.strip() in name for t in items)),'')
                assert cp and se,(name,cp,se)
                pairs=list(itertools.combinations(range(len(values)),2))
                if method=='RAND_V_REPLAY':
                    random.shuffle(pairs)
                    env['pairs']=list(map(list,pairs))
                result=env['GA'](name,values,cp,se,perf)
                assert len(result)==3 and result[0] and 0<result[1]<=len(pairs),(name,result)
                total+=result[1]
                records.append(dict(system=system,method=method,run=run,instance=name,oracle=cp,depth=se,rows=len(perf),tests=result[1],cumulative_tests=total))
        avg=statistics.mean(x['tests'] for x in records if x['system']==system and x['method']==method)
        print(system,method,avg,avg*rates[system])
with (out/'ndp_paired_replay.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
