"""Recalculate the published observations or check a fresh local control."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
MIX = 'direct_mixed_long_prefill'
GZ = 'nginx_gzip_buffered_solo'
LOCAL = {'local_direct', 'local_proxy_unbuffered', 'local_proxy_4k_buffered'}


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def read(file):
    with file.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def number(row, key):
    x = float(row[key])
    require(math.isfinite(x) and x >= 0, key)
    return x


def med(rows, key):
    return median(number(r, key) for r in rows)


def check_local(rows):
    require({r['phase'] for r in rows} == LOCAL, 'local routes')
    for name in sorted(LOCAL):
        block = [r for r in rows if r['phase'] == name]
        require(sorted(int(r['trial']) for r in block) == list(range(1,7)), 'six trials')
        buffered = name.endswith('4k_buffered')
        for row in block:
            require(row['status_code']=='200' and not row.get('error'), name)
            require(int(row['completion_tokens'])==101, 'missing local content')
            require(int(row['non_empty_chunks'])==3 if buffered else int(row['non_empty_chunks'])>=90, 'burst count')
            require(int(row['stalls_over_500ms'])==(2 if buffered else 0), 'stall count')
            require((number(row,'max_stall_ms')>500)==buffered, 'stall threshold')
        print(name, '6 trials, median maximum gap (ms)', round(med(block,'max_stall_ms'),3))


def archived():
    rows = read(ROOT / 'samples.csv')
    groups = defaultdict(list)
    for row in rows:
        groups[(row['budget'],row['phase'])].append(row)
    expected = {('local',p) for p in LOCAL}
    for budget in ['16384','512']:
        expected.update([(budget,'direct_solo'),(budget,MIX)])
    expected.update(('16384',p) for p in [GZ,'nginx_4k_buffered_solo','nginx_unbuffered_solo'])
    require(set(groups)==expected and len(rows)==102,'coverage')
    check_local([r for r in rows if r['budget']=='local'])
    measures = ('p50_chunk_gap_ms','p99_chunk_gap_ms','max_stall_ms','ttft_ms','total_ms')
    print('budget, route, median per-request p50, p99, max gap, first text, total (ms), count over 500 ms')
    for (budget,phase),block in groups.items():
        n = 6 if budget=='local' else 12
        require(sorted(int(r['trial']) for r in block)==list(range(1,n+1)), 'duplicate or missing trial')
        require(all(r['status_code']=='200' for r in block), 'transport status')
        if phase==GZ:
            require(all(r['outcome']=='gzip_decode_error' and all(not r[k] for k in
                        ('ttft_ms','non_empty_chunks','completion_tokens','max_stall_ms','stalls_over_500ms',
                         'p50_chunk_gap_ms','p99_chunk_gap_ms','decode_window_ms')) for r in block), 'failure handling')
            require(abs(med(block,'total_ms')-4482.355)<0.001, 'time to error')
            print(budget, phase, '12 decode errors excluded. Median time to error (ms)', med(block,'total_ms'))
            continue
        for r in block:
            require(r['outcome']=='ok' and int(r['completion_tokens'])==(101 if budget=='local' else 160),'usage')
            require(number(r,'p50_chunk_gap_ms') <= number(r,'p99_chunk_gap_ms') <= number(r,'max_stall_ms')
                    <= number(r,'decode_window_ms') <= number(r,'total_ms'), 'timing order')
            require(number(r,'ttft_ms')+number(r,'decode_window_ms')<=number(r,'total_ms')+.02,'inconsistent window')
            require((int(r['stalls_over_500ms'])>0)==(number(r,'max_stall_ms')>500),'inconsistent flag')
        vals=[med(block,k) for k in measures]
        stalled=sum(int(r['stalls_over_500ms'])>0 for r in block)
        print(budget, phase, *(round(x,3) for x in vals), stalled)
        if phase==MIX:
            ref = ([30.705,2329.4,2334.75,928.375,64356.835],12) if budget=='16384' else ([87.14,97.865,98.245,3741.72,17786.605],0)
            require(all(abs(x-y)<.0001 for x,y in zip(vals,ref[0])) and stalled==ref[1], 'mixed medians')
        elif budget!='local':
            require(stalled==0,'solo stalls')
    h=read(ROOT/'histograms.csv')
    require(len(h)==4 and len({(r['budget'],r['block']) for r in h})==4,'histograms')
    for r in h:
        mixed=r['block']=='mixed'
        n,le50,le100=map(int,(r['itl_count'],r['itl_le_50ms'],r['itl_le_100ms']))
        expected_counts={('16384','solo'):(7632,7632,7632),('512','solo'):(1908,1908,1908),
                         ('16384','mixed'):(3546,2475,2475),('512','mixed'):(2313,3,2313)}
        require((n,le50,le100)==expected_counts[r['budget'],r['block']],'histogram counts')
        if mixed:
            require(int(r['requests'])==12+int(r['bg_completed']) and int(r['bg_errors'])==0,'request reconciliation')
            require(int(r['bg_completed'])==(546 if r['budget']=='16384' else 135),'load')
            print('Mixed block',r['budget'],'engine ITL <= 50 ms',round(100*le50/n,1),'%')
        else:
            require(int(r['requests'])*159==n and int(r['ttft_le_40ms']) in (12,47),'solo totals')
    cache=read(ROOT/'cache.csv')
    require(len(cache)==2 and {r['budget'] for r in cache}=={'16384','512'},'cache snapshots')
    for r in cache:
        require(r['enable_prefix_caching']=='1' and number(r,'final_prefix_cache_hits_total')==0,'cache state')
        require(number(r,'final_prefix_cache_queries_total')=={'16384':5101509,'512':1261729}[r['budget']],'cache queries')
    print('Both final cache snapshots: enabled, zero hits recorded')
    traces=defaultdict(list)
    for t in read(ROOT/'traces.csv'):
        traces[t['budget'],t['phase']].append(t)
    require(set(traces)==expected-{('16384',GZ)},'trace coverage')
    for key,seq in traces.items():
        chosen=(max(groups[key],key=lambda r:number(r,'max_stall_ms')) if key[1]==MIX else
                min(groups[key],key=lambda r:int(r['trial'])))
        require(len(seq)==min(int(chosen['non_empty_chunks']),25 if key[0]=='local' else 80),'trace length')
        require(abs(number(seq[0],'elapsed_ms')-number(chosen,'ttft_ms'))<.011,'trace alignment')
        prev=0
        for i,point in enumerate(seq,1):
            ms=number(point,'elapsed_ms')
            require(ms>prev and int(point['burst'])==i and int(point['pieces'])>0,'trace order')
            if i>1:
                require(ms-prev<=number(chosen,'max_stall_ms')+.012,'gap bound')
            prev=ms
    print('PASS: 18 local controls, 72 valid GPU requests, 12 excluded GPU failures, 4 histogram blocks, 9 trace excerpts')


def chart(file):
    rows = read(ROOT/'samples.csv')
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 372" role="img" aria-labelledby="title desc">',
         '<title id="title">A smoother stream costs a longer initial wait</title>',
         '<desc id="desc">Median of twelve direct requests per budget. Three concurrent background prompt workers on an A40.</desc>',
         '<rect width="840" height="372" fill="#f6f8f7"/>',
         '<g font-family="Arial, sans-serif" font-size="16" fill="#152d35">',
         '<text x="28" y="40" font-size="23" font-weight="bold">A smoother stream costs a longer initial wait</text>',
         '<text x="28" y="70">vLLM 0.35.0  /  A40  /  12 requests per token budget  /  three background workers</text>']
    for index, (col, label) in enumerate([('max_stall_ms','Longest gap after the first text'),('ttft_ms','Time to first text')]):
        y=111+index*119
        svg.append(f'<text x="28" y="{y}" font-weight="bold">{label} · median</text>')
        for j,(budget,color) in enumerate([('16384','#235889'),('512','#087665')]):
            sample=[r for r in rows if r['phase']==MIX and r['budget']==budget and r['outcome']=='ok']
            val=med(sample,col)
            pos=y+29+j*31
            width=round(val*.14,2)
            svg.append(f'<text x="28" y="{pos}">{int(budget):,} tokens</text>')
            svg.append(f'<rect x="160" y="{pos-15}" width="{width}" height="17" rx="2" fill="{color}"/>')
            svg.append(f'<text x="{172+width}" y="{pos}">{val:,.2f} ms</text>')
    svg.append('<text x="28" y="348" font-size="14">Direct mixed load only. Both panels use the same linear scale. Source · samples.csv</text></g></svg>')
    file.write_text('\n'.join(svg)+'\n',encoding='utf-8',newline='\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--replay',type=Path,help='Directory with a fresh six-trial run')
    parser.add_argument('--chart',action='store_true',help='Regenerate comparison.svg from the archived rows')
    args=parser.parse_args()
    if args.replay:
        check_local(read(args.replay / 'local_replay_samples.csv'))
        print('PASS: 18 fresh control requests')
    else:
        archived()
        if args.chart:
            chart(ROOT/'comparison.svg')
