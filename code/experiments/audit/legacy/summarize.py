import csv,statistics
with open('blocks.csv') as f: rows=list(csv.DictReader(f))
assert len(rows)==192
with open('summary.csv','w') as f:
    out=csv.writer(f)
    out.writerow(['alpha','method','blocks','errors','BLER','mean_seconds','median_seconds','total_seconds','max_rounds','mean_ldpc_iterations'])
    for a in ['0.6','0.8','0.9','1.0','all']:
        for m in ['Full APP','D-APP','AGP','D-AGP']:
            g=[r for r in rows if (a=='all' or a==r['alpha']) and r['method']==m]
            n=len(g)
            assert n==len(set((r['alpha'],r['block']) for r in g))==(48 if a=='all' else 12)
            err=sum(int(r['symbol_errors'])>0 for r in g)
            total=sum(float(r['seconds']) for r in g)
            result=[a,m,n,err,err/n,round(total/n,6),round(statistics.median(float(r['seconds']) for r in g),6),round(total,6),max(int(r['rounds']) for r in g),round(statistics.mean(int(r['iterations']) for r in g),3)]
            out.writerow(result)
            print(*result)
