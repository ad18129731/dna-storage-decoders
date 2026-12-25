from .syndrome import ROOT,write
import csv


def load(f):
    with f.open() as src:
        return list(csv.DictReader(src))


def main():
    ev=load(ROOT/'evidence.csv')
    seq=load(ROOT/'syndrome.csv')
    rounds=[v for v in load(ROOT.parent/'direct_gls/rounds.csv') if v['method']=='Ridge' and
            (int(v['r']),float(v['alpha'])) in [(50,.95),(100,1.35)]]
    result=[]
    for r in ['50','100','both']:
        group=lambda rows: [v for v in rows if r=='both' or v['r']==r]
        e,s,d=map(group,(ev,seq,rounds))
        assert len(e)==(48 if r=='both' else 24) and len(d)==len(e)+len(s)
        first=[v for v in d if v['round']=='1']
        later=[v for v in d if v['round']!='1']
        def total(rows,k):return sum(float(v[k]) for v in rows)
        out=dict(r=r,words=len(e),positions=int(total(e,'positions')))
        for k in ['screen','screened_oracle','screened_1','screened_4','screened_8',
                  'all_oracle','all_1','all_4','all_8']:
            out[k]=total(e,k)/total(e,'positions')
        out['drift_boundaries']=int(total(e,'boundaries'))
        out['map_rate']=total(e,'top1')/total(e,'boundaries')
        out['top2_rate']=out['map_rate']+total(e,'second')/total(e,'boundaries')
        out['alternate_adjacent_share']=1-total(e,'second_far')/total(e,'second')
        out['secondary_peak_rate']=total(e,'distinct')/total(e,'boundaries')
        for name in ('omitted','wrong'):
            out['high_'+name]=total(e,'high_'+name)/(32*len(e))
            out['other_'+name]=(total(e,name)-total(e,'high_'+name))/(96*len(e))
        out['transitions']=len(s)
        for k in ('consensus','consensus_correct','agreed_added','agreed_hit','ridge_on_same',
                  'ext_on_same','any_added','any_hit','outside'):
            out[k]=int(total(s,k))
        out['seconds']=total(d,'seconds')
        out['first_app_s']=total(first,'app')
        out['max_first_share']=out['first_app_s']/out['seconds']
        out['mean_first_k']=total(first,'candidates')/(2048*len(first))
        out['mean_retry_k']=total(later,'candidates')/(2048*len(later))
        result.append(out)
        print(r,' '.join(f'{k}={v:.6g}' for k,v in list(out.items())[1:]))
    write('summary.csv',result)


if __name__=='__main__':main()
