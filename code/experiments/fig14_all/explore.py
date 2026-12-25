"""Build the standalone, offline read-depth explorer from the verified table."""
import json
from .analyze import read
from . import ROOT


def main():
    rows=read('summary.csv')
    assert len(rows)==236
    data = {}
    for row in rows:
        r=int(row['r'])
        a=round(100*float(row['alpha']))
        cell=data.setdefault(r,{}).setdefault(a,dict(paper=float(row['paper_full_bler_approx']) if row['paper_full_bler_approx'] else None))
        cell[row['method']]=[int(row['failures']),float(row['low95']),float(row['high95']),float(row['mean_s']),float(row['total_s']),int(row['undetected'])]
    assert sorted(map(len,data.values()))==[7,8,8,8,8,20]
    html=(ROOT/'explorer_template.html').read_text()
    (ROOT/'explore.html').write_text(html.replace('/*TABLE*/{}',json.dumps(data,separators=(',',':'))))


if __name__=='__main__':main()
