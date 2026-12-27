# Moyennes simple et pondérée (par effectif) de P et R au seuil du meilleur F1, lues dans les tableaux par classe des journaux ultralytics.
# Usage (depuis outputs/chauffage) : uv run python ../../scripts/pr_ponderes.py sans_f165/run.log baseline_val_8255/run.log baseline_val_8255/val1180.log
import re,sys,json
def blocs(path):
    L=open(path).read().splitlines(); out=[]
    for i,l in enumerate(L):
        m=re.match(r"\s+all\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",l)
        if not m: continue
        cl={}
        for l2 in L[i+1:i+20]:
            m2=re.match(r"\s+([a-z_]+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$",l2)
            if not m2 or m2.group(1)=="all": break
            cl[m2.group(1)]=(int(m2.group(3)),float(m2.group(4)),float(m2.group(5)))
        if cl: out.append((i+1,float(m.group(3)),float(m.group(4)),float(m.group(5)),cl))
    return out
def pond(cl):
    n=sum(v[0] for v in cl.values()); return sum(v[0]*v[1] for v in cl.values())/n, sum(v[0]*v[2] for v in cl.values())/n
for f in sys.argv[1:]:
    for ln,P,R,m50,cl in blocs(f):
        p,r=pond(cl); print(f"{f}:{ln} simple P {P:.3f} R {R:.3f} mAP50 {m50:.3f} | pondéré P {p:.3f} R {r:.3f}")
b=[x for x in blocs("sans_f165/run.log") if x[0]==15481][0][4]
mj=json.load(open("sans_f165_30ep/test/metrics.json"))
cl={c:(b[c][0],v["P"],v["R"]) for c,v in mj["par_classe"].items()}
print("30ep test simple",round(mj["P"],3),round(mj["R"],3),round(mj["mAP50"],3),"pondéré",[round(x,3) for x in pond(cl)], "classes",len(cl),len(b))
