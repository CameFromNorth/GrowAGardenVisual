import film as F, plan as P
for k in P.SHOTS:
    if P.SHOTS[k][3]=="home": a=F.home_plan(k); print(k,P.span(k),a[0],a[1],len(a[2]),list(a[2].items())[:2],[tuple(round(v,2) for v in F.box(k,p)) for p in a[1]])
