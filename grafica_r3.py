"""Gráfica del Resultado 3 del póster: razón CFN:CFP mínima (ahorro ≥ 1 %) vs prevalencia."""
import json, numpy as np
from estudio3 import razon_equilibrio, BANCO_AZUL
W,H=860,300; X0,X1,Y0,Y1=70,820,236,22; PMIN,PMAX,KMAX=0.02,0.24,12
x=lambda p: X0+(p-PMIN)/(PMAX-PMIN)*(X1-X0)
y=lambda k: Y0-min(k,KMAX)/KMAX*(Y0-Y1)
o=[f'<svg width="100%" viewBox="0 0 {W} {H}" role="img" aria-label="Razón de costos mínima para que el score ahorre según la prevalencia de mora, con los segmentos de Banco Azul: A 1.7:1, total digital 3.0:1, B 5.0:1, C 4.8:1; sustituto E1 8.2:1." style="display: block; font-family: Inter, sans-serif">']
for k in range(0,KMAX+1,2):
    o.append(f'<line x1="{X0}" y1="{y(k):.1f}" x2="{X1}" y2="{y(k):.1f}" stroke="#E8EDF3" stroke-width="1"></line><text x="{X0-8}" y="{y(k)+4:.1f}" font-size="13" fill="#5B6878" text-anchor="end">{k}:1</text>')
o.append(f'<line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}" stroke="#8994A0" stroke-width="1.2"></line>')
for p in range(2,25,2):
    o.append(f'<text x="{x(p/100):.1f}" y="{Y0+18}" font-size="13" fill="#5B6878" text-anchor="middle">{p} %</text>')
o.append(f'<text x="{(X0+X1)/2}" y="{H-4}" font-size="12.5" fill="#5B6878" text-anchor="middle">Prevalencia de mora («mal estado»; A, B y C: segmentos de tarjeta de Banco Azul) · eje vertical: razón CFN:CFP mínima para ahorrar ≥ 1 %</text>')
o.append(f'<line x1="{X0}" y1="{y(5):.1f}" x2="{X1}" y2="{y(5):.1f}" stroke="#C2560C" stroke-width="2"></line><text x="{X1-2}" y="{y(5)-7:.1f}" font-size="13" font-weight="700" fill="#C2560C" text-anchor="end">supuesto 5:1</text>')
curvas=[(0.60,'#9FB3CB','AUC 0.60'),(0.62,'#1F3A5F','AUC 0.62'),(0.65,'#5B7FA8','AUC 0.65'),(0.72,'#1F3A5F','AUC 0.72 (E2 con comportamiento)')]
ps=np.round(np.arange(PMIN,PMAX+1e-9,0.005),4)
data={}
for auc,col,lab in curvas:
    pts=[(p,razon_equilibrio(p,auc,1.0)) for p in ps]; data[auc]=pts
    d=' '.join(('M' if i==0 else 'L')+f'{x(p):.1f} {y(k):.1f}' for i,(p,k) in enumerate([q for q in pts if q[1] is not None and q[1]<=KMAX]))
    dash=' stroke-dasharray="7 5"' if auc==0.72 else ''
    o.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{3 if auc==0.62 else 2.2}"{dash}></path>')
# leyenda
lx,ly=560,40
for i,(auc,col,lab) in enumerate(curvas):
    dash=' stroke-dasharray="7 5"' if auc==0.72 else ''
    o.append(f'<line x1="{lx}" y1="{ly+i*19}" x2="{lx+28}" y2="{ly+i*19}" stroke="{col}" stroke-width="{3 if auc==0.62 else 2.2}"{dash}></line><text x="{lx+36}" y="{ly+i*19+5}" font-size="13" fill="#243041">{lab}</text>')
# puntos
e3=json.load(open('out/e3_resultados.json'))['banco_azul']
pts=[('E1 sustituto',0.052,razon_equilibrio(0.052,0.626,1.0),'#FFFFFF','#1F3A5F',  8,-12,'start')]
lab={'Segmento C':(-10,24,'end'),'Segmento B':(10,-12,'start'),'Total digital':(10,-12,'start'),'Segmento A':(0,-14,'middle')}
for seg,(pi,auc) in BANCO_AZUL.items():
    pts.append((seg,pi,e3[seg]['razon_equilibrio_1pct'],'#C2560C','#FFFFFF')+lab[seg])
for n,p,k,fill,st,dx,dy,anc in pts:
    o.append(f'<circle cx="{x(p):.1f}" cy="{y(k):.1f}" r="7" fill="{fill}" stroke="{st if fill!="#FFFFFF" else "#1F3A5F"}" stroke-width="{2 if fill!="#FFFFFF" else 3}"></circle>')
    o.append(f'<text x="{x(p)+dx:.1f}" y="{y(k)+dy:.1f}" font-size="13.5" font-weight="700" fill="{"#1F3A5F" if fill=="#FFFFFF" else "#A64708"}" text-anchor="{anc}">{n} {k:.1f}:1</text>')
o.append('</svg>')
open('out/r3_banco_azul.svg','w').write(''.join(o))
print({n:(p,k) for n,p,k,*_ in pts})
