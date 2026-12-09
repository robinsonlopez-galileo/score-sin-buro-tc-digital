"""Figuras de los estudios 2 y 3 (paleta del póster)."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from estudio3 import resultado, razon_equilibrio

NAVY, AZUL, NARANJA, GRIS, TXT = '#1F3A5F', '#426B99', '#C2560C', '#8994A0', '#243041'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': GRIS, 'axes.labelcolor': TXT, 'xtick.color': TXT, 'ytick.color': TXT})


def fig_bloques(e2, ruta):
    claves = ['S1 solicitud', 'S2 solicitud + comportamiento', 'S3 + buró (referencia)']
    etiquetas = ['S1 · solicitud', 'S2 · + comportamiento', 'S3 · + buró']
    v = [e2['prueba'][k]['auc_pr'] for k in claves]
    lo = [e2['prueba'][k]['auc_pr_ic'][0] for k in claves]; hi = [e2['prueba'][k]['auc_pr_ic'][1] for k in claves]
    prev = e2['particion']['test_eventos'] / e2['particion']['test']
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(etiquetas, v, color=[GRIS, NAVY, AZUL], width=0.6,
           yerr=[np.subtract(v, lo), np.subtract(hi, v)], capsize=6, ecolor=TXT)
    ax.axhline(prev, color=NARANJA, ls='--', lw=1.6, label=f'sin habilidad = {prev:.3f}')
    for i, x in enumerate(v):
        ax.text(i, hi[i] + 0.006, f'{x:.3f}', ha='center', fontweight='bold', color=TXT)
    ax.set_ylabel('AUC-PR (prueba)'); ax.set_ylim(0, max(hi) * 1.2); ax.legend(frameon=False, loc='upper left')
    ax.set_title('Estudio 2: aporte de cada bloque de variables', loc='left', fontsize=11, color=NAVY)
    fig.tight_layout(); fig.savefig(ruta, dpi=200); plt.close(fig)


def fig_importancia(e2, ruta):
    imp = pd.DataFrame(e2['importancia_S2'], index=['media', 'desv']).T.sort_values('media')
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.barh(imp.index, imp['media'], xerr=imp['desv'], color=NAVY, ecolor=TXT, capsize=3)
    ax.set_xlabel('Caída del AUC-PR al desordenar el grupo')
    fig.suptitle('Estudio 2: qué grupos concentran la señal (modelo S2, 30 repeticiones)', x=0.01, ha='left', fontsize=11, color=NAVY)
    fig.tight_layout(); fig.savefig(ruta, dpi=200); plt.close(fig)


def fig_validacion(e3, ruta):
    fig, axes = plt.subplots(1, len(e3['validacion']), figsize=(13, 3), sharey=True)
    for ax, (n, v) in zip(axes, e3['validacion'].items()):
        x = np.arange(6)
        ax.plot(x, v['observado'], 'o-', color=NAVY, label='observado')
        ax.plot(x, v['simulado'], 's--', color=NARANJA, label='simulado')
        ax.set_xticks(x, ['2', '3', '5', '10', '15', '20']); ax.set_title(n, fontsize=9)
        ax.set_xlabel('CFN:CFP')
    axes[0].set_ylabel('Ahorro vs aprobar a todos (%)'); axes[0].legend(frameon=False)
    fig.suptitle('Estudio 3: validación del simulador contra los resultados observados', x=0.01, ha='left', color=NAVY)
    fig.tight_layout(); fig.savefig(ruta, dpi=200); plt.close(fig)


def fig_equilibrio(ruta):
    prevs = np.linspace(0.02, 0.16, 57)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for auc, col, ls in [(0.626, NAVY, '-'), (0.65, AZUL, '--'), (0.72, GRIS, '-.')]:
        ax.plot(prevs * 100, [razon_equilibrio(p, auc) for p in prevs], color=col, ls=ls, lw=2, label=f'AUC {auc}')
    ax.axhline(5, color=NARANJA, lw=1.4); ax.text(15.9, 5.3, 'supuesto 5:1', color=NARANJA, ha='right')
    for p, lab in [(5.24, 'sustitutos\n5.2 %'), (13.6, '«mal estado»\ninterno 13.6 %')]:
        ax.axvline(p, color=GRIS, lw=1, ls=':'); ax.text(p + 0.2, 17, lab, fontsize=8, color=TXT)
    ax.set_xlabel('Prevalencia de mora (%)'); ax.set_ylabel('Razón CFN:CFP mínima para ahorrar ≥1 %')
    ax.set_ylim(0, 20); ax.legend(frameon=False)
    ax.set_title('Estudio 3: desde qué razón de costos conviene el score', loc='left', fontsize=11, color=NAVY)
    fig.tight_layout(); fig.savefig(ruta, dpi=200); plt.close(fig)


def fig_fuga(e2, ruta):
    f = e2['fuga']
    fig, ax = plt.subplots(figsize=(5, 3))
    x = np.arange(2); w = 0.35
    ax.bar(x - w / 2, [f['filas al azar']['auc_roc'], f['por cliente']['auc_roc']], w, color=NAVY, label='AUC-ROC')
    ax.bar(x + w / 2, [f['filas al azar']['auc_pr'], f['por cliente']['auc_pr']], w, color=AZUL, label='AUC-PR')
    ax.set_xticks(x, ['Partición de filas al azar\n(mismo cliente en ambos lados)', 'Partición por cliente'])
    ax.set_ylim(0, 1); ax.legend(frameon=False)
    ax.set_title('Validez: la fuga por cliente infla el desempeño', loc='left', fontsize=11, color=NAVY)
    fig.tight_layout(); fig.savefig(ruta, dpi=200); plt.close(fig)


def todas(salida):
    e2 = json.load(open(f'{salida}/e2_resultados.json')); e3 = json.load(open(f'{salida}/e3_resultados.json'))
    fig_bloques(e2, f'{salida}/fig_e2_bloques.png'); fig_importancia(e2, f'{salida}/fig_e2_importancia.png')
    fig_validacion(e3, f'{salida}/fig_e3_validacion.png'); fig_equilibrio(f'{salida}/fig_e3_equilibrio.png')
    fig_fuga(e2, f'{salida}/fig_e2_fuga.png')
