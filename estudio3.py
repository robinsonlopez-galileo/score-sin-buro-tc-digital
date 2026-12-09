"""Estudio 3 — Simulador de utilidad económica (modelo binormal + teorema de Bayes).

Supuestos (modelo binormal de igual varianza):
  puntaje de un cliente bueno  ~ N(0, 1)
  puntaje de un cliente malo   ~ N(mu, 1),   con AUC = Phi(mu / sqrt(2))
Por Bayes, P(malo | s) = pi*f1(s) / (pi*f1(s) + (1-pi)*f0(s)).
Con CFP = 1 y CFN = k, conviene rechazar si P(malo | s) > 1/(1+k), es decir, s > c con
  c = [ln((1-pi)/(k*pi)) + mu^2/2] / mu.
Costo esperado por solicitud (valor esperado):
  E[C] = k*pi*Phi(c - mu) + (1-pi)*(1 - Phi(c));   aprobar a todos: k*pi.
Validación con cifras ya reportadas (Act. 04 y Estudio 2). El escenario de Banco Azul usa solo
cifras agregadas internas (mal estado por segmento y AUC del score interno con variables previas).
"""
import json
import numpy as np
from scipy.stats import norm

RATIOS = [2, 3, 5, 10, 15, 20]


def mu_desde_auc(auc):
    return np.sqrt(2) * norm.ppf(auc)


def resultado(pi, auc, k):
    mu = mu_desde_auc(auc)
    c = (np.log((1 - pi) / (k * pi)) + mu ** 2 / 2) / mu
    malos_aprobados = pi * norm.cdf(c - mu)
    buenos_rechazados = (1 - pi) * (1 - norm.cdf(c))
    ec = k * malos_aprobados + buenos_rechazados
    todos = k * pi
    return {'ahorro_pct': 100 * (1 - ec / todos), 'rechazo_pct': 100 * (pi * (1 - norm.cdf(c - mu)) + buenos_rechazados),
            'umbral_p': 1 / (1 + k)}


def razon_equilibrio(pi, auc, meta=1.0):
    """Menor razón CFN:CFP a partir de la cual el ahorro esperado supera `meta` %."""
    for k in np.arange(1.0, 60.01, 0.05):
        if resultado(pi, auc, k)['ahorro_pct'] >= meta:
            return round(float(k), 2)
    return None


VALIDACION = {  # (prevalencia en prueba, AUC-ROC en prueba, ahorro observado % por razón)
    'Act.04 S1 sin buró (LC)': (155 / 2958, 0.626, [0, 0, 0, 0, 11.7, 17.7]),
    'Act.04 S2 con buró (LC)': (155 / 2958, 0.697, [0, 0, 0.4, 8.2, 24.0, 33.9]),
}


# Banco Azul: parámetros agregados internos (mal estado = moroso, con problema o jurídica; cohortes de
# al menos 4 meses). Prevalencia por segmento en TC digitales; AUC del score interno 0-100 con variables
# previas al otorgamiento. «Total digital» usa 13.6 % y el AUC del segmento A (0.62).
# Los nombres reales de los segmentos se omiten por confidencialidad.
BANCO_AZUL = {
    'Segmento C': (0.07, 0.65),
    'Segmento B': (0.10, 0.60),
    'Total digital': (0.136, 0.62),
    'Segmento A': (0.22, 0.62),
}
AUC_COMPORTAMIENTO = 0.72  # AUC-ROC de E2 con comportamiento (S2)


def escenario_banco_azul():
    out = {}
    for seg, (pi, auc) in BANCO_AZUL.items():
        fila = {'prevalencia': pi, 'auc_interno': auc,
                'razon_equilibrio_1pct': razon_equilibrio(pi, auc, 1.0),
                'razon_equilibrio_1pct_auc_comportamiento': razon_equilibrio(pi, AUC_COMPORTAMIENTO, 1.0)}
        for k in RATIOS:
            r = resultado(pi, auc, k)
            fila[f'ahorro_{k}'] = round(max(r['ahorro_pct'], 0), 2)
            fila[f'rechazo_{k}'] = round(r['rechazo_pct'], 1) if r['ahorro_pct'] > 0 else 0.0
        fila['ahorro_5_auc_comportamiento'] = round(max(resultado(pi, AUC_COMPORTAMIENTO, 5)['ahorro_pct'], 0), 2)
        out[seg] = fila
    return out


def main(salida, e2_json=None):
    R = {'validacion': {}}
    if e2_json:
        e2 = json.load(open(e2_json))
        pi2 = e2['particion']['test_eventos'] / e2['particion']['test']
        for j, cj in enumerate(['S1 solicitud', 'S2 solicitud + comportamiento', 'S3 + buró (referencia)']):
            v = e2['prueba'][cj]
            VALIDACION[f'Estudio 2 S{j+1}'] = (pi2, v['auc_roc'], [round(v['costos'][str(k)]['ahorro_pct'], 1) for k in RATIOS])
    for nombre, (pi, auc, obs) in VALIDACION.items():
        sim = [round(max(resultado(pi, auc, k)['ahorro_pct'], 0), 1) for k in RATIOS]
        err = [abs(a - b) for a, b in zip(sim, obs)]
        R['validacion'][nombre] = {'prevalencia': pi, 'auc': auc, 'observado': obs, 'simulado': sim,
                                   'error_abs_medio': float(np.mean(err)), 'error_abs_max': float(np.max(err))}
    # escenarios
    prevs = [0.03, 0.052, 0.08, 0.10, 0.136]
    aucs = [0.60, 0.626, 0.65, 0.70, 0.72, 0.75, 0.80]
    R['escenarios'] = []
    for pi in prevs:
        for auc in aucs:
            fila = {'prevalencia': pi, 'auc': auc, 'razon_equilibrio_1pct': razon_equilibrio(pi, auc, 1.0)}
            for k in RATIOS:
                fila[f'ahorro_{k}'] = round(max(resultado(pi, auc, k)['ahorro_pct'], 0), 2)
            R['escenarios'].append(fila)
    R['banco_azul'] = escenario_banco_azul()
    json.dump(R, open(f'{salida}/e3_resultados.json', 'w'), indent=2, ensure_ascii=False)
    return R


if __name__ == '__main__':
    import sys
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
