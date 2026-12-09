"""Estudio 2 — Prueba empírica con datos conductuales (ventana previa de 6 meses).

Sustituto: Credit Score Classification (12,500 clientes x 8 meses, enero-agosto).
Población: clientes sin categoría "Poor" de enero a junio (sin historial negativo).
Objetivo: deterioro temprano = categoría "Poor" en julio o agosto.
Predictores: agregados de enero a junio, en tres bloques (solicitud, comportamiento, buró).
"""
import json, re, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance  # noqa: F401 (referencia)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
SEED = 2026
MESES = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August']
RATIOS = [2, 3, 5, 10, 15, 20]
CFN_BASE = 5

# ----------------------------------------------------------------------------- limpieza
LIMITES = {  # valores fuera de rango -> NaN (luego mediana del propio cliente)
    'Age': (18, 100), 'Num_Bank_Accounts': (0, 11), 'Num_Credit_Card': (0, 11),
    'Interest_Rate': (1, 34), 'Num_of_Loan': (0, 9), 'Num_of_Delayed_Payment': (0, 28),
    'Num_Credit_Inquiries': (0, 17), 'Delay_from_due_date': (-5, 67),
}
NUM = ['Age', 'Annual_Income', 'Monthly_Inhand_Salary', 'Num_Bank_Accounts', 'Num_Credit_Card',
       'Interest_Rate', 'Num_of_Loan', 'Delay_from_due_date', 'Num_of_Delayed_Payment',
       'Changed_Credit_Limit', 'Num_Credit_Inquiries', 'Outstanding_Debt',
       'Credit_Utilization_Ratio', 'Total_EMI_per_month', 'Amount_invested_monthly', 'Monthly_Balance']


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace('_', '', regex=False).str.strip(), errors='coerce')


def _hist_meses(s):
    m = s.astype(str).str.extract(r'(\d+)\s*Years?\s*and\s*(\d+)\s*Months?')
    return m[0].astype(float) * 12 + m[1].astype(float)


def cargar(ruta):
    d = pd.read_csv(ruta, low_memory=False)
    d = d.drop(columns=['ID', 'Name', 'SSN', 'Type_of_Loan'])          # identificadores / texto libre
    d['t'] = d['Month'].map({m: i + 1 for i, m in enumerate(MESES)})
    for c in NUM:
        d[c] = _num(d[c])
    for c, (lo, hi) in LIMITES.items():
        d.loc[(d[c] < lo) | (d[c] > hi), c] = np.nan
    d.loc[d['Amount_invested_monthly'] >= 10000, 'Amount_invested_monthly'] = np.nan  # marcador
    d.loc[d['Monthly_Balance'].abs() > 1e6, 'Monthly_Balance'] = np.nan                 # marcador
    d.loc[d['Total_EMI_per_month'] > d['Total_EMI_per_month'].quantile(0.97), 'Total_EMI_per_month'] = np.nan
    d['Credit_History_Months'] = _hist_meses(d['Credit_History_Age'])
    d['Occupation'] = d['Occupation'].where(~d['Occupation'].astype(str).str.fullmatch(r'_+'))
    d['Credit_Mix'] = d['Credit_Mix'].replace('_', np.nan)
    d['Payment_Behaviour'] = d['Payment_Behaviour'].where(d['Payment_Behaviour'].astype(str).str.contains('spent'))
    d['Payment_of_Min_Amount'] = d['Payment_of_Min_Amount'].replace('NM', np.nan)
    # valores estables del cliente: corrige celdas sucias con la mediana/moda del propio cliente
    for c in ['Age', 'Annual_Income', 'Num_Bank_Accounts', 'Num_Credit_Card', 'Interest_Rate', 'Num_of_Loan']:
        d[c] = d[c].fillna(d.groupby('Customer_ID')[c].transform('median'))
    d['Occupation'] = d.groupby('Customer_ID')['Occupation'].transform(lambda s: s.ffill().bfill())
    return d.sort_values(['Customer_ID', 't'])


# ----------------------------------------------------------------------------- ventana
BLOQUES = {
    'solicitud': ['edad', 'ingreso_anual_log', 'salario_mensual'],
    'comportamiento': ['saldo_media', 'saldo_desv', 'saldo_min', 'saldo_tendencia', 'meses_saldo_bajo',
                       'inversion_media', 'inversion_desv', 'salario_desv', 'cuentas_bancarias',
                       'gasto_alto_share', 'pagos_grandes_share'],
    'buro': ['tarjetas', 'tasa_interes', 'prestamos', 'dias_atraso', 'pagos_atrasados', 'cambio_limite',
             'consultas', 'deuda_pendiente', 'utilizacion', 'cuota_prestamos', 'meses_historial'],
}
CATEG = {'solicitud': ['ocupacion'], 'comportamiento': [], 'buro': ['credit_mix', 'pago_minimo']}


def _pendiente(g):
    y = g.values.astype(float); x = np.arange(len(y), dtype=float); ok = ~np.isnan(y)
    if ok.sum() < 3:
        return np.nan
    return np.polyfit(x[ok], y[ok], 1)[0]


def ventana(d, ini, fin, obj_ini, obj_fin, p25_saldo):
    """Features de meses [ini, fin], objetivo 'Poor' en [obj_ini, obj_fin].
    Población: clientes sin 'Poor' en la ventana."""
    w = d[(d.t >= ini) & (d.t <= fin)]
    o = d[(d.t >= obj_ini) & (d.t <= obj_fin)]
    pob = w.groupby('Customer_ID')['Credit_Score'].apply(lambda s: (s != 'Poor').all())
    pob = pob[pob].index
    w = w[w.Customer_ID.isin(pob)]
    g = w.groupby('Customer_ID')
    ult = g.tail(1).set_index('Customer_ID')
    X = pd.DataFrame(index=pob)
    X['edad'] = g['Age'].median()
    X['ingreso_anual_log'] = np.log1p(g['Annual_Income'].median())
    X['salario_mensual'] = g['Monthly_Inhand_Salary'].median()
    X['ocupacion'] = ult['Occupation']
    X['saldo_media'] = g['Monthly_Balance'].mean()
    X['saldo_desv'] = g['Monthly_Balance'].std()
    X['saldo_min'] = g['Monthly_Balance'].min()
    X['saldo_tendencia'] = g['Monthly_Balance'].apply(_pendiente)
    X['meses_saldo_bajo'] = g['Monthly_Balance'].apply(lambda s: (s < p25_saldo).sum())
    X['inversion_media'] = g['Amount_invested_monthly'].mean()
    X['inversion_desv'] = g['Amount_invested_monthly'].std()
    X['salario_desv'] = g['Monthly_Inhand_Salary'].std()
    X['cuentas_bancarias'] = g['Num_Bank_Accounts'].median()
    X['gasto_alto_share'] = g['Payment_Behaviour'].apply(lambda s: s.dropna().str.startswith('High').mean())
    X['pagos_grandes_share'] = g['Payment_Behaviour'].apply(lambda s: s.dropna().str.contains('Large').mean())
    X['tarjetas'] = g['Num_Credit_Card'].median()
    X['tasa_interes'] = g['Interest_Rate'].median()
    X['prestamos'] = g['Num_of_Loan'].median()
    X['dias_atraso'] = g['Delay_from_due_date'].mean()
    X['pagos_atrasados'] = g['Num_of_Delayed_Payment'].median()
    X['cambio_limite'] = g['Changed_Credit_Limit'].median()
    X['consultas'] = g['Num_Credit_Inquiries'].median()
    X['deuda_pendiente'] = g['Outstanding_Debt'].median()
    X['utilizacion'] = g['Credit_Utilization_Ratio'].mean()
    X['cuota_prestamos'] = g['Total_EMI_per_month'].median()
    X['meses_historial'] = g['Credit_History_Months'].max()
    X['credit_mix'] = g['Credit_Mix'].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else np.nan)
    X['pago_minimo'] = g['Payment_of_Min_Amount'].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else np.nan)
    y = o[o.Customer_ID.isin(pob)].groupby('Customer_ID')['Credit_Score'].apply(lambda s: int((s == 'Poor').any()))
    return X, y.reindex(X.index).astype(int)


def columnas(conjunto):
    num, cat = [], []
    for b in conjunto:
        num += BLOQUES[b]; cat += CATEG[b]
    return num, cat


CONJUNTOS = {
    'S1 solicitud': ['solicitud'],
    'S2 solicitud + comportamiento': ['solicitud', 'comportamiento'],
    'S3 + buró (referencia)': ['solicitud', 'comportamiento', 'buro'],
}
ALGORITMOS = {
    'Reg. logística L2': lambda cw: LogisticRegression(C=1.0, max_iter=3000, class_weight=cw),
    'Random Forest': lambda cw: RandomForestClassifier(n_estimators=400, min_samples_leaf=20, n_jobs=-1,
                                                       class_weight=cw, random_state=SEED),
    'HistGradientBoosting': lambda cw: HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                                                      class_weight=cw, random_state=SEED),
}
BALANCEOS = ['ninguno', 'class_weight', 'SMOTE']


def pipeline(conjunto, algoritmo, balanceo):
    num, cat = columnas(CONJUNTOS[conjunto])
    pre = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('oh', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat),
    ], verbose_feature_names_out=False)
    clf = ALGORITMOS[algoritmo]('balanced' if balanceo == 'class_weight' else None)
    if balanceo == 'SMOTE':
        return ImbPipeline([('pre', pre), ('smote', SMOTE(random_state=SEED)), ('clf', clf)])
    return Pipeline([('pre', pre), ('clf', clf)])


def oof(pipe, X, y, cv):
    p = np.zeros(len(y))
    for tr, va in cv.split(X, y):
        m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        p[va] = m.predict_proba(X.iloc[va])[:, 1]
    return p


def costo(y, p, t, k):
    rech = p >= t
    return (k * ((~rech) & (y == 1)).sum() + (rech & (y == 0)).sum()) / len(y)


def umbral_optimo(y, p, k):
    cand = np.unique(np.concatenate([[1.01], np.quantile(p, np.linspace(0, 1, 400))]))
    c = [costo(y, p, t, k) for t in cand]
    return cand[int(np.argmin(c))]


def bootstrap(y, p_dict, B=2000, seed=SEED):
    rng = np.random.default_rng(seed); y = np.asarray(y); n = len(y)
    res = {k: [] for k in p_dict}; res['dif S2-S1'] = []; res['dif S3-S2'] = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        v = {k: average_precision_score(y[i], np.asarray(p)[i]) for k, p in p_dict.items()}
        for k in p_dict:
            res[k].append(v[k])
        res['dif S2-S1'].append(v['S2'] - v['S1']); res['dif S3-S2'].append(v['S3'] - v['S2'])
    return {k: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) for k, a in res.items()}


def importancia_grupos(model, X, y, grupos, reps=30, seed=SEED):
    rng = np.random.default_rng(seed)
    base = average_precision_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for nombre, cols in grupos.items():
        caidas = []
        for _ in range(reps):
            Xp = X.copy(); idx = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].iloc[idx].values
            caidas.append(base - average_precision_score(y, model.predict_proba(Xp)[:, 1]))
        out[nombre] = (float(np.mean(caidas)), float(np.std(caidas)))
    return out


def demo_fuga(d):
    """Misma tarea a nivel fila-mes: partición aleatoria de filas vs partición por cliente."""
    num = ['Age', 'Annual_Income', 'Monthly_Inhand_Salary', 'Num_Bank_Accounts', 'Num_Credit_Card',
           'Interest_Rate', 'Num_of_Loan', 'Delay_from_due_date', 'Num_of_Delayed_Payment',
           'Changed_Credit_Limit', 'Num_Credit_Inquiries', 'Outstanding_Debt', 'Credit_Utilization_Ratio',
           'Total_EMI_per_month', 'Amount_invested_monthly', 'Monthly_Balance', 'Credit_History_Months']
    X = d[num]; y = (d['Credit_Score'] == 'Poor').astype(int); g = d['Customer_ID']
    pipe = Pipeline([('imp', SimpleImputer(strategy='median')),
                     ('clf', RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED))])
    out = {}
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=SEED, stratify=y)
    m = clone(pipe).fit(X.iloc[tr], y.iloc[tr]); p = m.predict_proba(X.iloc[te])[:, 1]
    out['filas al azar'] = {'auc_roc': roc_auc_score(y.iloc[te], p), 'auc_pr': average_precision_score(y.iloc[te], p)}
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED).split(X, y, g))
    m = clone(pipe).fit(X.iloc[tr], y.iloc[tr]); p = m.predict_proba(X.iloc[te])[:, 1]
    out['por cliente'] = {'auc_roc': roc_auc_score(y.iloc[te], p), 'auc_pr': average_precision_score(y.iloc[te], p)}
    out['prevalencia'] = float(y.mean())
    return out


def main(ruta, salida):
    d = cargar(ruta)
    p25 = d.loc[d.t <= 6, 'Monthly_Balance'].quantile(0.25)
    R = {}
    # ---------------- análisis principal: ene-jun -> jul-ago
    X, y = ventana(d, 1, 6, 7, 8, p25)
    R['poblacion'] = {'clientes': int(len(y)), 'eventos': int(y.sum()), 'prevalencia': float(y.mean())}
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
    R['particion'] = {'train': int(len(ytr)), 'train_eventos': int(ytr.sum()), 'test': int(len(yte)),
                      'test_eventos': int(yte.sum())}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    filas = []; oofs = {}
    for cj in CONJUNTOS:
        for al in ALGORITMOS:
            for ba in BALANCEOS:
                pipe = pipeline(cj, al, ba)
                aucpr_f, aucroc_f = [], []
                p = np.zeros(len(ytr))
                for tr, va in cv.split(Xtr, ytr):
                    m = clone(pipe).fit(Xtr.iloc[tr], ytr.iloc[tr])
                    p[va] = m.predict_proba(Xtr.iloc[va])[:, 1]
                    aucpr_f.append(average_precision_score(ytr.iloc[va], p[va]))
                    aucroc_f.append(roc_auc_score(ytr.iloc[va], p[va]))
                t = umbral_optimo(ytr.values, p, CFN_BASE)
                oofs[(cj, al, ba)] = p
                filas.append({'conjunto': cj, 'algoritmo': al, 'balanceo': ba,
                              'auc_pr_cv': np.mean(aucpr_f), 'auc_pr_cv_sd': np.std(aucpr_f),
                              'auc_roc_cv': np.mean(aucroc_f), 'auc_roc_cv_sd': np.std(aucroc_f),
                              'costo_oof_5a1': costo(ytr.values, p, t, CFN_BASE)})
                pass
    tabla = pd.DataFrame(filas)
    tabla.to_csv(f'{salida}/e2_configuraciones.csv', index=False)
    # selección por conjunto (igual que la Act. 04): menor costo fuera de pliegue con 5:1;
    # desempate: mayor AUC-PR en CV y, luego, el modelo más simple
    orden_al = {a: i for i, a in enumerate(ALGORITMOS)}; orden_ba = {b: i for i, b in enumerate(BALANCEOS)}
    elegidos = {}
    for cj in CONJUNTOS:
        s = tabla[tabla.conjunto == cj].copy()
        s['c'] = s.costo_oof_5a1.round(4); s['o'] = s.algoritmo.map(orden_al) * 10 + s.balanceo.map(orden_ba)
        r = s.sort_values(['c', 'auc_pr_cv', 'o'], ascending=[True, False, True]).iloc[0]
        elegidos[cj] = (r.algoritmo, r.balanceo)
    R['elegidos'] = {k: list(v) for k, v in elegidos.items()}
    modelos, probs, umbrales = {}, {}, {}
    for cj, (al, ba) in elegidos.items():
        m = pipeline(cj, al, ba).fit(Xtr, ytr); modelos[cj] = m
        probs[cj] = m.predict_proba(Xte)[:, 1]
        umbrales[cj] = {k: float(umbral_optimo(ytr.values, oofs[(cj, al, ba)], k)) for k in RATIOS}
    keys = list(CONJUNTOS)
    ci = bootstrap(yte.values, {'S1': probs[keys[0]], 'S2': probs[keys[1]], 'S3': probs[keys[2]]})
    R['prueba'] = {}
    for j, cj in enumerate(keys):
        p = probs[cj]; tag = f'S{j + 1}'
        dec = np.argsort(-p)[: int(np.ceil(0.10 * len(p)))]
        costos = {}
        for k in RATIOS:
            todos = k * yte.mean()
            c = costo(yte.values, p, umbrales[cj][k], k)
            costos[str(k)] = {'umbral': umbrales[cj][k], 'costo_modelo': float(c), 'costo_aprobar_todos': float(todos),
                              'ahorro_pct': float(100 * (1 - c / todos)), 'rechazados': int((p >= umbrales[cj][k]).sum())}
        R['prueba'][cj] = {
            'auc_pr': float(average_precision_score(yte, p)), 'auc_pr_ic': ci[tag],
            'auc_roc': float(roc_auc_score(yte, p)), 'brier': float(brier_score_loss(yte, p)),
            'mora_decil_sup': float(yte.values[dec].mean()), 'lift_decil': float(yte.values[dec].mean() / yte.mean()),
            'capturados_decil': float(yte.values[dec].sum() / yte.sum()), 'p_max': float(p.max()),
            'costos': costos}
    R['prueba']['dif S2-S1'] = {'valor': R['prueba'][keys[1]]['auc_pr'] - R['prueba'][keys[0]]['auc_pr'], 'ic': ci['dif S2-S1']}
    R['prueba']['dif S3-S2'] = {'valor': R['prueba'][keys[2]]['auc_pr'] - R['prueba'][keys[1]]['auc_pr'], 'ic': ci['dif S3-S2']}
    # importancia por grupo (OE2) en el modelo S2
    num2, _ = columnas(CONJUNTOS[keys[1]])
    grupos = {'Saldo (5 variables)': ['saldo_media', 'saldo_desv', 'saldo_min', 'saldo_tendencia', 'meses_saldo_bajo'],
              'Inversión mensual': ['inversion_media', 'inversion_desv'],
              'Flujo de salario (variabilidad)': ['salario_desv'],
              'Patrón de pagos y gasto': ['gasto_alto_share', 'pagos_grandes_share'],
              'Cuentas bancarias': ['cuentas_bancarias'],
              'Solicitud (edad, ingreso, salario, ocupación)': ['edad', 'ingreso_anual_log', 'salario_mensual', 'ocupacion']}
    grupos['Saldo (5 variables)'] = grupos['Saldo (5 variables)']
    R['importancia_S2'] = importancia_grupos(modelos[keys[1]], Xte, yte.values, grupos)
    # ---------------- validación fuera de tiempo (OE4): ventanas de 4 meses, clientes disjuntos
    todos = d.Customer_ID.unique()
    rng = np.random.default_rng(SEED); rng.shuffle(todos)
    grupo_a = set(todos[: int(0.7 * len(todos))]); grupo_b = set(todos[int(0.7 * len(todos)):])
    Xa, ya = ventana(d, 1, 4, 5, 6, p25)     # ene-abr -> may-jun
    Xb, yb = ventana(d, 3, 6, 7, 8, p25)     # mar-jun -> jul-ago
    ia = [c for c in Xa.index if c in grupo_a]; ib_in = [c for c in Xa.index if c in grupo_b]
    ib_out = [c for c in Xb.index if c in grupo_b]
    R['fuera_de_tiempo'] = {'n_train': len(ia), 'prev_train': float(ya.loc[ia].mean())}
    for cj, (al, ba) in elegidos.items():
        m = pipeline(cj, al, ba).fit(Xa.loc[ia], ya.loc[ia])
        pin = m.predict_proba(Xa.loc[ib_in])[:, 1]; pout = m.predict_proba(Xb.loc[ib_out])[:, 1]
        R['fuera_de_tiempo'][cj] = {}
        for nombre, ids, yy, pp in [('mismo_periodo', ib_in, ya, pin), ('periodo_posterior', ib_out, yb, pout)]:
            prev = float(yy.loc[ids].mean()); ap = float(average_precision_score(yy.loc[ids], pp))
            R['fuera_de_tiempo'][cj][nombre] = {'n': len(ids), 'eventos': int(yy.loc[ids].sum()), 'prev': prev,
                                                'auc_pr': ap, 'auc_pr_sobre_prev': ap / prev,
                                                'auc_roc': float(roc_auc_score(yy.loc[ids], pp))}
    # ---------------- calibración: mismo conjunto S2 y algoritmo, solo cambia el balanceo
    R['calibracion_S2'] = {}
    for ba in BALANCEOS:
        pc = pipeline(list(CONJUNTOS)[1], 'Reg. logística L2', ba).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        R['calibracion_S2'][ba] = {'brier': float(brier_score_loss(yte, pc)), 'p_media': float(pc.mean()),
                                   'prevalencia': float(yte.mean())}
    # ---------------- demostración de fuga (validez)
    R['fuga'] = demo_fuga(d)
    json.dump(R, open(f'{salida}/e2_resultados.json', 'w'), indent=2, ensure_ascii=False, default=float)
    pd.DataFrame({'y': yte.values, **{f'p_S{j+1}': probs[k] for j, k in enumerate(keys)}}).to_csv(
        f'{salida}/e2_predicciones_prueba.csv', index=False)
    return R


if __name__ == '__main__':
    import sys
    main(sys.argv[1], sys.argv[2])
