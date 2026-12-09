# ¿Se puede otorgar crédito sin buró?

**Señal y costo de un score para clientes nuevos de tarjeta de crédito digital**

Robinson López Hidalgo · Carnet 26007448
Maestría en Data Science · Investigación en Data Science, Sección V · Universidad Galileo · Diciembre 2026

Póster: [`poster/Poster_v5_RobinsonLopez_26007448.pdf`](poster/Poster_v5_RobinsonLopez_26007448.pdf)

## Pregunta

1. ¿En qué medida el comportamiento de los seis meses previos al otorgamiento anticipa la mora temprana sin buró? (H1, H2)
2. ¿Con qué mora y costos ese score cuesta menos que aprobar a todos? (H3)

## Diseño

Design Science Research: el artefacto es un score con umbral de mínimo costo, evaluado en tres escenarios.

| Escenario | Datos | Para qué sirve |
|---|---|---|
| E1 · Lending Club | 9,857 préstamos con buró, sin comportamiento (Actividad 04) | ¿Hay señal sin buró? |
| E2 · Credit Score | 7,700 clientes con 6 meses de comportamiento | ¿Cuánto suman comportamiento y buró? |
| E3 · Simulador | Modelo binormal + Bayes, validado con E1 y E2 y calibrado con cifras agregadas de Banco Azul | ¿Con qué mora y costos ahorra? |

Pasos en E1 y E2: partición 70/30 con una fila por cliente → 3 algoritmos × 3 balanceos → selección por menor costo en validación cruzada de 5 pliegues (costo 5:1) → umbral 1/(1+5) = 0.167 → evaluación única en prueba con AUC-PR, IC 95 % por bootstrap (2,000) y ahorro.

## Resultados principales

- Sin buró hay señal solo con comportamiento: AUC-PR de 0.065 (solicitud) a 0.135 (+ comportamiento); diferencia +0.069 (IC 0.033–0.121). El buró encima suma +0.021, no significativo.
- Con 5 % de mora y costos 5:1, el score casi no cambia decisiones (E1: 0; E2: 2.3 % de ahorro).
- Razón de costos mínima para ahorrar ≥ 1 % (E3 calibrado con Banco Azul): segmento A 1.7:1, total digital 3.0:1, segmento B 5.0:1, segmento C 4.8:1.

## Cómo reproducir

1. Descargar `train.csv` del dataset público *Credit Score Classification* (Kaggle) y colocarlo en `data/` (no se incluye en este repositorio).
2. `pip install -r requirements.txt`
3. Ejecutar `Pruebas_Investigacion_v2_26007448.ipynb` (Restart & Run All). Semilla 2026 en todo.

## Contenido

- `estudio2.py` — E2: limpieza, ventana de 6 meses, 27 configuraciones, bootstrap, importancia por grupo, fuera de tiempo, calibración y demostración de fuga.
- `estudio3.py` — E3: simulador binormal, validación, escenarios y escenario de Banco Azul.
- `figuras.py`, `grafica_r3.py` — figuras del póster.
- `out/` — resultados (`e2_resultados.json`, `e3_resultados.json`, `e2_configuraciones.csv`) y figuras.
- `poster/` — póster final en PDF.

E1 corresponde a la Actividad 04 (datos `lending_club` del paquete de R `modeldata`).

## Datos de Banco Azul

«Banco Azul» es un nombre anonimizado. Este repositorio **no contiene microdatos** de la institución: solo cifras agregadas (mal estado por segmento y AUC de un score interno) escritas en `estudio3.py`. Los segmentos de tarjeta se identifican como A, B y C; sus nombres reales son confidenciales.

## Referencias

- Khandani, A. E., Kim, A. J., & Lo, A. W. (2010). Consumer credit-risk models via machine-learning algorithms. *Journal of Banking & Finance, 34*(11), 2767–2787.
- Lessmann, S., Baesens, B., Seow, H.-V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring. *European Journal of Operational Research, 247*(1), 124–136.
- Peffers, K., Tuunanen, T., Rothenberger, M. A., & Chatterjee, S. (2007). A design science research methodology for information systems research. *Journal of Management Information Systems, 24*(3), 45–77.
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE, 10*(3), e0118432.
