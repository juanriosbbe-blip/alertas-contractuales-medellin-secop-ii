"""Evaluación analítica e interpretabilidad de Isolation Forest (ACA III, versión v0.3).

Cubre los numerales 9.1 a 9.4 del documento:
  1. SHAP global: qué variables pesan más en el puntaje de anomalía.
  2. SHAP local: por qué se señalaron cuatro contratos elegidos con una regla fija.
  3. Pruebas de hipótesis e intervalos de confianza sobre la estabilidad (Jaccard).
  4. Ablación completa: las 15 combinaciones de las cuatro variables, y la transformación.

La versión base (127 alertas del modelo retrospectivo y 190 en la unión con recurrencia)
no cambia. Una alerta es una señal que pide revisión; no prueba ninguna irregularidad.

Uso (desde la raíz del repositorio):  python src/evaluacion_aca3.py
Tarda unos cuatro minutos en un equipo de cuatro núcleos.
"""
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from scipy.stats import hypergeom, norm, wilcoxon
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
TABLAS = RAIZ / "results" / "tables_aca3"
FIGURAS = RAIZ / "figures" / "aca3"
BASE = dict(n_estimators=200, contamination=0.05, max_samples="auto",
            max_features=1.0, bootstrap=False)
VIGENCIAS = [2023, 2024, 2025]
VARIABLES = ["log_valor", "frecuencia", "log_intervalo", "antecedente"]
NOMBRES = {"log_valor": "Valor del contrato", "frecuencia": "Frecuencia de contratación",
           "log_intervalo": "Días desde el contrato anterior", "antecedente": "Tiene contrato anterior"}
CORTOS = {"log_valor": "Valor", "frecuencia": "Frecuencia", "log_intervalo": "Intervalo",
          "antecedente": "Antecedente"}
N_SEMILLAS = 100        # estabilidad: 4.950 pares y 50 pares sin semillas repetidas
N_ABLACION = 30         # semillas por combinación de variables
N_REMUESTREOS = 2000
ALFA = 0.05

# --------------------------------------------------------------------------- datos y modelos
datos = pd.read_csv(RAIZ / "data" / "caracteristicas_isolation_forest.csv")
contratos = pd.read_csv(RAIZ / "powerbi" / "01_Bases_de_datos" / "alertas_integradas_powerbi.csv")
# Ambos archivos tienen los 2.528 contratos en el mismo orden; se comprueba antes de unirlos.
assert np.allclose(datos["puntaje_if_base"], contratos["puntaje_ajustado"])
assert (datos["valor_del_contrato"] == contratos["valor_modelo"]).all()
assert (datos["vigencia"] == contratos["anio_modelo"]).all()

vigencia = datos["vigencia"].to_numpy()
recurrencia = datos["alerta_recurrencia"].to_numpy(bool)
alerta_base = datos["alerta_if_base"].to_numpy(bool)
proveedor = pd.factorize(contratos["id_proveedor"])[0]      # código seudonimizado
TODO = np.ones(len(datos), bool)
FILTROS = {"Total": TODO, **{str(a): vigencia == a for a in VIGENCIAS}}


def matriz(modelo, logaritmo=True, escalar=True):
    """Cuatro características, iguales a las de src/experimentos.py."""
    if modelo == "retrospectivo":
        frecuencia, dias, ajuste = datos["frecuencia_directa_anio"], datos["dias_anterior_directa"], TODO
    else:
        frecuencia, dias = datos["frecuencia_directa_acumulada"], datos["dias_anterior_observado"]
        ajuste = vigencia == 2023
    f = np.log1p if logaritmo else (lambda v: v.astype(float))
    x = pd.DataFrame({
        "log_valor": f(datos["valor_del_contrato"]),
        "frecuencia": frecuencia.astype(float),
        "log_intervalo": f(dias.fillna(dias[ajuste].median())),
        "antecedente": dias.notna().astype(float),
    })
    if modelo == "temporal" and escalar:
        c = ["log_valor", "frecuencia", "log_intervalo"]
        x[c] = StandardScaler().fit(x.loc[ajuste, c]).transform(x[c])
    return x, ajuste


def entrenar(x, ajuste, semilla=42):
    filas = np.flatnonzero(ajuste)
    if not ajuste.all():        # el entrenamiento temporal respeta el orden cronológico
        filas = filas[np.argsort(datos["orden_temporal"].to_numpy()[filas])]
    return IsolationForest(random_state=semilla, **BASE).fit(np.asarray(x)[filas])


def marcar(x, ajuste, semilla=42):
    return entrenar(x, ajuste, semilla).predict(np.asarray(x)) == -1


def marcar_semillas(x, ajuste, semillas):
    """Matriz semillas x contratos con las alertas de cada entrenamiento."""
    return np.array(Parallel(n_jobs=-1)(delayed(marcar)(x, ajuste, s) for s in semillas))


def jaccard(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else np.nan


def matriz_jaccard(m):
    m = m.astype(float)
    comunes = m @ m.T
    n = m.sum(1)
    return comunes / (n[:, None] + n[None, :] - comunes)


def intervalo(v):
    return np.nanpercentile(v, [100 * ALFA / 2, 100 * (1 - ALFA / 2)])


def holm(p):
    """Corrección de Holm para pruebas múltiples."""
    p = np.asarray(p, float)
    orden = np.argsort(p)
    ajustado = np.empty(len(p))
    ajustado[orden] = np.minimum(1, np.maximum.accumulate(p[orden] * (len(p) - np.arange(len(p)))))
    return ajustado


X, AJ, MODELO = {}, {}, {}
for m in ("retrospectivo", "temporal"):
    X[m], AJ[m] = matriz(m)
    MODELO[m] = entrenar(X[m], AJ[m])
REF = {m: MODELO[m].predict(np.asarray(X[m])) == -1 for m in X}
# Controles: si la base no es idéntica a la del documento, el script se detiene.
assert (REF["retrospectivo"] == alerta_base).all() and alerta_base.sum() == 127
assert [int(REF["temporal"][vigencia == a].sum()) for a in VIGENCIAS] == [56, 46, 65]
assert (alerta_base | recurrencia).sum() == 190

# --------------------------------------------------------------------------- 1. SHAP global
# En Isolation Forest, TreeExplainer descompone la profundidad media de aislamiento: cuanto
# menor es la profundidad, más atípico es el contrato. Aquí se cambia el signo, de modo que
# un aporte positivo acerca el contrato a la alerta. Unidad: niveles de profundidad.
SHAP, PROF_BASE, SUMAN = {}, {}, {}
for m in X:
    e = shap.TreeExplainer(MODELO[m])
    v = e.shap_values(np.asarray(X[m]))
    SHAP[m] = -v
    PROF_BASE[m] = float(np.ravel(e.expected_value)[0])
    # Control de aditividad: puntaje = 2^(-profundidad / c(n)).
    n = MODELO[m].max_samples_
    c_n = 2 * (np.log(n - 1) + np.euler_gamma) - 2 * (n - 1) / n
    puntaje = -MODELO[m].score_samples(np.asarray(X[m]))
    error = np.abs(2 ** (-(v.sum(1) + PROF_BASE[m]) / c_n) - puntaje).max()
    assert error < 1e-9, error
    SUMAN[m] = error

rng = np.random.default_rng(42)
n_prov = proveedor.max() + 1
# Remuestreo por proveedor: los contratos de un mismo proveedor no son independientes.
PESOS = np.array([np.bincount(rng.integers(0, n_prov, n_prov), minlength=n_prov)[proveedor]
                  for _ in range(N_REMUESTREOS)], float)

filas = []
for m in X:
    for grupo, f in (("Todos los contratos", TODO), ("Contratos con alerta", REF[m])):
        a = np.abs(SHAP[m][f])
        media, w = a.mean(0), PESOS[:, f]
        boot = (w @ a) / w.sum(1, keepdims=True)
        boot_pct = boot / boot.sum(1, keepdims=True) * 100
        principal = SHAP[m][f].argmax(1)
        for j, v in enumerate(VARIABLES):
            (li, ls), (pi, ps) = intervalo(boot[:, j]), intervalo(boot_pct[:, j])
            filas.append({"modelo": m, "grupo": grupo, "contratos": int(f.sum()), "variable": NOMBRES[v],
                          "shap_abs_medio": media[j], "ic95_inf": li, "ic95_sup": ls,
                          "participacion_pct": media[j] / media.sum() * 100,
                          "participacion_ic95_inf": pi, "participacion_ic95_sup": ps,
                          "aporte_medio_con_signo": SHAP[m][f][:, j].mean(),
                          "contratos_donde_es_el_mayor_aporte": int((principal == j).sum())})
shap_global = pd.DataFrame(filas)


def importancia_semilla(m, s):
    v = np.abs(shap.TreeExplainer(entrenar(X[m], AJ[m], s)).shap_values(np.asarray(X[m])))
    return v.mean(0), v[REF[m]].mean(0)


# ¿Cambia el orden de las variables con la semilla?
filas = []
for m in X:
    r = Parallel(n_jobs=-1)(delayed(importancia_semilla)(m, s) for s in range(10))
    for k, grupo in enumerate(("Todos los contratos", "Contratos con alerta")):
        for s, par in enumerate(r):
            filas.append({"modelo": m, "grupo": grupo, "semilla": s, **dict(zip(VARIABLES, par[k])),
                          "primera": CORTOS[VARIABLES[int(par[k].argmax())]]})
shap_semillas = pd.DataFrame(filas)

# --------------------------------------------------------------------------- 2. SHAP local
# Regla de selección fijada antes de ver los casos; ningún contrato se eligió a mano.
puntaje = datos["puntaje_if_base"].to_numpy()
umbral = -MODELO["retrospectivo"].offset_
ambos = alerta_base & recurrencia


def primero(filtro, clave):
    i = np.flatnonzero(filtro)
    return int(i[np.argsort(clave[i], kind="stable")[0]])


sin_alerta = ~(alerta_base | recurrencia)
CASOS = [
    ("A", "Mayor puntaje de las 127 alertas", primero(alerta_base, -puntaje)),
    ("B", "Mayor puntaje entre los 27 contratos señalados por ambos métodos", primero(ambos, -puntaje)),
    ("C", "Alerta con el puntaje más cercano al umbral", primero(alerta_base, puntaje - umbral)),
    ("D", "Contrato sin alertas con el puntaje mediano de su grupo",
     primero(sin_alerta, np.abs(puntaje - np.median(puntaje[sin_alerta])))),
]
filas = []
for letra, regla, i in CASOS:
    s = SHAP["retrospectivo"][i]
    dias = datos["dias_anterior_directa"].iloc[i]
    filas.append({"caso": letra, "regla": regla, "id_contrato": contratos["id_contrato"].iloc[i],
                  "vigencia": vigencia[i], "valor_cop": datos["valor_del_contrato"].iloc[i],
                  "frecuencia_anual": datos["frecuencia_directa_anio"].iloc[i],
                  "dias_contrato_anterior": dias, "tiene_anterior": bool(pd.notna(dias)),
                  "puntaje": puntaje[i], "umbral": umbral, "alerta_if": bool(alerta_base[i]),
                  "alerta_recurrencia": bool(recurrencia[i]),
                  **{f"shap_{v}": s[j] for j, v in enumerate(VARIABLES)},
                  "profundidad_media": PROF_BASE["retrospectivo"] - s.sum(),
                  "profundidad_referencia": PROF_BASE["retrospectivo"]})
shap_local = pd.DataFrame(filas)
explicaciones = pd.DataFrame({
    "id_contrato": contratos["id_contrato"], "vigencia": vigencia, "puntaje": puntaje,
    **{f"shap_{v}": SHAP["retrospectivo"][:, j] for j, v in enumerate(VARIABLES)},
    "variable_principal": [CORTOS[VARIABLES[k]] for k in SHAP["retrospectivo"].argmax(1)],
})[alerta_base].sort_values("puntaje", ascending=False)

# --------------------------------------------------------------------------- 3. Pruebas e IC
SEM = list(range(N_SEMILLAS))
MARCAS = {m: marcar_semillas(X[m], AJ[m], SEM) for m in X}
rng = np.random.default_rng(2025)
muestras = rng.integers(0, N_SEMILLAS, (N_REMUESTREOS, N_SEMILLAS))


def jaccard_azar(na, nb, n):
    """Jaccard esperado entre dos conjuntos de na y nb contratos elegidos al azar."""
    k = np.arange(min(na, nb) + 1)
    return float((hypergeom.pmf(k, n, na, nb) * k / np.maximum(na + nb - k, 1)).sum())


# Persistencia: en cuántas de las cien semillas se repite la alerta de cada contrato.
persistencia = MARCAS["retrospectivo"].sum(0)
shap_local["semillas_con_alerta"] = [int(persistencia[i]) for *_, i in CASOS]
explicaciones["semillas_con_alerta"] = persistencia[explicaciones.index]

# 3a. Intervalo de confianza de la estabilidad. Se remuestrean semillas, no pares: los pares
# comparten semillas y tratarlos como independientes daría intervalos demasiado estrechos.
filas, PARES_J = [], {}
for m in X:
    for nombre, f in FILTROS.items():
        J = matriz_jaccard(MARCAS[m][:, f])
        PARES_J[m, nombre] = J[np.arange(0, N_SEMILLAS, 2), np.arange(1, N_SEMILLAS, 2)]
        tri = J[np.triu_indices(N_SEMILLAS, 1)]
        boot = []
        for idx in muestras:
            sub, distintas = J[np.ix_(idx, idx)], idx[:, None] != idx[None, :]
            boot.append(sub[distintas].mean())
        n_alertas = MARCAS[m][:, f].sum(1).mean()
        li, ls = intervalo(boot)
        filas.append({"modelo": m, "particion": nombre, "alertas_promedio": n_alertas,
                      "jaccard_medio": tri.mean(), "ic95_inf": li, "ic95_sup": ls,
                      "p2_5_pares": np.percentile(tri, 2.5), "p97_5_pares": np.percentile(tri, 97.5),
                      "minimo": tri.min(), "maximo": tri.max(),
                      "jaccard_esperado_azar": jaccard_azar(round(n_alertas), round(n_alertas), int(f.sum()))})
estabilidad = pd.DataFrame(filas)

pruebas = []
# 3b. H0: los dos modelos son igual de estables ante el cambio de semilla. Se usan 50 pares
# disjuntos de semillas, que sí son independientes; prueba de Wilcoxon de rangos con signo.
bloque = []
for nombre in FILTROS:
    d = PARES_J["temporal", nombre] - PARES_J["retrospectivo", nombre]
    b = rng.choice(d, (N_REMUESTREOS, len(d))).mean(1)
    li, ls = intervalo(b)
    bloque.append({"prueba": "Estabilidad: temporal menos retrospectivo", "particion": nombre,
                   "estadistico": "Diferencia media de Jaccard", "estimacion": d.mean(), "ic95_inf": li,
                   "ic95_sup": ls, "metodo": "Wilcoxon, 50 pares", "p": wilcoxon(d).pvalue})
for f, p in zip(bloque, holm([f["p"] for f in bloque])):
    pruebas.append({**f, "p_holm": p})

# 3c. H0: la coincidencia entre los dos modelos es la que daría el azar.
bloque = []
for nombre, f in FILTROS.items():
    a, b = REF["retrospectivo"], REF["temporal"]
    k = int((a & b & f).sum())
    na, nb = int((a & f).sum()), int((b & f).sum())
    w = PESOS[:, f]
    inter, union = w @ (a & b)[f].astype(float), w @ (a | b)[f].astype(float)
    li, ls = intervalo(inter / union)
    bloque.append({"prueba": "Coincidencia entre modelos", "particion": nombre, "estadistico": "Jaccard",
                   "estimacion": jaccard(a[f], b[f]), "ic95_inf": li, "ic95_sup": ls,
                   "valor_h0": jaccard_azar(na, nb, int(f.sum())), "metodo": "Hipergeométrica",
                   "p": hypergeom.sf(k - 1, int(f.sum()), na, nb)})
for f, p in zip(bloque, holm([f["p"] for f in bloque])):
    pruebas.append({**f, "p_holm": p})

# 3d. H0: el modelo temporal señala la misma proporción de contratos que en 2023. El valor p
# usa el error estándar del remuestreo por proveedor (aproximación normal, bilateral).
bloque = []
t = REF["temporal"].astype(float)
for a in (2024, 2025):
    f, g = vigencia == a, vigencia == 2023
    est = t[f].mean() - t[g].mean()
    b = (PESOS[:, f] @ t[f]) / PESOS[:, f].sum(1) - (PESOS[:, g] @ t[g]) / PESOS[:, g].sum(1)
    li, ls = intervalo(b * 100)
    p = 2 * norm.sf(abs(est) / b.std(ddof=1))
    bloque.append({"prueba": "Proporción de alertas del modelo temporal", "particion": f"{a} menos 2023",
                   "estadistico": "Diferencia en puntos porcentuales", "estimacion": est * 100,
                   "ic95_inf": li, "ic95_sup": ls, "valor_h0": 0.0,
                   "metodo": "Remuestreo por proveedor", "p": p})
for f, p in zip(bloque, holm([f["p"] for f in bloque])):
    pruebas.append({**f, "p_holm": p})
pruebas = pd.DataFrame(pruebas)

# --------------------------------------------------------------------------- 4. Ablación completa
# Un Jaccard menor que 1 frente a la base también aparece al cambiar solo la semilla. Por eso
# cada combinación se compara con ese ruido: base(s) contra base(s + 30).
filas = []
for m in X:
    ruido = np.array([jaccard(MARCAS[m][s], MARCAS[m][s + N_ABLACION]) for s in range(N_ABLACION)])
    bloque = []
    casos = [(list(c), X[m][list(c)]) for k in range(4, 0, -1) for c in combinations(VARIABLES, k)]
    casos.append((["sin logaritmo"], matriz(m, logaritmo=False)[0]))
    if m == "temporal":
        casos.append((["sin escalado"], matriz(m, escalar=False)[0]))
    for conservadas, x in casos:
        completa = conservadas == VARIABLES
        marcas = marcar_semillas(x, AJ[m], range(N_ABLACION))
        marca = marcar(x, AJ[m], 42)
        jj = np.array([jaccard(marcas[s], MARCAS[m][s]) for s in range(N_ABLACION)])
        li, ls = intervalo(rng.choice(jj, (N_REMUESTREOS, len(jj))).mean(1))
        d = ruido - jj
        especial = conservadas[0].startswith("sin ")
        bloque.append({
            "modelo": m,
            "configuracion": ("Cuatro variables, " + conservadas[0]) if especial
            else " + ".join(CORTOS[v] for v in conservadas),
            "retiradas": "" if especial or completa
            else ", ".join(CORTOS[v] for v in VARIABLES if v not in conservadas),
            "numero_variables": 4 if especial else len(conservadas),
            "alertas_semilla_42": int(marca.sum()), "coinciden_con_base_42": int((marca & REF[m]).sum()),
            "jaccard_42": jaccard(marca, REF[m]), "union_con_recurrencia": int((marca | recurrencia).sum()),
            "jaccard_medio": jj.mean(), "ic95_inf": li, "ic95_sup": ls, "ruido_semilla": ruido.mean(),
            "diferencia_con_ruido": d.mean(),
            "p": np.nan if completa else wilcoxon(d, alternative="greater").pvalue})
    q = [k for k, f in enumerate(bloque) if not np.isnan(f["p"])]
    for k, p in zip(q, holm([bloque[k]["p"] for k in q])):
        bloque[k]["p_holm"] = p
    filas += bloque
ablacion = pd.DataFrame(filas)
# Coherencia con src/experimentos.py (Tabla 28 del documento).
antes = pd.read_csv(RAIZ / "results" / "tables" / "ablacion.csv")
for m in X:
    for quitar, etiqueta in (("Frecuencia", "Sin frecuencia"), ("Valor", "Sin valor"),
                             ("Intervalo, Antecedente", "Sin intervalo ni antecedente")):
        nuevo = ablacion.query("modelo == @m and retiradas == @quitar")["jaccard_42"].item()
        previo = antes.query("modelo == @m and configuracion == @etiqueta")["jaccard_vs_base"].item()
        assert np.isclose(nuevo, previo), (m, etiqueta, nuevo, previo)

# --------------------------------------------------------------------------- tablas
TABLAS.mkdir(parents=True, exist_ok=True)
FIGURAS.mkdir(parents=True, exist_ok=True)
for nombre, tabla in {"shap_global": shap_global, "shap_semillas": shap_semillas, "shap_local": shap_local,
                      "shap_alertas": explicaciones, "estabilidad_ic": estabilidad,
                      "pruebas_hipotesis": pruebas, "ablacion_completa": ablacion}.items():
    tabla.to_csv(TABLAS / f"{nombre}.csv", index=False, encoding="utf-8-sig")

# --------------------------------------------------------------------------- figuras
AZUL, ROJO, TINTA, GRIS, REJILLA = "#257de0", "#ec4647", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": TINTA,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GRIS, "xtick.color": GRIS,
                     "ytick.color": TINTA, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "ytick.left": False, "axes.grid": True,
                     "axes.grid.axis": "x", "grid.color": REJILLA, "axes.axisbelow": True})


def coma(v, d=2):
    v = round(v, d) + 0.0        # evita mostrar «−0,00»
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def eje_coma(eje, d=1):
    eje.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: coma(v, d)))


def guardar(fig, nombre):
    fig.savefig(FIGURAS / nombre, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# Importancia global: todos los contratos y contratos con alerta.
fig, ejes = plt.subplots(1, 2, figsize=(8, 2.9), sharey=True, sharex=True)
t = shap_global[shap_global["modelo"] == "retrospectivo"]
orden = t[t["grupo"] == "Contratos con alerta"].sort_values("shap_abs_medio")["variable"].tolist()
for eje, grupo in zip(ejes, ("Todos los contratos", "Contratos con alerta")):
    g = t[t["grupo"] == grupo].set_index("variable").loc[orden]
    eje.barh(range(4), g["shap_abs_medio"], height=0.55, color=AZUL)
    eje.errorbar(g["shap_abs_medio"], range(4), fmt="none", ecolor=TINTA, elinewidth=1, capsize=3,
                 xerr=[g["shap_abs_medio"] - g["ic95_inf"], g["ic95_sup"] - g["shap_abs_medio"]])
    for y, (v, s) in enumerate(zip(g["shap_abs_medio"], g["ic95_sup"])):
        eje.text(s + 0.08, y, coma(v), va="center")
    eje.set_yticks(range(4), orden)
    eje.set_title(f"{grupo} ({g['contratos'].iloc[0]:,})".replace(",", "."), loc="left", fontsize=10)
    eje.set_xlim(0, 4)
    eje_coma(eje, 0)
fig.supxlabel("Media del valor absoluto de SHAP (niveles de profundidad)", fontsize=9, color=GRIS)
fig.tight_layout()
guardar(fig, "shap_global.png")

# Dirección: cada punto es un contrato, el color es el valor de la variable.
fig, eje = plt.subplots(figsize=(7.6, 3.6))
mapa = matplotlib.colors.LinearSegmentedColormap.from_list("azul", ["#84b9f3", "#257de0", "#0e3d7e"])
azar = np.random.default_rng(0)
for y, nombre in enumerate(orden):
    j = [NOMBRES[v] for v in VARIABLES].index(nombre)
    s = SHAP["retrospectivo"][:, j]
    r = X["retrospectivo"].iloc[:, j].rank(pct=True).to_numpy()
    r = (r - r.min()) / (r.max() - r.min())
    h, bordes = np.histogram(s, 80)
    alto = h[np.clip(np.digitize(s, bordes) - 1, 0, 79)] / h.max()
    eje.scatter(s, y + azar.uniform(-0.38, 0.38, len(s)) * np.sqrt(alto), c=r, cmap=mapa, s=7, linewidths=0)
eje.axvline(0, color=GRIS, lw=1)
eje.set_yticks(range(4), orden)
eje.set_xlabel("Valor SHAP: a la derecha de cero, acerca el contrato a la alerta")
eje_coma(eje, 0)
barra = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=mapa), ax=eje, ticks=[0, 1], pad=0.02, aspect=25)
barra.ax.set_yticklabels(["Bajo", "Alto"])
barra.outline.set_visible(False)
barra.set_label("Valor de la variable", color=GRIS)
guardar(fig, "shap_direccion.png")

# Casos locales.
fig, ejes = plt.subplots(2, 2, figsize=(8, 5), sharex=True, sharey=True)
lim = np.abs(shap_local[[f"shap_{v}" for v in VARIABLES]].to_numpy()).max() * 1.3
for eje, (_, c) in zip(ejes.flat, shap_local.iterrows()):
    for y, v in enumerate(VARIABLES[::-1]):
        s = c[f"shap_{v}"]
        eje.barh(y, s, height=0.55, color=ROJO if s > 0 else AZUL)
        eje.text(s + np.sign(s) * 0.12, y, coma(s), va="center", ha="left" if s > 0 else "right")
    eje.axvline(0, color=GRIS, lw=1)
    eje.set_yticks(range(4), [NOMBRES[v] for v in VARIABLES[::-1]])
    eje.set_xlim(-lim, lim)
    eje.set_title(f"Caso {c['caso']}. Puntaje {coma(c['puntaje'], 4)}", loc="left", fontsize=10)
    eje_coma(eje, 0)
fig.supxlabel(f"Valor SHAP. Rojo: acerca a la alerta. Azul: aleja. Umbral de alerta: {coma(umbral, 4)}",
              fontsize=9, color=GRIS)
fig.tight_layout()
guardar(fig, "shap_casos.png")

# Ablación completa con intervalos, frente al ruido de la semilla.
fig, ejes = plt.subplots(1, 2, figsize=(8, 5), sharex=True, sharey=True)
for eje, m in zip(ejes, X):
    g = ablacion[(ablacion["modelo"] == m) & ~ablacion["configuracion"].str.startswith("Cuatro")].iloc[1:][::-1]
    y = range(len(g))
    eje.axvline(g["ruido_semilla"].iloc[0], color=ROJO, lw=1.5, ls="--")
    eje.hlines(y, g["ic95_inf"], g["ic95_sup"], color=AZUL, lw=2)
    eje.plot(g["jaccard_medio"], y, "o", color=AZUL, ms=6)
    eje.set_yticks(y, g["configuracion"])
    eje.set_xlim(0, 1)
    eje.set_title(f"Modelo {m}", loc="left", fontsize=10)
    eje.text(g["ruido_semilla"].iloc[0] + 0.015, len(g) - 0.45, "Solo cambia\nla semilla",
             fontsize=8, color=GRIS, va="top")
    eje_coma(eje)
fig.supxlabel("Jaccard medio frente a la versión base (30 semillas, IC del 95 %)", fontsize=9, color=GRIS)
fig.tight_layout()
guardar(fig, "ablacion_completa.png")

print(f"Aditividad de SHAP comprobada (error máximo {max(SUMAN.values()):.1e}).")
print(f"Tablas en {TABLAS.relative_to(RAIZ)} y figuras en {FIGURAS.relative_to(RAIZ)}.")
