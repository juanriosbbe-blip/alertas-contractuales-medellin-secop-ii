"""Experimentos de comparación para Isolation Forest (ACA II, versión v0.2).

La versión base son las 127 alertas del modelo retrospectivo y las 190 de la unión con
recurrencia. Los resultados de este script son comparaciones: no reemplazan esas alertas.

Uso (desde la raíz del repositorio):  python src/experimentos.py
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "results"
TABLAS = RESULTADOS / "tables"
SEMILLAS = [10, 21, 42, 100, 2025]          # las mismas de la Tabla 25
BASE = dict(n_estimators=200, contamination=0.05, max_samples="auto",
            max_features=1.0, bootstrap=False)
PARTICIONES = {2023: "Entrenamiento", 2024: "Validación", 2025: "Prueba"}
N_ENSAYOS = 40

datos = pd.read_csv(RAIZ / "data" / "caracteristicas_isolation_forest.csv")
vigencia = datos["vigencia"].to_numpy()
es_2023 = vigencia == 2023
recurrencia = datos["alerta_recurrencia"].to_numpy(bool)
alerta_base = datos["alerta_if_base"].to_numpy(bool)


def jaccard(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else np.nan


def matriz(modelo):
    """Cuatro características. El temporal ajusta imputación y escala solo con 2023."""
    if modelo == "retrospectivo":
        frecuencia, dias = datos["frecuencia_directa_anio"], datos["dias_anterior_directa"]
        ajuste = np.ones(len(datos), bool)
    else:
        frecuencia, dias = datos["frecuencia_directa_acumulada"], datos["dias_anterior_observado"]
        ajuste = es_2023
    x = pd.DataFrame({
        "log_valor": np.log1p(datos["valor_del_contrato"]),
        "frecuencia": frecuencia.astype(float),
        "log_intervalo": np.log1p(dias.fillna(dias[ajuste].median())),
        "antecedente": dias.notna().astype(float),
    })
    continuas = ["log_valor", "frecuencia", "log_intervalo"]
    if modelo == "temporal":            # el retrospectivo no usa escalado (cuaderno, 4.6)
        x[continuas] = StandardScaler().fit(x.loc[ajuste, continuas]).transform(x[continuas])
    return x, ajuste


def alertas(x, ajuste, semilla=42, **cambios):
    """Marca de alerta y umbral. Isolation Forest submuestrea por posición, así que el
    entrenamiento temporal respeta el orden cronológico del cuaderno original."""
    x = np.asarray(x)
    filas = np.flatnonzero(ajuste)
    if not ajuste.all():
        filas = filas[np.argsort(datos["orden_temporal"].to_numpy()[filas])]
    modelo = IsolationForest(random_state=semilla, **{**BASE, **cambios}).fit(x[filas])
    return modelo.predict(x) == -1, -modelo.offset_


def estabilidad(marcas, filtro):
    """Jaccard entre pares de semillas (promedio, mínimo, máximo)."""
    v = [jaccard(a[filtro], b[filtro]) for a, b in combinations(marcas, 2)]
    return np.mean(v), np.min(v), np.max(v)


registro = []


def registrar(bloque, modelo, configuracion, variables, marca, referencia, estab, **params):
    p = {**BASE, **params}
    fila = {"id_experimento": f"EXP-{len(registro) + 1:03d}", "bloque": bloque, "modelo": modelo,
            "configuracion": configuracion, "variables": variables,
            **p, "semilla": params.get("semilla", 42)}
    for anio in PARTICIONES:
        # Durante la búsqueda no se consulta 2025.
        fila[f"alertas_{anio}"] = "" if marca is None else int(marca[vigencia == anio].sum())
    fila["jaccard_vs_base"] = "" if marca is None else jaccard(marca, referencia)
    fila["jaccard_entre_semillas"] = estab
    registro.append(fila)


optuna.logging.set_verbosity(optuna.logging.WARNING)
X, AJ, REF, UMB, MARCAS = {}, {}, {}, {}, {}
for m in ("retrospectivo", "temporal"):
    X[m], AJ[m] = matriz(m)
    MARCAS[m] = [alertas(X[m], AJ[m], s)[0] for s in SEMILLAS]
    REF[m], UMB[m] = alertas(X[m], AJ[m])

# Controles: la base reconstruida debe ser idéntica a la entregada (127) y a la Tabla 26.
assert (REF["retrospectivo"] == alerta_base).all() and alerta_base.sum() == 127
assert [REF["temporal"][vigencia == a].sum() for a in PARTICIONES] == [56, 46, 65]
assert round(UMB["temporal"], 6) == 0.616201 and round(UMB["retrospectivo"], 6) == 0.605247
assert (alerta_base | recurrencia).sum() == 190

# 1. Sensibilidad manual (Tabla 25)
for m in X:
    for nombre, valores in (("contamination", [.01, .03, .05, .07, .10]),
                            ("n_estimators", [100, 200, 300]), ("semilla", SEMILLAS)):
        for v in valores:
            marca = alertas(X[m], AJ[m], **{nombre: v})[0]
            registrar("Sensibilidad manual", m, f"{nombre}={v}", "4 características", marca, REF[m], "", **{nombre: v})

# 2. Ablación por bloques
BLOQUES = {
    "Versión base": [],
    "Sin frecuencia": ["frecuencia"],
    "Sin intervalo ni antecedente": ["log_intervalo", "antecedente"],
    "Sin valor": ["log_valor"],
    "Solo valor (sin variables creadas de proveedor)": ["frecuencia", "log_intervalo", "antecedente"],
}
filas = []
for m in X:
    for nombre, quitar in BLOQUES.items():
        x = X[m].drop(columns=quitar)
        marcas = [alertas(x, AJ[m], s)[0] for s in SEMILLAS]
        marca = marcas[SEMILLAS.index(42)]
        todo = np.ones(len(datos), bool)
        filas.append({
            "modelo": m, "configuracion": nombre, "variables": ", ".join(x.columns),
            **{f"alertas_{a}": int(marca[vigencia == a].sum()) for a in PARTICIONES},
            "alertas_total": int(marca.sum()), "coinciden_con_base": int((marca & REF[m]).sum()),
            "salen": int((REF[m] & ~marca).sum()), "entran": int((marca & ~REF[m]).sum()),
            "jaccard_vs_base": jaccard(marca, REF[m]),
            # Misma comparación, semilla a semilla: evita depender solo de la 42.
            "jaccard_vs_base_5_semillas": np.mean([jaccard(a, b) for a, b in zip(marcas, MARCAS[m])]),
            **{f"jaccard_vs_base_{a}": jaccard(marca[vigencia == a], REF[m][vigencia == a]) for a in PARTICIONES},
            "jaccard_entre_semillas": estabilidad(marcas, todo)[0],
            "union_con_recurrencia": int((marca | recurrencia).sum()),
        })
        registrar("Ablación", m, nombre, ", ".join(x.columns), marca, REF[m], filas[-1]["jaccard_entre_semillas"])
ablacion = pd.DataFrame(filas)

# 3. PCA como diagnóstico (ajustado con 2023, modelo temporal)
xt = X["temporal"].copy()
xt["antecedente"] = StandardScaler().fit(xt.loc[es_2023, ["antecedente"]]).transform(xt[["antecedente"]])
pca = PCA().fit(xt[es_2023])
varianza = pca.explained_variance_ratio_
tabla_pca = pd.DataFrame(pca.components_, columns=xt.columns)
tabla_pca.insert(0, "componente", [f"CP{i + 1}" for i in range(4)])
tabla_pca["varianza_explicada_pct"] = varianza * 100
tabla_pca["varianza_acumulada_pct"] = varianza.cumsum() * 100
filas = []
for k in (2, 3, 4):
    z = pca.transform(xt)[:, :k]
    marcas = [alertas(z, es_2023, s)[0] for s in SEMILLAS]
    marca = marcas[SEMILLAS.index(42)]
    estab = estabilidad(marcas, np.ones(len(datos), bool))[0]
    filas.append({"componentes": k, "varianza_acumulada_pct": varianza[:k].sum() * 100,
                  **{f"alertas_{a}": int(marca[vigencia == a].sum()) for a in PARTICIONES},
                  "jaccard_vs_base": jaccard(marca, REF["temporal"]), "jaccard_entre_semillas": estab})
    registrar("PCA", "temporal", f"{k} componentes", f"CP1 a CP{k}", marca, REF["temporal"], estab)
pca_if = pd.DataFrame(filas)
correlacion = X["temporal"][es_2023].corr("spearman").rename_axis("variable").reset_index()

# 4. Optuna: estabilidad en 2024. La contaminación queda fija en 5 % y 2025 no se consulta.
# Se entrena con 2023 y solo se lee la marca de 2024.
v24 = vigencia == 2024
ya_evaluados = {}


def objetivo(ensayo):
    p = dict(n_estimators=ensayo.suggest_int("n_estimators", 100, 500, step=50),
             max_samples=ensayo.suggest_categorical("max_samples", [64, 128, 256, 512, 1024]),
             max_features=ensayo.suggest_categorical("max_features", [0.5, 0.75, 1.0]),
             bootstrap=ensayo.suggest_categorical("bootstrap", [False, True]))
    clave = tuple(p.values())
    if clave not in ya_evaluados:       # el modelo es determinista: no se repite un ensayo igual
        marcas = [alertas(X["temporal"], es_2023, s, **p)[0] for s in SEMILLAS]
        ya_evaluados[clave] = estabilidad(marcas, v24)[0]
    return ya_evaluados[clave]


estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
estudio.enqueue_trial(dict(n_estimators=200, max_samples=256, max_features=1.0, bootstrap=False))
estudio.optimize(objetivo, n_trials=N_ENSAYOS)
for t in estudio.trials:
    registrar("Optuna", "temporal", f"Ensayo {t.number + 1}", "4 características", None, None, t.value, **t.params)
mejor = estudio.best_params
marcas_mejor = [alertas(X["temporal"], es_2023, s, **mejor)[0] for s in SEMILLAS]
marca_mejor = marcas_mejor[SEMILLAS.index(42)]
filas = []
for nombre, marcas, p in (("Versión base", MARCAS["temporal"], {**BASE, "max_samples": 256}),
                          ("Mejor ensayo de Optuna", marcas_mejor, {**BASE, **mejor})):
    marca = marcas[SEMILLAS.index(42)]
    fila = {"configuracion": nombre, **p}
    for a in PARTICIONES:
        f = vigencia == a
        fila[f"alertas_{a}"] = int(marca[f].sum())
        fila[f"jaccard_semillas_{a}"] = estabilidad(marcas, f)[0]
        fila[f"jaccard_vs_base_{a}"] = jaccard(marca[f], REF["temporal"][f])
    filas.append(fila)
comparacion_optuna = pd.DataFrame(filas)
registrar("Optuna", "temporal", "Mejor ensayo, evaluado también en 2025", "4 características",
          marca_mejor, REF["temporal"], estabilidad(marcas_mejor, np.ones(len(datos), bool))[0], **mejor)

# 5. Métricas por partición
filas = []
for a, conjunto in PARTICIONES.items():
    f = vigencia == a
    r, t = REF["retrospectivo"][f], REF["temporal"][f]
    er, et = estabilidad(MARCAS["retrospectivo"], f), estabilidad(MARCAS["temporal"], f)
    filas.append({
        "particion": conjunto, "vigencia": a, "contratos": int(f.sum()),
        "alertas_retrospectivo": int(r.sum()), "alertas_temporal": int(t.sum()),
        "alertas_temporal_pct": t.mean() * 100, "umbral_retrospectivo": UMB["retrospectivo"],
        "umbral_temporal": UMB["temporal"], "interseccion": int((r & t).sum()), "union": int((r | t).sum()),
        "jaccard_retrospectivo_temporal": jaccard(r, t), "acuerdo_pct": (r == t).mean() * 100,
        "jaccard_semillas_retrospectivo": er[0], "jaccard_semillas_temporal": et[0],
        "jaccard_semillas_temporal_min": et[1], "jaccard_semillas_temporal_max": et[2],
        "alertas_recurrencia": int(recurrencia[f].sum()),
        "alertas_union_190": int((r | recurrencia[f]).sum()),
        "jaccard_if_recurrencia": jaccard(r, recurrencia[f]),
    })
metricas = pd.DataFrame(filas)

# 6. Carga de revisión de las 190 alertas. Las horas por unidad son supuestos, no mediciones.
PARES = 45
solo_if = int((alerta_base & ~recurrencia).sum())
unidades = solo_if + PARES        # cada par de recurrencia se revisa como un solo caso
carga = pd.DataFrame([{
    "horas_por_caso_supuestas": h, "contratos_solo_if": solo_if, "pares_recurrencia": PARES,
    "casos": unidades, "horas_totales": unidades * h, "dias_una_persona_8h": unidades * h / 8,
    "dias_dos_personas_8h": unidades * h / 16} for h in (1, 2, 4)])

TABLAS.mkdir(parents=True, exist_ok=True)
pd.DataFrame(registro).to_csv(RESULTADOS / "experiments.csv", index=False, encoding="utf-8-sig")
for nombre, tabla in {"metricas_por_particion": metricas, "ablacion": ablacion, "pca_componentes": tabla_pca,
                      "pca_isolation_forest": pca_if, "correlacion_spearman_2023": correlacion,
                      "optuna_comparacion": comparacion_optuna, "carga_revision": carga}.items():
    tabla.to_csv(TABLAS / f"{nombre}.csv", index=False, encoding="utf-8-sig")
print(f"Configuraciones distintas evaluadas en Optuna: {len(ya_evaluados)}")
print(f"{len(registro)} experimentos registrados. Mejor ensayo de Optuna: {mejor}")
