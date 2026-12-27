# Alertas sobre patrones contractuales atípicos, Distrito de Medellín, 2023-2025

Código, datos y resultados del proyecto de grado *Herramienta analítica para la generación de alertas sobre patrones contractuales atípicos en la administración central del Distrito de Medellín, 2023-2025*. Especialización en Analítica de Datos, Corporación Unificada Nacional de Educación Superior (CUN).

Autores: Juan Camilo Ríos Bermúdez, Nubia Margoth Guadir Cumbalaza y Yurley Yecenia Núñez Vergel. Director: Andrés Felipe Solís Pino. Versión: v0.5.

> **Cómo leer las alertas.** Una alerta es una señal estadística que pide revisar el contexto de un contrato. No prueba corrupción, direccionamiento ni incumplimiento, y no señala como responsable a ningún contratista.

## Contenido

| Carpeta | Contenido |
| --- | --- |
| `notebooks/` | Cuaderno de Python con los bloques 0 a 7: extracción, ETL, caracterización, detección, evaluación y datos para Power BI |
| `src/experimentos.py` | Ablación, búsqueda con Optuna, PCA, métricas por partición y carga de revisión |
| `src/evaluacion_aca3.py` | SHAP global y local, pruebas de hipótesis, intervalos de confianza y ablación completa (capítulo 9) |
| `data/caracteristicas_isolation_forest.csv` | Características de los 2.528 contratos de contratación directa |
| `data/bases/` | Base integrada de 2.837 contratos y detalle de los 103 registros excluidos del análisis monetario |
| `data/respaldos/` | Respaldos que necesita el cuaderno |
| `data/insumos_historicos/` | Alertas y detalles de concentración y recurrencia recuperados del desarrollo inicial |
| `models/` | Modelos entrenados y sus parámetros |
| `results/experiments.csv` | Registro de 80 experimentos |
| `results/tables/` | `metricas_por_particion.csv` y las demás tablas de comparación |
| `results/tables_aca3/`, `figures/aca3/` | Tablas y figuras del capítulo 9 |
| `results/tables_aca2/`, `figures/`, `evidence/` | Tablas, figuras y controles citados en el documento |
| `powerbi/` | Proyecto del tablero (`.pbip`), exportación en PDF, guía de uso, registro de las 26 pruebas funcionales, bases, relaciones y diccionario de datos |
| `docs/bitacora_decisiones.md` | Decisiones metodológicas y su efecto |

## Reproducir los experimentos

Con Python 3.13:

```
pip install -r requirements.txt
python src/experimentos.py
python src/evaluacion_aca3.py
```

El primero tarda unos dos minutos y el segundo, unos cuatro. Cada script comprueba primero que la versión base sea idéntica a la del documento (127 alertas del modelo retrospectivo, 56, 46 y 65 del temporal, y 190 en la unión con recurrencia) y se detiene si no lo es. `evaluacion_aca3.py` usa también `results/tables/ablacion.csv`, que genera el primero.

## Ejecutar el cuaderno

El cuaderno está hecho para Google Colab y lee los archivos desde Google Drive. Cree la carpeta `Mi unidad/Proyecto_Grado_SECOP_II_Medellin` y copie en ella:

| Origen en el repositorio | Destino en esa carpeta |
| --- | --- |
| los dos `.pkl` de `data/respaldos/` | carpeta principal |
| `data/insumos_historicos/` | `Version_Final/01_Datos_Originales/` |
| `powerbi/01_Bases_de_datos/`, `powerbi/02_Modelo_relacional/` y `powerbi/03_Diccionario_de_datos/` | `Entrega_Power_BI/` |

La ejecución completa del 23 de diciembre de 2026 (53 celdas, sin errores, con las versiones de `requirements.txt`) se hizo fuera de Colab, con la conexión a Drive reemplazada por una carpeta local. De los 251 archivos CSV que generó, 246 coincidieron con los de la investigación. Los otros cinco son inventarios de archivos y el registro del respaldo final, que cambian en cada ejecución.

El 26 de diciembre se repitió desde un clon nuevo de la v0.2, en otro equipo: 228 archivos fueron idénticos, 16 tuvieron diferencias de redondeo (menores que 10⁻¹³ en términos relativos o absolutos) y siete son inventarios con rutas, fechas o tamaños. Con los datos de la v0.4, que ya no incluyen las columnas retiradas, el resultado fue el mismo.

## Abrir el tablero

Abra `powerbi/Tablero_Alertas_SECOP_Medellin.pbip` en Power BI Desktop, cambie el parámetro `RutaDatos` por la ubicación de `powerbi/01_Bases_de_datos/` (con la barra final) y actualice los datos.

Guarde el repositorio en una ruta corta, por ejemplo `C:\secop\`. Los archivos del tablero tienen nombres largos y Power BI Desktop puede no abrirlos si la ruta completa supera 260 caracteres.

## Datos y límites

Los datos provienen de SECOP II - Procesos de Contratación y SECOP II - Contratos Electrónicos, publicados por Colombia Compra Eficiente en [datos.gov.co](https://www.datos.gov.co), consultados el 9 de noviembre de 2026. Una consulta nueva puede traer diferencias.

- No se conservaron los archivos brutos de esa extracción. El punto de partida es la base integrada de 2.837 contratos.
- El cuaderno parte de `data/respaldos/base_proyecto.pkl` y no repite la consulta a SECOP II. Los experimentos no lo necesitan.
- Las bases y los respaldos incluyen la identificación de los proveedores tal como aparece en la fuente. Se dejaron por fuera de la base, y vacías en los respaldos, 18 columnas que el análisis no usa: banco, tipo y número de cuenta, y los datos de representantes legales, supervisores, ordenadores del gasto y ordenadores de pago. Por eso `base_general.csv` tiene 111 columnas y no las 129 de la base original.
- La huella SHA-256 de `evidence/00_04_configuracion_proyecto.json` es la del respaldo original, anterior a ese cambio, y no coincide con la del archivo publicado.
- Los archivos de `evidence/` conservan el estado del 12 de diciembre de 2026, cuando se cerró el desarrollo en Python. `06_05_pendientes_documentales.csv`, `07_03_evidencias_pendientes.csv` y `07_04_metadatos_proyecto.json` registran el tablero como pendiente porque se implementó después. Su estado actual está en `powerbi/Registro_pruebas_aceptacion_Power_BI.xlsx`.
- En el diagrama de Venn (numeral 4.9 del cuaderno) se corrigió la ruta de guardado de la figura.
