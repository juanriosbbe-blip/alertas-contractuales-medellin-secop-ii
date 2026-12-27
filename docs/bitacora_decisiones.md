# Bitácora de decisiones

Las fechas anteriores al 22 de diciembre corresponden a la evidencia donde quedó registrada cada decisión.

| Fecha | Decisión | Razón | Efecto | Evidencia |
| --- | --- | --- | --- | --- |
| 2026-11-09 | Extraer Procesos y Contratos de SECOP II por la API de Socrata, con código de entidad 700221021 y tres modalidades | Delimitar la administración central y las vigencias 2023-2025 | 4.458 registros de procesos y 2.837 contratos | `evidence/01_02_configuracion_consulta.json` |
| 2026-12-08 | Sacar del análisis monetario 103 contratos con valor cero, nominal, didáctico o pendiente de revisión | No aportan un valor comparable | 2.734 contratos aptos; se excluyen $141 | `evidence/02_06_resumen_exclusiones.csv` |
| 2026-12-12 | Aplicar Isolation Forest solo en contratación directa | Tiene 2.528 contratos; las otras dos modalidades suman 206 | Las alertas individuales se limitan a esa modalidad | `results/tables_aca2/04_06_resumen_modelos.csv` |
| 2026-12-12 | Usar 200 árboles, contaminación de 5 % y semilla 42 | Criterio operativo; no hay etiquetas para optimizar precisión | 127 alertas | `results/tables_aca2/04_06_parametros_if.csv` |
| 2026-12-12 | Crear un modelo temporal con frecuencia acumulada, ajustado con 2023 | La frecuencia anual usa contratos posteriores a la fecha evaluada en 834 casos | 56, 46 y 65 alertas en 2023, 2024 y 2025 | `results/tables_aca2/04_07_resultados_temporales_finales.csv` |
| 2026-12-12 | Fijar la recurrencia en 30 días y similitud de 0,80, con procesos y referencias distintos | Reducir pares que son versiones de un mismo contrato | 45 pares y 90 contratos | `results/tables_aca2/04_08_resumen_recurrencia.csv` |
| 2026-12-23 | Mantener las 190 alertas como versión base y presentar lo nuevo como comparación | Sin etiquetas, los experimentos solo miden estabilidad | Tablas, tablero y conclusiones conservan sus cifras | `results/tables/ablacion.csv` |
| 2026-12-23 | Hacer la ablación en los dos modelos | La frecuencia acumulada solo existe en el temporal; las 190 alertas salen del retrospectivo | Sin frecuencia, el retrospectivo conserva 66 de 127 alertas y el temporal 132 de 167 | `results/tables/ablacion.csv` |
| 2026-12-23 | Usar PCA como diagnóstico y no usar Boruta | Boruta necesita una variable objetivo y aquí no hay etiquetas | Tres componentes explican 90,84 %; se conservan las cuatro variables | `results/tables/pca_componentes.csv` |
| 2026-12-23 | Optimizar con Optuna el Jaccard entre cinco semillas en 2024, sin consultar 2025 | Es la única validación posible sin etiquetas | El Jaccard sube de 0,8863 a 0,9370 en 2024 y de 0,9130 a 0,9254 en 2025; no se cambian los parámetros | `results/tables/optuna_comparacion.csv` |
| 2026-12-23 | Publicar el repositorio con la identificación de los proveedores | Los datos ya son públicos en SECOP II y los docentes deben poder revisarlos | El tablero sigue usando identificadores seudonimizados; se omiten datos bancarios y domicilios | `README.md` |
| 2026-12-26 | Explicar las alertas con SHAP y elegir los casos con una regla fija | Mostrar de qué depende cada alerta sin escoger casos a mano | La frecuencia es el mayor aporte en 81 de 127 alertas | `results/tables_aca3/shap_global.csv` |
| 2026-12-26 | Medir la estabilidad con cien semillas y remuestrear semillas y proveedores | Los pares de semillas y los contratos de un proveedor no son independientes | Jaccard de 0,8277 en el retrospectivo y 0,8808 en el temporal | `results/tables_aca3/estabilidad_ic.csv` |
| 2026-12-26 | Comparar la ablación completa con el cambio que produce la semilla | Un Jaccard menor que 1 también aparece al cambiar solo la semilla | Se conservan las cuatro variables y las 190 alertas | `results/tables_aca3/ablacion_completa.csv` |
| 2026-12-26 | Corregir el aviso de alcance del tablero | Decía que la recurrencia se aplicó solo a contratación directa; se buscó en las tres modalidades | Cambia el texto de la página de resumen, no las cifras | `powerbi/Tablero_Alertas_SECOP_Medellin.pdf` |
| 2026-12-26 | Retirar de la base y los respaldos publicados los datos de representantes legales, supervisores y ordenadores | El análisis no los usa | Se vacían 14 columnas más; las alertas y los resultados no cambian | `README.md` |
