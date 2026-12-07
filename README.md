# Regresión de precios de vehículos Fasecolda

Regresión con red neuronal sobre la guía colombiana **Fasecolda**. Dadas las
características técnicas de un vehículo y el **año-modelo** a valorar, el modelo
estima su precio comercial de referencia en **pesos colombianos (COP)**.

El repositorio contiene el pipeline completo: inspección de datos,
preprocesamiento, splits agrupados, un MLP residual con embeddings entrenado
desde cero en PyTorch (6 capas ocultas de 512), dos modelos LightGBM (target
`log1p` y pérdida L1), un ensamble de los tres, evaluación en test, gráficas, reportes, CLI de
predicción, interfaz web local y notebook ejecutable.

El target del MLP y de LightGBM es `log1p(precio_millones)`: la pérdida
penaliza el error relativo, lo que alinea el entrenamiento con el MAPE. Las
métricas se retransforman a COP con `expm1`. El mejor resultado en test es el
ensamble de tres modelos: **MAE 4.870.608 COP** y **15,99% de MAPE**.

---

## Resultados principales

Conjunto de test: **7.984 filas / 1.825 vehículos** (nunca usado para ajuste).

| Modelo | MAE (COP) | RMSE (COP) | MAPE | R² |
|---|---:|---:|---:|---:|
| **Ensamble MLP + LightGBM log1p + LightGBM L1** (0,25 / 0,55 / 0,20) | **4.870.608** | 10.830.673 | **15,99%** | 0,9565 |
| Ensamble MLP + LightGBM log1p (anterior, 0,40 / 0,60) | 5.031.461 | **10.689.343** | 16,14% | **0,9576** |
| LightGBM, target `log1p` | 5.063.697 | 11.276.962 | 17,14% | 0,9529 |
| LightGBM, pérdida L1 sobre precio | 5.379.728 | 13.774.361 | 19,54% | 0,9297 |
| MLP residual 6×512, target `log1p` (`res_6x512`) | 5.660.230 | 11.723.697 | 17,24% | 0,9490 |
| MLP 256-128-64, target `log1p` (`mse_bs64`, anterior) | 5.848.503 | 12.844.928 | 17,56% | 0,9388 |
| MLP baseline, target lineal | 5.482.511 | 11.130.896 | 24,66% | 0,9541 |

*Las predicciones se recortan a un piso de 30.000 COP como red de seguridad.
MLP `res_6x512`: 17 predicciones recortadas (15 negativas), MAPE crudo 17,87%.
LightGBM log1p: 0 recortadas.*

- El ensamble actual es una suma ponderada de tres modelos: MLP (0,25),
  LightGBM sobre `log1p` (0,55) y LightGBM con pérdida L1 sobre el precio
  (0,20). Los pesos se eligieron por **MAE de validación** (4,55M) con una
  grilla de 0,05; test se evaluó una sola vez.
- Frente al ensamble anterior de dos modelos, baja el MAE **−3,2%**
  (5,03M → 4,87M) y el MAPE 0,15 pp, a cambio de RMSE **+1,3%** y R² −0,001:
  protege un poco menos contra los errores grandes de autos caros. En
  validación la mejora de MAE es menor (−0,9%), así que el −3,2% es optimista.
- LightGBM L1 solo es el peor modelo (19,54% de MAPE), pero sus errores
  difieren de los otros dos y por eso aporta al ensamble.
- Calibrar el ensamble con un factor multiplicativo no ayudó: el factor
  óptimo en validación fue 1,0.
- La red más profunda (6 capas residuales de 512) baja el MAPE del MLP de
  17,56% a 17,24% y el del ensamble de dos modelos de 16,44% a 16,14%. La mejora individual
  (0,3 pp) está en el orden del ruido entre epochs; la ganancia más clara es
  en RMSE de ese ensamble (11,05M → 10,69M).
- Con el mismo target `log1p`, LightGBM pasa de 25,52% a **17,14%** de MAPE y
  supera al MLP en las cuatro métricas.
- El cambio a `log1p` bajó el MAPE del MLP **7,09 pp** (24,66% → 17,56%), con
  un costo de MAE **+6,7%**, RMSE **+15,4%** y R² **−0,0152**.
- RMSE sigue siendo ≈ **2,1×** el MAE: unos pocos vehículos caros/raros dominan
  los errores grandes. Todos los modelos subestiman el extremo alto (bias medio
  del ensamble −1,34M COP).
- El MAPE de test queda 2-3 pp por encima del de validación en todos los
  modelos (varianza del split agrupado); 15,99% es una estimación, no un piso.
- La CLI, la web y la API predicen con el ensamble de tres modelos.
  `src/evaluate.py` guarda los pesos en `models/ensemble_config.json`.

---

## La columna 2018: hallazgo clave

La fase 1 mostró que la columna `2018` **no es un año-modelo normal**:

- está poblada en **las 12.433 filas**, incluidos vehículos de los años 1970 y
  1980;
- `Bcpp` es aproximadamente **1,25 × 2018** (correlación 0,9988) y está
  documentado como el *precio comercial base*;
- para un Toyota Corolla 1987-1991 o un Ford Mustang 1979-1981, el valor de
  2018 es un **valor comercial actual**, no el precio de un modelo 2018.

Por eso, `2018` se **excluyó del melt** y el target es el panel de precios por
año-modelo 1970-2017. `Bcpp` también se excluye de las variables por la misma
razón (fuga de información).

Los valores almacenados están en **miles de COP**; el pipeline los multiplica
por 1.000. El target es `precio` (COP), mientras que el entrenamiento usa
`precio_millones` (millones de COP) por estabilidad numérica. Todas las
métricas reportadas se convierten de vuelta a COP.

---

## Estructura del proyecto

```text
Proyect/
├── data/
│   ├── raw/
│   │   └── Guia_CSV_251_2.csv          # extraído de archive.zip
│   ├── examples/
│   │   ├── example_input.csv           # 5 vehículos con precio de referencia
│   │   └── minimal_input.csv           # columnas mínimas requeridas
│   └── processed/
│       ├── train.parquet
│       ├── val.parquet
│       ├── test.parquet
│       └── preprocessing_metadata.json # mappings, scaler, variables, split
├── src/
│   ├── data.py                         # carga, melt, variables, split, guardado
│   ├── model.py                        # MLP con embeddings
│   ├── train.py                        # experimentos, early stopping, checkpoint
│   ├── evaluate.py                     # test, LightGBM, ensamble, gráficas
│   └── predict.py                      # CLI de inferencia (ensamble): CSV -> COP
├── webapp/
│   ├── app.py                          # rutas FastAPI + render de la UI
│   ├── schemas.py                      # esquemas Pydantic de la API JSON
│   ├── templates/index.html            # formulario y tarjeta de resultado
│   └── static/styles.css               # estilos responsive
├── scripts/
│   ├── 01_data_report.py               # reporte de inspección (fase 1)
│   └── 02_preprocess.py                # reporte de preprocesamiento (fase 2)
├── notebooks/
│   └── 01_exploration.ipynb            # EDA ejecutable
├── outputs/
│   ├── 01_data_report.txt
│   ├── 02_preprocessing_report.txt
│   ├── 03_training_report.txt
│   ├── 03_training_log.txt
│   ├── 04_evaluation_report.txt
│   ├── metrics.json
│   ├── top10_errors.csv
│   └── figures/
│       ├── loss_curve.png
│       ├── val_rmse_all.png
│       ├── pred_vs_actual.png
│       └── residuals.png
├── models/
│   ├── best_model.pt
│   ├── best_model_config.json
│   ├── best_model_linear.pt            # baseline con target lineal
│   ├── best_model_linear_config.json
│   ├── training_history.json
│   ├── lightgbm_model.txt              # LightGBM sobre log1p
│   ├── lightgbm_l1_model.txt           # LightGBM con pérdida L1
│   └── ensemble_config.json            # pesos del ensamble (lo usan CLI y web)
├── requirements.txt
├── run_pipeline.sh
└── README.md
```

`archive.zip` (la descarga original) permanece en la raíz del proyecto.

---

## Instalación

Se recomienda Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

O con `uv`:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

`requirements.txt` fija una versión **CPU-only de PyTorch** mediante
`--extra-index-url https://download.pytorch.org/whl/cpu`. El dataset y el MLP
son pequeños; no se requiere GPU.

---

## Ejecución

### Comando único (entrenamiento)

```bash
python src/train.py
```

Si `data/processed/` no existe, `src/train.py` ejecuta automáticamente el
preprocesamiento de la fase 2 y luego entrena las seis arquitecturas de la
grilla (`EXPERIMENTS` en `src/train.py`). Guarda la de menor MAPE de
validación en `models/best_model.pt`. En CPU tarda unos 20 minutos.

### Evaluación y benchmark LightGBM

```bash
python src/evaluate.py
```

### Predicción por CLI

```bash
python src/predict.py --input data/examples/example_input.csv \
    --output outputs/predictions.csv
```

- Por defecto predice con el **ensamble** (MLP + LightGBM log1p + LightGBM L1).
  Con `--model nn` usa solo el MLP. Si faltan `models/ensemble_config.json`,
  `models/lightgbm_model.txt` o `models/lightgbm_l1_model.txt`, avisa y usa el
  MLP; se generan con
  `python src/evaluate.py`.
- El CSV de entrada necesita al menos `Marca`, `Referencia1` y `año_modelo`.
- Las demás columnas son opcionales y reciben valores por defecto; para
  predicciones útiles conviene pasar la especificación completa (ver
  `data/examples/example_input.csv`).
- Si incluyes una columna `precio` (en COP), se usa solo para reportar el error;
  la salida agrega `error_cop` y `ape_pct`.
- La salida agrega `prediccion_cop`, `prediccion_millones` y
  `prediccion_raw_cop` (antes del piso).
- El modelo aplica `expm1` al output `log1p` antes de convertir a COP.
- Las predicciones se recortan al mínimo observado (30.000 COP) como red de
  seguridad.
- El modelo predice un **precio por año-modelo (1970-2017)**, no el valor
  comercial actual de 2018; los años fuera de ese rango se marcan como
  extrapolación.
- `data/examples/minimal_input.csv` muestra las columnas mínimas.

### Interfaz web local

```bash
python webapp/app.py
```

Abre **http://127.0.0.1:8000**. La página permite ingresar las características
del vehículo y muestra:

- el valor estimado en COP, calculado con el ensamble de tres modelos;
- un rango orientativo (± MAE del test del ensamble);
- avisos por categorías no vistas o años fuera de rango;
- las métricas de test del ensamble: MAE, MAPE y R²;
- en el pie, la descripción de los modelos en uso y sus pesos.

Si los archivos del ensamble no existen, la web usa el MLP solo y muestra sus
métricas. `/health` informa qué modelo está activo (`"model": "ensemble"` o
`"nn"`), y la respuesta de `/api/predict` incluye el campo `model`.

**Marca** y **Línea** son desplegables con las categorías conocidas por el
modelo (150 marcas y 495 líneas con representación suficiente en
entrenamiento). **Versión** sigue siendo una sugerencia de búsqueda. Las
categorías raras o no vistas se mapean a `OTROS` y la interfaz lo advierte.

También puedes levantarla con Uvicorn:

```bash
uvicorn webapp.app:app --host 127.0.0.1 --port 8000 --reload
```

Si el puerto 8000 está ocupado, usa otro puerto:

```bash
uvicorn webapp.app:app --host 127.0.0.1 --port 8001
```

API JSON (mismo modelo y preprocesamiento):

```bash
curl -s http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Marca":"CHEVROLET","Referencia1":"SPARK [2]","año_modelo":2008,"Cilindraje":995,"Potencia":62,"Peso":855,"Combustible":"GSL","Transmision":"4X2","TipoCaja":"MT","Nacionalidad":"COL","CapacidadPasajeros":5,"Servicio":"Particular","Novedad":"N","PesoCategoria":1}'
```

Health check:

```bash
curl -s http://127.0.0.1:8000/health
```

Documentación interactiva: **http://127.0.0.1:8000/docs**.

> Esta interfaz **no** implementa la API de OpenAI/LLM. Rutas como
> `/v1/models` o `/v1/chat/completions` no existen; un cliente de modelos que
> apunte aquí recibirá `404`. Para el estimador usa `/`, `/api/predict`,
> `/health` y `/docs`.

### Pipeline completo

```bash
bash run_pipeline.sh
```

Ejecuta el reporte de la fase 1, el preprocesamiento, el entrenamiento y la
evaluación. Asume que el CSV crudo ya está en
`data/raw/Guia_CSV_251_2.csv`.

### Reportes de fase

```bash
python scripts/01_data_report.py
python scripts/02_preprocess.py
```

### Notebook

```bash
pip install jupyterlab   # opcional; ver requirements.txt
jupyter lab notebooks/01_exploration.ipynb
```

---

## Pipeline de datos

1. **Inspección cruda** (`scripts/01_data_report.py`): forma, tipos, nulos,
   cardinalidades, distribución de precios y grupos duplicados.
2. **Melt** (`src/data.py`): las 48 columnas de año-modelo 1970-2017 se
   convierten en filas `(vehículo, año_modelo, precio)`. Se eliminan precios
   nulos, cero o negativos.
3. **Ingeniería de variables**: edad, novedad ordinal, bandera 4×4, A/C,
   importado, indicadores de cero y columnas categóricas para embeddings.
4. **Split agrupado**: 70/15/15 por `Marca + Referencia1 + Referencia2`, para
   que la misma línea/versión no cruce entre splits.
5. **Preprocesamiento ajustado**: mappings de categorías y `StandardScaler` se
   ajustan **solo con train**; los valores faltantes usan `UNKNOWN` y las
   categorías raras/no vistas usan `OTROS`.
6. **Persistencia**: `train/val/test.parquet` y
   `preprocessing_metadata.json` (mappings, scaler, cardinalidades, listas de
   variables y conteos del split).

### Tamaños del dataset

| Etapa | Filas | Vehículos |
|---|---:|---:|
| Crudo | 12.433 | 12.433 |
| Panel largo 1970-2017 | 51.043 | 12.328 |
| Train | 35.052 | 8.634 |
| Validación | 8.007 | 1.869 |
| Test | 7.984 | 1.825 |

- 105 vehículos solo tenían un valor 2018 y se descartaron del panel largo.
- Se descartaron 545.741 celdas en cero de 1970-2017.
- El split usa 7.995 grupos de línea/versión: 5.596 train / 1.199 validación /
  1.200 test.

---

## Variables

### Embeddings categóricos (10)

| Variable | Origen | Cardinalidad en train (después de `<5 → OTROS`) | Dimensión embedding |
|---|---|---:|---:|
| `marca` | Marca | 152 | 16 |
| `linea` | Referencia1 | 497 | 16 |
| `version` | Referencia2 | 319 | 16 |
| `clase` | Clase | 18 | 8 |
| `combustible` | Combustible | 7 | 4 |
| `tipo_caja` | TipoCaja | 5 | 4 |
| `nacionalidad` | Nacionalidad | 28 | 8 |
| `servicio` | Servicio | 4 | 2 |
| `traccion` | Transmision | 10 | 4 |
| `novedad` | Novedad | 5 | 4 |

Total de embeddings: **82 dimensiones**. La entrada del MLP es **101**
variables (82 embeddings + 19 numéricas/ordinales/binarias/cero).

### Variables numéricas estandarizadas (9)

`cilindraje`, `potencia`, `peso`, `edad`, `año_modelo`,
`capacidad_pasajeros`, `capacidad_carga`, `ejes`, `puertas`.

Se eligió `StandardScaler` sobre `MinMaxScaler`: centra y escala las variables
para el entrenamiento por gradiente y es menos sensible a los valores extremos
de la cola pesada.

### Ordinales, binarias e indicadores de cero

- Ordinales: `novedad_ord` (N=2, M=1, A=0), `peso_categoria`.
- Binarias: `es_4x4`, `aire_acondicionado_bin`, `importado_bin`.
- Indicadores de cero: `peso_is_zero`, `potencia_is_zero`,
  `cilindraje_is_zero`, `ejes_is_zero`, `puertas_is_zero`.

Los ceros en esas cinco especificaciones se conservan y se marcan.
`CapacidadCarga` y `CapacidadPasajeros` en cero son valores válidos y se
conservan tal cual.

### Columnas excluidas y por qué

| Columna | Razón |
|---|---|
| `Codigo` | Identificador único del vehículo; solo se usa para el split agrupado. |
| `Bcpp` | Precio comercial base actual (≈1,25 × 2018); fuga de información. |
| `2018` | Valor comercial actual, no un año-modelo; excluido del melt. |
| Columnas originales de años | Son el panel del target; usarlas como entrada filtraría el precio. |
| `precio_miles` | Duplicado del target (solo se conserva durante el preprocesamiento). |
| `HomologoCodigo` | 100% nula. |
| `Estado` | Constante (`Activo`). |
| `IdServicio` | Duplicado de `Servicio`. |
| `Um` | Casi constante. |
| `Referencia3` | Descripción de texto libre, alta cardinalidad, redundante con las especificaciones. |

El modelo usa el escalar `año_modelo` (el año que se predice) y `edad`, nunca
las columnas originales de años.

---

## Modelo

### MLP con embeddings

```text
códigos categóricos ──► tablas de embedding ─┐
                                             ├──► 512 ──► [bloque residual 512] ×5 ──► 1
numéricas escaladas / binarias / ceros ──────┘    ReLU    x + Dropout(ReLU(Linear(LayerNorm(x))))
                                                  dropout 0,2 en cada capa oculta
```

- 10 tablas de embedding (82 variables) + 19 variables numéricas.
- 6 capas ocultas de 512 (`res_6x512`): la primera es una capa plana; las 5
  siguientes son bloques residuales pre-norm. La conexión `x + f(x)` deja
  pasar el gradiente y mantiene entrenable una pila profunda.
- Salida: 1 neurona lineal entrenada sobre `log1p(precio_millones)`.
- Parámetros entrenables: **1.387.109** (el modelo anterior 256-128-64 tenía
  83.301).
- `FasecoldaMLP(residual=False)` reproduce la arquitectura plana; los
  checkpoints sin la clave `residual` cargan como planos.

### Entrenamiento

- Target: `log1p(precio_millones)`; las métricas se retransforman a COP con
  `expm1`.
- Pérdidas probadas: **MSE** y **Huber** (`delta=0.5` en espacio log1p, ≈65% de
  error relativo antes de la región lineal).
- Optimizador: **Adam**, lr `1e-3`, weight decay `1e-5`.
- Scheduler: **ReduceLROnPlateau** (factor 0,5, paciencia 5, lr mínimo `1e-5`).
- Early stopping: **MAPE de validación**, paciencia 15, máximo 200 epochs.
- Selección del mejor experimento: **MAPE de validación**.
- Batch sizes probados: **64** y **128** (búsqueda anterior). La grilla actual
  fija MSE + batch 64 y varía profundidad, ancho y conexiones residuales.
- Semilla: `42` en todo el pipeline.

Grilla de arquitecturas (MSE, batch 64, target `log1p`; métricas de
validación retransformadas a COP):

| Run | Capas ocultas | Residual | Parámetros | Mejor epoch | RMSE val | MAE val | MAPE val | Tiempo |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **res_6x512** | 6 × 512 | sí | 1.387.109 | 25 | 11,30 M COP | 5,27 M COP | **15,07%** | 413 s |
| plain_4x512 | 4 × 512 | no | 856.677 | 26 | 11,79 M COP | **5,25 M COP** | 15,29% | 309 s |
| mse_bs64 | 256-128-64 | no | 83.301 | 53 | 11,72 M COP | 5,29 M COP | 15,63% | 128 s |
| res_6x256 | 6 × 256 | sí | 373.861 | 14 | 12,09 M COP | 5,51 M COP | 16,11% | 122 s |
| res_8x256 | 8 × 256 | sí | 506.469 | 14 | 11,72 M COP | 5,54 M COP | 16,11% | 153 s |
| plain_5x256 | 5 × 256 | no | 305.509 | 25 | **11,21 M COP** | 5,31 M COP | 16,20% | 206 s |

Lectura: lo que ayudó fue el **ancho** (512), no la profundidad por sí sola.
Con 256 neuronas, apilar 5-8 capas empeoró el MAPE frente a 256-128-64. Las
diferencias menores a ~0,3 pp están dentro del ruido entre epochs (una sola
semilla).

Búsqueda anterior de pérdida y batch (arquitectura 256-128-64):

| Run | Pérdida | Batch | Mejor epoch | Epochs ejecutados | RMSE val | MAE val | MAPE val |
|---|---|---:|---:|---:|---:|---:|---:|
| **mse_bs64** | MSE | 64 | 53 | 68 | 11,72 M COP | 5,29 M COP | **15,63%** |
| mse_bs128 | MSE | 128 | 81 | 96 | **11,16 M COP** | **5,11 M COP** | 15,64% |
| huber_bs128 | Huber | 128 | 53 | 68 | 11,18 M COP | 5,15 M COP | 15,76% |
| huber_bs64 | Huber | 64 | 16 | 31 | 11,70 M COP | 5,56 M COP | 16,49% |

En esa búsqueda `mse_bs64` se seleccionó por **MAPE de validación**. `mse_bs128` tiene el menor
RMSE/MAE (11,16M / 5,11M) pero su MAPE es 0,01 pp mayor; se priorizó el objetivo
de MAPE. La pérdida se calcula en espacio `log1p`; las métricas de validación
retransforman con `expm1` y no aplican el piso de inferencia.

Tiempo de entrenamiento del mejor run actual (`res_6x512`): **413 s** en CPU. El conjunto de test no
se tocó durante el entrenamiento ni la selección del modelo.

### Post-procesamiento de inferencia

La capa de salida es lineal, pero el modelo predice en espacio `log1p`: la
inferencia aplica `expm1` y obtiene precios en millones de COP. Una
extrapolación extrema todavía podría producir un valor muy bajo o negativo; por
eso se mantiene un piso de **30.000 COP** como red de seguridad. La predicción
antes del piso se conserva en `prediccion_raw_cop`; la evaluación reporta
métricas crudas y con piso.

---

## Evaluación en test

### Métricas

| Métrica | MLP `res_6x512` | LightGBM log1p | LightGBM L1 | Ensamble (3) | Ganador |
|---|---:|---:|---:|---:|---|
| MAE | 5.660.230 COP | 5.063.697 COP | 5.379.728 COP | **4.870.608 COP** | Ensamble |
| RMSE | 11.723.697 COP | 11.276.962 COP | 13.774.361 COP | **10.830.673 COP** | Ensamble |
| MAPE | 17,24% | 17,14% | 19,54% | **15,99%** | Ensamble |
| R² | 0,9490 | 0,9529 | 0,9297 | **0,9565** | Ensamble |

*Piso de 30.000 COP: NN 17 predicciones recortadas (15 negativas), MAPE crudo
17,87%; LightGBM 0 recortadas.*

- Sesgo medio: MLP **−2.220.823 COP**, LightGBM log1p **−1.136.880 COP**,
  ensamble **−1.338.350 COP** (todos subestiman los vehículos caros).
- LightGBM usa las mismas variables (numéricas sin escalar en lugar de
  escaladas), 10 categóricas nativas y el target `log1p(precio_millones)`. Una
  grilla de 3 configuraciones con early stopping por RMSE en escala log; la
  configuración se elige por MAPE de validación, igual que el MLP. Mejor:
  `num_leaves=63`, `learning_rate=0.05`, `min_child_samples=20`, 2.776 árboles,
  MAPE de validación 14,08%.
- LightGBM L1: misma grilla de 3 configuraciones, pérdida L1 sobre
  `precio_millones` sin transformar, hasta 20.000 árboles con early stopping;
  la configuración se elige por MAE de validación. Mejor: `num_leaves=127`,
  `learning_rate=0.03`, 6.971 árboles, MAE de validación 5,02M COP.
- Ensamble: `w₁·MLP + w₂·LightGBM_log1p + w₃·LightGBM_L1` (en millones de COP,
  pesos que suman 1), buscados en pasos de 0,05 por MAE de validación.
  Resultado: `(0,25, 0,55, 0,20)`.
- Con target crudo, LightGBM daba 25,52% de MAPE (MAE 5.715.076, RMSE
  12.428.765, R² 0,9427).

### Mayores errores

Los 10 errores más grandes son vehículos caros o raros; el MLP suele subestimar
el extremo alto. Ejemplos:

| Vehículo | Año-modelo | Real (COP) | Predicho (COP) | Error absoluto (COP) | APE |
|---|---:|---:|---:|---:|---:|
| Porsche 911 [991] GT3 RS | 2016 | 915.000.000 | 754.852.132 | 160.147.868 | 17,5% |
| Scania K250 IB (chasis) | 2016 | 320.200.000 | 163.355.177 | 156.844.823 | 49,0% |
| Mercedes Benz S 400 [W222] | 2016 | 349.900.000 | 210.194.676 | 139.705.324 | 39,9% |
| Audi R8 4.2 FSI Quattro | 2009 | 256.000.000 | 129.942.743 | 126.057.257 | 49,2% |
| BMW 640i F06 Gran Coupé | 2015 | 283.100.000 | 162.963.634 | 120.136.366 | 42,4% |

Con la red `res_6x512` el peor error (Porsche 911 GT3 RS) bajó de 253M a
160M COP, pero el patrón se mantiene: subestima los vehículos caros o raros.

La tabla completa está en `outputs/top10_errors.csv` y
`outputs/04_evaluation_report.txt`.

### Importancia de variables en LightGBM (top 10, ganancia)

`edad`, `potencia`, `marca_code`, `combustible_code`, `clase_code`,
`linea_code`, `cilindraje`, `tipo_caja_code`, `peso`, `año_modelo`.

---

## Limitaciones

1. **Alcance del target**: el modelo predice **precios por año-modelo
   1970-2017**, no el valor comercial actual de 2018. Para estimar el valor
   actual se requiere otro target/modelo.
2. **Solapamiento de línea**: el split agrupado evita la fuga exacta de
   `Codigo` y de línea/versión, pero la misma `Marca + Referencia1` puede
   aparecer en distintos splits con versiones diferentes (591 train/val, 556
   train/test, 270 val/test de claves de línea compartidas). Por lo tanto, las
   métricas miden generalización a **nuevas versiones de líneas conocidas**, no
   a líneas completamente nuevas.
3. **Extrapolación extrema**: aunque el target `log1p` garantiza precios
   positivos en el rango observado, una salida muy negativa del MLP produciría
   un `expm1` negativo. La inferencia aplica un piso de 30.000 COP como red de
   seguridad (17 predicciones de test recortadas, 15 negativas).
4. **Cola pesada**: el MLP subestima los vehículos más caros; el RMSE está
   dominado por esos casos. El MAE resume mejor el error típico.
5. **MAPE** es sensible a vehículos baratos y no es la métrica absoluta
   principal.
6. **Categorías raras**: la regla `<5` colapsa el 38% de las líneas y el 56% de
   las versiones en `OTROS`, perdiendo resolución de identidad.
7. **Una sola foto**: los datos son una única edición de la guía Fasecolda; no
   se hizo validación temporal ni externa.
8. **Baseline LightGBM**: está ajustado de forma ligera; una búsqueda más
   grande podría cambiar la comparación.
9. **Una sola semilla**: la grilla de arquitecturas se corrió con semilla 42.
   La ventaja de `res_6x512` sobre 256-128-64 (0,56 pp en validación, 0,32 pp
   en test) está cerca del ruido entre epochs; falta confirmarla con varias
   semillas.
10. **Tamaño del modelo**: `res_6x512` tiene 1,39M de parámetros (16× el modelo
    anterior) y produce más predicciones bajo el piso (17 contra 4).

---

## Próximos pasos

- **Split estricto por línea** (`Marca + Referencia1`) para medir
  generalización a líneas no vistas.
- **Repetir la grilla de arquitecturas con 3+ semillas** y comparar la media y
  la dispersión del MAPE de validación.
- **Reducir el colapso a `OTROS`**: bajar el corte de frecuencia de 5 a 2 o usar
  vocabulario completo con encoding de frecuencia.
- **Pérdidas alternativas**: pérdida quantile o un modelo de dos etapas para
  afinar la cola alta.
- **Baselines más fuertes**: CatBoost/XGBoost, ajuste con Optuna, explicaciones
  SHAP.
- **Modelo separado para el valor actual** de la columna 2018 (el valor que
  publica la guía).
- **Validación temporal** con ediciones históricas de la guía.
- **Ingeniería**: suite de pytest, CI y empaquetado con Docker.

---

## Reportes y artefactos

| Artefacto | Ruta |
|---|---|
| Reporte de datos (fase 1) | `outputs/01_data_report.txt` |
| Reporte de preprocesamiento (fase 2) | `outputs/02_preprocessing_report.txt` |
| Reporte de entrenamiento (fase 3) | `outputs/03_training_report.txt` |
| Log de entrenamiento (fase 3) | `outputs/03_training_log.txt` |
| Reporte de evaluación (fase 4) | `outputs/04_evaluation_report.txt` |
| Métricas legibles por máquina | `outputs/metrics.json` |
| Errores top-10 | `outputs/top10_errors.csv` |
| CLI de predicción | `src/predict.py` |
| Interfaz web local | `webapp/app.py` |
| API JSON | `POST /api/predict` |
| Entradas de ejemplo | `data/examples/` |
| Predicciones de ejemplo (generadas) | `outputs/predictions.csv` |
| Mejor MLP | `models/best_model.pt` |
| Configuración del MLP | `models/best_model_config.json` |
| Baseline MLP (target lineal) | `models/best_model_linear.pt` |
| Configuración del baseline | `models/best_model_linear_config.json` |
| Métricas del baseline | `outputs/metrics_linear_baseline.json` |
| Historial de entrenamiento | `models/training_history.json` |
| LightGBM (target `log1p`) | `models/lightgbm_model.txt` |
| LightGBM (pérdida L1) | `models/lightgbm_l1_model.txt` |
| Configuración del ensamble | `models/ensemble_config.json` |
| Curva de pérdida | `outputs/figures/loss_curve.png` |
| Comparación de experimentos | `outputs/figures/val_rmse_all.png` |
| Predicho vs real | `outputs/figures/pred_vs_actual.png` |
| Residuos | `outputs/figures/residuals.png` |

---

## Notas de reproducibilidad

- `random_state=42` se usa en el split, el preprocesamiento, la inicialización
  del modelo y LightGBM.
- Los mappings de categorías y el scaler se ajustan solo con train y se
  serializan en `data/processed/preprocessing_metadata.json`.
- El CSV crudo es `data/raw/Guia_CSV_251_2.csv`; el `archive.zip` original se
  conserva en la raíz del proyecto.
- El target `precio` está en COP; `precio_millones` es la columna base y el
  MLP entrena sobre `log1p(precio_millones)`.
- La inferencia aplica `expm1` y recorta las predicciones a 30.000 COP como red
  de seguridad; las métricas crudas (sin piso) están en `outputs/metrics.json`.
- El baseline con target lineal quedó preservado en
  `models/best_model_linear.pt`, `models/best_model_linear_config.json` y
  `outputs/metrics_linear_baseline.json` para comparar.
- La columna 2018, `Bcpp`, `Codigo` y las columnas originales de años nunca son
  entradas del modelo.
