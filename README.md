# Sistema Experto de IA Simbólica para Búsqueda y Optimización

Aplicación gráfica interactiva desarrollada en **Python + Streamlit** que implementa un sistema experto determinista basado en reglas `IF–THEN` (100 % offline, sin llamadas a APIs externas de IA) para analizar problemas en formato JSON, diseñar experimentos justificados, ejecutar algoritmos con trazabilidad paso a paso y generar comparaciones y conclusiones automáticas basadas en evidencias.

---

## 1. Arquitectura de los 6 módulos

```text
Proyecto_Sistema_Experto_IA/
├── app.py                        # Interfaz gráfica obligatoria en Streamlit
├── requirements.txt              # Dependencias exactas del proyecto
├── README.md                     # Instrucciones de instalación, uso y pruebas
├── src/
│   ├── __init__.py
│   ├── mod1_2_validador.py       # Módulos 1 y 2: Carga JSON, identificación, reciprocidad, ciclos, árboles y validación
│   ├── mod3_preguntas.py         # Módulo 3: Preguntas contextuales dinámicas y progresivas
│   ├── mod4_motor_experto.py     # Módulo 4: Base de conocimiento y motor de inferencia IF–THEN
│   ├── mod5_algoritmos.py        # Módulo 5: BFS, DFS, UCS, Greedy, A*, Hill Climbing y Algoritmo Genético
│   ├── mod5_visualizador.py      # Módulo 5: Gráficas individuales (NetworkX / Matplotlib)
│   └── mod6_comparador.py        # Módulo 6: Verificación de coherencia, métricas, gráficas y conclusión automática
└── ejemplos_json/                # Casos de prueba obligatorios (Sección 10) + optimización evolutiva
```

---

## 2. Requisitos

- Python 3.9 o superior.
- Dependencias de `requirements.txt`.

## 3. Instalación y ejecución (VS Code, Windows PowerShell)

```powershell
git clone https://github.com/woood3d/Sistema-experto-IA-simbolica.git
cd Sistema-experto-IA-simbolica
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

En Linux o macOS sustituya `.venv\Scripts\python.exe` por `.venv/bin/python`.
La aplicación se abre en <http://localhost:8501>.

## 4. Uso

1. Suba un archivo `.json` (por ejemplo, de `ejemplos_json/`).
2. Revise el análisis y la validación.
3. Elija el objetivo y responda las preguntas.
4. Pulse **Validar parámetros e inferir experimento** y revise las reglas activadas.
5. Pulse **Ejecutar experimento y generar trazas**.
6. Consulte la comparación y descargue las trazas (CSV) o el reporte (Markdown).

Al cambiar de archivo o de respuestas se descartan los resultados anteriores.

## 5. Casos de prueba

| Archivo | Propósito | Qué probar |
|---|---|---|
| `01_grafo_sin_costos_no_dirigido.json` | Grafo sin costos, no dirigido | BFS/DFS y UCS con costo unitario declarado |
| `02_arbol_sin_costos.json` | Árbol sin costos | Detección de árbol y orden de exploración |
| `03_grafo_ponderado.json` | Grafo ponderado | Menos pasos frente a menor costo |
| `04_grafo_dirigido_con_ciclo.json` | Grafo dirigido con ciclo | Respeto de direcciones sin ciclos infinitos |
| `05_laberinto_con_salida.json` | Laberinto con salida | Inicio (0,0), objetivo (5,5) |
| `06_laberinto_sin_salida.json` | Laberinto sin salida | Inicio (0,0), objetivo (4,4): «Sin camino» |
| `07_grafo_con_heuristica.json` | Heurística hacia G | A*, UCS y Greedy |
| `08_grafo_hill_climbing.json` | Evaluaciones locales f(u,v) | Laterales, reinicios y detención |
| `09_optimizacion_genetico.json` | Paisaje discreto | Algoritmo Genético frente a Hill Climbing |
| `10_error_sintaxis_invalido.json` | JSON mal formado | Rechazo en el Módulo 1 |
| `11_error_referencia_y_pesos.json` | Referencia inexistente (y otros defectos) | Rechazo en el Módulo 2 |
