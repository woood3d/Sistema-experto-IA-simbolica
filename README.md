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