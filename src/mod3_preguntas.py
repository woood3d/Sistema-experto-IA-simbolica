"""
Módulo 3: Preguntas contextuales dinámicas y progresivas.
Responsabilidad:
- Distinguir entre hechos detectados, objetivo del usuario y parámetros faltantes.
- Generar únicamente preguntas pertinentes según el formato del JSON y el objetivo elegido
  (no pedir h(n) si no se evalúa búsqueda heurística, ni maximizar/minimizar en búsqueda
  estándar de rutas).
- Validar las respuestas del usuario (nodos existentes, coordenadas libres en laberinto,
  coherencia de h(n) manual respecto al nodo objetivo).
"""

from dataclasses import dataclass, field
import json
from typing import Any, Dict, List, Optional, Tuple

from src.mod1_2_validador import ProblemaValidado, _es_numero_valido


@dataclass
class ConfiguracionUsuario:
    """Estructura normalizada de respuestas del Módulo 3 para los Módulos 4 y 5."""

    valido: bool = False
    errores: List[str] = field(default_factory=list)
    advertencias: List[str] = field(default_factory=list)

    # Objetivo principal del usuario
    objetivo_usuario: str = ""
    criterio_comparacion: str = ""

    # Interpretación de dirección
    es_dirigido: bool = False

    # Parámetros de búsqueda en grafos / árboles
    nodo_inicio: Optional[str] = None
    nodo_objetivo: Optional[str] = None
    asumir_costo_unitario: bool = True

    # Heurística (archivo o cargada en Módulo 3)
    heuristica_disponible: bool = False
    heuristica: Dict[str, float] = field(default_factory=dict)
    fuente_heuristica: str = "ninguna"  # "json", "usuario", "manhattan", "euclidiana", "ninguna"

    # Parámetros de laberinto
    inicio_laberinto: Optional[Tuple[int, int]] = None
    objetivo_laberinto: Optional[Tuple[int, int]] = None
    movimientos_laberinto: str = "4_direcciones"  # "4_direcciones" | "8_direcciones"
    costo_movimiento_laberinto: float = 1.0

    # Parámetros de Hill Climbing
    sentido_optimizacion: str = "maximizar"  # "maximizar" | "minimizar"
    permitir_laterales: bool = True
    max_laterales: int = 3
    max_iteraciones_hc: int = 50
    num_reinicios_hc: int = 5
    semilla: int = 42

    # Parámetros de Algoritmo Genético
    tamano_poblacion: int = 20
    num_generaciones: int = 30
    prob_cruce: float = 0.8
    prob_mutacion: float = 0.15
    metodo_seleccion: str = "torneo"  # "torneo" | "ruleta"

    # Resumen estructurado de preguntas y respuestas
    preguntas_respuestas: List[Dict[str, str]] = field(default_factory=list)


OBJETIVOS_POR_FORMATO: Dict[str, List[Tuple[str, str]]] = {
    "grafo_simple": [
        ("pocos_pasos", "Camino con menor número de pasos / aristas (BFS vs DFS)"),
        ("costo_minimo", "Camino de menor costo asumiendo costo unitario = 1"),
        ("exploracion_comparada", "Comparar estrategias de exploración (orden y expansión)"),
        ("exploracion_heuristica", "Evaluar búsqueda guiada por una h(n) propia (Greedy / A*)"),
    ],
    "grafo_ponderado": [
        ("costo_minimo", "Camino de menor costo total (UCS / A* si hay heurística)"),
        ("pocos_pasos", "Camino con menor número de pasos (contraste con costo)"),
        ("exploracion_heuristica", "Evaluar búsqueda guiada por heurística h(n) (Greedy / A*)"),
        ("optimizacion_local", "Optimización de valor local sobre transiciones (Hill Climbing)"),
    ],
    "grafo_heuristico": [
        ("costo_minimo", "Camino de costo mínimo con heurística h(n) (A* vs UCS y Greedy)"),
        ("exploracion_heuristica", "Explorar primero nodos con menor estimación h(n) (Greedy vs A*)"),
        ("pocos_pasos", "Camino con menor número de pasos (BFS vs DFS)"),
        ("optimizacion_local", "Optimización de valor local sobre transiciones (Hill Climbing)"),
    ],
    "laberinto": [
        ("costo_minimo", "Ruta de costo mínimo en laberinto (A* / UCS con heurística)"),
        ("pocos_pasos", "Ruta de menor número de pasos (BFS vs DFS)"),
        ("exploracion_heuristica", "Explorar primero celdas con menor h(n) (Greedy vs A*)"),
        ("optimizacion_local", "Optimización local hacia la salida (Hill Climbing con Manhattan)"),
    ],
    "optimizacion": [
        ("optimizacion_evolutiva", "Optimización con población de soluciones (Algoritmo Genético)"),
        (
            "optimizacion_comparada",
            "Comparar Algoritmo Genético vs Hill Climbing sobre la misma función objetivo",
        ),
    ],
}


def obtener_opciones_objetivo(prob: ProblemaValidado) -> List[Tuple[str, str]]:
    """Devuelve únicamente los objetivos pertinentes al formato detectado."""
    if not prob.valido:
        return []
    return OBJETIVOS_POR_FORMATO.get(prob.tipo_formato, [])


def puede_cargar_heuristica(
    prob: ProblemaValidado,
    objetivo_usuario: str,
    nodo_objetivo: Optional[str] = None,
    destino_confirmado: bool = False,
) -> bool:
    """Indica si falta una h(n) válida para el destino y el usuario puede aportarla."""
    if prob.tipo_formato not in ("grafo_simple", "grafo_ponderado", "grafo_heuristico"):
        return False
    if objetivo_usuario not in ("exploracion_heuristica", "costo_minimo"):
        return False
    if not prob.tiene_heuristica or not prob.heuristica_no_negativa:
        return True
    if not prob.objetivo_heuristica:
        return not destino_confirmado
    return nodo_objetivo is not None and nodo_objetivo != prob.objetivo_heuristica


def obtener_preguntas_contextuales(
    prob: ProblemaValidado,
    objetivo_usuario: str,
    desea_cargar_heuristica: bool = False,
    nodo_objetivo: Optional[str] = None,
    destino_confirmado: bool = False,
) -> List[Dict[str, Any]]:
    """
    Construye de manera progresiva la lista exacta de preguntas que deben hacerse
    al usuario, omitiendo campos irrelevantes para el formato y objetivo elegidos.
    """
    if not prob.valido:
        return []

    preguntas: List[Dict[str, Any]] = []

    if prob.tipo_formato in ("grafo_simple", "grafo_ponderado", "grafo_heuristico"):
        if prob.dirigido_explicito is None:
            sugerencia = "no_dirigido" if prob.es_reciproco else "dirigido"
            preguntas.append(
                {
                    "id": "es_dirigido",
                    "etiqueta": "¿Cómo debe interpretarse la dirección de las aristas?",
                    "tipo": "select",
                    "opciones": (
                        ["No dirigido", "Dirigido"]
                        if prob.es_reciproco
                        else ["Dirigido", "No dirigido (solo si las aristas fueran recíprocas)"]
                    ),
                    "valor_sugerido": "No dirigido" if sugerencia == "no_dirigido" else "Dirigido",
                    "ayuda": (
                        "Todas las aristas son recíprocas."
                        if prob.es_reciproco
                        else "Se detectaron aristas sin retorno; se recomienda tratarlo como Dirigido."
                    ),
                }
            )

    if prob.tipo_formato == "laberinto":
        preguntas.extend(
            [
                {
                    "id": "inicio_laberinto",
                    "etiqueta": "Coordenada de inicio (fila, columna)",
                    "tipo": "coordenada",
                    "max_fila": prob.filas - 1,
                    "max_col": prob.columnas - 1,
                },
                {
                    "id": "objetivo_laberinto",
                    "etiqueta": "Coordenada objetivo (fila, columna)",
                    "tipo": "coordenada",
                    "max_fila": prob.filas - 1,
                    "max_col": prob.columnas - 1,
                },
                {
                    "id": "movimientos_laberinto",
                    "etiqueta": "Movimientos autorizados en el laberinto",
                    "tipo": "select",
                    "opciones": ["4_direcciones", "8_direcciones"],
                    "valor_sugerido": "4_direcciones",
                    "ayuda": "En 4 direcciones unitarias se habilita la heurística Manhattan admisible.",
                },
                {
                    "id": "costo_movimiento_laberinto",
                    "etiqueta": "Costo por movimiento",
                    "tipo": "float",
                    "min": 0.1,
                    "valor_sugerido": 1.0,
                },
            ]
        )

    elif prob.tipo_formato in ("grafo_simple", "grafo_ponderado", "grafo_heuristico"):
        preguntas.append(
            {
                "id": "nodo_inicio",
                "etiqueta": "Nodo inicial",
                "tipo": "select",
                "opciones": prob.nodos,
                "valor_sugerido": prob.raiz_dirigida or prob.nodos[0],
            }
        )

        if objetivo_usuario == "optimizacion_local":
            preguntas.append(
                {
                    "id": "nodo_objetivo",
                    "etiqueta": "Nodo objetivo de parada (opcional en Hill Climbing)",
                    "tipo": "select",
                    "opciones": ["(Ninguno - optimizar hasta óptimo local/límite)"] + prob.nodos,
                    "valor_sugerido": "(Ninguno - optimizar hasta óptimo local/límite)",
                }
            )
        else:
            objetivo_default = (
                prob.objetivo_heuristica
                if prob.objetivo_heuristica in prob.nodos
                else prob.nodos[-1]
            )
            preguntas.append(
                {
                    "id": "nodo_objetivo",
                    "etiqueta": "Nodo objetivo",
                    "tipo": "select",
                    "opciones": prob.nodos,
                    "valor_sugerido": objetivo_default,
                }
            )

        if (
            prob.tiene_heuristica
            and not prob.objetivo_heuristica
            and objetivo_usuario in ("exploracion_heuristica", "costo_minimo")
        ):
            preguntas.append(
                {
                    "id": "confirmar_heuristica_destino",
                    "etiqueta": "¿La h(n) del archivo está calculada respecto al nodo objetivo seleccionado?",
                    "tipo": "bool",
                    "valor_sugerido": False,
                    "ayuda": "El JSON no indica 'objetivo_heuristica'. Sin confirmación no se usan Greedy ni A*.",
                }
            )

        if (not prob.tiene_costos_explicitos) and objetivo_usuario == "costo_minimo":
            preguntas.append(
                {
                    "id": "asumir_costo_unitario",
                    "etiqueta": "El grafo no tiene costos explícitos. ¿Asumir costo unitario = 1 para UCS?",
                    "tipo": "bool",
                    "valor_sugerido": True,
                }
            )

        if puede_cargar_heuristica(prob, objetivo_usuario, nodo_objetivo, destino_confirmado):
            preguntas.append(
                {
                    "id": "desea_cargar_heuristica",
                    "etiqueta": "¿Dispones de valores heurísticos h(n) respecto al destino y deseas ingresarlos?",
                    "tipo": "bool",
                    "valor_sugerido": False,
                    "ayuda": "Si no dispones de h(n), el sistema descartará Greedy/A* y usará técnicas no informadas.",
                }
            )
            if desea_cargar_heuristica:
                preguntas.append(
                    {
                        "id": "heuristica_manual_json",
                        "etiqueta": "Ingresa h(n) en formato JSON para cada nodo (ej. {\"A\": 3, \"B\": 0})",
                        "tipo": "json_heuristica",
                    }
                )

    if objetivo_usuario in ("optimizacion_local", "optimizacion_comparada"):
        preguntas.extend(
            [
                {
                    "id": "sentido_optimizacion",
                    "etiqueta": "Criterio de optimización para evaluaciones locales",
                    "tipo": "select",
                    "opciones": ["maximizar", "minimizar"],
                    "valor_sugerido": "minimizar" if prob.tipo_formato == "laberinto" else "maximizar",
                    "ayuda": (
                        "En laberinto se evalúa la distancia al objetivo: minimizar acerca, maximizar aleja."
                        if prob.tipo_formato == "laberinto"
                        else None
                    ),
                },
                {
                    "id": "permitir_laterales",
                    "etiqueta": "¿Permitir movimientos laterales (mesetas)?",
                    "tipo": "bool",
                    "valor_sugerido": True,
                },
                {
                    "id": "max_laterales",
                    "etiqueta": "Máximo de movimientos laterales consecutivos",
                    "tipo": "int",
                    "min": 1,
                    "valor_sugerido": 3,
                },
                {
                    "id": "max_iteraciones_hc",
                    "etiqueta": "Límite máximo de iteraciones por ejecución",
                    "tipo": "int",
                    "min": 1,
                    "valor_sugerido": 50,
                },
                {
                    "id": "num_reinicios_hc",
                    "etiqueta": "Número de reinicios aleatorios (0 = sin reinicios)",
                    "tipo": "int",
                    "min": 0,
                    "valor_sugerido": 5,
                },
                {
                    "id": "semilla",
                    "etiqueta": "Semilla aleatoria (reproducibilidad)",
                    "tipo": "int",
                    "min": 0,
                    "valor_sugerido": 42,
                },
            ]
        )

    if prob.tipo_formato == "optimizacion" and objetivo_usuario in (
        "optimizacion_evolutiva",
        "optimizacion_comparada",
    ):
        if objetivo_usuario == "optimizacion_evolutiva":
            preguntas.extend(
                [
                    {
                        "id": "sentido_optimizacion",
                        "etiqueta": "Criterio de optimización (fitness)",
                        "tipo": "select",
                        "opciones": ["maximizar", "minimizar"],
                        "valor_sugerido": "maximizar",
                    },
                    {
                        "id": "semilla",
                        "etiqueta": "Semilla aleatoria (reproducibilidad)",
                        "tipo": "int",
                        "min": 0,
                        "valor_sugerido": 42,
                    },
                ]
            )
        preguntas.extend(
            [
                {
                    "id": "tamano_poblacion",
                    "etiqueta": "Tamaño de la población",
                    "tipo": "int",
                    "min": 4,
                    "valor_sugerido": 20,
                },
                {
                    "id": "num_generaciones",
                    "etiqueta": "Número máximo de generaciones",
                    "tipo": "int",
                    "min": 1,
                    "valor_sugerido": 30,
                },
                {
                    "id": "prob_cruce",
                    "etiqueta": "Probabilidad de cruce",
                    "tipo": "float",
                    "min": 0.0,
                    "max": 1.0,
                    "valor_sugerido": 0.8,
                },
                {
                    "id": "prob_mutacion",
                    "etiqueta": "Probabilidad de mutación",
                    "tipo": "float",
                    "min": 0.0,
                    "max": 1.0,
                    "valor_sugerido": 0.15,
                },
                {
                    "id": "metodo_seleccion",
                    "etiqueta": "Método de selección",
                    "tipo": "select",
                    "opciones": ["torneo", "ruleta"],
                    "valor_sugerido": "torneo",
                },
            ]
        )

    return preguntas


def construir_y_validar_configuracion(
    prob: ProblemaValidado,
    respuestas: Dict[str, Any],
) -> ConfiguracionUsuario:
    """
    Valida todas las respuestas recopiladas en el Módulo 3 y genera el objeto
    ConfiguracionUsuario listo para el motor simbólico (Módulo 4).
    """
    cfg = ConfiguracionUsuario()
    if not prob.valido:
        cfg.errores.append("No puede configurarse un problema con errores de validación.")
        return cfg

    objetivo_usuario = respuestas.get("objetivo_usuario", "")
    opciones_validas = [cod for cod, _ in obtener_opciones_objetivo(prob)]
    if objetivo_usuario not in opciones_validas:
        cfg.errores.append(
            f"Objetivo '{objetivo_usuario}' no válido para el formato '{prob.tipo_formato}'."
        )
        return cfg

    cfg.objetivo_usuario = objetivo_usuario
    mapa_criterio = {
        "pocos_pasos": "Distancia mínima (menor número de pasos/aristas)",
        "costo_minimo": "Costo total mínimo del camino",
        "exploracion_heuristica": "Eficiencia de exploración guiada por h(n) y calidad de ruta",
        "exploracion_comparada": "Orden de exploración y nodos expandidos",
        "optimizacion_local": "Mejor valor de evaluación local f(u, v) alcanzado",
        "optimizacion_evolutiva": "Mejor fitness global alcanzado y convergencia",
        "optimizacion_comparada": "Mejor valor objetivo y eficiencia en evaluaciones",
    }
    cfg.criterio_comparacion = mapa_criterio.get(objetivo_usuario, objetivo_usuario)
    cfg.preguntas_respuestas.append(
        {"Pregunta": "Objetivo principal del experimento", "Respuesta": cfg.criterio_comparacion}
    )

    if prob.tipo_formato == "laberinto":
        cfg.es_dirigido = False
        inicio = respuestas.get("inicio_laberinto")
        objetivo = respuestas.get("objetivo_laberinto")

        for etiqueta, coord in [("inicio", inicio), ("objetivo", objetivo)]:
            if (
                not isinstance(coord, (tuple, list))
                or len(coord) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in coord)
            ):
                cfg.errores.append(f"La coordenada de {etiqueta} debe ser una pareja entera (fila, columna).")
            else:
                r, c = coord
                if not (0 <= r < prob.filas and 0 <= c < prob.columnas):
                    cfg.errores.append(
                        f"La coordenada de {etiqueta} ({r}, {c}) está fuera del laberinto "
                        f"({prob.filas}x{prob.columnas})."
                    )
                elif prob.matriz is not None and prob.matriz[r][c] == 1:
                    cfg.errores.append(
                        f"La coordenada de {etiqueta} ({r}, {c}) cae sobre una pared (valor 1). "
                        "Debe seleccionar una celda libre (0)."
                    )

        if not cfg.errores:
            cfg.inicio_laberinto = (int(inicio[0]), int(inicio[1]))
            cfg.objetivo_laberinto = (int(objetivo[0]), int(objetivo[1]))
            if cfg.inicio_laberinto == cfg.objetivo_laberinto:
                cfg.advertencias.append("El inicio y el objetivo coinciden; el camino trivial tiene 0 pasos.")

        movs = respuestas.get("movimientos_laberinto", "4_direcciones")
        if movs not in ("4_direcciones", "8_direcciones"):
            cfg.errores.append("Movimientos autorizados inválidos; use '4_direcciones' u '8_direcciones'.")
        cfg.movimientos_laberinto = movs

        costo_mov = respuestas.get("costo_movimiento_laberinto", 1.0)
        if not _es_numero_valido(costo_mov) or float(costo_mov) <= 0:
            cfg.errores.append("El costo por movimiento en el laberinto debe ser mayor que 0.")
        else:
            cfg.costo_movimiento_laberinto = float(costo_mov)

        if movs == "4_direcciones":
            cfg.heuristica_disponible = True
            cfg.fuente_heuristica = "manhattan"
        else:
            cfg.heuristica_disponible = True
            cfg.fuente_heuristica = "euclidiana"
            cfg.advertencias.append(
                "En movimientos de 8 direcciones la distancia Manhattan sobreestima movimientos diagonales "
                "y deja de ser admisible; se utilizará distancia Euclidiana."
            )

        cfg.preguntas_respuestas.extend(
            [
                {"Pregunta": "Inicio en laberinto", "Respuesta": str(cfg.inicio_laberinto)},
                {"Pregunta": "Objetivo en laberinto", "Respuesta": str(cfg.objetivo_laberinto)},
                {"Pregunta": "Movimientos autorizados", "Respuesta": cfg.movimientos_laberinto},
                {"Pregunta": "Costo por movimiento", "Respuesta": str(cfg.costo_movimiento_laberinto)},
            ]
        )

    elif prob.tipo_formato in ("grafo_simple", "grafo_ponderado", "grafo_heuristico"):
        if prob.dirigido_explicito is not None:
            cfg.es_dirigido = prob.dirigido_explicito
        else:
            dir_resp = respuestas.get("es_dirigido", "Dirigido" if not prob.es_reciproco else "No dirigido")
            quiero_no_dirigido = str(dir_resp).lower().startswith("no")
            if quiero_no_dirigido and not prob.es_reciproco:
                cfg.errores.append(
                    "No puede interpretarse como 'No dirigido' porque existen aristas sin reciprocidad "
                    f"(p. ej. {prob.aristas_no_reciprocas[:3]})."
                )
            cfg.es_dirigido = not quiero_no_dirigido

        cfg.preguntas_respuestas.append(
            {
                "Pregunta": "Interpretación de dirección",
                "Respuesta": "Dirigido" if cfg.es_dirigido else "No dirigido",
            }
        )

        inicio = respuestas.get("nodo_inicio")
        if inicio not in prob.nodos:
            cfg.errores.append(f"El nodo inicial '{inicio}' no existe en el grafo.")
        else:
            cfg.nodo_inicio = inicio
            cfg.preguntas_respuestas.append({"Pregunta": "Nodo inicial", "Respuesta": str(inicio)})

        objetivo = respuestas.get("nodo_objetivo")
        if objetivo_usuario == "optimizacion_local" and (
            objetivo is None or str(objetivo).startswith("(Ninguno")
        ):
            cfg.nodo_objetivo = None
            cfg.preguntas_respuestas.append({"Pregunta": "Nodo objetivo", "Respuesta": "Ninguno (óptimo local)"})
        elif objetivo not in prob.nodos:
            cfg.errores.append(f"El nodo objetivo '{objetivo}' no existe en el grafo.")
        else:
            cfg.nodo_objetivo = objetivo
            cfg.preguntas_respuestas.append({"Pregunta": "Nodo objetivo", "Respuesta": str(objetivo)})

        cfg.asumir_costo_unitario = bool(respuestas.get("asumir_costo_unitario", True))
        if not prob.tiene_costos_explicitos and objetivo_usuario == "costo_minimo":
            cfg.preguntas_respuestas.append(
                {
                    "Pregunta": "Asumir costo unitario = 1 en UCS",
                    "Respuesta": "Sí" if cfg.asumir_costo_unitario else "No",
                }
            )

        if respuestas.get("desea_cargar_heuristica", False):
            raw_h = respuestas.get("heuristica_manual_json", "")
            try:
                h_dict = json.loads(raw_h) if isinstance(raw_h, str) else raw_h
                if not isinstance(h_dict, dict):
                    raise ValueError("La heurística debe ser un objeto JSON {nodo: h}.")
                faltantes = [n for n in prob.nodos if n not in h_dict]
                if faltantes:
                    cfg.errores.append(f"Faltan valores h(n) para los nodos: {faltantes}.")
                else:
                    h_limpia: Dict[str, float] = {}
                    for k, v in h_dict.items():
                        if k not in prob.nodos:
                            cfg.errores.append(f"La heurística ingresada incluye el nodo inexistente '{k}'.")
                        elif not _es_numero_valido(v) or float(v) < 0:
                            cfg.errores.append(f"Valor heurístico inválido para '{k}': {v!r} (debe ser >= 0).")
                        else:
                            h_limpia[k] = float(v)
                    if not cfg.errores:
                        if cfg.nodo_objetivo and h_limpia.get(cfg.nodo_objetivo, 0.0) != 0.0:
                            cfg.advertencias.append(
                                f"h({cfg.nodo_objetivo}) debería ser 0 en el nodo objetivo."
                            )
                        cfg.heuristica_disponible = True
                        cfg.heuristica = h_limpia
                        cfg.fuente_heuristica = "usuario"
            except Exception as exc:
                cfg.errores.append(f"No se pudo interpretar la heurística ingresada: {exc}")
        elif prob.tiene_heuristica:
            sin_destino = not prob.objetivo_heuristica
            if not prob.heuristica_no_negativa:
                cfg.advertencias.append(
                    "La heurística del JSON tiene valores negativos: se deshabilitan Greedy y A*."
                )
            elif sin_destino and not respuestas.get("confirmar_heuristica_destino", False):
                cfg.advertencias.append(
                    "No se confirmó que la h(n) del JSON corresponda al objetivo elegido: no se utilizará."
                )
            elif cfg.nodo_objetivo and prob.objetivo_heuristica and cfg.nodo_objetivo != prob.objetivo_heuristica:
                cfg.advertencias.append(
                    f"La heurística del JSON fue definida para '{prob.objetivo_heuristica}', "
                    f"pero el objetivo seleccionado es '{cfg.nodo_objetivo}'. "
                    "Se deshabilita el uso automático de esa h(n) para evitar estimaciones inválidas."
                )
                cfg.heuristica_disponible = False
                cfg.fuente_heuristica = "ninguna"
            else:
                cfg.heuristica_disponible = True
                cfg.heuristica = dict(prob.heuristica)
                cfg.fuente_heuristica = "json"

    if objetivo_usuario in ("optimizacion_local", "optimizacion_evolutiva", "optimizacion_comparada"):
        sentido = respuestas.get("sentido_optimizacion", "maximizar")
        if sentido not in ("maximizar", "minimizar"):
            cfg.errores.append("El sentido de optimización debe ser 'maximizar' o 'minimizar'.")
        cfg.sentido_optimizacion = sentido
        cfg.semilla = int(respuestas.get("semilla", 42))
        cfg.preguntas_respuestas.append({"Pregunta": "Sentido de optimización", "Respuesta": sentido})
        cfg.preguntas_respuestas.append({"Pregunta": "Semilla aleatoria", "Respuesta": str(cfg.semilla)})

    if objetivo_usuario in ("optimizacion_local", "optimizacion_comparada"):
        cfg.permitir_laterales = bool(respuestas.get("permitir_laterales", True))
        cfg.max_laterales = max(0, int(respuestas.get("max_laterales", 3)))
        cfg.max_iteraciones_hc = max(1, int(respuestas.get("max_iteraciones_hc", 50)))
        cfg.num_reinicios_hc = max(0, int(respuestas.get("num_reinicios_hc", 5)))
        cfg.preguntas_respuestas.extend(
            [
                {
                    "Pregunta": "Permitir movimientos laterales (HC)",
                    "Respuesta": f"Sí (máx {cfg.max_laterales})" if cfg.permitir_laterales else "No",
                },
                {"Pregunta": "Máximo de iteraciones (HC)", "Respuesta": str(cfg.max_iteraciones_hc)},
                {"Pregunta": "Reinicios aleatorios (HC)", "Respuesta": str(cfg.num_reinicios_hc)},
            ]
        )

    if objetivo_usuario in ("optimizacion_evolutiva", "optimizacion_comparada"):
        cfg.tamano_poblacion = max(4, int(respuestas.get("tamano_poblacion", 20)))
        cfg.num_generaciones = max(1, int(respuestas.get("num_generaciones", 30)))
        cfg.prob_cruce = float(respuestas.get("prob_cruce", 0.8))
        cfg.prob_mutacion = float(respuestas.get("prob_mutacion", 0.15))
        cfg.metodo_seleccion = str(respuestas.get("metodo_seleccion", "torneo"))
        if not (0.0 <= cfg.prob_cruce <= 1.0 and 0.0 <= cfg.prob_mutacion <= 1.0):
            cfg.errores.append("Las probabilidades de cruce y mutación deben estar en [0, 1].")
        cfg.preguntas_respuestas.extend(
            [
                {"Pregunta": "Tamaño de población (AG)", "Respuesta": str(cfg.tamano_poblacion)},
                {"Pregunta": "Generaciones (AG)", "Respuesta": str(cfg.num_generaciones)},
                {
                    "Pregunta": "Cruce / Mutación (AG)",
                    "Respuesta": f"{cfg.prob_cruce} / {cfg.prob_mutacion}",
                },
                {"Pregunta": "Método de selección (AG)", "Respuesta": cfg.metodo_seleccion},
            ]
        )

    cfg.valido = len(cfg.errores) == 0
    return cfg
