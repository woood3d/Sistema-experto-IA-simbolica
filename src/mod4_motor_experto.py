"""
Módulo 4: Sistema experto simbólico y diseño de experimentos.
Responsabilidad:
- Motor de inferencia determinista basado en reglas IF-THEN explícitas (100% offline,
  sin llamadas a APIs externas ni modelos de lenguaje).
- Diferenciar compatibilidad técnica, pertinencia de la recomendación y utilidad
  contrastiva de cada algoritmo elegido.
- Producir un plan experimental completo con: pregunta experimental, hipótesis
  comprobable previa a la ejecución, algoritmos recomendados/alternativos,
  métricas comunes, reglas activadas con su justificación, condiciones de optimalidad
  y técnicas descartadas.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List

from src.mod1_2_validador import ProblemaValidado
from src.mod3_preguntas import ConfiguracionUsuario


@dataclass
class ReglaActivada:
    """Representa una regla IF-THEN disparada por el motor de inferencia."""

    id_regla: str
    condicion_if: str
    accion_then: str
    justificacion: str


@dataclass
class PlanExperimental:
    """Salida estructurada del Módulo 4 para ejecución (Módulo 5) y comparación (Módulo 6)."""

    ejecutable: bool
    grupo_evaluacion: str  # "busqueda_caminos" | "optimizacion"
    nombre_experimento: str
    pregunta_experimental: str
    hipotesis: str
    algoritmos_recomendados: List[str] = field(default_factory=list)
    algoritmos_alternativos: List[str] = field(default_factory=list)
    algoritmos_compatibles: List[str] = field(default_factory=list)
    criterio_principal: str = ""
    metricas_comunes: List[str] = field(default_factory=list)
    condiciones_comunes: List[str] = field(default_factory=list)
    condiciones_optimalidad: str = ""
    reglas_activadas: List[ReglaActivada] = field(default_factory=list)
    tecnicas_descartadas: Dict[str, str] = field(default_factory=dict)
    advertencias_experimento: List[str] = field(default_factory=list)


def _compatibles_efectivos(
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
) -> Dict[str, Dict[str, Any]]:
    """
    Combina la compatibilidad base del Módulo 2 con los parámetros dinámicos
    confirmados en el Módulo 3 (por ejemplo, heurística cargada manualmente
    o negativa a asumir costo unitario en UCS).
    """
    comp = {k: dict(v) for k, v in prob.compatibilidad_tecnicas.items()}

    if prob.tipo_formato in ("grafo_simple", "grafo_ponderado", "grafo_heuristico"):
        if cfg.heuristica_disponible:
            comp["Greedy Best-First Search"] = {
                "compatible": True,
                "motivo": f"Heurística h(n) válida disponible (fuente: {cfg.fuente_heuristica}).",
            }
            sin_costo = not prob.tiene_costos_explicitos and not cfg.asumir_costo_unitario
            if sin_costo:
                comp["A*"] = {"compatible": False, "motivo": "A* necesita costos y se rechazó el costo unitario."}
            elif prob.costos_no_negativos:
                comp["A*"] = {
                    "compatible": True,
                    "motivo": (
                        f"Costos no negativos y heurística h(n) válida (fuente: {cfg.fuente_heuristica})."
                    ),
                }
        else:
            razon = (
                "Deshabilitado: no hay heurística h(n) válida para el objetivo seleccionado "
                f"('{cfg.nodo_objetivo}'). En grafos generales no se inventan heurísticas."
            )
            comp["Greedy Best-First Search"] = {"compatible": False, "motivo": razon}
            comp["A*"] = {"compatible": False, "motivo": razon}

        if (not prob.tiene_costos_explicitos) and (not cfg.asumir_costo_unitario):
            comp["UCS"] = {
                "compatible": False,
                "motivo": "El usuario decidió no asumir costo unitario = 1 sobre el grafo sin pesos.",
            }

    return comp


def ejecutar_motor_inferencia(
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
) -> PlanExperimental:
    """
    Motor de inferencia simbólico determinista (encadenamiento hacia adelante sobre
    hechos del Módulo 2 + objetivo/parámetros del Módulo 3).
    """
    if not prob.valido or not cfg.valido:
        return PlanExperimental(
            ejecutable=False,
            grupo_evaluacion="busqueda_caminos",
            nombre_experimento="Experimento inválido",
            pregunta_experimental="No aplica por errores de entrada.",
            hipotesis="No formulable hasta corregir los errores de validación.",
            tecnicas_descartadas={"Todas": "Existen errores de validación o configuración."},
        )

    comp = _compatibles_efectivos(prob, cfg)
    compatibles_lista = [alg for alg, info in comp.items() if info.get("compatible", False)]

    hechos_motor = {
        "tipo_formato": prob.tipo_formato,
        "estructura": prob.estructura,
        "objetivo": cfg.objetivo_usuario,
        "es_dirigido": cfg.es_dirigido,
        "tiene_costos_explicitos": prob.tiene_costos_explicitos,
        "pesos_no_negativos": prob.costos_no_negativos,
        "heuristica_usable": cfg.heuristica_disponible,
        "asumir_costo_unitario": cfg.asumir_costo_unitario,
        "movimientos_laberinto": cfg.movimientos_laberinto,
        "costo_movimiento_laberinto": cfg.costo_movimiento_laberinto,
    }

    reglas: List[ReglaActivada] = []
    descartadas: Dict[str, str] = {
        alg: info["motivo"]
        for alg, info in comp.items()
        if not info.get("compatible", False)
    }
    advertencias: List[str] = list(cfg.advertencias)

    # ------------------------------------------------------------------
    # REGLA BASE DE DIRECCIÓN Y TOPOLOGÍA (Contexto estructural)
    # ------------------------------------------------------------------
    if prob.tipo_formato in ("grafo_simple", "grafo_ponderado", "grafo_heuristico"):
        reglas.append(
            ReglaActivada(
                id_regla="R0_TOPOLOGIA",
                condicion_if=(
                    f"estructura == '{prob.estructura}' Y es_dirigido == {cfg.es_dirigido} "
                    f"Y ciclos == {prob.tiene_ciclos_dirigido if cfg.es_dirigido else prob.tiene_ciclos_no_dirigido}"
                ),
                accion_then=(
                    "Activar control estricto de estados visitados/cerrados y respetar dirección de aristas."
                ),
                justificacion=(
                    "Evita ciclos infinitos en grafos cíclicos y preserva la asimetría en aristas dirigidas."
                ),
            )
        )

    # ------------------------------------------------------------------
    # REGLA R1: Mínimo número de aristas / pasos
    # ------------------------------------------------------------------
    if hechos_motor["objetivo"] == "pocos_pasos":
        reglas.append(
            ReglaActivada(
                id_regla="R1_MENOR_PASOS",
                condicion_if="objetivo == 'pocos_pasos' Y formato en {grafo, arbol, laberinto}",
                accion_then="Recomendar BFS; contrastar con DFS por orden de expansión y longitud de ruta.",
                justificacion=(
                    "BFS explora por niveles (frontera FIFO) garantizando la ruta con menor número de aristas; "
                    "DFS (frontera LIFO) permite observar cómo la exploración en profundidad puede hallar rutas "
                    "más largas o expandir distinta cantidad de nodos."
                ),
            )
        )
        recomendados = ["BFS", "DFS"]
        alternativos = ["UCS"] if "UCS" in compatibles_lista else []
        for alg in compatibles_lista:
            if alg not in recomendados:
                descartadas.setdefault(
                    alg,
                    "Descartado por pertinencia: el objetivo prioritario es minimizar pasos (aristas), "
                    "no costo ponderado ni optimización local.",
                )

        if prob.tiene_costos_explicitos:
            advertencias.append(
                "Nota experimental: el problema tiene pesos en las aristas, pero el objetivo elegido "
                "prioriza distancia mínima en pasos. Una ruta con menos aristas puede tener mayor costo total."
            )

        return PlanExperimental(
            ejecutable=True,
            grupo_evaluacion="busqueda_caminos",
            nombre_experimento="Exp. 1: Distancia mínima en pasos (BFS vs DFS)",
            pregunta_experimental=(
                "¿Qué diferencia existe en longitud de camino y nodos expandidos entre BFS (nivel a nivel) "
                "y DFS (profundidad) sobre la instancia actual?"
            ),
            hipotesis=(
                "BFS encontrará una ruta con longitud (número de aristas) menor o igual que DFS, "
                "mientras DFS podrá requerir menor frontera en memoria pero no garantiza ruta mínima en pasos."
            ),
            algoritmos_recomendados=recomendados,
            algoritmos_alternativos=alternativos,
            algoritmos_compatibles=compatibles_lista,
            criterio_principal="Distancia mínima (longitud del camino en pasos/aristas)",
            metricas_comunes=[
                "Éxito de búsqueda",
                "Longitud del camino (pasos)",
                "Nodos expandidos",
                "Costo total del camino",
                "Tiempo de ejecución (ms)",
            ],
            condiciones_comunes=[
                f"Misma instancia ({prob.tipo_formato})",
                f"Dirección: {'Dirigido' if cfg.es_dirigido else 'No dirigido'}",
                f"Inicio: {cfg.inicio_laberinto or cfg.nodo_inicio}, Objetivo: {cfg.objetivo_laberinto or cfg.nodo_objetivo}",
            ],
            condiciones_optimalidad=(
                "BFS garantiza optimalidad en número de aristas cuando todas las transiciones tienen igual longitud unitaria. "
                "DFS no garantiza optimalidad ni en pasos ni en costo."
            ),
            reglas_activadas=reglas,
            tecnicas_descartadas=descartadas,
            advertencias_experimento=advertencias,
        )

    # ------------------------------------------------------------------
    # REGLA R2: Exploración comparada en grafos sin costos
    # ------------------------------------------------------------------
    if hechos_motor["objetivo"] == "exploracion_comparada":
        reglas.append(
            ReglaActivada(
                id_regla="R2_EXPLORACION_NO_INFORMADA",
                condicion_if="objetivo == 'exploracion_comparada' Y sin costos explícitos",
                accion_then="Recomendar BFS, DFS y UCS (con costo unitario = 1) para contrastar fronteras.",
                justificacion=(
                    "Permite contrastar directamente el comportamiento de cola FIFO (BFS), pila LIFO (DFS) "
                    "y cola de prioridad con costo unitario (UCS)."
                ),
            )
        )
        recomendados = [a for a in ["BFS", "DFS", "UCS"] if a in compatibles_lista]
        for alg in compatibles_lista:
            if alg not in recomendados:
                descartadas.setdefault(alg, "No pertinente para comparación de búsqueda no informada.")

        return PlanExperimental(
            ejecutable=True,
            grupo_evaluacion="busqueda_caminos",
            nombre_experimento="Exp. Comparación de estrategias de exploración no informada",
            pregunta_experimental=(
                "¿Cómo cambian el orden de expansión y la frontera al usar FIFO (BFS), LIFO (DFS) "
                "y prioridad unitaria (UCS)?"
            ),
            hipotesis=(
                "BFS y UCS con costo unitario = 1 producirán longitudes mínimas equivalentes, "
                "mientras DFS seguirá una rama profunda generando distinto orden de expansión."
            ),
            algoritmos_recomendados=recomendados,
            algoritmos_alternativos=[],
            algoritmos_compatibles=compatibles_lista,
            criterio_principal="Eficiencia de exploración (nodos expandidos y orden de búsqueda)",
            metricas_comunes=[
                "Éxito de búsqueda",
                "Nodos expandidos",
                "Longitud del camino",
                "Costo total (unitario=1)",
                "Tiempo de ejecución (ms)",
            ],
            condiciones_comunes=[
                f"Mismo grafo ({prob.estructura}), costo unitario = 1 declarado para UCS",
                f"Inicio: {cfg.nodo_inicio}, Objetivo: {cfg.nodo_objetivo}",
            ],
            condiciones_optimalidad=(
                "Con costos unitarios = 1, BFS y UCS son óptimos en longitud/costo; DFS solo garantiza completitud en grafos finitos con control de visitados."
            ),
            reglas_activadas=reglas,
            tecnicas_descartadas=descartadas,
            advertencias_experimento=advertencias,
        )

    # ------------------------------------------------------------------
    # REGLAS R3, R4, R5, R6: Objetivo = costo_minimo
    # ------------------------------------------------------------------
    if hechos_motor["objetivo"] == "costo_minimo":
        if not hechos_motor["pesos_no_negativos"]:
            reglas.append(
                ReglaActivada(
                    id_regla="R5_BLOQUEO_PESOS_NEGATIVOS",
                    condicion_if="objetivo == 'costo_minimo' Y pesos_no_negativos == False",
                    accion_then="Descartar UCS y A*; proponer alternativa de conectividad (BFS/DFS).",
                    justificacion=(
                        "UCS y A* pierden su garantía de optimalidad y pueden fallar ante aristas negativas; "
                        "se proponen BFS/DFS únicamente para verificar conectividad o distancia en aristas."
                    ),
                )
            )
            recomendados = ["BFS", "DFS"]
            for alg in compatibles_lista:
                if alg not in recomendados:
                    descartadas.setdefault(alg, "No pertinente ante bloqueo de costo mínimo por pesos negativos.")
            advertencias.append(
                "No se puede garantizar costo mínimo con UCS ni A* debido a pesos negativos en el grafo."
            )
            return PlanExperimental(
                ejecutable=True,
                grupo_evaluacion="busqueda_caminos",
                nombre_experimento="Exp. Alternativa por pesos negativos (Conectividad BFS vs DFS)",
                pregunta_experimental="¿Existe al menos una ruta válida entre inicio y objetivo ignorando pesos negativos?",
                hipotesis="BFS y DFS verificarán alcanzabilidad, sin poder demostrar optimalidad de costo.",
                algoritmos_recomendados=recomendados,
                algoritmos_alternativos=[],
                algoritmos_compatibles=compatibles_lista,
                criterio_principal="Éxito de búsqueda y distancia mínima en pasos (alternativa por pesos negativos)",
                metricas_comunes=["Éxito de búsqueda", "Longitud del camino", "Nodos expandidos", "Tiempo de ejecución (ms)"],
                condiciones_comunes=[f"Inicio: {cfg.nodo_inicio}, Objetivo: {cfg.nodo_objetivo}"],
                condiciones_optimalidad="No es posible garantizar costo óptimo con UCS/A* cuando existen costos negativos.",
                reglas_activadas=reglas,
                tecnicas_descartadas=descartadas,
                advertencias_experimento=advertencias,
            )

        if hechos_motor["heuristica_usable"] and ("A*" in compatibles_lista):
            reglas.append(
                ReglaActivada(
                    id_regla="R3_COSTO_MINIMO_CON_HEURISTICA",
                    condicion_if="objetivo == 'costo_minimo' Y pesos_no_negativos == True Y heuristica_usable == True",
                    accion_then=(
                        "Recomendar A*; contrastar con UCS y Greedy Best-First Search; "
                        "explicar diferencias entre g(n), h(n) y f(n)=g(n)+h(n)."
                    ),
                    justificacion=(
                        "A* combina el costo real acumulado g(n) y la estimación heurística h(n) para obtener "
                        "costo óptimo reduciendo expansiones frente a UCS; Greedy (solo h(n)) sirve de contraste "
                        "para evidenciar que ignorar g(n) puede sacrificar el costo mínimo."
                    ),
                )
            )
            recomendados = ["A*", "UCS", "Greedy Best-First Search"]
            alternativos = ["BFS"] if "BFS" in compatibles_lista else []
            for alg in compatibles_lista:
                if alg not in recomendados:
                    descartadas.setdefault(
                        alg,
                        "Descartado como principal porque el experimento contrasta específicamente "
                        "g(n) [UCS], h(n) [Greedy] y f(n)=g(n)+h(n) [A*].",
                    )

            cond_opt = (
                "A* garantiza costo óptimo si: (1) todos los costos de arista son no negativos (w >= 0) y "
                "(2) la heurística h(n) es admisible (nunca sobreestima el costo real restante hacia el objetivo). "
                "En laberintos de 4 direcciones con costo uniforme, Manhattan * costo_movimiento es admisible y consistente."
                if prob.tipo_formato == "laberinto" and cfg.movimientos_laberinto == "4_direcciones"
                else "A* garantiza costo óptimo si: (1) todos los costos son no negativos (w >= 0) y "
                "(2) la heurística h(n) provista es admisible (0 <= h(n) <= h*(n)). UCS garantiza costo óptimo sin requerir heurística."
            )

            return PlanExperimental(
                ejecutable=True,
                grupo_evaluacion="busqueda_caminos",
                nombre_experimento="Exp. Costo mínimo informado (A* vs UCS y Greedy)",
                pregunta_experimental=(
                    "¿Logra A* obtener el mismo costo mínimo que UCS expandiendo menos nodos, "
                    "y en qué difiere de Greedy Best-First Search?"
                ),
                hipotesis=(
                    "A* obtendrá el costo mínimo demostrado por UCS pero con menor o igual número de nodos expandidos "
                    "gracias a f(n)=g(n)+h(n), mientras Greedy podría expandir menos nodos pero sin garantizar costo mínimo."
                ),
                algoritmos_recomendados=recomendados,
                algoritmos_alternativos=alternativos,
                algoritmos_compatibles=compatibles_lista,
                criterio_principal="Costo total mínimo del camino y eficiencia de expansión",
                metricas_comunes=[
                    "Éxito de búsqueda",
                    "Costo total del camino",
                    "Nodos expandidos",
                    "Longitud del camino",
                    "Tiempo de ejecución (ms)",
                ],
                condiciones_comunes=[
                    f"Fuente de heurística: {cfg.fuente_heuristica}",
                    "Costos de transición no negativos verificados",
                    f"Inicio: {cfg.inicio_laberinto or cfg.nodo_inicio}, Objetivo: {cfg.objetivo_laberinto or cfg.nodo_objetivo}",
                ],
                condiciones_optimalidad=cond_opt,
                reglas_activadas=reglas,
                tecnicas_descartadas=descartadas,
                advertencias_experimento=advertencias,
            )

        # Sin heurística usable: usar UCS si está disponible
        if "UCS" in compatibles_lista:
            reglas.append(
                ReglaActivada(
                    id_regla="R4_COSTO_MINIMO_SIN_HEURISTICA",
                    condicion_if="objetivo == 'costo_minimo' Y pesos_no_negativos == True Y heuristica_usable == False",
                    accion_then="Recomendar UCS; contrastar con BFS y DFS para observar el efecto de ignorar pesos.",
                    justificacion=(
                        "Al no existir heurística válida (y sin inventarla en grafos generales), UCS es el algoritmo "
                        "exacto que garantiza costo mínimo expandiendo por g(n); BFS y DFS sirven como contraste "
                        "para evidenciar que menor número de pasos no implica menor costo total."
                    ),
                )
            )
            recomendados = ["UCS", "BFS", "DFS"]
            for alg in compatibles_lista:
                if alg not in recomendados:
                    descartadas.setdefault(alg, "No pertinente para contraste de búsqueda no informada con costos.")

            return PlanExperimental(
                ejecutable=True,
                grupo_evaluacion="busqueda_caminos",
                nombre_experimento="Exp. Costo mínimo sin heurística (UCS vs BFS y DFS)",
                pregunta_experimental=(
                    "¿Cuál es la diferencia en costo acumulado entre la ruta óptima en costo (UCS) "
                    "y las rutas halladas ignorando los pesos de las aristas (BFS y DFS)?"
                ),
                hipotesis=(
                    "UCS encontrará la ruta de menor costo acumulado g(n) aunque pueda requerir más pasos "
                    "o más expansiones que BFS/DFS."
                ),
                algoritmos_recomendados=recomendados,
                algoritmos_alternativos=[],
                algoritmos_compatibles=compatibles_lista,
                criterio_principal="Costo total mínimo del camino",
                metricas_comunes=[
                    "Éxito de búsqueda",
                    "Costo total del camino",
                    "Longitud del camino",
                    "Nodos expandidos",
                    "Tiempo de ejecución (ms)",
                ],
                condiciones_comunes=[
                    (
                        "Costo unitario = 1 asumido explícitamente por ausencia de pesos"
                        if not prob.tiene_costos_explicitos
                        else "Pesos explícitos no negativos del grafo"
                    ),
                    f"Inicio: {cfg.inicio_laberinto or cfg.nodo_inicio}, Objetivo: {cfg.objetivo_laberinto or cfg.nodo_objetivo}",
                ],
                condiciones_optimalidad=(
                    "UCS garantiza el costo mínimo global porque todas las aristas tienen costo >= 0."
                ),
                reglas_activadas=reglas,
                tecnicas_descartadas=descartadas,
                advertencias_experimento=advertencias,
            )

        # Caso R6: Grafo sin costos donde el usuario rechazó costo unitario para UCS
        reglas.append(
            ReglaActivada(
                id_regla="R6_SIN_COSTOS_NI_UNITARIO",
                condicion_if="tiene_costos_explicitos == False Y asumir_costo_unitario == False",
                accion_then="Descartar UCS y proponer BFS vs DFS sobre aristas unitarias.",
                justificacion="Sin pesos ni supuesto unitario en UCS, BFS es la técnica equivalente para distancia mínima.",
            )
        )
        return PlanExperimental(
            ejecutable=True,
            grupo_evaluacion="busqueda_caminos",
            nombre_experimento="Exp. Alternativo por ausencia de costos (BFS vs DFS)",
            pregunta_experimental="¿Qué ruta tiene menos saltos entre inicio y objetivo?",
            hipotesis="BFS hallará la ruta con menos aristas frente a DFS.",
            algoritmos_recomendados=["BFS", "DFS"],
            algoritmos_alternativos=[],
            algoritmos_compatibles=compatibles_lista,
            criterio_principal="Distancia mínima en pasos",
            metricas_comunes=["Éxito de búsqueda", "Longitud del camino", "Nodos expandidos", "Tiempo de ejecución (ms)"],
            condiciones_comunes=[f"Inicio: {cfg.nodo_inicio}, Objetivo: {cfg.nodo_objetivo}"],
            condiciones_optimalidad="BFS es óptimo en número de pasos.",
            reglas_activadas=reglas,
            tecnicas_descartadas=descartadas,
            advertencias_experimento=advertencias,
        )

    # ------------------------------------------------------------------
    # REGLAS R7 y R8: Objetivo = exploracion_heuristica
    # ------------------------------------------------------------------
    if hechos_motor["objetivo"] == "exploracion_heuristica":
        if hechos_motor["heuristica_usable"] and ("Greedy Best-First Search" in compatibles_lista):
            reglas.append(
                ReglaActivada(
                    id_regla="R7_EXPLORACION_GREEDY_VS_ASTAR",
                    condicion_if="objetivo == 'exploracion_heuristica' Y heuristica_usable == True",
                    accion_then="Recomendar Greedy Best-First Search; contrastar con A* por calidad de ruta y expansiones.",
                    justificacion=(
                        "Greedy prioriza únicamente h(n), tendiendo a expandir menos nodos hacia el objetivo, "
                        "mientras A* equilibra g(n)+h(n) para preservar optimalidad de costo."
                    ),
                )
            )
            recomendados = ["Greedy Best-First Search"] + (["A*"] if "A*" in compatibles_lista else [])
            alternativos = ["UCS"] if "UCS" in compatibles_lista else []
            for alg in compatibles_lista:
                if alg not in recomendados:
                    descartadas.setdefault(alg, "Descartado para aislar el contraste heurístico entre Greedy y A*.")

            return PlanExperimental(
                ejecutable=True,
                grupo_evaluacion="busqueda_caminos",
                nombre_experimento="Exp. Búsqueda heurística (Greedy Best-First vs A*)",
                pregunta_experimental=(
                    "¿Cuántos nodos ahorra Greedy guiándose solo por h(n) respecto a A*, "
                    "y a costa de qué incremento en el costo total de la ruta?"
                ),
                hipotesis=(
                    "Greedy expandirá menos o igual número de nodos que A*, pero puede obtener un costo total "
                    "mayor cuando la heurística induce hacia caminos localmente atractivos pero más costosos."
                ),
                algoritmos_recomendados=recomendados,
                algoritmos_alternativos=alternativos,
                algoritmos_compatibles=compatibles_lista,
                criterio_principal="Eficiencia de búsqueda (nodos expandidos) vs calidad/costo de la ruta",
                metricas_comunes=[
                    "Éxito de búsqueda",
                    "Nodos expandidos",
                    "Costo total del camino",
                    "Longitud del camino",
                    "Tiempo de ejecución (ms)",
                ],
                condiciones_comunes=[
                    f"Heurística idéntica para ambos ({cfg.fuente_heuristica})",
                    f"Inicio: {cfg.inicio_laberinto or cfg.nodo_inicio}, Objetivo: {cfg.objetivo_laberinto or cfg.nodo_objetivo}",
                ],
                condiciones_optimalidad=(
                    "Greedy no garantiza optimalidad. A* garantiza costo óptimo bajo costos >= 0 y h(n) admisible."
                ),
                reglas_activadas=reglas,
                tecnicas_descartadas=descartadas,
                advertencias_experimento=advertencias,
            )

        reglas.append(
            ReglaActivada(
                id_regla="R8_SIN_HEURISTICA_NO_INVENTAR",
                condicion_if="objetivo == 'exploracion_heuristica' Y heuristica_usable == False",
                accion_then="Descartar Greedy y A*; proponer alternativa no informada válida (UCS / BFS).",
                justificacion=(
                    "El sistema prohíbe inventar heurísticas en grafos generales. Ante ausencia de h(n) "
                    "compatible, se redirige a técnicas no informadas compatibles."
                ),
            )
        )
        recomendados = [a for a in ["UCS", "BFS", "DFS"] if a in compatibles_lista]
        advertencias.append(
            "No fue posible ejecutar búsqueda heurística porque falta h(n) compatible con el objetivo."
        )
        return PlanExperimental(
            ejecutable=True,
            grupo_evaluacion="busqueda_caminos",
            nombre_experimento="Exp. Alternativo no informado (ausencia de heurística h(n))",
            pregunta_experimental="¿Qué desempeño tienen los métodos no informados disponibles ante la falta de h(n)?",
            hipotesis="UCS minimizará el costo y BFS minimizará el número de pasos sin guía heurística.",
            algoritmos_recomendados=recomendados,
            algoritmos_alternativos=[],
            algoritmos_compatibles=compatibles_lista,
            criterio_principal="Costo total / distancia mínima sin heurística",
            metricas_comunes=["Éxito de búsqueda", "Costo total del camino", "Longitud del camino", "Nodos expandidos"],
            condiciones_comunes=[f"Inicio: {cfg.nodo_inicio}, Objetivo: {cfg.nodo_objetivo}"],
            condiciones_optimalidad="Sin h(n), A* y Greedy no son aplicables; UCS mantiene optimalidad en costo.",
            reglas_activadas=reglas,
            tecnicas_descartadas=descartadas,
            advertencias_experimento=advertencias,
        )

    # ------------------------------------------------------------------
    # REGLA R9: Optimización local (Hill Climbing)
    # ------------------------------------------------------------------
    if hechos_motor["objetivo"] == "optimizacion_local":
        reglas.append(
            ReglaActivada(
                id_regla="R9_HILL_CLIMBING_EVALUACION_LOCAL",
                condicion_if=(
                    "objetivo == 'optimizacion_local' Y Hill Climbing compatible "
                    "(transiciones con evaluación local o laberinto)"
                ),
                accion_then=(
                    "Recomendar Hill Climbing con movimientos laterales y reinicios aleatorios; "
                    "documentar interpretación local f(u, v)."
                ),
                justificacion=(
                    "Hill Climbing evalúa localmente a los vecinos inmediatos sin almacenar frontera global ni costo "
                    "acumulado g(n). Los movimientos laterales ayudan a cruzar mesetas y los reinicios aleatorios "
                    "mitigan el estancamiento en óptimos locales."
                ),
            )
        )
        for alg in compatibles_lista:
            if alg != "Hill Climbing":
                descartadas.setdefault(
                    alg,
                    "Descartado por pertinencia: el objetivo es optimización local greedy (f(u,v)), "
                    "no búsqueda sistemática de rutas de costo acumulado g(n).",
                )
        return PlanExperimental(
            ejecutable=True,
            grupo_evaluacion="optimizacion",
            nombre_experimento="Exp. Optimización local mediante Hill Climbing",
            pregunta_experimental=(
                "¿Qué mejor evaluación local alcanza Hill Climbing y cómo influyen los movimientos laterales "
                "y reinicios frente a óptimos locales?"
            ),
            hipotesis=(
                f"Al {cfg.sentido_optimizacion} con laterales={cfg.permitir_laterales} y "
                f"{cfg.num_reinicios_hc} reinicios, el algoritmo superará mesetas u óptimos locales iniciales "
                "alcanzando una evaluación igual o superior a una escalada simple sin reinicios."
            ),
            algoritmos_recomendados=["Hill Climbing"],
            algoritmos_alternativos=[],
            algoritmos_compatibles=compatibles_lista,
            criterio_principal=f"Mejor valor de evaluación local ({cfg.sentido_optimizacion})",
            metricas_comunes=[
                "Mejor valor de función objetivo",
                "Número de iteraciones",
                "Evaluaciones de la función objetivo",
                "Número de reinicios",
                "Tiempo de ejecución (ms)",
            ],
            condiciones_comunes=[
                f"Sentido: {cfg.sentido_optimizacion}, Semilla: {cfg.semilla}",
                f"Laterales permitidos: {cfg.permitir_laterales} (máx {cfg.max_laterales}), Reinicios: {cfg.num_reinicios_hc}",
                "Interpretación explícita: los pesos f(u,v) son evaluaciones locales, no costo acumulado g(n).",
            ],
            condiciones_optimalidad=(
                "Hill Climbing es un método heurístico local: NO garantiza óptimo global, aunque los reinicios "
                "incrementan la probabilidad de alcanzarlo."
            ),
            reglas_activadas=reglas,
            tecnicas_descartadas=descartadas,
            advertencias_experimento=advertencias,
        )

    # ------------------------------------------------------------------
    # REGLAS R10 y R11: Optimización evolutiva (Algoritmo Genético / Comparada con HC)
    # ------------------------------------------------------------------
    if hechos_motor["objetivo"] == "optimizacion_evolutiva":
        reglas.append(
            ReglaActivada(
                id_regla="R10_ALGORITMO_GENETICO",
                condicion_if="tipo_formato == 'optimizacion' Y objetivo == 'optimizacion_evolutiva'",
                accion_then="Recomendar Algoritmo Genético sobre paisaje discreto.",
                justificacion=(
                    "La búsqueda poblacional mediante selección, cruce y mutación explora múltiples regiones "
                    "del paisaje discreto simultáneamente evitando quedar atrapada en un único óptimo local."
                ),
            )
        )
        descartadas.setdefault(
            "Hill Climbing",
            "No seleccionado por el usuario (se eligió ejecución evolutiva individual).",
        )
        return PlanExperimental(
            ejecutable=True,
            grupo_evaluacion="optimizacion",
            nombre_experimento="Exp. Optimización poblacional con Algoritmo Genético",
            pregunta_experimental=(
                "¿Cómo evoluciona el mejor fitness y el fitness promedio de la población a lo largo de las generaciones?"
            ),
            hipotesis=(
                f"El Algoritmo Genético convergerá hacia un óptimo de alta calidad ({cfg.sentido_optimizacion}) "
                "incrementando o estabilizando el fitness promedio generacional."
            ),
            algoritmos_recomendados=["Algoritmo Genético"],
            algoritmos_alternativos=["Hill Climbing"],
            algoritmos_compatibles=compatibles_lista,
            criterio_principal=f"Mejor fitness obtenido ({cfg.sentido_optimizacion}) y convergencia",
            metricas_comunes=[
                "Mejor fitness",
                "Número de generaciones",
                "Evaluaciones acumuladas",
                "Tiempo de ejecución (ms)",
            ],
            condiciones_comunes=[
                f"Población: {cfg.tamano_poblacion}, Generaciones: {cfg.num_generaciones}, Semilla: {cfg.semilla}",
                f"Selección: {cfg.metodo_seleccion}, Cruce: {cfg.prob_cruce}, Mutación: {cfg.prob_mutacion}",
            ],
            condiciones_optimalidad=(
                "Metaheurística estocástica: no garantiza demostración matemática de óptimo global, "
                "pero explora globalmente el espacio discreto."
            ),
            reglas_activadas=reglas,
            tecnicas_descartadas=descartadas,
            advertencias_experimento=advertencias,
        )

    # R11: Comparación directa Algoritmo Genético vs Hill Climbing sobre el mismo paisaje discreto
    reglas.append(
        ReglaActivada(
            id_regla="R11_COMPARACION_EVOLUTIVA_VS_HC",
            condicion_if="tipo_formato == 'optimizacion' Y objetivo == 'optimizacion_comparada'",
            accion_then=(
                "Recomendar Algoritmo Genético y Hill Climbing adaptados a la misma función objetivo "
                "valores_objetivo y codificación discreta."
            ),
            justificacion=(
                "Cumple la condición del manual (Sección 4.5 y 7): ambos algoritmos optimizan exactamente "
                "la misma función objetivo discreta, permitiendo comparar convergencia, calidad final "
                "y número de evaluaciones de fitness."
            ),
        )
    )
    return PlanExperimental(
        ejecutable=True,
        grupo_evaluacion="optimizacion",
        nombre_experimento="Exp. Comparativo: Algoritmo Genético vs Hill Climbing",
        pregunta_experimental=(
            "Sobre el mismo paisaje discreto, ¿qué técnica logra mejor valor objetivo con menor número "
            "de evaluaciones de la función fitness?"
        ),
        hipotesis=(
            "Hill Climbing consumirá menos evaluaciones locales pero dependerá fuertemente de los reinicios; "
            "el Algoritmo Genético requerirá más evaluaciones por generación pero tendrá mayor robustez global."
        ),
        algoritmos_recomendados=["Algoritmo Genético", "Hill Climbing"],
        algoritmos_alternativos=[],
        algoritmos_compatibles=compatibles_lista,
        criterio_principal=f"Mejor valor objetivo ({cfg.sentido_optimizacion}) y eficiencia en evaluaciones",
        metricas_comunes=[
            "Mejor valor de función objetivo",
            "Iteraciones / Generaciones",
            "Evaluaciones de la función objetivo",
            "Tiempo de ejecución (ms)",
        ],
        condiciones_comunes=[
            "Misma función objetivo discreta (valores_objetivo del JSON)",
            f"Codificación equivalente por índice en dominio [{prob.datos_optimizacion['dominio']['min']}, {prob.datos_optimizacion['dominio']['max']}]",
            f"Sentido: {cfg.sentido_optimizacion}, Semilla reproducible: {cfg.semilla}",
        ],
        condiciones_optimalidad=(
            "Ambos son métodos heurísticos/metaheurísticos; la comparación evalúa calidad alcanzada "
            "frente a presupuesto computacional."
        ),
        reglas_activadas=reglas,
        tecnicas_descartadas=descartadas,
        advertencias_experimento=advertencias,
    )
