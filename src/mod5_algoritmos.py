"""
Módulo 5 (Parte A): Implementación de algoritmos de búsqueda y optimización con trazabilidad.
Algoritmos implementados:
- Búsqueda de caminos: BFS, DFS, UCS, Greedy Best-First Search, A*
- Optimización: Hill Climbing (laterales, reinicios y evaluación local f(u,v)) y Algoritmo Genético

Cada algoritmo genera:
- Tabla de iteraciones real con las columnas EXACTAS exigidas en la Sección 8.2 del manual.
- Secuencia ordenada de nodos expandidos/visitados o estados evaluados.
- Ruta objetivo o mejor solución, métricas obligatorias y condición exacta de terminación.
"""

from collections import deque
from dataclasses import dataclass, field
import hashlib
import heapq
import math
import random
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.mod1_2_validador import ProblemaValidado
from src.mod3_preguntas import ConfiguracionUsuario


@dataclass
class ResultadoAlgoritmo:
    """Contenedor individual de evidencias y métricas de ejecución (Secciones 8.3 y 9.3)."""

    algoritmo: str
    grupo: str  # "busqueda_caminos" | "optimizacion"
    exito: bool
    ruta: List[str] = field(default_factory=list)
    ruta_coords: List[Tuple[int, int]] = field(default_factory=list)
    orden_busqueda: List[str] = field(default_factory=list)
    tipo_orden_busqueda: str = "Nodos expandidos"

    longitud_camino: Optional[int] = None
    costo_total: Optional[float] = None
    nodos_expandidos: int = 0
    iteraciones: int = 0
    evaluaciones_objetivo: int = 0
    reinicios_realizados: int = 0

    mejor_solucion_str: str = ""
    mejor_valor_objetivo: Optional[float] = None
    historial_convergencia: List[Dict[str, float]] = field(default_factory=list)

    tiempo_ms: float = 0.0
    memoria_pico_kb: float = 0.0
    condicion_terminacion: str = ""
    tabla_traza: pd.DataFrame = field(default_factory=pd.DataFrame)
    notas_interpretacion: str = ""
    # Entradas y parámetros con los que realmente se ejecutó (verificación Sección 9.4)
    condiciones_ejecucion: Dict[str, str] = field(default_factory=dict)


def _formato_coord(coord: Tuple[int, int]) -> str:
    return f"({coord[0]}, {coord[1]})"


def _reconstruir_ruta(padres: Dict[str, Optional[str]], inicio: str, objetivo: str) -> List[str]:
    camino: List[str] = []
    actual: Optional[str] = objetivo
    while actual is not None:
        camino.append(actual)
        if actual == inicio:
            break
        actual = padres.get(actual)
    camino.reverse()
    return camino if camino and camino[0] == inicio else []


def _construir_entorno_busqueda(
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
) -> Dict[str, Any]:
    """
    Normaliza grafos/árboles y laberintos bajo una interfaz común de vecinos,
    costos de transición y función heurística h(n).
    """
    if prob.tipo_formato == "laberinto" and prob.matriz is not None:
        assert cfg.inicio_laberinto is not None and cfg.objetivo_laberinto is not None
        matriz = prob.matriz
        filas, cols = prob.filas, prob.columnas
        inicio_c = cfg.inicio_laberinto
        objetivo_c = cfg.objetivo_laberinto
        inicio = _formato_coord(inicio_c)
        objetivo = _formato_coord(objetivo_c)
        costo_unit = cfg.costo_movimiento_laberinto

        if cfg.movimientos_laberinto == "4_direcciones":
            deltas = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        else:
            deltas = [
                (-1, 0), (-1, 1), (0, 1), (1, 1),
                (1, 0), (1, -1), (0, -1), (-1, -1),
            ]

        def parse_coord(nombre: str) -> Tuple[int, int]:
            limpio = nombre.strip("()")
            r_s, c_s = limpio.split(",")
            return int(r_s.strip()), int(c_s.strip())

        def vecinos_fn(nodo: str) -> List[Tuple[str, float]]:
            r, c = parse_coord(nodo)
            res: List[Tuple[str, float]] = []
            for dr, dc in deltas:
                nr, nc = r + dr, c + dc
                if 0 <= nr < filas and 0 <= nc < cols and matriz[nr][nc] == 0:
                    res.append((_formato_coord((nr, nc)), costo_unit))
            return res

        def heuristica_fn(nodo: str) -> float:
            r, c = parse_coord(nodo)
            orow, ocol = objetivo_c
            if cfg.movimientos_laberinto == "4_direcciones":
                return (abs(r - orow) + abs(c - ocol)) * costo_unit
            return math.hypot(r - orow, c - ocol) * costo_unit

        return {
            "es_laberinto": True,
            "inicio": inicio,
            "objetivo": objetivo,
            "vecinos_fn": vecinos_fn,
            "heuristica_fn": heuristica_fn,
            "parse_coord": parse_coord,
            "nodos_libres": [
                _formato_coord((r, c))
                for r in range(filas)
                for c in range(cols)
                if matriz[r][c] == 0
            ],
        }

    # Grafo o árbol
    assert cfg.nodo_inicio is not None
    inicio = cfg.nodo_inicio
    objetivo = cfg.nodo_objetivo or ""

    def vecinos_fn_grafo(nodo: str) -> List[Tuple[str, float]]:
        salientes = prob.adyacencia.get(nodo, {})
        res: List[Tuple[str, float]] = []
        for v, w in salientes.items():
            costo = 1.0 if w is None else float(w)
            res.append((v, costo))
        return res

    def heuristica_fn_grafo(nodo: str) -> float:
        return float(cfg.heuristica.get(nodo, 0.0))

    return {
        "es_laberinto": False,
        "inicio": inicio,
        "objetivo": objetivo,
        "vecinos_fn": vecinos_fn_grafo,
        "heuristica_fn": heuristica_fn_grafo,
        "parse_coord": None,
        "nodos_libres": list(prob.nodos),
    }


def _medir_ejecucion(fn: Callable[[], ResultadoAlgoritmo]) -> ResultadoAlgoritmo:
    """Ejecuta un algoritmo midiendo tiempo (ms) y memoria pico (KB) de manera segura."""
    ya_rastreando = tracemalloc.is_tracing()
    if not ya_rastreando:
        tracemalloc.start()
    t0 = time.perf_counter()
    res = fn()
    t1 = time.perf_counter()
    if not ya_rastreando:
        _, pico = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        res.memoria_pico_kb = round(pico / 1024.0, 3)
    res.tiempo_ms = round((t1 - t0) * 1000.0, 4)
    return res


def _calcular_costo_ruta(
    ruta: List[str],
    vecinos_fn: Callable[[str], List[Tuple[str, float]]],
) -> float:
    if len(ruta) <= 1:
        return 0.0
    total = 0.0
    for i in range(len(ruta) - 1):
        u, v = ruta[i], ruta[i + 1]
        for vec, w in vecinos_fn(u):
            if vec == v:
                total += w
                break
    return round(total, 6)


# ==============================================================================
# 1. BFS
# ==============================================================================
def ejecutar_bfs(prob: ProblemaValidado, cfg: ConfiguracionUsuario) -> ResultadoAlgoritmo:
    ent = _construir_entorno_busqueda(prob, cfg)
    inicio, objetivo = ent["inicio"], ent["objetivo"]
    vecinos_fn = ent["vecinos_fn"]

    def _run() -> ResultadoAlgoritmo:
        cola = deque([inicio])
        visitados: Set[str] = {inicio}
        padres: Dict[str, Optional[str]] = {inicio: None}
        orden_exp: List[str] = []
        filas_traza: List[Dict[str, Any]] = []
        paso = 0
        encontrado = False

        while cola:
            paso += 1
            actual = cola.popleft()
            orden_exp.append(actual)

            if actual == objetivo:
                encontrado = True
                filas_traza.append(
                    {
                        "Paso": paso,
                        "Nodo extraído": actual,
                        "Frontera (cola/pila)": str(list(cola)),
                        "Nodos expandidos/visitados": str(orden_exp),
                        "Padre": padres.get(actual) or "-",
                    }
                )
                break

            for vecino, _ in vecinos_fn(actual):
                if vecino not in visitados:
                    visitados.add(vecino)
                    padres[vecino] = actual
                    cola.append(vecino)

            filas_traza.append(
                {
                    "Paso": paso,
                    "Nodo extraído": actual,
                    "Frontera (cola/pila)": str(list(cola)),
                    "Nodos expandidos/visitados": str(orden_exp),
                    "Padre": padres.get(actual) or "-",
                }
            )

        columnas = [
            "Paso",
            "Nodo extraído",
            "Frontera (cola/pila)",
            "Nodos expandidos/visitados",
            "Padre",
        ]
        df = pd.DataFrame(filas_traza, columns=columnas)
        ruta = _reconstruir_ruta(padres, inicio, objetivo) if encontrado else []
        coords = [ent["parse_coord"](n) for n in ruta] if (encontrado and ent["es_laberinto"]) else []
        costo = _calcular_costo_ruta(ruta, vecinos_fn) if encontrado else None

        return ResultadoAlgoritmo(
            algoritmo="BFS",
            grupo="busqueda_caminos",
            exito=encontrado,
            ruta=ruta,
            ruta_coords=coords,
            orden_busqueda=orden_exp,
            tipo_orden_busqueda="Nodos expandidos (orden FIFO)",
            longitud_camino=(len(ruta) - 1) if encontrado else None,
            costo_total=costo,
            nodos_expandidos=len(orden_exp),
            iteraciones=paso,
            mejor_solucion_str=" -> ".join(ruta) if encontrado else "Sin camino",
            condicion_terminacion="Objetivo alcanzado" if encontrado else "Frontera vacía (Sin camino)",
            tabla_traza=df,
            notas_interpretacion=(
                "Explora por niveles garantizando distancia mínima en aristas."
                if prob.tiene_costos_explicitos
                else "Explora por niveles con costo unitario implícito."
            ),
        )

    return _medir_ejecucion(_run)


# ==============================================================================
# 2. DFS
# ==============================================================================
def ejecutar_dfs(prob: ProblemaValidado, cfg: ConfiguracionUsuario) -> ResultadoAlgoritmo:
    ent = _construir_entorno_busqueda(prob, cfg)
    inicio, objetivo = ent["inicio"], ent["objetivo"]
    vecinos_fn = ent["vecinos_fn"]

    def _run() -> ResultadoAlgoritmo:
        pila: List[Tuple[str, Optional[str]]] = [(inicio, None)]
        visitados: Set[str] = set()
        padres: Dict[str, Optional[str]] = {}
        orden_exp: List[str] = []
        filas_traza: List[Dict[str, Any]] = []
        paso = 0
        encontrado = False

        while pila:
            actual, padre_act = pila.pop()
            if actual in visitados:
                continue

            paso += 1
            visitados.add(actual)
            padres[actual] = padre_act
            orden_exp.append(actual)

            if actual == objetivo:
                encontrado = True
                filas_traza.append(
                    {
                        "Paso": paso,
                        "Nodo extraído": actual,
                        "Frontera (cola/pila)": str([n for n, _ in pila]),
                        "Nodos expandidos/visitados": str(orden_exp),
                        "Padre": padre_act or "-",
                    }
                )
                break

            vecinos = vecinos_fn(actual)
            for vecino, _ in reversed(vecinos):
                if vecino not in visitados:
                    pila.append((vecino, actual))

            filas_traza.append(
                {
                    "Paso": paso,
                    "Nodo extraído": actual,
                    "Frontera (cola/pila)": str([n for n, _ in pila]),
                    "Nodos expandidos/visitados": str(orden_exp),
                    "Padre": padre_act or "-",
                }
            )

        columnas = [
            "Paso",
            "Nodo extraído",
            "Frontera (cola/pila)",
            "Nodos expandidos/visitados",
            "Padre",
        ]
        df = pd.DataFrame(filas_traza, columns=columnas)
        ruta = _reconstruir_ruta(padres, inicio, objetivo) if encontrado else []
        coords = [ent["parse_coord"](n) for n in ruta] if (encontrado and ent["es_laberinto"]) else []
        costo = _calcular_costo_ruta(ruta, vecinos_fn) if encontrado else None

        return ResultadoAlgoritmo(
            algoritmo="DFS",
            grupo="busqueda_caminos",
            exito=encontrado,
            ruta=ruta,
            ruta_coords=coords,
            orden_busqueda=orden_exp,
            tipo_orden_busqueda="Nodos visitados/expandidos (orden LIFO)",
            longitud_camino=(len(ruta) - 1) if encontrado else None,
            costo_total=costo,
            nodos_expandidos=len(orden_exp),
            iteraciones=paso,
            mejor_solucion_str=" -> ".join(ruta) if encontrado else "Sin camino",
            condicion_terminacion="Objetivo alcanzado" if encontrado else "Pila vacía (Sin camino)",
            tabla_traza=df,
            notas_interpretacion="Evita ciclos infinitos mediante conjunto de nodos visitados.",
        )

    return _medir_ejecucion(_run)


# ==============================================================================
# 3. UCS (Uniform Cost Search)
# ==============================================================================
def ejecutar_ucs(prob: ProblemaValidado, cfg: ConfiguracionUsuario) -> ResultadoAlgoritmo:
    ent = _construir_entorno_busqueda(prob, cfg)
    inicio, objetivo = ent["inicio"], ent["objetivo"]
    vecinos_fn = ent["vecinos_fn"]

    def _run() -> ResultadoAlgoritmo:
        contador = 0
        heap: List[Tuple[float, int, str]] = [(0.0, contador, inicio)]
        mejor_g: Dict[str, float] = {inicio: 0.0}
        padres: Dict[str, Optional[str]] = {inicio: None}
        cerrados: Set[str] = set()
        orden_exp: List[str] = []
        filas_traza: List[Dict[str, Any]] = []
        paso = 0
        encontrado = False

        while heap:
            g_actual, _, actual = heapq.heappop(heap)
            if actual in cerrados or g_actual > mejor_g.get(actual, float("inf")):
                continue

            paso += 1
            cerrados.add(actual)
            orden_exp.append(actual)

            if actual == objetivo:
                encontrado = True
                frontera_str = str([(round(g, 4), n) for g, _, n in sorted(heap)])
                filas_traza.append(
                    {
                        "Paso": paso,
                        "Nodo extraído": actual,
                        "Frontera con prioridades": frontera_str,
                        "g(n)": round(g_actual, 4),
                        "Actualización de costos y padres": f"Objetivo '{actual}' alcanzado con g={round(g_actual, 4)}",
                    }
                )
                break

            actualizaciones: List[str] = []
            for vecino, w in vecinos_fn(actual):
                if vecino in cerrados:
                    continue
                nuevo_g = g_actual + w
                if nuevo_g < mejor_g.get(vecino, float("inf")):
                    mejor_g[vecino] = nuevo_g
                    padres[vecino] = actual
                    contador += 1
                    heapq.heappush(heap, (nuevo_g, contador, vecino))
                    actualizaciones.append(f"{vecino}: g={round(nuevo_g, 4)}, padre={actual}")

            frontera_str = str([(round(g, 4), n) for g, _, n in sorted(heap)])
            filas_traza.append(
                {
                    "Paso": paso,
                    "Nodo extraído": actual,
                    "Frontera con prioridades": frontera_str,
                    "g(n)": round(g_actual, 4),
                    "Actualización de costos y padres": "; ".join(actualizaciones) if actualizaciones else "Sin cambios",
                }
            )

        columnas = [
            "Paso",
            "Nodo extraído",
            "Frontera con prioridades",
            "g(n)",
            "Actualización de costos y padres",
        ]
        df = pd.DataFrame(filas_traza, columns=columnas)
        ruta = _reconstruir_ruta(padres, inicio, objetivo) if encontrado else []
        coords = [ent["parse_coord"](n) for n in ruta] if (encontrado and ent["es_laberinto"]) else []
        costo = round(mejor_g[objetivo], 6) if encontrado else None

        nota_u = (
            "Se asumió costo unitario = 1 por arista al no existir pesos explícitos."
            if (not prob.tiene_costos_explicitos and prob.tipo_formato != "laberinto")
            else "Garantiza costo mínimo al expandir según g(n) con aristas no negativas."
        )

        return ResultadoAlgoritmo(
            algoritmo="UCS",
            grupo="busqueda_caminos",
            exito=encontrado,
            ruta=ruta,
            ruta_coords=coords,
            orden_busqueda=orden_exp,
            tipo_orden_busqueda="Nodos expandidos (orden por menor g(n))",
            longitud_camino=(len(ruta) - 1) if encontrado else None,
            costo_total=costo,
            nodos_expandidos=len(orden_exp),
            iteraciones=paso,
            mejor_solucion_str=" -> ".join(ruta) if encontrado else "Sin camino",
            condicion_terminacion="Objetivo alcanzado" if encontrado else "Frontera vacía (Sin camino)",
            tabla_traza=df,
            notas_interpretacion=nota_u,
        )

    return _medir_ejecucion(_run)


# ==============================================================================
# 4. Greedy Best-First Search
# ==============================================================================
def ejecutar_greedy(prob: ProblemaValidado, cfg: ConfiguracionUsuario) -> ResultadoAlgoritmo:
    ent = _construir_entorno_busqueda(prob, cfg)
    inicio, objetivo = ent["inicio"], ent["objetivo"]
    vecinos_fn = ent["vecinos_fn"]
    h_fn = ent["heuristica_fn"]

    def _run() -> ResultadoAlgoritmo:
        contador = 0
        heap: List[Tuple[float, int, str, Optional[str]]] = [(h_fn(inicio), contador, inicio, None)]
        visitados: Set[str] = set()
        padres: Dict[str, Optional[str]] = {}
        orden_exp: List[str] = []
        filas_traza: List[Dict[str, Any]] = []
        paso = 0
        encontrado = False

        while heap:
            h_actual, _, actual, padre_act = heapq.heappop(heap)
            if actual in visitados:
                continue

            paso += 1
            visitados.add(actual)
            padres[actual] = padre_act
            orden_exp.append(actual)

            if actual == objetivo:
                encontrado = True
                frontera_str = str([(round(hv, 4), n) for hv, _, n, _ in sorted(heap)])
                filas_traza.append(
                    {
                        "Paso": paso,
                        "Nodo expandido": actual,
                        "Frontera priorizada": frontera_str,
                        "h(n)": round(h_actual, 4),
                        "Padre": padre_act or "-",
                    }
                )
                break

            for vecino, _ in vecinos_fn(actual):
                if vecino not in visitados:
                    contador += 1
                    heapq.heappush(heap, (h_fn(vecino), contador, vecino, actual))

            frontera_str = str([(round(hv, 4), n) for hv, _, n, _ in sorted(heap)])
            filas_traza.append(
                {
                    "Paso": paso,
                    "Nodo expandido": actual,
                    "Frontera priorizada": frontera_str,
                    "h(n)": round(h_actual, 4),
                    "Padre": padre_act or "-",
                }
            )

        columnas = ["Paso", "Nodo expandido", "Frontera priorizada", "h(n)", "Padre"]
        df = pd.DataFrame(filas_traza, columns=columnas)
        ruta = _reconstruir_ruta(padres, inicio, objetivo) if encontrado else []
        coords = [ent["parse_coord"](n) for n in ruta] if (encontrado and ent["es_laberinto"]) else []
        costo = _calcular_costo_ruta(ruta, vecinos_fn) if encontrado else None

        return ResultadoAlgoritmo(
            algoritmo="Greedy Best-First Search",
            grupo="busqueda_caminos",
            exito=encontrado,
            ruta=ruta,
            ruta_coords=coords,
            orden_busqueda=orden_exp,
            tipo_orden_busqueda="Nodos expandidos (orden por menor h(n))",
            longitud_camino=(len(ruta) - 1) if encontrado else None,
            costo_total=costo,
            nodos_expandidos=len(orden_exp),
            iteraciones=paso,
            mejor_solucion_str=" -> ".join(ruta) if encontrado else "Sin camino",
            condicion_terminacion="Objetivo alcanzado" if encontrado else "Frontera vacía (Sin camino)",
            tabla_traza=df,
            notas_interpretacion=(
                f"Prioriza exclusivamente h(n) (fuente: {cfg.fuente_heuristica}); no considera g(n) ni garantiza costo óptimo."
            ),
        )

    return _medir_ejecucion(_run)


# ==============================================================================
# 5. A* (A-Estrella)
# ==============================================================================
def ejecutar_astar(prob: ProblemaValidado, cfg: ConfiguracionUsuario) -> ResultadoAlgoritmo:
    ent = _construir_entorno_busqueda(prob, cfg)
    inicio, objetivo = ent["inicio"], ent["objetivo"]
    vecinos_fn = ent["vecinos_fn"]
    h_fn = ent["heuristica_fn"]

    def _run() -> ResultadoAlgoritmo:
        contador = 0
        h0 = h_fn(inicio)
        heap: List[Tuple[float, float, int, float, str]] = [(h0, h0, contador, 0.0, inicio)]
        mejor_g: Dict[str, float] = {inicio: 0.0}
        padres: Dict[str, Optional[str]] = {inicio: None}
        cerrados: Set[str] = set()
        orden_exp: List[str] = []
        filas_traza: List[Dict[str, Any]] = []
        paso = 0
        encontrado = False

        while heap:
            f_act, h_act, _, g_act, actual = heapq.heappop(heap)
            if actual in cerrados or g_act > mejor_g.get(actual, float("inf")):
                continue

            paso += 1
            cerrados.add(actual)
            orden_exp.append(actual)

            if actual == objetivo:
                encontrado = True
                frontera_str = str([(round(f, 4), n) for f, _, _, _, n in sorted(heap)])
                filas_traza.append(
                    {
                        "Paso": paso,
                        "Nodo expandido": actual,
                        "Frontera": frontera_str,
                        "g(n)": round(g_act, 4),
                        "h(n)": round(h_act, 4),
                        "f(n)": round(f_act, 4),
                        "Actualización de padres": f"Objetivo '{actual}' alcanzado con f=g={round(g_act, 4)}",
                    }
                )
                break

            actualizaciones: List[str] = []
            for vecino, w in vecinos_fn(actual):
                nuevo_g = g_act + w
                if nuevo_g < mejor_g.get(vecino, float("inf")):
                    # Con h admisible pero no consistente un nodo cerrado puede mejorar: se reabre.
                    reabierto = vecino in cerrados
                    cerrados.discard(vecino)
                    mejor_g[vecino] = nuevo_g
                    padres[vecino] = actual
                    h_v = h_fn(vecino)
                    f_v = nuevo_g + h_v
                    contador += 1
                    heapq.heappush(heap, (f_v, h_v, contador, nuevo_g, vecino))
                    actualizaciones.append(
                        f"{vecino}: padre={actual}, g={round(nuevo_g, 4)}, f={round(f_v, 4)}"
                        + (" (reabierto)" if reabierto else "")
                    )

            frontera_str = str([(round(f, 4), n) for f, _, _, _, n in sorted(heap)])
            filas_traza.append(
                {
                    "Paso": paso,
                    "Nodo expandido": actual,
                    "Frontera": frontera_str,
                    "g(n)": round(g_act, 4),
                    "h(n)": round(h_act, 4),
                    "f(n)": round(f_act, 4),
                    "Actualización de padres": "; ".join(actualizaciones) if actualizaciones else "Sin cambios",
                }
            )

        columnas = ["Paso", "Nodo expandido", "Frontera", "g(n)", "h(n)", "f(n)", "Actualización de padres"]
        df = pd.DataFrame(filas_traza, columns=columnas)
        ruta = _reconstruir_ruta(padres, inicio, objetivo) if encontrado else []
        coords = [ent["parse_coord"](n) for n in ruta] if (encontrado and ent["es_laberinto"]) else []
        costo = round(mejor_g[objetivo], 6) if encontrado else None

        return ResultadoAlgoritmo(
            algoritmo="A*",
            grupo="busqueda_caminos",
            exito=encontrado,
            ruta=ruta,
            ruta_coords=coords,
            orden_busqueda=orden_exp,
            tipo_orden_busqueda="Nodos expandidos (orden por menor f(n)=g(n)+h(n))",
            longitud_camino=(len(ruta) - 1) if encontrado else None,
            costo_total=costo,
            nodos_expandidos=len(orden_exp),
            iteraciones=paso,
            mejor_solucion_str=" -> ".join(ruta) if encontrado else "Sin camino",
            condicion_terminacion="Objetivo alcanzado" if encontrado else "Frontera vacía (Sin camino)",
            tabla_traza=df,
            notas_interpretacion=(
                f"Combina g(n) + h(n) (fuente: {cfg.fuente_heuristica}). Óptimo si h(n) es admisible y costos >= 0."
            ),
        )

    return _medir_ejecucion(_run)


# ==============================================================================
# 6. Hill Climbing (Grafo ponderado f(u,v), Laberinto o Paisaje Discreto)
# ==============================================================================
def ejecutar_hill_climbing(prob: ProblemaValidado, cfg: ConfiguracionUsuario) -> ResultadoAlgoritmo:
    rng = random.Random(cfg.semilla)
    maximizar = cfg.sentido_optimizacion == "maximizar"

    def _es_mejor(nuevo: float, actual: float) -> bool:
        return nuevo > actual if maximizar else nuevo < actual

    def _run_paisaje_optimizacion() -> ResultadoAlgoritmo:
        assert prob.datos_optimizacion is not None
        valores = prob.datos_optimizacion["valores_objetivo"]
        d_min = float(prob.datos_optimizacion["dominio"]["min"])
        paso_dom = float(prob.datos_optimizacion["dominio"]["paso"])
        n_pts = len(valores)

        idx_actual = rng.randrange(n_pts)
        val_actual = valores[idx_actual]
        mejor_idx_global = idx_actual
        mejor_val_global = val_actual
        evaluaciones = 1
        laterales_seg = 0
        reinicios = 0
        paso = 0

        estados_eval: List[str] = [f"x={round(d_min + idx_actual * paso_dom, 4)} (f={val_actual})"]
        filas_traza: List[Dict[str, Any]] = []
        convergencia: List[Dict[str, float]] = []
        condicion_fin = "Límite de iteraciones"

        while paso < cfg.max_iteraciones_hc:
            paso += 1
            origen_str = f"x={round(d_min + idx_actual * paso_dom, 4)} ({round(val_actual, 4)})"
            candidatos: List[Tuple[int, float]] = []
            for d in (-1, 1):
                ni = idx_actual + d
                if 0 <= ni < n_pts:
                    candidatos.append((ni, valores[ni]))
                    evaluaciones += 1

            vecinos_str = ", ".join(
                f"x={round(d_min + i * paso_dom, 4)}:{round(v, 4)}" for i, v in candidatos
            )
            if not candidatos:
                condicion_fin = "Sin vecinos disponibles"
                break

            mejor_cand_idx, mejor_cand_val = (
                max(candidatos, key=lambda item: item[1])
                if maximizar
                else min(candidatos, key=lambda item: item[1])
            )

            if _es_mejor(mejor_cand_val, val_actual):
                tipo_mov = "mejora"
                idx_actual, val_actual = mejor_cand_idx, mejor_cand_val
                laterales_seg = 0
                if _es_mejor(val_actual, mejor_val_global):
                    mejor_val_global = val_actual
                    mejor_idx_global = idx_actual
                mov_str = f"-> x={round(d_min + idx_actual * paso_dom, 4)} ({round(val_actual, 4)})"
            elif cfg.permitir_laterales and mejor_cand_val == val_actual and laterales_seg < cfg.max_laterales:
                tipo_mov = "lateral"
                idx_actual, val_actual = mejor_cand_idx, mejor_cand_val
                laterales_seg += 1
                mov_str = f"-> x={round(d_min + idx_actual * paso_dom, 4)} ({round(val_actual, 4)})"
            else:
                if reinicios < cfg.num_reinicios_hc:
                    reinicios += 1
                    tipo_mov = "reinicio"
                    idx_actual = rng.randrange(n_pts)
                    val_actual = valores[idx_actual]
                    evaluaciones += 1
                    laterales_seg = 0
                    if _es_mejor(val_actual, mejor_val_global):
                        mejor_val_global = val_actual
                        mejor_idx_global = idx_actual
                    mov_str = f"Reinicio a x={round(d_min + idx_actual * paso_dom, 4)} ({round(val_actual, 4)})"
                else:
                    tipo_mov = "óptimo local"
                    mov_str = "Detenido (sin reinicios restantes)"
                    filas_traza.append(
                        {
                            "Paso": paso,
                            "Estado": origen_str,
                            "Vecinos evaluados": vecinos_str,
                            "Movimiento elegido": mov_str,
                            "Tipo (mejora/lateral/reinicio)": tipo_mov,
                            "Mejor valor conocido": round(mejor_val_global, 4),
                        }
                    )
                    convergencia.append({"Paso": paso, "Mejor": mejor_val_global, "Actual": val_actual})
                    condicion_fin = "Óptimo local / reinicios agotados"
                    break

            estados_eval.append(f"x={round(d_min + idx_actual * paso_dom, 4)} (f={val_actual})")
            filas_traza.append(
                {
                    "Paso": paso,
                    "Estado": origen_str,
                    "Vecinos evaluados": vecinos_str,
                    "Movimiento elegido": mov_str,
                    "Tipo (mejora/lateral/reinicio)": tipo_mov,
                    "Mejor valor conocido": round(mejor_val_global, 4),
                }
            )
            convergencia.append({"Paso": paso, "Mejor": mejor_val_global, "Actual": val_actual})

        columnas = [
            "Paso",
            "Estado",
            "Vecinos evaluados",
            "Movimiento elegido",
            "Tipo (mejora/lateral/reinicio)",
            "Mejor valor conocido",
        ]
        x_mejor = round(d_min + mejor_idx_global * paso_dom, 4)
        return ResultadoAlgoritmo(
            algoritmo="Hill Climbing",
            grupo="optimizacion",
            exito=True,
            orden_busqueda=estados_eval,
            tipo_orden_busqueda="Estados evaluados en paisaje discreto",
            nodos_expandidos=len(estados_eval),
            iteraciones=paso,
            evaluaciones_objetivo=evaluaciones,
            reinicios_realizados=reinicios,
            mejor_solucion_str=f"x = {x_mejor} (índice {mejor_idx_global}), f(x) = {round(mejor_val_global, 4)}",
            mejor_valor_objetivo=round(mejor_val_global, 6),
            historial_convergencia=convergencia,
            condicion_terminacion=condicion_fin,
            tabla_traza=pd.DataFrame(filas_traza, columns=columnas),
            notas_interpretacion="Adaptado al mismo paisaje discreto y función objetivo que el Algoritmo Genético.",
        )

    def _run_grafo_o_laberinto() -> ResultadoAlgoritmo:
        ent = _construir_entorno_busqueda(prob, cfg)
        es_lab = ent["es_laberinto"]
        inicio = ent["inicio"]
        objetivo = ent["objetivo"]
        vecinos_fn = ent["vecinos_fn"]
        h_fn = ent["heuristica_fn"]
        nodos_libres = ent["nodos_libres"]

        estado = inicio
        ruta_actual: List[str] = [estado]
        visitados_trayectoria: Set[str] = {estado}
        evaluaciones = 0
        laterales_seg = 0
        reinicios = 0
        paso = 0

        # En laberinto evaluamos proximidad (distancia al objetivo);
        # en grafo ponderado evaluamos los movimientos f(estado, vecino) directamente.
        valor_actual: Optional[float] = (
            h_fn(estado) if es_lab else None
        )
        mejor_val_global: Optional[float] = valor_actual
        mejor_ruta_global: List[str] = list(ruta_actual)

        estados_eval: List[str] = [estado]
        filas_traza: List[Dict[str, Any]] = []
        convergencia: List[Dict[str, float]] = []
        condicion_fin = "Límite de iteraciones alcanzado"
        objetivo_alcanzado = False

        while paso < cfg.max_iteraciones_hc:
            if objetivo and estado == objetivo:
                objetivo_alcanzado = True
                condicion_fin = "Objetivo alcanzado"
                break

            paso += 1
            origen = estado
            raw_vecinos = vecinos_fn(estado)
            candidatos: List[Tuple[str, float]] = []
            for vec, peso in raw_vecinos:
                if vec in visitados_trayectoria:
                    continue
                eval_v = h_fn(vec) if es_lab else peso
                candidatos.append((vec, eval_v))
                evaluaciones += 1

            vecinos_str = (
                ", ".join(f"{v}:{round(val, 4)}" for v, val in candidatos)
                if candidatos
                else "Sin vecinos no visitados"
            )

            if not candidatos:
                if reinicios < cfg.num_reinicios_hc and len(nodos_libres) > 1:
                    reinicios += 1
                    estado = rng.choice(nodos_libres)
                    ruta_actual = [estado]
                    visitados_trayectoria = {estado}
                    valor_actual = h_fn(estado) if es_lab else None
                    laterales_seg = 0
                    estados_eval.append(estado)
                    filas_traza.append(
                        {
                            "Paso": paso,
                            "Estado": origen,
                            "Vecinos evaluados": vecinos_str,
                            "Movimiento elegido": f"Reinicio en {estado}",
                            "Tipo (mejora/lateral/reinicio)": "reinicio",
                            "Mejor valor conocido": (
                                round(mejor_val_global, 4) if mejor_val_global is not None else "-"
                            ),
                        }
                    )
                    continue
                condicion_fin = "Sin vecinos disponibles / reinicios agotados"
                filas_traza.append(
                    {
                        "Paso": paso,
                        "Estado": origen,
                        "Vecinos evaluados": vecinos_str,
                        "Movimiento elegido": "Detenido",
                        "Tipo (mejora/lateral/reinicio)": "óptimo local",
                        "Mejor valor conocido": (
                            round(mejor_val_global, 4) if mejor_val_global is not None else "-"
                        ),
                    }
                )
                break

            mejor_vec, mejor_eval = (
                max(candidatos, key=lambda x: x[1])
                if maximizar
                else min(candidatos, key=lambda x: x[1])
            )

            # Primera transición en grafo ponderado o mejora estricta
            if valor_actual is None or _es_mejor(mejor_eval, valor_actual):
                tipo_mov = "mejora"
                estado = mejor_vec
                valor_actual = mejor_eval
                laterales_seg = 0
                ruta_actual.append(estado)
                visitados_trayectoria.add(estado)
                if mejor_val_global is None or _es_mejor(valor_actual, mejor_val_global):
                    mejor_val_global = valor_actual
                    mejor_ruta_global = list(ruta_actual)
                mov_str = f"{ruta_actual[-2]} -> {estado} (f={round(valor_actual, 4)})"
            elif cfg.permitir_laterales and mejor_eval == valor_actual and laterales_seg < cfg.max_laterales:
                tipo_mov = "lateral"
                estado = mejor_vec
                laterales_seg += 1
                ruta_actual.append(estado)
                visitados_trayectoria.add(estado)
                mov_str = f"{ruta_actual[-2]} -> {estado} (f={round(valor_actual, 4)})"
            else:
                if reinicios < cfg.num_reinicios_hc and len(nodos_libres) > 1:
                    reinicios += 1
                    tipo_mov = "reinicio"
                    nuevo_ini = rng.choice(nodos_libres)
                    estado_prev = estado
                    estado = nuevo_ini
                    ruta_actual = [estado]
                    visitados_trayectoria = {estado}
                    valor_actual = h_fn(estado) if es_lab else None
                    laterales_seg = 0
                    mov_str = f"De {estado_prev} reinicio a {estado}"
                else:
                    tipo_mov = "óptimo local"
                    mov_str = "Detenido en meseta u óptimo local"
                    filas_traza.append(
                        {
                            "Paso": paso,
                            "Estado": origen,
                            "Vecinos evaluados": vecinos_str,
                            "Movimiento elegido": mov_str,
                            "Tipo (mejora/lateral/reinicio)": tipo_mov,
                            "Mejor valor conocido": (
                                round(mejor_val_global, 4) if mejor_val_global is not None else "-"
                            ),
                        }
                    )
                    condicion_fin = (
                        "Meseta / óptimo local alcanzado"
                        if cfg.num_reinicios_hc == 0
                        else "Óptimo local / reinicios agotados"
                    )
                    break

            estados_eval.append(estado)
            filas_traza.append(
                {
                    "Paso": paso,
                    "Estado": origen,
                    "Vecinos evaluados": vecinos_str,
                    "Movimiento elegido": mov_str,
                    "Tipo (mejora/lateral/reinicio)": tipo_mov,
                    "Mejor valor conocido": (
                        round(mejor_val_global, 4) if mejor_val_global is not None else "-"
                    ),
                }
            )
            if mejor_val_global is not None:
                convergencia.append({"Paso": paso, "Mejor": mejor_val_global})

            if objetivo and estado == objetivo:
                objetivo_alcanzado = True
                mejor_ruta_global = list(ruta_actual)
                condicion_fin = "Objetivo alcanzado"
                break

        columnas = [
            "Paso",
            "Estado",
            "Vecinos evaluados",
            "Movimiento elegido",
            "Tipo (mejora/lateral/reinicio)",
            "Mejor valor conocido",
        ]
        exito_hc = objetivo_alcanzado if (es_lab or bool(objetivo)) else (mejor_val_global is not None)
        ruta_final = ruta_actual if objetivo_alcanzado else mejor_ruta_global
        coords = (
            [ent["parse_coord"](n) for n in ruta_final]
            if (es_lab and ruta_final)
            else []
        )

        return ResultadoAlgoritmo(
            algoritmo="Hill Climbing",
            grupo="optimizacion",
            exito=exito_hc,
            ruta=ruta_final,
            ruta_coords=coords,
            orden_busqueda=estados_eval,
            tipo_orden_busqueda="Secuencia de estados evaluados",
            longitud_camino=(len(ruta_final) - 1) if ruta_final else None,
            costo_total=None,  # Nunca confundir evaluación local f(u,v) con costo acumulado g(n)
            nodos_expandidos=len(estados_eval),
            iteraciones=paso,
            evaluaciones_objetivo=evaluaciones,
            reinicios_realizados=reinicios,
            mejor_solucion_str=(
                f"Trayectoria: {' -> '.join(ruta_final)} | Mejor f(u,v) = {round(mejor_val_global, 4)}"
                if mejor_val_global is not None
                else "Sin movimientos válidos"
            ),
            mejor_valor_objetivo=round(mejor_val_global, 6) if mejor_val_global is not None else None,
            historial_convergencia=convergencia,
            condicion_terminacion=condicion_fin,
            tabla_traza=pd.DataFrame(filas_traza, columns=columnas),
            notas_interpretacion=(
                "Evaluación local sobre transiciones f(u, v) (no es costo acumulado g(n))."
                if not es_lab
                else "Evaluación local mediante proximidad al objetivo en laberinto."
            ),
        )

    if prob.tipo_formato == "optimizacion":
        return _medir_ejecucion(_run_paisaje_optimizacion)
    return _medir_ejecucion(_run_grafo_o_laberinto)


# ==============================================================================
# 7. Algoritmo Genético (Sección 4.5 y 8.2)
# ==============================================================================
def ejecutar_algoritmo_genetico(prob: ProblemaValidado, cfg: ConfiguracionUsuario) -> ResultadoAlgoritmo:
    assert prob.datos_optimizacion is not None
    valores = prob.datos_optimizacion["valores_objetivo"]
    d_min = float(prob.datos_optimizacion["dominio"]["min"])
    paso_dom = float(prob.datos_optimizacion["dominio"]["paso"])
    n_pts = len(valores)
    maximizar = cfg.sentido_optimizacion == "maximizar"
    rng = random.Random(cfg.semilla)

    def _run() -> ResultadoAlgoritmo:
        tam = cfg.tamano_poblacion
        gens = cfg.num_generaciones
        poblacion = [rng.randrange(n_pts) for _ in range(tam)]
        evaluaciones = 0
        filas_traza: List[Dict[str, Any]] = []
        convergencia: List[Dict[str, float]] = []
        estados_eval: List[str] = []

        mejor_idx_global = poblacion[0]
        mejor_fit_global = valores[mejor_idx_global]
        sin_mejora = 0
        condicion_fin = "Máximo de generaciones alcanzado"

        def seleccionar(pop: List[int], fits: List[float]) -> int:
            if cfg.metodo_seleccion == "ruleta":
                min_f = min(fits)
                max_f = max(fits)
                if maximizar:
                    pesos = [(f - min_f) + 1e-6 for f in fits]
                else:
                    pesos = [(max_f - f) + 1e-6 for f in fits]
                return rng.choices(pop, weights=pesos, k=1)[0]
            # Torneo binario / k=3
            k = min(3, len(pop))
            muestra = rng.sample(list(zip(pop, fits)), k)
            ganador = max(muestra, key=lambda x: x[1]) if maximizar else min(muestra, key=lambda x: x[1])
            return ganador[0]

        for gen in range(1, gens + 1):
            fits = [valores[ind] for ind in poblacion]
            evaluaciones += len(poblacion)

            mejor_gen_idx, mejor_gen_fit = (
                max(zip(poblacion, fits), key=lambda x: x[1])
                if maximizar
                else min(zip(poblacion, fits), key=lambda x: x[1])
            )
            prom_fit = sum(fits) / len(fits)

            mejoro = (mejor_gen_fit > mejor_fit_global) if maximizar else (mejor_gen_fit < mejor_fit_global)
            if gen == 1 or mejoro:
                mejor_fit_global = mejor_gen_fit
                mejor_idx_global = mejor_gen_idx
                sin_mejora = 0
            else:
                sin_mejora += 1

            x_gen = round(d_min + mejor_gen_idx * paso_dom, 4)
            estados_eval.append(f"Gen {gen}: x={x_gen} (fit={round(mejor_gen_fit, 4)})")

            filas_traza.append(
                {
                    "Generación": gen,
                    "Mejor fitness": round(mejor_gen_fit, 4),
                    "Fitness promedio": round(prom_fit, 4),
                    "Tamaño de población": len(poblacion),
                    "Evaluaciones acumuladas": evaluaciones,
                }
            )
            convergencia.append(
                {
                    "Generación": gen,
                    "Mejor": mejor_fit_global,
                    "Mejor generación": mejor_gen_fit,
                    "Promedio": prom_fit,
                }
            )

            # Criterio temprano por convergencia prolongada si población ya colapsó en el óptimo
            if sin_mejora >= max(10, gens // 2) and len(set(poblacion)) == 1:
                condicion_fin = "Convergencia poblacional alcanzada"
                break

            # Elitismo (conservar al mejor individuo) + reproducción
            nueva_pop: List[int] = [mejor_idx_global]
            while len(nueva_pop) < tam:
                p1 = seleccionar(poblacion, fits)
                p2 = seleccionar(poblacion, fits)
                if rng.random() < cfg.prob_cruce:
                    alpha = rng.random()
                    h1 = int(round(alpha * p1 + (1.0 - alpha) * p2))
                    h2 = int(round((1.0 - alpha) * p1 + alpha * p2))
                else:
                    h1, h2 = p1, p2

                for h in (h1, h2):
                    if rng.random() < cfg.prob_mutacion:
                        # Mutación local (±1, ±2) o salto aleatorio para preservar exploración
                        delta = rng.choice([-2, -1, 1, 2])
                        h = max(0, min(n_pts - 1, h + delta))
                    nueva_pop.append(max(0, min(n_pts - 1, h)))
                    if len(nueva_pop) >= tam:
                        break
            poblacion = nueva_pop

        columnas = [
            "Generación",
            "Mejor fitness",
            "Fitness promedio",
            "Tamaño de población",
            "Evaluaciones acumuladas",
        ]
        x_mejor = round(d_min + mejor_idx_global * paso_dom, 4)
        return ResultadoAlgoritmo(
            algoritmo="Algoritmo Genético",
            grupo="optimizacion",
            exito=True,
            orden_busqueda=estados_eval,
            tipo_orden_busqueda="Mejor individuo evaluado por generación",
            nodos_expandidos=evaluaciones,
            iteraciones=len(filas_traza),
            evaluaciones_objetivo=evaluaciones,
            mejor_solucion_str=f"x = {x_mejor} (índice {mejor_idx_global}), fitness = {round(mejor_fit_global, 4)}",
            mejor_valor_objetivo=round(mejor_fit_global, 6),
            historial_convergencia=convergencia,
            condicion_terminacion=condicion_fin,
            tabla_traza=pd.DataFrame(filas_traza, columns=columnas),
            notas_interpretacion=(
                f"Codificación entera sobre índice [0, {n_pts - 1}] -> x en [{d_min}, "
                f"{round(d_min + (n_pts - 1) * paso_dom, 4)}], elitismo=1, selección={cfg.metodo_seleccion}."
            ),
        )

    return _medir_ejecucion(_run)


EJECUTORES = {
    "BFS": ejecutar_bfs,
    "DFS": ejecutar_dfs,
    "UCS": ejecutar_ucs,
    "Greedy Best-First Search": ejecutar_greedy,
    "A*": ejecutar_astar,
    "Hill Climbing": ejecutar_hill_climbing,
    "Algoritmo Genético": ejecutar_algoritmo_genetico,
}


def _registrar_condiciones(prob: ProblemaValidado, cfg: ConfiguracionUsuario) -> Dict[str, str]:
    """Toma una huella de la instancia y la configuración usadas en una ejecución."""
    instancia = repr((prob.tipo_formato, prob.adyacencia, prob.matriz, prob.datos_optimizacion))
    parametros = {
        k: v for k, v in vars(cfg).items() if k not in ("preguntas_respuestas", "advertencias", "errores")
    }
    return {
        "instancia": hashlib.sha256(instancia.encode("utf-8")).hexdigest()[:12],
        "objetivo": cfg.objetivo_usuario,
        "extremos": repr((cfg.nodo_inicio, cfg.nodo_objetivo, cfg.inicio_laberinto, cfg.objetivo_laberinto)),
        "parametros": repr(sorted(parametros.items())),
        "semilla": str(cfg.semilla),
    }


def ejecutar_experimento(
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
    algoritmos: List[str],
) -> Dict[str, ResultadoAlgoritmo]:
    """Ejecuta de manera independiente cada algoritmo seleccionado y retorna sus resultados aislados."""
    resultados: Dict[str, ResultadoAlgoritmo] = {}
    for alg in algoritmos:
        if alg in EJECUTORES:
            registro = _registrar_condiciones(prob, cfg)
            resultados[alg] = EJECUTORES[alg](prob, cfg)
            resultados[alg].condiciones_ejecucion = registro
    return resultados
