"""
Módulos 1 y 2: Carga de archivos JSON, identificación estructural y validación.
Responsabilidades:
- Módulo 1: Recibir archivos .json subidos desde la GUI, conservar metadatos y
  capturar errores de sintaxis/codificación sin detener la aplicación.
- Módulo 2: Detectar formato (laberinto, lista simple, lista ponderada, esquema
  con heurística u optimización evolutiva), validar integridad, examinar reciprocidad
  y simetría, distinguir árbol de grafo, verificar costos no negativos y heurísticas,
  y determinar compatibilidad técnica explícita por algoritmo.
"""

from collections import deque
from dataclasses import dataclass, field
import json
from typing import Any, Dict, List, Optional, Set, Tuple


def _es_numero_valido(valor: Any) -> bool:
    """Verifica que valor sea int o float sin aceptar booleanos."""
    return isinstance(valor, (int, float)) and not isinstance(valor, bool)


@dataclass
class ArchivoCargado:
    """Contenedor estructurado del resultado del Módulo 1."""

    exito: bool
    nombre_archivo: str
    tamano_bytes: int
    contenido_crudo: str
    datos: Optional[Any]
    error_carga: Optional[str] = None


@dataclass
class ProblemaValidado:
    """Resumen completo de hechos y validaciones producido por el Módulo 2."""

    valido: bool
    errores: List[str] = field(default_factory=list)
    advertencias: List[str] = field(default_factory=list)

    # Identificación de formato y estructura
    tipo_formato: str = "invalido"
    estructura: str = "desconocido"  # arbol, grafo, laberinto, paisaje_optimizacion

    # Representación normalizada para grafos/árboles
    nodos: List[str] = field(default_factory=list)
    adyacencia: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    tiene_costos_explicitos: bool = False
    costos_no_negativos: bool = True
    costos_negativos_detalle: List[str] = field(default_factory=list)

    # Dirección, reciprocidad y topología
    dirigido_explicito: Optional[bool] = None
    es_reciproco: bool = False
    aristas_no_reciprocas: List[Tuple[str, str]] = field(default_factory=list)
    pesos_simetricos: bool = True
    pesos_asimetricos_detalle: List[str] = field(default_factory=list)
    tiene_autolazos: bool = False

    es_conexo_no_dirigido: bool = False
    tiene_ciclos_no_dirigido: bool = False
    es_arbol_no_dirigido: bool = False
    es_arbol_dirigido: bool = False
    raiz_dirigida: Optional[str] = None
    tiene_ciclos_dirigido: bool = False

    # Heurística
    tiene_heuristica: bool = False
    heuristica: Dict[str, float] = field(default_factory=dict)
    objetivo_heuristica: Optional[str] = None
    heuristica_completa: bool = False
    heuristica_no_negativa: bool = True

    # Laberinto
    matriz: Optional[List[List[int]]] = None
    filas: int = 0
    columnas: int = 0
    celdas_libres: int = 0

    # Optimización (Algoritmo Genético)
    datos_optimizacion: Optional[Dict[str, Any]] = None

    # Compatibilidad técnica por algoritmo y tabla de hechos para IA simbólica
    compatibilidad_tecnicas: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    hechos: Dict[str, Any] = field(default_factory=dict)


def cargar_desde_bytes(nombre_archivo: str, contenido_bytes: bytes) -> ArchivoCargado:
    """
    Módulo 1: Decodifica y parsea un archivo JSON recibido desde el componente de carga de la GUI.
    """
    tamano = len(contenido_bytes)

    if not nombre_archivo.lower().endswith(".json"):
        return ArchivoCargado(
            exito=False,
            nombre_archivo=nombre_archivo,
            tamano_bytes=tamano,
            contenido_crudo="",
            datos=None,
            error_carga=(
                f"Extensión no permitida en '{nombre_archivo}'. "
                "Debe cargar un archivo con extensión .json."
            ),
        )

    if tamano == 0:
        return ArchivoCargado(
            exito=False,
            nombre_archivo=nombre_archivo,
            tamano_bytes=0,
            contenido_crudo="",
            datos=None,
            error_carga="El archivo JSON está vacío (0 bytes).",
        )

    try:
        contenido_crudo = contenido_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        return ArchivoCargado(
            exito=False,
            nombre_archivo=nombre_archivo,
            tamano_bytes=tamano,
            contenido_crudo="",
            datos=None,
            error_carga=f"No fue posible decodificar el archivo como UTF-8: {exc}",
        )

    try:
        datos = json.loads(contenido_crudo)
    except json.JSONDecodeError as exc:
        return ArchivoCargado(
            exito=False,
            nombre_archivo=nombre_archivo,
            tamano_bytes=tamano,
            contenido_crudo=contenido_crudo,
            datos=None,
            error_carga=(
                f"JSON mal formado en línea {exc.lineno}, columna {exc.colno}: {exc.msg}. "
                "Corrija la sintaxis del archivo e intente nuevamente."
            ),
        )

    if not isinstance(datos, dict):
        return ArchivoCargado(
            exito=False,
            nombre_archivo=nombre_archivo,
            tamano_bytes=tamano,
            contenido_crudo=contenido_crudo,
            datos=None,
            error_carga=(
                "La raíz del archivo JSON debe ser un objeto ({...}) compatible con los "
                "formatos del manual (grafo/árbol, laberinto, grafo con heurística u optimización)."
            ),
        )

    return ArchivoCargado(
        exito=True,
        nombre_archivo=nombre_archivo,
        tamano_bytes=tamano,
        contenido_crudo=contenido_crudo,
        datos=datos,
        error_carga=None,
    )


def _analizar_topologia_grafo(
    nodos: List[str],
    adyacencia: Dict[str, Dict[str, Optional[float]]],
) -> Dict[str, Any]:
    """
    Analiza conectividad, ciclos (dirigidos y no dirigidos), autolazos y
    propiedades de árbol sobre el grafo ya validado sintácticamente.
    """
    n = len(nodos)
    if n == 0:
        return {
            "tiene_autolazos": False,
            "es_conexo_no_dirigido": False,
            "tiene_ciclos_no_dirigido": False,
            "es_arbol_no_dirigido": False,
            "tiene_ciclos_dirigido": False,
            "es_arbol_dirigido": False,
            "raiz_dirigida": None,
        }

    tiene_autolazos = any(u in vecinos for u, vecinos in adyacencia.items())

    undirected: Dict[str, Set[str]] = {u: set() for u in nodos}
    aristas_unicas: Set[Tuple[str, str]] = set()
    for u, vecinos in adyacencia.items():
        for v in vecinos:
            if u == v:
                continue
            undirected[u].add(v)
            undirected[v].add(u)
            par = (u, v) if u < v else (v, u)
            aristas_unicas.add(par)

    # Conectividad no dirigida con BFS
    visitados: Set[str] = set()
    cola = deque([nodos[0]])
    visitados.add(nodos[0])
    while cola:
        actual = cola.popleft()
        for nxt in undirected[actual]:
            if nxt not in visitados:
                visitados.add(nxt)
                cola.append(nxt)
    es_conexo_nd = len(visitados) == n

    # Detección de ciclos no dirigidos con DFS
    visitados_ciclo: Set[str] = set()
    tiene_ciclos_nd = tiene_autolazos

    def dfs_nd(raiz: str) -> bool:
        # Iterativo para no agotar la pila de recursión en grafos profundos.
        visitados_ciclo.add(raiz)
        pila: List[Tuple[str, Optional[str]]] = [(raiz, None)]
        while pila:
            u, padre = pila.pop()
            for v in undirected[u]:
                if v == padre:
                    continue
                if v in visitados_ciclo:
                    return True
                visitados_ciclo.add(v)
                pila.append((v, u))
        return False

    if not tiene_ciclos_nd:
        for nodo in nodos:
            if nodo not in visitados_ciclo:
                if dfs_nd(nodo):
                    tiene_ciclos_nd = True
                    break

    es_arbol_nd = es_conexo_nd and (not tiene_ciclos_nd) and (len(aristas_unicas) == n - 1)

    # Detección de ciclos dirigidos (0=no visitado, 1=en pila, 2=cerrado)
    estado: Dict[str, int] = {u: 0 for u in nodos}
    tiene_ciclos_d = tiene_autolazos

    def dfs_d(raiz: str) -> bool:
        estado[raiz] = 1
        pila = [(raiz, iter(adyacencia[raiz]))]
        while pila:
            u, pendientes = pila[-1]
            v = next(pendientes, None)
            if v is None:
                estado[u] = 2
                pila.pop()
            elif estado[v] == 1:
                return True
            elif estado[v] == 0:
                estado[v] = 1
                pila.append((v, iter(adyacencia[v])))
        return False

    if not tiene_ciclos_d:
        for nodo in nodos:
            if estado[nodo] == 0:
                if dfs_d(nodo):
                    tiene_ciclos_d = True
                    break

    # Árbol dirigido: 1 raíz con grado de entrada 0, resto con grado 1, sin ciclos y conexo desde raíz
    grado_entrada: Dict[str, int] = {u: 0 for u in nodos}
    for u, vecinos in adyacencia.items():
        for v in vecinos:
            grado_entrada[v] += 1

    raices = [u for u, g in grado_entrada.items() if g == 0]
    es_arbol_d = False
    raiz_dirigida = None
    if len(raices) == 1 and not tiene_ciclos_d:
        candidata = raices[0]
        if all(grado_entrada[u] == 1 for u in nodos if u != candidata):
            alcanzables: Set[str] = set()
            q = deque([candidata])
            alcanzables.add(candidata)
            while q:
                act = q.popleft()
                for nxt in adyacencia[act]:
                    if nxt not in alcanzables:
                        alcanzables.add(nxt)
                        q.append(nxt)
            if len(alcanzables) == n:
                es_arbol_d = True
                raiz_dirigida = candidata

    return {
        "tiene_autolazos": tiene_autolazos,
        "es_conexo_no_dirigido": es_conexo_nd,
        "tiene_ciclos_no_dirigido": tiene_ciclos_nd,
        "es_arbol_no_dirigido": es_arbol_nd,
        "tiene_ciclos_dirigido": tiene_ciclos_d,
        "es_arbol_dirigido": es_arbol_d,
        "raiz_dirigida": raiz_dirigida,
    }


def _evaluar_compatibilidad(prob: ProblemaValidado) -> Dict[str, Dict[str, Any]]:
    """
    Determina qué técnicas son técnicamente compatibles con los datos cargados
    y explica claramente por qué una técnica no puede ejecutarse si no procede.
    """
    comp: Dict[str, Dict[str, Any]] = {}

    if not prob.valido:
        for alg in [
            "BFS",
            "DFS",
            "UCS",
            "Greedy Best-First Search",
            "A*",
            "Hill Climbing",
            "Algoritmo Genético",
        ]:
            comp[alg] = {
                "compatible": False,
                "motivo": "El archivo presenta errores de validación que impiden la ejecución.",
                "requiere_parametros": [],
            }
        return comp

    if prob.tipo_formato == "optimizacion":
        for alg in ["BFS", "DFS", "UCS", "Greedy Best-First Search", "A*"]:
            comp[alg] = {
                "compatible": False,
                "motivo": (
                    "El JSON corresponde a un esquema de optimización discreta (paisaje_discreto), "
                    "no a una búsqueda de rutas entre nodos en un grafo o laberinto."
                ),
                "requiere_parametros": [],
            }
        comp["Algoritmo Genético"] = {
            "compatible": True,
            "motivo": "Esquema de optimización discreta válido con dominio y valores objetivo.",
            "requiere_parametros": ["sentido_optimizacion", "tamano_poblacion", "num_generaciones"],
        }
        comp["Hill Climbing"] = {
            "compatible": True,
            "motivo": (
                "Compatible si se adapta al mismo paisaje discreto usando vecindad "
                "(±paso) sobre la misma función objetivo para comparación controlada."
            ),
            "requiere_parametros": ["sentido_optimizacion", "max_iteraciones", "num_reinicios"],
        }
        return comp

    if prob.tipo_formato == "laberinto":
        comp["BFS"] = {
            "compatible": True,
            "motivo": "Laberinto válido; BFS encuentra el camino de menor número de pasos.",
            "requiere_parametros": ["inicio", "objetivo", "movimientos_laberinto"],
        }
        comp["DFS"] = {
            "compatible": True,
            "motivo": "Laberinto válido; DFS explora profundidad con control de visitados.",
            "requiere_parametros": ["inicio", "objetivo", "movimientos_laberinto"],
        }
        comp["UCS"] = {
            "compatible": True,
            "motivo": "Laberinto válido con costo no negativo por movimiento (unitario por defecto).",
            "requiere_parametros": ["inicio", "objetivo", "movimientos_laberinto", "costo_movimiento"],
        }
        comp["Greedy Best-First Search"] = {
            "compatible": True,
            "motivo": (
                "Compatible mediante distancia Manhattan (4 direcciones) o Euclidiana (8 direcciones) "
                "calculada desde las coordenadas de la matriz."
            ),
            "requiere_parametros": ["inicio", "objetivo", "movimientos_laberinto"],
        }
        comp["A*"] = {
            "compatible": True,
            "motivo": (
                "Compatible y óptimo con costos unitarios y heurística Manhattan admisible "
                "en movimientos ortogonales."
            ),
            "requiere_parametros": ["inicio", "objetivo", "movimientos_laberinto"],
        }
        comp["Hill Climbing"] = {
            "compatible": True,
            "motivo": (
                "Compatible sobre laberinto usando evaluación local de proximidad al objetivo "
                "(p. ej. distancia Manhattan) sujeta a óptimos locales."
            ),
            "requiere_parametros": ["inicio", "objetivo", "sentido_optimizacion", "permitir_laterales"],
        }
        comp["Algoritmo Genético"] = {
            "compatible": False,
            "motivo": (
                "El Algoritmo Genético está definido para el esquema de optimización discreta "
                "de la sección 4.5, no como buscador estándar sobre matriz de laberinto."
            ),
            "requiere_parametros": [],
        }
        return comp

    # Grafos y árboles
    comp["BFS"] = {
        "compatible": True,
        "motivo": "Compatible con cualquier grafo o árbol válido para búsqueda por niveles.",
        "requiere_parametros": ["inicio", "objetivo"],
    }
    comp["DFS"] = {
        "compatible": True,
        "motivo": "Compatible con cualquier grafo o árbol válido usando registro de visitados para evitar ciclos.",
        "requiere_parametros": ["inicio", "objetivo"],
    }

    if not prob.tiene_costos_explicitos:
        comp["UCS"] = {
            "compatible": True,
            "motivo": (
                "El grafo no tiene costos explícitos; UCS puede ejecutarse asumiendo costo unitario = 1 "
                "por arista (debe informarse explícitamente en pantalla)."
            ),
            "requiere_parametros": ["inicio", "objetivo", "asumir_costo_unitario"],
        }
    elif prob.costos_no_negativos:
        comp["UCS"] = {
            "compatible": True,
            "motivo": "Todos los costos de aristas son no negativos (>= 0).",
            "requiere_parametros": ["inicio", "objetivo"],
        }
    else:
        comp["UCS"] = {
            "compatible": False,
            "motivo": (
                "Incompatible: UCS requiere costos de arista no negativos (>= 0). "
                f"Se detectaron pesos negativos: {', '.join(prob.costos_negativos_detalle)}."
            ),
            "requiere_parametros": [],
        }

    if prob.tiene_heuristica and prob.heuristica_completa and prob.heuristica_no_negativa:
        comp["Greedy Best-First Search"] = {
            "compatible": True,
            "motivo": (
                f"Heurística h(n) completa disponible para el objetivo '{prob.objetivo_heuristica}'."
            ),
            "requiere_parametros": ["inicio", "objetivo"],
        }
        if prob.costos_no_negativos:
            comp["A*"] = {
                "compatible": True,
                "motivo": (
                    f"Costos no negativos y heurística h(n) disponible para '{prob.objetivo_heuristica}'."
                ),
                "requiere_parametros": ["inicio", "objetivo"],
            }
        else:
            comp["A*"] = {
                "compatible": False,
                "motivo": "Incompatible: A* requiere costos de arista no negativos (>= 0).",
                "requiere_parametros": [],
            }
    else:
        razon_h = (
            "No hay heurística h(n) definida en el JSON; en grafos generales no deben inventarse "
            "heurísticas automáticamente (puede cargarse una h(n) en el Módulo 3 si el usuario dispone de ella)."
        )
        comp["Greedy Best-First Search"] = {
            "compatible": False,
            "motivo": razon_h,
            "requiere_parametros": ["heuristica_usuario"],
        }
        comp["A*"] = {
            "compatible": False,
            "motivo": (
                razon_h
                if prob.costos_no_negativos
                else "Incompatible: costos negativos detectados y ausencia de heurística h(n)."
            ),
            "requiere_parametros": ["heuristica_usuario"],
        }

    if prob.tiene_costos_explicitos:
        comp["Hill Climbing"] = {
            "compatible": True,
            "motivo": (
                "Compatible: los valores numéricos de las transiciones se interpretan como "
                "evaluaciones locales del movimiento f(u, v), no como costo acumulado g(n)."
            ),
            "requiere_parametros": [
                "inicio",
                "sentido_optimizacion",
                "permitir_laterales",
                "max_iteraciones",
                "num_reinicios",
            ],
        }
    else:
        comp["Hill Climbing"] = {
            "compatible": False,
            "motivo": (
                "Incompatible: el grafo no posee valores numéricos en las transiciones "
                "para evaluar movimientos locales f(u, v)."
            ),
            "requiere_parametros": [],
        }

    comp["Algoritmo Genético"] = {
        "compatible": False,
        "motivo": (
            "El Algoritmo Genético opera sobre el esquema de optimización discreta (Sección 4.5), "
            "no directamente sobre listas de adyacencia de grafos."
        ),
        "requiere_parametros": [],
    }
    return comp


def _construir_hechos(prob: ProblemaValidado) -> Dict[str, Any]:
    """Genera el diccionario explícito de hechos usados por la base de reglas IF-THEN."""
    total_aristas = sum(len(v) for v in prob.adyacencia.values())
    return {
        "tipo_formato": prob.tipo_formato,
        "estructura": prob.estructura,
        "num_nodos": len(prob.nodos),
        "num_aristas_dirigidas": total_aristas,
        "tiene_costos_explicitos": prob.tiene_costos_explicitos,
        "costos_no_negativos": prob.costos_no_negativos,
        "dirigido_explicito": prob.dirigido_explicito,
        "es_reciproco": prob.es_reciproco,
        "pesos_simetricos": prob.pesos_simetricos,
        "es_conexo_no_dirigido": prob.es_conexo_no_dirigido,
        "tiene_ciclos_no_dirigido": prob.tiene_ciclos_no_dirigido,
        "tiene_ciclos_dirigido": prob.tiene_ciclos_dirigido,
        "es_arbol_no_dirigido": prob.es_arbol_no_dirigido,
        "es_arbol_dirigido": prob.es_arbol_dirigido,
        "raiz_dirigida": prob.raiz_dirigida,
        "tiene_heuristica": prob.tiene_heuristica,
        "objetivo_heuristica": prob.objetivo_heuristica,
        "filas_laberinto": prob.filas,
        "columnas_laberinto": prob.columnas,
        "celdas_libres": prob.celdas_libres,
    }


def validar_y_analizar(datos: Dict[str, Any]) -> ProblemaValidado:
    """
    Módulo 2: Detecta formato, valida integridad y construye los hechos simbólicos del problema.
    """
    prob = ProblemaValidado(valido=False)

    # ------------------------------------------------------------------
    # CASO 1: Laberinto como matriz (Sección 4.3)
    # ------------------------------------------------------------------
    if "laberinto" in datos:
        claves_extra = set(datos.keys()) - {"laberinto"}
        if claves_extra:
            prob.advertencias.append(
                f"Claves adicionales ignoradas en formato laberinto: {sorted(claves_extra)}."
            )
        matriz = datos["laberinto"]
        if not isinstance(matriz, list) or len(matriz) == 0:
            prob.errores.append("El campo 'laberinto' debe ser una matriz (lista de listas) no vacía.")
            prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
            return prob

        if not all(isinstance(fila, list) for fila in matriz):
            prob.errores.append("Todas las filas de 'laberinto' deben ser listas.")
            prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
            return prob

        longitudes = {len(fila) for fila in matriz}
        if len(longitudes) != 1 or 0 in longitudes:
            prob.errores.append(
                "Matriz de laberinto irregular o con filas vacías: todas las filas deben tener igual longitud > 0."
            )
            prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
            return prob

        libres = 0
        for r, fila in enumerate(matriz):
            for c, celda in enumerate(fila):
                if isinstance(celda, bool) or celda not in (0, 1):
                    prob.errores.append(
                        f"Celda inválida en ({r}, {c}): valor {celda!r}. Solo se permiten 0 (libre) o 1 (obstáculo)."
                    )
                elif celda == 0:
                    libres += 1

        if prob.errores:
            prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
            return prob

        if libres < 2:
            prob.errores.append(
                "El laberinto debe contener al menos 2 celdas libres (0) para definir inicio y objetivo."
            )
            prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
            return prob

        prob.valido = True
        prob.tipo_formato = "laberinto"
        prob.estructura = "laberinto"
        prob.matriz = [[int(v) for v in fila] for fila in matriz]
        prob.filas = len(matriz)
        prob.columnas = len(matriz[0])
        prob.celdas_libres = libres
        prob.tiene_costos_explicitos = False
        prob.costos_no_negativos = True
        prob.dirigido_explicito = False
        prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
        prob.hechos = _construir_hechos(prob)
        return prob

    # ------------------------------------------------------------------
    # CASO 2: Esquema de optimización para Algoritmo Genético (Sección 4.5)
    # ------------------------------------------------------------------
    if datos.get("tipo") == "optimizacion":
        prob.tipo_formato = "optimizacion"
        prob.estructura = "paisaje_optimizacion"
        dominio = datos.get("dominio")
        valores_obj = datos.get("valores_objetivo")
        problema_nombre = datos.get("problema", "paisaje_discreto")

        if not isinstance(dominio, dict):
            prob.errores.append("El campo 'dominio' debe ser un objeto con 'min', 'max' y 'paso'.")
        else:
            for clave in ("min", "max", "paso"):
                if clave not in dominio or not _es_numero_valido(dominio[clave]):
                    prob.errores.append(f"El campo dominio['{clave}'] es obligatorio y debe ser numérico.")
            if not prob.errores:
                if dominio["min"] >= dominio["max"]:
                    prob.errores.append("En 'dominio', 'min' debe ser estrictamente menor que 'max'.")
                if dominio["paso"] <= 0:
                    prob.errores.append("En 'dominio', 'paso' debe ser mayor que 0.")

        if not isinstance(valores_obj, list) or len(valores_obj) < 2:
            prob.errores.append("El campo 'valores_objetivo' debe ser una lista de al menos 2 valores numéricos.")
        else:
            for idx, v in enumerate(valores_obj):
                if not _es_numero_valido(v):
                    prob.errores.append(f"valores_objetivo[{idx}] = {v!r} no es un número válido.")

        if not prob.errores:
            d_min, d_max, paso = dominio["min"], dominio["max"], dominio["paso"]
            esperados = int(round((d_max - d_min) / paso)) + 1
            if esperados != len(valores_obj):
                prob.advertencias.append(
                    f"El dominio [{d_min}, {d_max}] con paso {paso} define {esperados} puntos, "
                    f"pero 'valores_objetivo' tiene {len(valores_obj)} elementos. "
                    "Se indexará por posición entera sobre 'valores_objetivo'."
                )
            prob.valido = True
            prob.datos_optimizacion = {
                "problema": problema_nombre,
                "dominio": dominio,
                "valores_objetivo": [float(v) for v in valores_obj],
            }

        prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
        prob.hechos = _construir_hechos(prob)
        return prob

    # ------------------------------------------------------------------
    # CASO 3: Grafos / árboles (simples, ponderados o ampliados con heurística)
    # ------------------------------------------------------------------
    dirigido_explicito: Optional[bool] = None
    objetivo_heuristica: Optional[str] = None
    heuristica_raw: Optional[Dict[str, Any]] = None
    tipo_declarado: Optional[str] = None

    if "grafo" in datos:
        if not isinstance(datos["grafo"], dict):
            prob.errores.append("El campo 'grafo' debe ser un objeto JSON con nodos como claves.")
            prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
            return prob

        tipo_declarado = datos.get("tipo")
        if tipo_declarado is not None and tipo_declarado not in ("grafo", "arbol"):
            prob.errores.append(
                f"El campo 'tipo' tiene valor inválido {tipo_declarado!r}; se esperaba 'grafo' o 'arbol'."
            )

        if "dirigido" in datos:
            if not isinstance(datos["dirigido"], bool):
                prob.errores.append("El campo 'dirigido' debe ser booleano (true o false).")
            else:
                dirigido_explicito = datos["dirigido"]

        if "objetivo_heuristica" in datos:
            if not isinstance(datos["objetivo_heuristica"], str) or not datos["objetivo_heuristica"]:
                prob.errores.append("El campo 'objetivo_heuristica' debe ser una cadena no vacía.")
            else:
                objetivo_heuristica = datos["objetivo_heuristica"]

        if "heuristica" in datos:
            if not isinstance(datos["heuristica"], dict):
                prob.errores.append("El campo 'heuristica' debe ser un objeto {nodo: valor_h}.")
            else:
                heuristica_raw = datos["heuristica"]

        grafo_raw = datos["grafo"]
        es_formato_ampliado = True
    else:
        grafo_raw = datos
        es_formato_ampliado = False

    if len(grafo_raw) == 0:
        prob.errores.append("El grafo o árbol está vacío: no contiene nodos.")
        prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
        return prob

    nodos_declarados = list(grafo_raw.keys())
    tipos_valores = set()
    for nodo, vecinos in grafo_raw.items():
        if not isinstance(nodo, str) or not nodo.strip():
            prob.errores.append(f"Nombre de nodo inválido: {nodo!r}. Debe ser texto no vacío.")
        if isinstance(vecinos, list):
            tipos_valores.add("list")
        elif isinstance(vecinos, dict):
            tipos_valores.add("dict")
        else:
            prob.errores.append(
                f"Las conexiones del nodo '{nodo}' deben ser una lista (sin costos) o un objeto (con costos)."
            )

    if len(tipos_valores) > 1:
        prob.errores.append(
            "Formato inconsistente: se mezclan listas simples y objetos ponderados en las adyacencias."
        )

    if prob.errores:
        prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
        return prob

    es_ponderado = "dict" in tipos_valores
    adyacencia: Dict[str, Dict[str, Optional[float]]] = {u: {} for u in nodos_declarados}
    costos_negativos: List[str] = []

    if not es_ponderado:
        for u, lista_v in grafo_raw.items():
            for v in lista_v:
                if not isinstance(v, str):
                    prob.errores.append(f"En nodo '{u}', el vecino {v!r} debe ser texto.")
                    continue
                if v not in grafo_raw:
                    prob.errores.append(
                        f"Referencia a nodo inexistente: '{u}' apunta a '{v}', pero '{v}' no está declarado."
                    )
                    continue
                if v in adyacencia[u]:
                    prob.advertencias.append(f"Arista duplicada ignorada: '{u}' -> '{v}'.")
                adyacencia[u][v] = None
    else:
        for u, dict_v in grafo_raw.items():
            for v, peso in dict_v.items():
                if not isinstance(v, str):
                    prob.errores.append(f"En nodo '{u}', la clave de vecino {v!r} debe ser texto.")
                    continue
                if v not in grafo_raw:
                    prob.errores.append(
                        f"Referencia a nodo inexistente: '{u}' apunta a '{v}', pero '{v}' no está declarado."
                    )
                    continue
                if not _es_numero_valido(peso):
                    prob.errores.append(
                        f"Peso inválido en arista '{u}' -> '{v}': {peso!r}. Debe ser numérico (int/float)."
                    )
                    continue
                peso_f = float(peso)
                if peso_f < 0:
                    costos_negativos.append(f"{u}->{v}={peso_f}")
                adyacencia[u][v] = peso_f

    if prob.errores:
        prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
        return prob

    heuristica_validada: Dict[str, float] = {}
    heuristica_completa = False
    heuristica_no_negativa = True

    if heuristica_raw is not None:
        for k, h_val in heuristica_raw.items():
            if k not in adyacencia:
                prob.errores.append(f"La heurística referencia un nodo inexistente: '{k}'.")
            elif not _es_numero_valido(h_val):
                prob.errores.append(f"Valor heurístico inválido para '{k}': {h_val!r}. Debe ser numérico.")
            else:
                h_f = float(h_val)
                if h_f < 0:
                    heuristica_no_negativa = False
                    prob.advertencias.append(
                        f"Se detectó heurística negativa h({k}) = {h_f}. Esto puede invalidar optimalidad en A*."
                    )
                heuristica_validada[k] = h_f

        faltantes = [n for n in nodos_declarados if n not in heuristica_validada]
        if faltantes:
            prob.errores.append(
                f"Heurística incompleta: faltan valores h(n) para los nodos {faltantes}."
            )
        else:
            heuristica_completa = True

        if objetivo_heuristica is not None:
            if objetivo_heuristica not in adyacencia:
                prob.errores.append(
                    f"El 'objetivo_heuristica' ('{objetivo_heuristica}') no existe en el grafo."
                )
            elif objetivo_heuristica in heuristica_validada and heuristica_validada[objetivo_heuristica] != 0:
                prob.advertencias.append(
                    f"Se recomienda que h({objetivo_heuristica}) = 0 en el objetivo, "
                    f"pero vale {heuristica_validada[objetivo_heuristica]}."
                )
        else:
            prob.advertencias.append(
                "Se incluyó 'heuristica' sin 'objetivo_heuristica'. Debe confirmar el nodo destino en el Módulo 3."
            )

    if prob.errores:
        prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
        return prob

    aristas_no_reciprocas: List[Tuple[str, str]] = []
    pesos_asimetricos: List[str] = []

    for u, vecinos in adyacencia.items():
        for v, w_uv in vecinos.items():
            if u not in adyacencia[v]:
                aristas_no_reciprocas.append((u, v))
            elif es_ponderado:
                w_vu = adyacencia[v][u]
                if w_uv != w_vu:
                    pesos_asimetricos.append(f"{u}->{v} ({w_uv}) vs {v}->{u} ({w_vu})")

    es_reciproco = len(aristas_no_reciprocas) == 0
    pesos_simetricos = len(pesos_asimetricos) == 0

    if dirigido_explicito is False and not es_reciproco:
        prob.errores.append(
            "El JSON declara 'dirigido': false, pero existen aristas sin reciprocidad: "
            f"{aristas_no_reciprocas[:5]}."
        )
    if dirigido_explicito is False and not pesos_simetricos:
        prob.advertencias.append(
            f"El grafo se declara no dirigido pero tiene pesos asimétricos: {pesos_asimetricos[:5]}."
        )

    if prob.errores:
        prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
        return prob

    topo = _analizar_topologia_grafo(nodos_declarados, adyacencia)

    if tipo_declarado == "arbol":
        if dirigido_explicito is True and not topo["es_arbol_dirigido"]:
            prob.errores.append(
                "El archivo se declara como 'tipo': 'arbol' y 'dirigido': true, pero no cumple con "
                "tener raíz única, relación padre-hijo sin ciclos y conectividad completa."
            )
        elif dirigido_explicito in (False, None) and not topo["es_arbol_no_dirigido"]:
            prob.errores.append(
                "El archivo se declara como 'tipo': 'arbol', pero no es un árbol válido "
                "(presenta ciclos o no es conexo)."
            )

    if prob.errores:
        prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
        return prob

    if es_formato_ampliado and heuristica_raw is not None:
        prob.tipo_formato = "grafo_heuristico"
    elif es_ponderado:
        prob.tipo_formato = "grafo_ponderado"
    else:
        prob.tipo_formato = "grafo_simple"

    if dirigido_explicito is True:
        prob.estructura = "arbol" if topo["es_arbol_dirigido"] else "grafo"
    elif dirigido_explicito is False:
        prob.estructura = "arbol" if topo["es_arbol_no_dirigido"] else "grafo"
    else:
        if es_reciproco and topo["es_arbol_no_dirigido"]:
            prob.estructura = "arbol"
        elif (not es_reciproco) and topo["es_arbol_dirigido"]:
            prob.estructura = "arbol"
        else:
            prob.estructura = "grafo"

    if not es_reciproco and dirigido_explicito is None:
        prob.advertencias.append(
            "Se detectaron aristas no recíprocas sin campo 'dirigido'; "
            "el grafo parece dirigido. Se confirmará la intención en el Módulo 3."
        )
    elif es_reciproco and dirigido_explicito is None:
        prob.advertencias.append(
            "Todas las aristas son recíprocas y no se especificó 'dirigido'. "
            "Puede interpretarse como no dirigido (o dirigido simétrico); se confirmará en el Módulo 3."
        )

    prob.valido = True
    prob.nodos = nodos_declarados
    prob.adyacencia = adyacencia
    prob.tiene_costos_explicitos = es_ponderado
    prob.costos_no_negativos = len(costos_negativos) == 0
    prob.costos_negativos_detalle = costos_negativos
    prob.dirigido_explicito = dirigido_explicito
    prob.es_reciproco = es_reciproco
    prob.aristas_no_reciprocas = aristas_no_reciprocas
    prob.pesos_simetricos = pesos_simetricos
    prob.pesos_asimetricos_detalle = pesos_asimetricos

    prob.tiene_autolazos = topo["tiene_autolazos"]
    prob.es_conexo_no_dirigido = topo["es_conexo_no_dirigido"]
    prob.tiene_ciclos_no_dirigido = topo["tiene_ciclos_no_dirigido"]
    prob.es_arbol_no_dirigido = topo["es_arbol_no_dirigido"]
    prob.es_arbol_dirigido = topo["es_arbol_dirigido"]
    prob.raiz_dirigida = topo["raiz_dirigida"]
    prob.tiene_ciclos_dirigido = topo["tiene_ciclos_dirigido"]

    prob.tiene_heuristica = heuristica_raw is not None and heuristica_completa
    prob.heuristica = heuristica_validada
    prob.objetivo_heuristica = objetivo_heuristica
    prob.heuristica_completa = heuristica_completa
    prob.heuristica_no_negativa = heuristica_no_negativa

    prob.compatibilidad_tecnicas = _evaluar_compatibilidad(prob)
    prob.hechos = _construir_hechos(prob)
    return prob
