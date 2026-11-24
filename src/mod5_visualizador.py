"""
Módulo 5 (Parte B): Generación de representaciones gráficas individuales por algoritmo.
Responsabilidad:
- Dibujar grafos/árboles (dirigidos y no dirigidos) resaltando nodo inicial, objetivo,
  orden de búsqueda y ruta solución (o mensaje explícito "SIN CAMINO").
- Dibujar laberintos (matriz 0/1) resaltando celdas libres, obstáculos, celdas exploradas
  con su orden, inicio, meta y camino final (o "SIN CAMINO").
- Dibujar gráficas de convergencia y paisaje discreto para Hill Climbing y Algoritmo Genético.
"""

from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np

from src.mod1_2_validador import ProblemaValidado
from src.mod3_preguntas import ConfiguracionUsuario
from src.mod5_algoritmos import ResultadoAlgoritmo


def graficar_resultado_individual(
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
    res: ResultadoAlgoritmo,
) -> plt.Figure:
    """Despachador visual según formato del problema y tipo de algoritmo."""
    if prob.tipo_formato == "optimizacion":
        return _graficar_optimizacion_paisaje(prob, res)
    if prob.tipo_formato == "laberinto":
        return _graficar_laberinto(prob, cfg, res)
    return _graficar_grafo(prob, cfg, res)


def _graficar_grafo(
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
    res: ResultadoAlgoritmo,
) -> plt.Figure:
    G = nx.DiGraph() if cfg.es_dirigido else nx.Graph()
    for u in prob.nodos:
        G.add_node(u)

    etiquetas_aristas: Dict[Tuple[str, str], str] = {}
    for u, vecinos in prob.adyacencia.items():
        for v, w in vecinos.items():
            G.add_edge(u, v)
            if w is not None:
                if cfg.es_dirigido or (v, u) not in etiquetas_aristas:
                    etiquetas_aristas[(u, v)] = f"{w:g}"

    pos = nx.spring_layout(G, seed=42, k=1.4)
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=110)

    inicio = cfg.nodo_inicio
    objetivo = cfg.nodo_objetivo
    ruta = res.ruta or []
    aristas_ruta = set(zip(ruta[:-1], ruta[1:]))
    if not cfg.es_dirigido:
        aristas_ruta = aristas_ruta | {(v, u) for u, v in aristas_ruta}

    # Colores de nodos según rol en la búsqueda
    orden_limpio = [n for n in res.orden_busqueda if n in G.nodes]
    expandidos_set = set(orden_limpio)
    ruta_set = set(ruta)

    colores_nodos: List[str] = []
    for n in G.nodes:
        if n == inicio:
            colores_nodos.append("#2ecc71")  # Verde: inicio
        elif objetivo and n == objetivo:
            colores_nodos.append("#f39c12")  # Dorado: objetivo
        elif n in ruta_set:
            colores_nodos.append("#e74c3c")  # Rojo: ruta solución
        elif n in expandidos_set:
            colores_nodos.append("#85c1e9")  # Azul claro: explorado/expandido
        else:
            colores_nodos.append("#d5dbdb")  # Gris: no visitado

    aristas_normales = [e for e in G.edges if e not in aristas_ruta]
    aristas_resaltadas = [e for e in G.edges if e in aristas_ruta]

    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=aristas_normales,
        edge_color="#95a5a6",
        width=1.5,
        arrows=cfg.es_dirigido,
        arrowsize=16,
        ax=ax,
        connectionstyle="arc3,rad=0.08" if cfg.es_dirigido else "arc3,rad=0.0",
    )
    if aristas_resaltadas:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=aristas_resaltadas,
            edge_color="#c0392b",
            width=3.2,
            arrows=cfg.es_dirigido,
            arrowsize=20,
            ax=ax,
            connectionstyle="arc3,rad=0.08" if cfg.es_dirigido else "arc3,rad=0.0",
        )

    nx.draw_networkx_nodes(
        G, pos, node_color=colores_nodos, node_size=750, edgecolors="#2c3e50", linewidths=1.5, ax=ax
    )

    # Etiquetas con orden de visita y heurística si aplica
    orden_map: Dict[str, int] = {}
    for idx, n in enumerate(orden_limpio, start=1):
        if n not in orden_map:
            orden_map[n] = idx

    etiquetas_nodos: Dict[str, str] = {}
    for n in G.nodes:
        txt = n
        if n in orden_map:
            txt += f"\n#{orden_map[n]}"
        if cfg.heuristica_disponible and n in cfg.heuristica:
            txt += f" (h={cfg.heuristica[n]:g})"
        etiquetas_nodos[n] = txt

    nx.draw_networkx_labels(G, pos, labels=etiquetas_nodos, font_size=8.5, font_weight="bold", ax=ax)

    if etiquetas_aristas:
        nx.draw_networkx_edge_labels(
            G,
            pos,
            edge_labels=etiquetas_aristas,
            font_size=8,
            font_color="#34495e",
            label_pos=0.35 if cfg.es_dirigido else 0.5,
            ax=ax,
        )

    if not res.exito:
        ax.text(
            0.5,
            0.04,
            "SIN CAMINO HACIA EL OBJETIVO",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#c0392b", alpha=0.9),
        )

    leyenda = [
        mpatches.Patch(color="#2ecc71", label="Inicio"),
        mpatches.Patch(color="#f39c12", label="Objetivo"),
        mpatches.Patch(color="#e74c3c", label="Ruta / Trayectoria"),
        mpatches.Patch(color="#85c1e9", label="Explorado (#orden)"),
        mpatches.Patch(color="#d5dbdb", label="No visitado"),
    ]
    ax.legend(handles=leyenda, loc="upper left", fontsize=7.5, framealpha=0.9)
    ax.set_title(f"{res.algoritmo} — {res.condicion_terminacion}", fontsize=11, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    return fig


def _graficar_laberinto(
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
    res: ResultadoAlgoritmo,
) -> plt.Figure:
    assert prob.matriz is not None
    matriz = np.array(prob.matriz, dtype=float)
    filas, cols = matriz.shape

    # Mapa RGB personalizado
    img = np.ones((filas, cols, 3), dtype=float)
    img[matriz == 1] = [0.18, 0.22, 0.27]  # Pared oscura
    img[matriz == 0] = [0.97, 0.98, 0.99]  # Libre casi blanco

    # Celdas exploradas
    for idx, nodo in enumerate(res.orden_busqueda, start=1):
        limpio = nodo.strip("()")
        r_s, c_s = limpio.split(",")
        r, c = int(r_s.strip()), int(c_s.strip())
        if matriz[r, c] == 0:
            img[r, c] = [0.68, 0.85, 0.95]

    # Ruta solución
    for r, c in res.ruta_coords:
        img[r, c] = [0.91, 0.30, 0.24]

    if cfg.inicio_laberinto is not None:
        ir, ic = cfg.inicio_laberinto
        img[ir, ic] = [0.18, 0.80, 0.44]
    if cfg.objetivo_laberinto is not None:
        gr, gc = cfg.objetivo_laberinto
        img[gr, gc] = [0.95, 0.61, 0.07]

    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=110)
    ax.imshow(img, interpolation="nearest")

    # Cuadrícula
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, filas, 1), minor=True)
    ax.grid(which="minor", color="#7f8c8d", linestyle="-", linewidth=0.8)
    ax.set_xticks(range(cols))
    ax.set_yticks(range(filas))
    ax.tick_params(which="minor", bottom=False, left=False)

    # Trazar línea continua del camino si existe
    if len(res.ruta_coords) > 1:
        ys = [r for r, _ in res.ruta_coords]
        xs = [c for _, c in res.ruta_coords]
        ax.plot(xs, ys, color="#78281f", linewidth=2.5, marker="o", markersize=4)

    # Anotar orden de exploración si el laberinto es manejable visualmente
    if filas * cols <= 144:
        vistos_orden: Dict[Tuple[int, int], int] = {}
        for idx, nodo in enumerate(res.orden_busqueda, start=1):
            limpio = nodo.strip("()")
            r_s, c_s = limpio.split(",")
            coord = (int(r_s.strip()), int(c_s.strip()))
            if coord not in vistos_orden:
                vistos_orden[coord] = idx
        for (r, c), orden in vistos_orden.items():
            if (r, c) not in (cfg.inicio_laberinto, cfg.objetivo_laberinto):
                ax.text(c, r, str(orden), ha="center", va="center", fontsize=7.5, color="#1b2631")

    if cfg.inicio_laberinto is not None:
        ax.text(
            cfg.inicio_laberinto[1],
            cfg.inicio_laberinto[0],
            "I",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="white",
        )
    if cfg.objetivo_laberinto is not None:
        ax.text(
            cfg.objetivo_laberinto[1],
            cfg.objetivo_laberinto[0],
            "M",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="white",
        )

    if not res.exito:
        ax.text(
            0.5,
            0.03,
            "SIN CAMINO",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#c0392b", alpha=0.92),
        )

    leyenda = [
        mpatches.Patch(color="#2ecc71", label="Inicio (I)"),
        mpatches.Patch(color="#f39c12", label="Meta (M)"),
        mpatches.Patch(color="#e74c3c", label="Ruta"),
        mpatches.Patch(color="#add8e6", label="Explorado"),
        mpatches.Patch(color="#2e3845", label="Obstáculo (1)"),
    ]
    ax.legend(handles=leyenda, loc="upper right", bbox_to_anchor=(1.28, 1.0), fontsize=7.5)
    ax.set_title(f"{res.algoritmo} — {res.condicion_terminacion}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def _graficar_optimizacion_paisaje(
    prob: ProblemaValidado,
    res: ResultadoAlgoritmo,
) -> plt.Figure:
    assert prob.datos_optimizacion is not None
    valores = prob.datos_optimizacion["valores_objetivo"]
    d_min = float(prob.datos_optimizacion["dominio"]["min"])
    paso_dom = float(prob.datos_optimizacion["dominio"]["paso"])
    xs = [d_min + i * paso_dom for i in range(len(valores))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=110)

    # Panel 1: Paisaje discreto y mejor solución encontrada
    ax1.plot(xs, valores, marker="o", color="#2980b9", linewidth=2, label="Función objetivo f(x)")
    if res.mejor_valor_objetivo is not None:
        # Localizar el índice de la mejor solución
        mejor_x = None
        for i, val in enumerate(valores):
            if abs(val - res.mejor_valor_objetivo) < 1e-5 and f"índice {i}" in res.mejor_solucion_str:
                mejor_x = xs[i]
                break
        if mejor_x is not None:
            ax1.scatter(
                [mejor_x],
                [res.mejor_valor_objetivo],
                color="#e74c3c",
                s=130,
                zorder=5,
                label=f"Mejor: x={mejor_x:g}, f={res.mejor_valor_objetivo:g}",
            )
    ax1.set_title("Paisaje discreto y mejor solución", fontsize=10, fontweight="bold")
    ax1.set_xlabel("x (dominio)")
    ax1.set_ylabel("f(x)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=8)

    # Panel 2: Curva de convergencia
    if res.historial_convergencia:
        if "Generación" in res.historial_convergencia[0]:
            eje_x = [p["Generación"] for p in res.historial_convergencia]
            y_mejor = [p["Mejor"] for p in res.historial_convergencia]
            y_prom = [p["Promedio"] for p in res.historial_convergencia]
            ax2.plot(eje_x, y_mejor, color="#27ae60", linewidth=2.2, label="Mejor fitness")
            ax2.plot(eje_x, y_prom, color="#8e44ad", linestyle="--", linewidth=1.8, label="Fitness promedio")
            ax2.set_xlabel("Generación")
        else:
            eje_x = [p["Paso"] for p in res.historial_convergencia]
            y_mejor = [p["Mejor"] for p in res.historial_convergencia]
            ax2.plot(eje_x, y_mejor, color="#27ae60", linewidth=2.2, label="Mejor valor conocido")
            ax2.set_xlabel("Iteración")
        ax2.set_ylabel("Valor objetivo")
        ax2.legend(fontsize=8)
    ax2.set_title(f"Convergencia — {res.algoritmo}", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    return fig
