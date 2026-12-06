"""
Módulo 6: Comparación cuantitativa, validación de coherencia y conclusión automática.
Responsabilidad:
- Verificar condiciones coherentes de comparación (Sección 9.4): objetivo común,
  entradas equivalentes, configuración documentada, métricas consistentes y reproducibilidad.
- Evitar comparaciones directas inválidas (p. ej., costo acumulado g(n) vs evaluación local
  f(u,v) de Hill Climbing en grafos ponderados).
- Distinguir distancia mínima (pasos), costo mínimo, costo óptimo demostrado y
  coincidencias circunstanciales de algoritmos sin garantía de optimalidad (p. ej. DFS).
- Reconocer empates o ausencia de ganador único (Sección 9.6).
- Generar conclusión automática con la estructura obligatoria:
  Criterio prioritario -> Resultados medidos -> Algoritmo favorecido -> Justificación -> Empates y limitaciones.
"""

import base64
from dataclasses import dataclass, field
import io
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.mod1_2_validador import ProblemaValidado
from src.mod3_preguntas import ConfiguracionUsuario
from src.mod4_motor_experto import PlanExperimental
from src.mod5_visualizador import graficar_resultado_individual
from src.mod5_algoritmos import ResultadoAlgoritmo


@dataclass
class ResultadoComparacion:
    """Salida estructurada del Módulo 6."""

    comparacion_valida: bool
    grupo_comparado: str
    motivo_invalidez: str = ""
    condiciones_verificadas: List[Dict[str, str]] = field(default_factory=list)
    tabla_comparativa: pd.DataFrame = field(default_factory=pd.DataFrame)
    analisis_criterios: List[str] = field(default_factory=list)

    # Estructura obligatoria de conclusión (Sección 9.6)
    criterio_prioritario: str = ""
    resultados_medidos: str = ""
    algoritmo_favorecido: str = ""
    justificacion: str = ""
    empates_y_limitaciones: str = ""
    conclusion_completa: str = ""


def _df_a_markdown_seguro(df: pd.DataFrame) -> str:
    """Convierte un DataFrame a tabla Markdown sin depender obligatoriamente de tabulate."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        columnas = [str(c) for c in df.columns]
        encabezado = "| " + " | ".join(columnas) + " |"
        separador = "| " + " | ".join(["---"] * len(columnas)) + " |"
        filas_md = [
            "| " + " | ".join(str(val).replace("|", "\\|") for val in fila) + " |"
            for fila in df.itertuples(index=False, name=None)
        ]
        return "\n".join([encabezado, separador] + filas_md)


def _verificar_coherencia(
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
    resultados: Dict[str, ResultadoAlgoritmo],
) -> Dict[str, object]:
    """Evalúa las cinco condiciones mínimas de la Sección 9.4."""
    grupos = {res.grupo for res in resultados.values()}
    mismo_grupo = len(grupos) == 1
    grupo = next(iter(grupos)) if mismo_grupo else "mixto"

    registros = [res.condiciones_ejecucion for res in resultados.values()]
    registrados = all(registros)

    def _iguales(clave: str) -> bool:
        return registrados and len({r[clave] for r in registros}) == 1

    if grupo == "busqueda_caminos":
        metricas_completas = all(
            r.nodos_expandidos > 0 and (not r.exito or (r.costo_total is not None and r.longitud_camino is not None))
            for r in resultados.values()
        )
        detalle_metricas = "pasos (aristas), costo g(n), nodos expandidos, tiempo (ms) y memoria (KB)"
    else:
        metricas_completas = all(r.evaluaciones_objetivo > 0 or r.iteraciones > 0 for r in resultados.values())
        detalle_metricas = "valor objetivo, iteraciones/generaciones, evaluaciones y tiempo (ms)"

    comprobaciones = [
        (
            "Objetivo común",
            mismo_grupo and _iguales("objetivo") and _iguales("extremos"),
            f"Grupos: {sorted(grupos)}; objetivo '{cfg.criterio_comparacion}' con los mismos extremos.",
        ),
        (
            "Entradas equivalentes",
            _iguales("instancia") and _iguales("extremos"),
            "Huella de instancia: "
            + ", ".join(sorted({r.get("instancia", "sin registro") for r in registros})),
        ),
        (
            "Configuración documentada",
            _iguales("parametros") and bool(cfg.preguntas_respuestas),
            f"Parámetros idénticos entre ejecuciones; {len(cfg.preguntas_respuestas)} respuestas del Módulo 3.",
        ),
        ("Métricas consistentes", mismo_grupo and metricas_completas, f"Métricas: {detalle_metricas}."),
        (
            "Reproducibilidad",
            _iguales("semilla") and _iguales("parametros"),
            "Semilla registrada: " + ", ".join(sorted({r.get("semilla", "sin registro") for r in registros})),
        ),
    ]
    condiciones = [
        {"Condición": nombre, "Estado": "Cumple" if ok else "No cumple", "Detalle": detalle}
        for nombre, ok, detalle in comprobaciones
    ]

    fallidas = [nombre for nombre, ok, _ in comprobaciones if not ok]
    motivo = ""
    if not mismo_grupo:
        motivo = (
            "No es válido comparar directamente métricas de búsqueda de caminos (costo acumulado g(n)) "
            "con optimización local/evolutiva (evaluación local f(u,v) o fitness) en una misma tabla."
        )
    elif fallidas:
        motivo = f"Las ejecuciones no cumplen: {', '.join(fallidas)}."
    return {
        "valida": not fallidas,
        "grupo": grupo,
        "motivo": motivo,
        "condiciones": condiciones,
    }


def comparar_resultados(
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
    plan: PlanExperimental,
    resultados: Dict[str, ResultadoAlgoritmo],
) -> ResultadoComparacion:
    """Construye la tabla comparativa, análisis de criterios y conclusión automática."""
    if not resultados:
        return ResultadoComparacion(
            comparacion_valida=False,
            grupo_comparado="ninguno",
            motivo_invalidez="No hay algoritmos ejecutados para comparar.",
        )

    coherencia = _verificar_coherencia(prob, cfg, resultados)
    if not coherencia["valida"]:
        return ResultadoComparacion(
            comparacion_valida=False,
            grupo_comparado=str(coherencia["grupo"]),
            motivo_invalidez=str(coherencia["motivo"]),
            condiciones_verificadas=coherencia["condiciones"],  # type: ignore[arg-type]
        )

    grupo = str(coherencia["grupo"])
    if grupo == "busqueda_caminos":
        return _comparar_busqueda_caminos(prob, cfg, plan, resultados, coherencia["condiciones"])  # type: ignore[arg-type]
    return _comparar_optimizacion(prob, cfg, plan, resultados, coherencia["condiciones"])  # type: ignore[arg-type]


def _comparar_busqueda_caminos(
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
    plan: PlanExperimental,
    resultados: Dict[str, ResultadoAlgoritmo],
    condiciones: List[Dict[str, str]],
) -> ResultadoComparacion:
    filas = []
    for alg, res in resultados.items():
        filas.append(
            {
                "Algoritmo": alg,
                "Éxito": "Sí" if res.exito else "No (Sin camino)",
                "Ruta encontrada": res.mejor_solucion_str,
                "Longitud (pasos)": res.longitud_camino if res.longitud_camino is not None else "-",
                "Costo total": round(res.costo_total, 4) if res.costo_total is not None else "-",
                "Nodos expandidos": res.nodos_expandidos,
                "Tiempo (ms)": res.tiempo_ms,
                "Memoria pico (KB)": res.memoria_pico_kb,
                "Terminación": res.condicion_terminacion,
            }
        )
    df = pd.DataFrame(filas)

    exitosos = [r for r in resultados.values() if r.exito]
    analisis: List[str] = []
    criterio_prio = plan.criterio_principal or cfg.criterio_comparacion

    if not exitosos:
        resultados_str = "; ".join(
            f"{r.algoritmo}: Sin camino ({r.nodos_expandidos} nodos expandidos, {r.tiempo_ms} ms)"
            for r in resultados.values()
        )
        favorecido = "Ninguno (Sin solución válida)"
        justificacion = (
            "Ningún algoritmo encontró una ruta entre el nodo inicial y el objetivo porque "
            "no existe conectividad válida en la instancia evaluada."
        )
        limitaciones = (
            "Todos los algoritmos empatan en ausencia de solución. En problemas pequeños las diferencias "
            "en milisegundos son sensibles al entorno de ejecución."
        )
        analisis.append("No existe camino válido entre origen y destino; se demuestra inalcanzabilidad.")
    else:
        min_pasos = min(r.longitud_camino for r in exitosos if r.longitud_camino is not None)
        algs_min_pasos = [r.algoritmo for r in exitosos if r.longitud_camino == min_pasos]

        min_costo = min(r.costo_total for r in exitosos if r.costo_total is not None)
        algs_min_costo = [r.algoritmo for r in exitosos if r.costo_total == min_costo]

        min_exp = min(r.nodos_expandidos for r in exitosos)
        algs_min_exp = [r.algoritmo for r in exitosos if r.nodos_expandidos == min_exp]

        analisis.append(
            f"Distancia mínima (menor número de pasos): {min_pasos} pasos, alcanzada por {', '.join(algs_min_pasos)}."
        )
        analisis.append(
            f"Costo mínimo entre las alternativas ejecutadas: {round(min_costo, 4)}, logrado por {', '.join(algs_min_costo)}."
        )

        evidencia_optimo = []
        if "UCS" in resultados and resultados["UCS"].exito and prob.costos_no_negativos:
            evidencia_optimo.append("UCS (costos no negativos)")
        if "A*" in resultados and resultados["A*"].exito and prob.costos_no_negativos:
            evidencia_optimo.append("A* (sujeto a admisibilidad de h(n))")
        if evidencia_optimo:
            analisis.append(
                f"Costo óptimo demostrado: {round(min_costo, 4)} mediante {', '.join(evidencia_optimo)}."
            )
        else:
            analisis.append(
                "Costo óptimo no demostrado matemáticamente: ninguno de los algoritmos ejecutados "
                "garantiza optimalidad en costo ponderado (BFS/DFS ignoran pesos y Greedy ignora g(n))."
            )

        if len(set(algs_min_pasos) ^ set(algs_min_costo)) > 0:
            analisis.append(
                "Contraste clave: la ruta con menor número de pasos NO coincide con la de menor costo total "
                "en todos los algoritmos."
            )

        if any(a in resultados for a in ("Greedy Best-First Search", "A*")):
            analisis.append(
                f"Uso de heurística ({cfg.fuente_heuristica}): menor expansión observada = {min_exp} "
                f"nodos ({', '.join(algs_min_exp)})."
            )

        notas_circunstanciales: List[str] = []

        # Sin garantía de costo (pesos negativos o sin costos ni supuesto unitario) el plan compara pasos.
        costo_no_aplicable = cfg.objetivo_usuario == "costo_minimo" and (
            not prob.costos_no_negativos
            or (
                prob.tipo_formato == "grafo_simple"
                and not cfg.asumir_costo_unitario
            )
        )

        if cfg.objetivo_usuario == "pocos_pasos" or costo_no_aplicable:
            # En distancia mínima (aristas), BFS garantiza optimalidad; DFS puede igualar pasos por orden de vecinos.
            garantizan_pasos = {"BFS"}
            if not prob.tiene_costos_explicitos or prob.tipo_formato == "laberinto":
                garantizan_pasos.add("UCS")
            candidatos = [r for r in exitosos if r.longitud_camino == min_pasos]
            con_garantia = [r for r in candidatos if r.algoritmo in garantizan_pasos]

            if con_garantia:
                con_garantia.sort(key=lambda r: (r.nodos_expandidos, r.tiempo_ms))
                mejor = con_garantia[0]
                favorecidos = [
                    r.algoritmo
                    for r in con_garantia
                    if r.nodos_expandidos == mejor.nodos_expandidos
                ]
                sin_garantia_misma_dist = [
                    r for r in candidatos if r.algoritmo not in garantizan_pasos
                ]
                for r_sg in sin_garantia_misma_dist:
                    if r_sg.nodos_expandidos < mejor.nodos_expandidos:
                        notas_circunstanciales.append(
                            f"{r_sg.algoritmo} igualó la distancia mínima ({min_pasos} pasos) con menos "
                            f"expansiones ({r_sg.nodos_expandidos} vs {mejor.nodos_expandidos}), pero de forma "
                            "circunstancial según el orden de vecinos en la lista de adyacencia (sin garantía general)."
                        )
                    else:
                        notas_circunstanciales.append(
                            f"{r_sg.algoritmo} también alcanzó {min_pasos} pasos, aunque sin garantía metodológica."
                        )
                razon_criterio = (
                    f"garantizar la distancia mínima ({min_pasos} pasos) con {mejor.nodos_expandidos} nodos expandidos"
                )
            else:
                candidatos.sort(key=lambda r: (r.nodos_expandidos, r.tiempo_ms))
                favorecidos = [
                    r.algoritmo
                    for r in candidatos
                    if r.nodos_expandidos == candidatos[0].nodos_expandidos
                ]
                razon_criterio = (
                    f"menor longitud observada ({min_pasos} pasos) y {candidatos[0].nodos_expandidos} nodos expandidos"
                )

        elif cfg.objetivo_usuario == "costo_minimo":
            # En costo mínimo, priorizar algoritmos con garantía metodológica (UCS, A*) cuando alcanzan min_costo.
            garantizan_costo = set()
            if prob.costos_no_negativos:
                garantizan_costo.update(["UCS", "A*"])
            candidatos = [r for r in exitosos if r.costo_total == min_costo]
            con_garantia = [r for r in candidatos if r.algoritmo in garantizan_costo]

            if con_garantia:
                con_garantia.sort(key=lambda r: (r.nodos_expandidos, r.tiempo_ms))
                mejor = con_garantia[0]
                favorecidos = [
                    r.algoritmo
                    for r in con_garantia
                    if r.nodos_expandidos == mejor.nodos_expandidos
                ]
                sin_garantia_mismo_costo = [
                    r for r in candidatos if r.algoritmo not in garantizan_costo
                ]
                for r_sg in sin_garantia_mismo_costo:
                    if r_sg.nodos_expandidos < mejor.nodos_expandidos:
                        notas_circunstanciales.append(
                            f"{r_sg.algoritmo} coincidió en el costo mínimo ({round(min_costo, 4)}) con menos "
                            f"expansiones ({r_sg.nodos_expandidos} vs {mejor.nodos_expandidos}), pero sin considerar "
                            "pesos ni demostrar optimalidad (resultado dependiente del orden de exploración)."
                        )
                    else:
                        notas_circunstanciales.append(
                            f"{r_sg.algoritmo} también obtuvo costo {round(min_costo, 4)} de manera incidental."
                        )
                razon_criterio = (
                    f"demostrar el costo mínimo ({round(min_costo, 4)}) con {mejor.nodos_expandidos} nodos expandidos"
                )
            else:
                candidatos.sort(key=lambda r: (r.nodos_expandidos, r.tiempo_ms))
                favorecidos = [
                    r.algoritmo
                    for r in candidatos
                    if r.nodos_expandidos == candidatos[0].nodos_expandidos
                ]
                razon_criterio = (
                    f"menor costo observado ({round(min_costo, 4)}) y {candidatos[0].nodos_expandidos} nodos expandidos"
                )

        else:  # exploracion_heuristica / exploracion_comparada
            candidatos = sorted(
                exitosos,
                key=lambda r: (
                    r.nodos_expandidos,
                    r.costo_total if r.costo_total is not None else float("inf"),
                ),
            )
            favorecidos = [
                r.algoritmo
                for r in candidatos
                if r.nodos_expandidos == candidatos[0].nodos_expandidos
                and r.costo_total == candidatos[0].costo_total
            ]
            razon_criterio = (
                f"menor cantidad de nodos expandidos ({candidatos[0].nodos_expandidos}) "
                f"con costo {round(candidatos[0].costo_total or 0.0, 4)}"
            )

        favorecido = (
            f"Empate entre {' y '.join(favorecidos)}" if len(favorecidos) > 1 else favorecidos[0]
        )

        resultados_str = "; ".join(
            f"{r.algoritmo}: pasos={r.longitud_camino}, costo={round(r.costo_total, 4) if r.costo_total is not None else '-'}, "
            f"expandidos={r.nodos_expandidos}, tiempo={r.tiempo_ms} ms"
            for r in resultados.values()
        )
        justificacion = (
            f"Bajo el criterio prioritario '{criterio_prio}', destaca {favorecido} al {razon_criterio}."
        )

        notas_lim: List[str] = list(notas_circunstanciales)
        if len(favorecidos) > 1:
            notas_lim.append(
                f"Se presentó empate en las métricas principales entre {' y '.join(favorecidos)}."
            )
        if len(algs_min_costo) > 1 or len(algs_min_pasos) > 1:
            notas_lim.append(
                "Distintos algoritmos pueden empatar en calidad de ruta y diferenciarse en garantía de optimalidad o nodos expandidos."
            )
        if not prob.tiene_costos_explicitos and prob.tipo_formato != "laberinto":
            notas_lim.append(
                "Al no existir pesos explícitos en el JSON, el costo en UCS refleja el supuesto unitario (=1)."
            )
        notas_lim.append(
            "En instancias pequeñas, las diferencias en tiempo de ejecución (ms) están influenciadas por "
            "sobrecarga del sistema y no deben interpretarse como ventaja asintótica por sí solas."
        )
        limitaciones = " ".join(notas_lim)

    conclusion = (
        f"**Criterio prioritario:** {criterio_prio}\n\n"
        f"**Resultados medidos:** {resultados_str}\n\n"
        f"**Algoritmo favorecido:** {favorecido}\n\n"
        f"**Justificación:** {justificacion}\n\n"
        f"**Empates y limitaciones del hallazgo:** {limitaciones}"
    )

    return ResultadoComparacion(
        comparacion_valida=True,
        grupo_comparado="busqueda_caminos",
        condiciones_verificadas=condiciones,
        tabla_comparativa=df,
        analisis_criterios=analisis,
        criterio_prioritario=criterio_prio,
        resultados_medidos=resultados_str,
        algoritmo_favorecido=favorecido,
        justificacion=justificacion,
        empates_y_limitaciones=limitaciones,
        conclusion_completa=conclusion,
    )


def _comparar_optimizacion(
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
    plan: PlanExperimental,
    resultados: Dict[str, ResultadoAlgoritmo],
    condiciones: List[Dict[str, str]],
) -> ResultadoComparacion:
    maximizar = cfg.sentido_optimizacion == "maximizar"
    filas = []
    for alg, res in resultados.items():
        filas.append(
            {
                "Algoritmo": alg,
                "Mejor solución": res.mejor_solucion_str,
                "Valor objetivo (fitness)": (
                    round(res.mejor_valor_objetivo, 4) if res.mejor_valor_objetivo is not None else "-"
                ),
                "Iteraciones / Generaciones": res.iteraciones,
                "Evaluaciones función objetivo": res.evaluaciones_objetivo,
                "Reinicios": res.reinicios_realizados if alg == "Hill Climbing" else "-",
                "Tiempo (ms)": res.tiempo_ms,
                "Memoria pico (KB)": res.memoria_pico_kb,
                "Terminación": res.condicion_terminacion,
            }
        )
    df = pd.DataFrame(filas)
    criterio_prio = plan.criterio_principal or f"Optimización ({cfg.sentido_optimizacion})"

    validos = [r for r in resultados.values() if r.mejor_valor_objetivo is not None]
    if not validos:
        return ResultadoComparacion(
            comparacion_valida=True,
            grupo_comparado="optimizacion",
            condiciones_verificadas=condiciones,
            tabla_comparativa=df,
            criterio_prioritario=criterio_prio,
            resultados_medidos="No se obtuvieron valores objetivo válidos.",
            algoritmo_favorecido="Ninguno",
            justificacion="No hubo transiciones o soluciones evaluables.",
            empates_y_limitaciones="Revise parámetros o valores del JSON.",
            conclusion_completa="No hubo resultados de optimización evaluables.",
        )

    mejor_val = (
        max(r.mejor_valor_objetivo for r in validos if r.mejor_valor_objetivo is not None)
        if maximizar
        else min(r.mejor_valor_objetivo for r in validos if r.mejor_valor_objetivo is not None)
    )
    empate_valor = [r for r in validos if r.mejor_valor_objetivo == mejor_val]
    empate_valor.sort(key=lambda r: (r.evaluaciones_objetivo, r.tiempo_ms))
    favorecidos = [
        r.algoritmo
        for r in empate_valor
        if r.evaluaciones_objetivo == empate_valor[0].evaluaciones_objetivo
    ]
    favorecido = (
        f"Empate entre {' y '.join(favorecidos)}" if len(favorecidos) > 1 else favorecidos[0]
    )

    resultados_str = "; ".join(
        f"{r.algoritmo}: valor={round(r.mejor_valor_objetivo, 4) if r.mejor_valor_objetivo is not None else '-'}, "
        f"evaluaciones={r.evaluaciones_objetivo}, iter/gen={r.iteraciones}, tiempo={r.tiempo_ms} ms"
        for r in validos
    )
    justificacion = (
        f"Al {cfg.sentido_optimizacion} la función objetivo, {favorecido} alcanzó el mejor valor "
        f"({round(mejor_val, 4)}) con {empate_valor[0].evaluaciones_objetivo} evaluaciones."
    )

    notas_lim: List[str] = []
    if len(empate_valor) > 1:
        notas_lim.append(
            f"{' y '.join(r.algoritmo for r in empate_valor)} empataron en el valor objetivo ({round(mejor_val, 4)}); "
            f"el desempate por menor esfuerzo computacional favorece al de menos evaluaciones."
        )
    if prob.tipo_formato != "optimizacion":
        notas_lim.append(
            "En grafos ponderados, Hill Climbing evalúa movimientos locales f(u,v) y puede quedar en óptimos locales."
        )
    else:
        notas_lim.append(
            "Tanto Hill Climbing como el Algoritmo Genético son métodos estocásticos dependientes de la semilla "
            f"({cfg.semilla}) y no demuestran exhaustivamente optimalidad global sin recorrer todo el dominio."
        )
    limitaciones = " ".join(notas_lim)

    analisis = [
        f"Mejor valor objetivo alcanzado ({cfg.sentido_optimizacion}): {round(mejor_val, 4)}.",
        f"Algoritmo(s) con mejor calidad: {', '.join(r.algoritmo for r in empate_valor)}.",
    ]

    conclusion = (
        f"**Criterio prioritario:** {criterio_prio}\n\n"
        f"**Resultados medidos:** {resultados_str}\n\n"
        f"**Algoritmo favorecido:** {favorecido}\n\n"
        f"**Justificación:** {justificacion}\n\n"
        f"**Empates y limitaciones del hallazgo:** {limitaciones}"
    )

    return ResultadoComparacion(
        comparacion_valida=True,
        grupo_comparado="optimizacion",
        condiciones_verificadas=condiciones,
        tabla_comparativa=df,
        analisis_criterios=analisis,
        criterio_prioritario=criterio_prio,
        resultados_medidos=resultados_str,
        algoritmo_favorecido=favorecido,
        justificacion=justificacion,
        empates_y_limitaciones=limitaciones,
        conclusion_completa=conclusion,
    )


def graficar_comparacion(
    comp: ResultadoComparacion,
    resultados: Dict[str, ResultadoAlgoritmo],
) -> Optional[plt.Figure]:
    """Genera gráficas comparativas de desempeño o convergencia según el grupo evaluado."""
    if not comp.comparacion_valida or not resultados:
        return None

    algs = list(resultados.keys())

    if comp.grupo_comparado == "busqueda_caminos":
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), dpi=110)

        costos = [resultados[a].costo_total if resultados[a].costo_total is not None else 0.0 for a in algs]
        pasos = [resultados[a].longitud_camino if resultados[a].longitud_camino is not None else 0 for a in algs]
        expandidos = [resultados[a].nodos_expandidos for a in algs]

        colores = ["#2980b9", "#27ae60", "#e67e22", "#8e44ad", "#c0392b"][: len(algs)]

        axes[0].bar(algs, costos, color=colores)
        axes[0].set_title("Costo total del camino", fontsize=10, fontweight="bold")
        axes[0].set_ylabel("Costo")
        axes[0].tick_params(axis="x", rotation=20)
        axes[0].grid(axis="y", linestyle="--", alpha=0.5)

        axes[1].bar(algs, pasos, color=colores)
        axes[1].set_title("Longitud (número de pasos)", fontsize=10, fontweight="bold")
        axes[1].set_ylabel("Pasos")
        axes[1].tick_params(axis="x", rotation=20)
        axes[1].grid(axis="y", linestyle="--", alpha=0.5)

        axes[2].bar(algs, expandidos, color=colores)
        axes[2].set_title("Nodos expandidos", fontsize=10, fontweight="bold")
        axes[2].set_ylabel("Nodos")
        axes[2].tick_params(axis="x", rotation=20)
        axes[2].grid(axis="y", linestyle="--", alpha=0.5)

        for ax in axes:
            for bar in ax.patches:
                h = bar.get_height()
                ax.annotate(
                    f"{h:g}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        fig.tight_layout()
        return fig

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=110)
    colores = ["#27ae60", "#2980b9", "#e67e22"][: len(algs)]

    evals = [resultados[a].evaluaciones_objetivo for a in algs]
    vals = [resultados[a].mejor_valor_objetivo or 0.0 for a in algs]

    x_pos = np.arange(len(algs))
    axes[0].bar(x_pos - 0.18, vals, width=0.35, color="#27ae60", label="Mejor valor")
    ax0_b = axes[0].twinx()
    ax0_b.bar(x_pos + 0.18, evals, width=0.35, color="#2980b9", alpha=0.75, label="Evaluaciones")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(algs)
    axes[0].set_ylabel("Mejor valor objetivo", color="#27ae60")
    ax0_b.set_ylabel("Evaluaciones de f(x)", color="#2980b9")
    axes[0].set_title("Calidad vs esfuerzo computacional", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    for idx, alg in enumerate(algs):
        hist = resultados[alg].historial_convergencia
        if hist:
            eje_x = list(range(1, len(hist) + 1))
            y = [p["Mejor"] for p in hist]
            axes[1].plot(eje_x, y, marker="o", markersize=3.5, linewidth=2, color=colores[idx], label=alg)
    axes[1].set_title("Curva de convergencia comparada", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Iteración / Generación")
    axes[1].set_ylabel("Mejor valor acumulado")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    return fig


def generar_reporte_markdown(
    nombre_archivo: str,
    prob: ProblemaValidado,
    cfg: ConfiguracionUsuario,
    plan: PlanExperimental,
    resultados: Dict[str, ResultadoAlgoritmo],
    comp: ResultadoComparacion,
) -> str:
    """Genera un reporte consolidado en Markdown con toda la evidencia del experimento."""
    lineas = [
        f"# Reporte Comparativo — {plan.nombre_experimento}",
        "",
        f"- **Archivo analizado:** `{nombre_archivo}`",
        f"- **Formato / Estructura:** `{prob.tipo_formato}` / `{prob.estructura}`",
        f"- **Pregunta experimental:** {plan.pregunta_experimental}",
        f"- **Hipótesis:** {plan.hipotesis}",
        f"- **Condiciones de optimalidad:** {plan.condiciones_optimalidad}",
        "",
        "## Reglas IF–THEN Activadas",
    ]
    for r in plan.reglas_activadas:
        lineas.append(f"- **{r.id_regla}:** SI `{r.condicion_if}` ENTONCES `{r.accion_then}` — *{r.justificacion}*")

    lineas.extend(["", "## Condiciones experimentales", ""])
    lineas.extend(f"- {c}" for c in plan.condiciones_comunes)
    lineas.extend(["", "### Parámetros y respuestas", ""])
    lineas.append(_df_a_markdown_seguro(pd.DataFrame(cfg.preguntas_respuestas)))
    if comp.condiciones_verificadas:
        lineas.extend(["", "### Verificación de comparabilidad", ""])
        lineas.append(_df_a_markdown_seguro(pd.DataFrame(comp.condiciones_verificadas)))

    lineas.extend(["", "## Métricas de evaluación", ""])
    lineas.extend(f"- {m}" for m in plan.metricas_comunes)

    lineas.extend(["", "## Tabla Comparativa", ""])
    if comp.comparacion_valida:
        lineas.append(_df_a_markdown_seguro(comp.tabla_comparativa))
        lineas.extend(["", *(f"- {p}" for p in comp.analisis_criterios)])
        figura = graficar_comparacion(comp, resultados)
        if figura is not None:
            lineas.extend(["", "## Gráficas de desempeño", "", _figura_a_markdown(figura, "Comparación")])
    else:
        lineas.append(f"Comparación bloqueada: {comp.motivo_invalidez}")

    lineas.extend(["", "## Ventajas y limitaciones", ""])
    for alg in resultados:
        ventaja, limitacion = VENTAJAS_LIMITACIONES[alg]
        lineas.append(f"- **{alg}.** Ventaja: {ventaja} Limitación: {limitacion}")

    lineas.extend(["", "## Conclusión Automática", "", comp.conclusion_completa or "Sin conclusión comparativa.", ""])

    lineas.append("## Resultados individuales por algoritmo")
    for alg, res in resultados.items():
        lineas.extend(
            [
                "",
                f"### {alg}",
                f"- **Condición de terminación:** {res.condicion_terminacion}",
                f"- **Solución / Ruta:** {res.mejor_solucion_str}",
                f"- **{res.tipo_orden_busqueda}:** `{' -> '.join(res.orden_busqueda)}`",
                f"- **Tiempo / Memoria:** {res.tiempo_ms} ms / {res.memoria_pico_kb} KB",
                "",
                _figura_a_markdown(graficar_resultado_individual(prob, cfg, res), alg),
                "",
                _df_a_markdown_seguro(res.tabla_traza),
            ]
        )
    return "\n".join(lineas)


def _figura_a_markdown(figura: plt.Figure, titulo: str) -> str:
    """Incrusta la figura como PNG en base64 para que el reporte sea un solo archivo."""
    memoria = io.BytesIO()
    figura.savefig(memoria, format="png", bbox_inches="tight")
    plt.close(figura)
    datos = base64.b64encode(memoria.getvalue()).decode("ascii")
    return f"![{titulo}](data:image/png;base64,{datos})"


VENTAJAS_LIMITACIONES = {
    "BFS": ("garantiza el mínimo de aristas.", "ignora los pesos y puede usar mucha memoria."),
    "DFS": ("mantiene una frontera reducida en muchos casos.", "no garantiza menos pasos ni menor costo."),
    "UCS": ("garantiza costo mínimo con pesos no negativos.", "no usa información del destino."),
    "Greedy Best-First Search": ("se orienta rápido al destino.", "no garantiza costo óptimo."),
    "A*": ("combina g(n) y h(n); óptimo con h admisible.", "depende de la calidad de la heurística."),
    "Hill Climbing": ("usa pocas evaluaciones por paso.", "puede detenerse en óptimos locales o mesetas."),
    "Algoritmo Genético": ("explora varias regiones a la vez.", "no garantiza el óptimo y requiere más evaluaciones."),
}
