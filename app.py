"""
Interfaz Gráfica Principal en Streamlit — Sistema Experto de IA Simbólica
para Selección, Ejecución y Comparación de Algoritmos de Búsqueda y Optimización.

Flujo obligatorio de 6 módulos:
1. Carga de archivos JSON (mediante componente de subida sin rutas escritas a mano).
2. Identificación, análisis estructural y validación.
3. Preguntas contextuales dinámicas y progresivas.
4. Inferencia simbólica con reglas IF-THEN explícitas y diseño experimental.
5. Ejecución aislada, trazas paso a paso y visualizaciones individuales.
6. Comparación cuantitativa coherente y conclusión automática fundamentada.
"""

import hashlib
from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.mod1_2_validador import (
    ArchivoCargado,
    ProblemaValidado,
    cargar_desde_bytes,
    validar_y_analizar,
)
from src.mod3_preguntas import (
    ConfiguracionUsuario,
    construir_y_validar_configuracion,
    obtener_opciones_objetivo,
    obtener_preguntas_contextuales,
    puede_cargar_heuristica,
)
from src.mod4_motor_experto import PlanExperimental, ejecutar_motor_inferencia
from src.mod5_algoritmos import ResultadoAlgoritmo, ejecutar_experimento
from src.mod5_visualizador import graficar_resultado_individual
from src.mod6_comparador import (
    ResultadoComparacion,
    comparar_resultados,
    generar_reporte_markdown,
    graficar_comparacion,
)


st.set_page_config(
    page_title="Sistema Experto IA — Búsqueda y Optimización",
    page_icon=":material/neurology:",
    layout="wide",
)


def _inicializar_estado() -> None:
    defaults = {
        "uploader_key": 0,
        "archivo_cargado": None,
        "problema_validado": None,
        "config_usuario": None,
        "plan_experimental": None,
        "resultados_ejecucion": None,
        "comparacion": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reiniciar_aplicacion() -> None:
    nuevo_key = st.session_state.get("uploader_key", 0) + 1
    st.session_state.clear()
    st.session_state["uploader_key"] = nuevo_key
    st.rerun()


_inicializar_estado()

# ==============================================================================
# BARRA LATERAL: Control de sesión y resumen de flujo
# ==============================================================================
def _paso(numero: int, titulo: str, descripcion: str, icono: str) -> None:
    """Encabezado uniforme para cada uno de los seis módulos."""
    st.space("small")
    st.header(f"{numero}. {titulo}", icon=icono, divider="violet")
    st.caption(descripcion)


with st.sidebar:
    st.title("Sistema experto", icon=":material/neurology:")
    st.caption("IA simbólica sin conexión · Búsqueda y optimización")
    st.subheader("Recorrido")
    st.markdown(
        ":material/upload_file: 1. Carga de JSON\n\n"
        ":material/fact_check: 2. Análisis y validación\n\n"
        ":material/quiz: 3. Preguntas dinámicas\n\n"
        ":material/account_tree: 4. Reglas IF–THEN\n\n"
        ":material/play_circle: 5. Ejecución y trazas\n\n"
        ":material/leaderboard: 6. Comparación y conclusión"
    )
    st.space("medium")
    if st.button("Reiniciar proceso", icon=":material/restart_alt:", width="stretch"):
        _reiniciar_aplicacion()
    st.caption("Borra el archivo y los resultados para empezar de nuevo.")

st.title("Selección y comparación de algoritmos", icon=":material/hub:")
st.markdown(
    "Sube un problema en **JSON**, responde unas preguntas y el sistema experto elegirá, ejecutará "
    "y comparará los algoritmos adecuados."
)
st.markdown(
    ":violet-badge[Grafos y árboles] :blue-badge[Laberintos] "
    ":green-badge[Heurísticas] :orange-badge[Optimización]"
)

# ==============================================================================
# MÓDULO 1: Carga de archivos JSON
# ==============================================================================
_paso(1, "Carga de datos", "Selecciona el archivo con el problema que quieres resolver.", ":material/upload_file:")
archivo_subido = st.file_uploader(
    "Selecciona un archivo .json desde tu equipo",
    type=["json"],
    key=f"json_uploader_{st.session_state['uploader_key']}",
    help="Formatos soportados: grafo/árbol sin costos, ponderado, con heurística, laberinto o paisaje discreto.",
)

if archivo_subido is None:
    st.info(
        "Sube un archivo `.json` para comenzar. En la carpeta `ejemplos_json/` hay casos listos para probar.",
        icon=":material/lightbulb:",
    )
    st.stop()

archivo: ArchivoCargado = cargar_desde_bytes(archivo_subido.name, archivo_subido.getvalue())
st.session_state["archivo_cargado"] = archivo


def _descartar_inferencia() -> None:
    """Elimina plan y resultados que ya no corresponden a las entradas actuales."""
    for clave in ("config_usuario", "plan_experimental", "resultados_ejecucion", "comparacion", "respuestas_validadas"):
        st.session_state[clave] = None


huella = hashlib.sha256(archivo_subido.name.encode("utf-8") + b"\0" + archivo_subido.getvalue()).hexdigest()[:12]
if st.session_state.get("huella_archivo") != huella:
    _descartar_inferencia()
    st.session_state["huella_archivo"] = huella

with st.container(border=True):
    st.markdown(
        f":material/description: **{archivo.nombre_archivo}** &nbsp; :gray-badge[{archivo.tamano_bytes} bytes]"
    )
    with st.expander("Ver contenido JSON", icon=":material/data_object:"):
        st.code(archivo.contenido_crudo or "(vacío)", language="json")

if not archivo.exito or archivo.datos is None:
    st.error(f" Error en Módulo 1 (Carga): {archivo.error_carga}")
    st.stop()

# ==============================================================================
# MÓDULO 2: Identificación, análisis y validación
# ==============================================================================
_paso(2, "Análisis y validación", "Qué se detectó en el archivo y qué algoritmos pueden usarse.", ":material/fact_check:")
prob: ProblemaValidado = validar_y_analizar(archivo.datos)
st.session_state["problema_validado"] = prob

if not prob.valido:
    st.error("El archivo JSON fue rechazado por el validador del Módulo 2:")
    for err in prob.errores:
        st.error(f"• {err}")
    if prob.advertencias:
        for adv in prob.advertencias:
            st.warning(f"• {adv}")
    st.info("Corrige los datos señalados en el archivo JSON y vuelve a subirlo.")
    st.stop()

st.success(
    f"Archivo válido. Formato detectado: **`{prob.tipo_formato}`** | "
    f"Estructura: **`{prob.estructura}`**"
)
for adv in prob.advertencias:
    st.warning(adv, icon=":material/warning:")

tab_comp, tab_hechos = st.tabs(
    [":material/checklist: Compatibilidad por algoritmo", ":material/info: Hechos detectados"]
)
with tab_hechos:
    df_hechos = pd.DataFrame([{"Hecho": k, "Valor": str(v)} for k, v in prob.hechos.items()])
    st.dataframe(df_hechos, width="stretch", hide_index=True)

with tab_comp:
    df_comp = pd.DataFrame(
        [
            {
                "Algoritmo": alg,
                "Estado": "✅ Compatible" if info["compatible"] else "⛔ Incompatible",
                "Explicación": info["motivo"],
            }
            for alg, info in prob.compatibilidad_tecnicas.items()
        ]
    )
    st.dataframe(df_comp, width="stretch", hide_index=True)

# ==============================================================================
# MÓDULO 3: Preguntas contextuales dinámicas y progresivas
# ==============================================================================
_paso(3, "Preguntas del contexto", "Solo se pide la información que falta para tu objetivo.", ":material/quiz:")
opciones_obj = obtener_opciones_objetivo(prob)
etiquetas_obj = {cod: desc for cod, desc in opciones_obj}

objetivo_sel = st.selectbox(
    "¿Cuál es el objetivo principal de tu experimento?",
    options=[cod for cod, _ in opciones_obj],
    format_func=lambda c: etiquetas_obj[c],
    key=f"sel_objetivo_m3_{huella}",
)

destino_sel = st.session_state.get(f"q_nodo_objetivo_{huella}", prob.objetivo_heuristica)
confirmado = bool(st.session_state.get(f"q_confirmar_heuristica_destino_{huella}", False))
desea_h_flag = False
if puede_cargar_heuristica(prob, objetivo_sel, destino_sel, confirmado):
    desea_h_flag = st.checkbox(
        "¿Dispones de valores heurísticos h(n) respecto al destino y deseas ingresarlos manualmente?",
        value=False,
        key=f"chk_heuristica_manual_{huella}_{destino_sel}",
        help="Si no los ingresas, el sistema no inventará heurísticas.",
    )

preguntas = obtener_preguntas_contextuales(
    prob,
    objetivo_sel,
    desea_cargar_heuristica=desea_h_flag,
    nodo_objetivo=destino_sel,
    destino_confirmado=confirmado,
)
respuestas_m3 = {"objetivo_usuario": objetivo_sel}
if desea_h_flag:
    respuestas_m3["desea_cargar_heuristica"] = True

st.markdown("##### Parámetros del experimento")
cols_q = st.columns(2, gap="medium")
col_idx = 0

for q in preguntas:
    qid = q["id"]
    if qid == "desea_cargar_heuristica":
        continue

    target_col = cols_q[col_idx % 2]
    col_idx += 1

    with target_col:
        tipo = q["tipo"]
        ayuda = q.get("ayuda")
        if tipo == "select":
            opciones = q["opciones"]
            def_val = q.get("valor_sugerido", opciones[0])
            idx_def = opciones.index(def_val) if def_val in opciones else 0
            respuestas_m3[qid] = st.selectbox(
                q["etiqueta"], options=opciones, index=idx_def, help=ayuda, key=f"q_{qid}_{huella}"
            )
        elif tipo == "bool":
            respuestas_m3[qid] = st.checkbox(
                q["etiqueta"], value=bool(q.get("valor_sugerido", False)), help=ayuda, key=f"q_{qid}_{huella}"
            )
        elif tipo == "int":
            respuestas_m3[qid] = st.number_input(
                q["etiqueta"],
                min_value=int(q.get("min", 0)),
                value=int(q.get("valor_sugerido", 1)),
                step=1,
                help=ayuda,
                key=f"q_{qid}_{huella}",
            )
        elif tipo == "float":
            respuestas_m3[qid] = st.number_input(
                q["etiqueta"],
                min_value=float(q.get("min", 0.0)),
                max_value=float(q["max"]) if "max" in q else 1e9,
                value=float(q.get("valor_sugerido", 1.0)),
                step=0.05 if q.get("max") == 1.0 else 0.5,
                help=ayuda,
                key=f"q_{qid}_{huella}",
            )
        elif tipo == "coordenada":
            st.markdown(f"**{q['etiqueta']}**")
            c1, c2 = st.columns(2)
            def_r = 0 if "inicio" in qid else q["max_fila"]
            def_c = 0 if "inicio" in qid else q["max_col"]
            with c1:
                r_val = st.number_input(
                    f"Fila ({qid})", min_value=0, max_value=q["max_fila"], value=def_r, step=1, key=f"r_{qid}_{huella}"
                )
            with c2:
                c_val = st.number_input(
                    f"Columna ({qid})", min_value=0, max_value=q["max_col"], value=def_c, step=1, key=f"c_{qid}_{huella}"
                )
            respuestas_m3[qid] = (int(r_val), int(c_val))
        elif tipo == "json_heuristica":
            ejemplo_h = {n: 0 for n in prob.nodos}
            respuestas_m3[qid] = st.text_area(
                q["etiqueta"],
                value=str(ejemplo_h).replace("'", '"'),
                height=110,
                key=f"q_{qid}_{huella}_{destino_sel}",
            )

if st.session_state.get("respuestas_validadas") not in (None, respuestas_m3):
    _descartar_inferencia()
    st.info("Cambiaste los parámetros: vuelve a validarlos para actualizar el experimento.")

if st.button("Validar parámetros e inferir experimento", type="primary", icon=":material/auto_awesome:"):
    cfg: ConfiguracionUsuario = construir_y_validar_configuracion(prob, respuestas_m3)
    st.session_state["config_usuario"] = cfg
    st.session_state["respuestas_validadas"] = dict(respuestas_m3)
    if cfg.valido:
        plan: PlanExperimental = ejecutar_motor_inferencia(prob, cfg)
        st.session_state["plan_experimental"] = plan
    else:
        st.session_state["plan_experimental"] = None
    st.session_state["resultados_ejecucion"] = None
    st.session_state["comparacion"] = None

cfg_actual: Optional[ConfiguracionUsuario] = st.session_state.get("config_usuario")
if cfg_actual is None:
    st.stop()

if not cfg_actual.valido:
    for err in cfg_actual.errores:
        st.error(f"Error en parámetros (Módulo 3): {err}", icon=":material/error:")
    st.stop()

with st.expander("Resumen de preguntas y respuestas", icon=":material/list_alt:"):
    st.table(pd.DataFrame(cfg_actual.preguntas_respuestas))

# ==============================================================================
# MÓDULO 4: Sistema experto simbólico (Reglas IF-THEN y Plan Experimental)
# ==============================================================================
plan_actual: Optional[PlanExperimental] = st.session_state.get("plan_experimental")
if plan_actual is None:
    st.stop()

_paso(4, "Diseño del experimento", "Reglas IF–THEN activadas y plan propuesto antes de ejecutar.", ":material/account_tree:")
for adv in plan_actual.advertencias_experimento:
    st.warning(adv, icon=":material/warning:")

st.subheader(plan_actual.nombre_experimento)
col_p1, col_p2 = st.columns(2, gap="medium")
with col_p1:
    st.info(f"**Pregunta experimental**\n\n{plan_actual.pregunta_experimental}", icon=":material/help:")
with col_p2:
    st.success(f"**Hipótesis previa comprobable**\n\n{plan_actual.hipotesis}", icon=":material/science:")
with st.container(border=True):
    st.markdown(f"**Criterio principal:** {plan_actual.criterio_principal}")
    st.markdown(f"**Condiciones de optimalidad:** {plan_actual.condiciones_optimalidad}")
    st.markdown("**Condiciones comunes:** " + " · ".join(plan_actual.condiciones_comunes))
    st.markdown("**Métricas:** " + " · ".join(plan_actual.metricas_comunes))

st.markdown("#### Reglas IF–THEN activadas y justificación")
for regla in plan_actual.reglas_activadas:
    with st.container(border=True):
        st.markdown(f":violet-badge[{regla.id_regla}]")
        st.code(f"SI {regla.condicion_if}\nENTONCES {regla.accion_then}", language="text")
        st.caption(f"Justificación: {regla.justificacion}")

col_rec, col_desc = st.columns(2)
with col_rec:
    st.markdown("#### Algoritmos recomendados y alternativas")
    st.write("**Recomendados:**", ", ".join(plan_actual.algoritmos_recomendados))
    if plan_actual.algoritmos_alternativos:
        st.write("**Alternativos:**", ", ".join(plan_actual.algoritmos_alternativos))
with col_desc:
    st.markdown("#### Técnicas descartadas y motivo")
    if plan_actual.tecnicas_descartadas:
        df_desc = pd.DataFrame(
            [{"Técnica": k, "Motivo del descarte": v} for k, v in plan_actual.tecnicas_descartadas.items()]
        )
        st.dataframe(df_desc, width="stretch", hide_index=True)

algoritmos_a_ejecutar = st.multiselect(
    "Algoritmos a ejecutar en este experimento (preseleccionados por el motor experto):",
    options=plan_actual.algoritmos_compatibles,
    default=plan_actual.algoritmos_recomendados,
    help="Puedes ajustar la selección entre técnicas compatibles para probar contrastes adicionales.",
)

if st.button("Ejecutar experimento y generar trazas", type="primary", icon=":material/play_arrow:"):
    if not algoritmos_a_ejecutar:
        st.error("Debes seleccionar al menos un algoritmo compatible para ejecutar.")
    else:
        resultados = ejecutar_experimento(prob, cfg_actual, algoritmos_a_ejecutar)
        comp = comparar_resultados(prob, cfg_actual, plan_actual, resultados)
        st.session_state["resultados_ejecucion"] = resultados
        st.session_state["comparacion"] = comp

# ==============================================================================
# MÓDULO 5: Ejecución aislada, trazas y gráficas individuales
# ==============================================================================
resultados_exec: Optional[Dict[str, ResultadoAlgoritmo]] = st.session_state.get("resultados_ejecucion")
comp_exec: Optional[ResultadoComparacion] = st.session_state.get("comparacion")

if not resultados_exec or not comp_exec:
    st.stop()

_paso(5, "Resultados por algoritmo", "Métricas, gráfica y traza paso a paso de cada ejecución.", ":material/play_circle:")
tabs = st.tabs([f":material/route: {alg}" for alg in resultados_exec.keys()])

for tab, (alg, res) in zip(tabs, resultados_exec.items()):
    with tab:
        st.subheader(f"Evidencias individuales: {alg}")
        if res.notas_interpretacion:
            st.caption(f":material/info: {res.notas_interpretacion}")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Éxito", "Sí" if res.exito else "Sin camino", border=True)
        m2.metric("Pasos / Iter.", res.longitud_camino if res.longitud_camino is not None else res.iteraciones, border=True)
        m3.metric(
            "Costo / Valor obj.",
            f"{res.costo_total:g}"
            if res.costo_total is not None
            else (f"{res.mejor_valor_objetivo:g}" if res.mejor_valor_objetivo is not None else "N/A"),
            border=True,
        )
        m4.metric("Expandidos / Eval.", res.evaluaciones_objetivo or res.nodos_expandidos, border=True)
        m5.metric("Tiempo (ms)", f"{res.tiempo_ms}", border=True)

        st.write(f"**Condición de terminación:** `{res.condicion_terminacion}` | **Memoria pico:** `{res.memoria_pico_kb} KB`")
        st.write(f"**Ruta objetivo / Mejor solución:** `{res.mejor_solucion_str}`")
        st.write(f"**{res.tipo_orden_busqueda}:** `{' -> '.join(res.orden_busqueda)}`")

        fig_ind = graficar_resultado_individual(prob, cfg_actual, res)
        st.pyplot(fig_ind, width="content")
        plt.close(fig_ind)

        st.markdown("#### Tabla de iteraciones (Traza completa)")
        st.dataframe(res.tabla_traza, width="stretch", hide_index=True)

        csv_traza = res.tabla_traza.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Descargar traza de {alg} (CSV)",
            icon=":material/download:",
            data=csv_traza,
            file_name=f"traza_{alg.lower().replace(' ', '_').replace('*', 'star')}.csv",
            mime="text/csv",
            key=f"dl_{alg}",
        )

# ==============================================================================
# MÓDULO 6: Comparación coherente y conclusión automática
# ==============================================================================
_paso(6, "Comparación y conclusión", "Resultados comparados bajo las mismas condiciones.", ":material/leaderboard:")

with st.expander("Verificación de condiciones de comparación", icon=":material/verified:"):
    st.dataframe(pd.DataFrame(comp_exec.condiciones_verificadas), width="stretch", hide_index=True)

if not comp_exec.comparacion_valida:
    st.error(f"Comparación directa bloqueada: {comp_exec.motivo_invalidez}")
    st.info(
        "Para comparar de manera coherente, selecciona algoritmos del mismo grupo de evaluación "
        "(Búsqueda de caminos u Optimización)."
    )
else:
    st.subheader("Tabla comparativa")
    st.dataframe(comp_exec.tabla_comparativa, width="stretch", hide_index=True)

    if comp_exec.analisis_criterios:
        st.subheader("Interpretación de criterios (Distancia vs Costo vs Optimalidad)")
        for punto in comp_exec.analisis_criterios:
            st.markdown(f"- {punto}")

    fig_comp = graficar_comparacion(comp_exec, resultados_exec)
    if fig_comp is not None:
        st.subheader("Gráficas comparativas")
        st.pyplot(fig_comp, width="stretch")
        plt.close(fig_comp)

    st.subheader("Conclusión automática fundamentada")
    with st.container(border=True):
        st.markdown(comp_exec.conclusion_completa)

    reporte_md = generar_reporte_markdown(
        archivo.nombre_archivo, prob, cfg_actual, plan_actual, resultados_exec, comp_exec
    )
    st.download_button(
        label="Descargar reporte del experimento (.md)",
        icon=":material/download:",
        type="primary",
        data=reporte_md.encode("utf-8"),
        file_name="reporte_comparativo_experimento.md",
        mime="text/markdown",
    )
