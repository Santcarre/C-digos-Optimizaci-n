import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sympy as sp

# Configuración de página principal
st.set_page_config(page_title="Métodos Numéricos", layout="wide")

st.title("Programa Optimización")
st.markdown("Daniel Santiago Carreño Briceño")
st.markdown("Implementación de los métodos: Newton-Raphson, Sección Dorada y Aproximación Cuadrática.")

# ===== Función Objetivo y Derivadas de manera Dinámica =====
st.sidebar.header("Definición del Problema")
expr_str = st.sidebar.text_input("Función objetivo $f(x)$", value="x^4 - 3*x^2 + x")

# Convertir potencias de ^ a ** para comodidad del usuario
expr_str_py = expr_str.replace("^", "**")

x_sym = sp.Symbol('x')
try:
    f_sym = sp.sympify(expr_str_py)
    df_sym = sp.diff(f_sym, x_sym)
    ddf_sym = sp.diff(df_sym, x_sym)
    
    st.sidebar.latex(r"f(x) = " + sp.latex(f_sym))
    
    # Lambdify para evaluaciones ultrarrápidas en numpy
    f_lam = sp.lambdify(x_sym, f_sym, 'numpy')
    df_lam = sp.lambdify(x_sym, df_sym, 'numpy')
    ddf_lam = sp.lambdify(x_sym, ddf_sym, 'numpy')
    
    # Wrappers para mantener la compatibilidad con el resto del código
    def f(x):
        res = f_lam(x)
        return float(res) if np.isscalar(x) and np.isscalar(res) else res
    def df(x):
        res = df_lam(x)
        return float(res) if np.isscalar(x) and np.isscalar(res) else res
    def ddf(x):
        res = ddf_lam(x)
        return float(res) if np.isscalar(x) and np.isscalar(res) else res

except Exception as e:
    st.sidebar.error("Sintaxis matemática inválida. Por favor, revisa la función.")
    st.stop()

# Valores referenciales de la curva
X_BASE = np.linspace(-10.0, 10.0, 600)
try:
    Y_BASE = f_lam(X_BASE)
    if isinstance(Y_BASE, (int, float)):
        Y_BASE = np.full_like(X_BASE, Y_BASE)
except Exception:
    st.error("No se pudo evaluar la función en el rango base.")
    st.stop()

# ===== Algoritmos Numéricos =====

def run_newton_raphson(x0, tol, max_iters=20):
    history = []
    x = x0
    for i in range(max_iters):
        fx = f(x)
        grad = df(x)
        hess = ddf(x)
        
        history.append({
            'Iter': i, 'x': x, 'f(x)': fx, 'f\'(x)': grad, 'f\'\'(x)': hess
        })
        
        if abs(grad) < tol:
            break
        if abs(hess) < 1e-10:
            break
            
        x = x - (grad / hess)
    return pd.DataFrame(history)

def run_golden_section(xl, xu, max_iters):
    history = []
    R = (np.sqrt(5) - 1) / 2
    for i in range(max_iters):
        d = R * (xu - xl)
        x1 = xl + d
        x2 = xu - d
        
        f1, f2 = f(x1), f(x2)
        history.append({
            'Iter': i, 'xl': xl, 'xu': xu, 'x1': x1, 'x2': x2, 'f(x1)': f1, 'f(x2)': f2
        })
        
        if f1 < f2:
            xl = x2
        else:
            xu = x1
    return pd.DataFrame(history)

def run_quadratic(x1, x2, x3, max_iters):
    history = []
    pts = sorted([(x1, f(x1)), (x2, f(x2)), (x3, f(x3))], key=lambda p: p[0])
    
    for i in range(max_iters):
        (p1x, p1f), (p2x, p2f), (p3x, p3f) = pts
        
        n1 = (p2x**2 - p3x**2) * p1f
        n2 = (p3x**2 - p1x**2) * p2f
        n3 = (p1x**2 - p2x**2) * p3f
        num = n1 + n2 + n3
        
        d1 = (p2x - p3x) * p1f
        d2 = (p3x - p1x) * p2f
        d3 = (p1x - p2x) * p3f
        den = d1 + d2 + d3
        
        if abs(den) > 1e-10:
            x4 = 0.5 * num / den
            f4 = f(x4)
        else:
            break # Evita división por cero
            
        history.append({
            'Iter': i, 'x1': p1x, 'x2': p2x, 'x3': p3x, 
            'f1': p1f, 'f2': p2f, 'f3': p3f,
            'x4_nuevo': x4, 'f4': f4
        })
        
        all_pts = pts + [(x4, f4)]
        all_pts = sorted(all_pts, key=lambda p: p[1])[:3] # Mejores 3 minimos
        pts = sorted(all_pts, key=lambda p: p[0])
        
    return pd.DataFrame(history)

# ===== Interfaz Sidebar =====
st.sidebar.header("Parámetros del Método")

metodo = st.sidebar.selectbox("Método de Optimización", 
                              ["Newton-Raphson", "Sección Dorada", "Aproximación Cuadrática"])

if 'metodo_previo' not in st.session_state:
    st.session_state.metodo_previo = metodo

# Si cambiamos de método, limpiamos los resultados anteriores para evitar errores de llaves/columnas
if st.session_state.metodo_previo != metodo:
    if 'df_res' in st.session_state:
        st.session_state.df_res = pd.DataFrame()
    st.session_state.metodo_previo = metodo

df_res = pd.DataFrame()

if metodo == "Newton-Raphson":
    st.markdown("### Newton-Raphson")
    st.markdown("Este método iterativo encuentra los mínimos buscando raíces en la primera derivada de la función. Emplea la fórmula de actualización $x_{n+1} = x_n - \\frac{f'(x_n)}{f''(x_n)}$. Es muy rápido pero requiere el cálculo de derivadas.")
    
    x0 = st.sidebar.number_input(r"Punto inicial ($x_0$)", value=2.0, step=0.1)
    tol = st.sidebar.number_input("Tolerancia", value=0.001, format="%g")
    iters = st.sidebar.number_input("Max Iteraciones permitidas", value=50, step=1, max_value=500)
    if st.sidebar.button("Calcular"):
        st.session_state.df_res = run_newton_raphson(x0, tol, max_iters=int(iters))

elif metodo == "Sección Dorada":
    st.markdown("### Sección Dorada")
    st.markdown("Este es un método de reducción de intervalos. Toma dos límites ($x_l, x_u$) y usa la razón áurea para evaluar dos puntos interiores. En cada paso descarta el subintervalo que no contiene el mínimo, cerrándose progresivamente alrededor de la respuesta.")

    xl = st.sidebar.number_input(r"Límite Inf. ($x_l$)", value=-10.0, step=0.1)
    xu = st.sidebar.number_input(r"Límite Sup. ($x_u$)", value=10.0, step=0.1)
    iters = st.sidebar.number_input("Iteraciones", value=30, step=1, max_value=500)
    if st.sidebar.button("Calcular"):
        st.session_state.df_res = run_golden_section(xl, xu, int(iters))

elif metodo == "Aproximación Cuadrática":
    st.markdown("### Aproximación Cuadrática")
    st.markdown("Este algoritmo toma 3 puntos iniciales para ajustar una parábola exacta. El vértice de dicha parábola se utiliza como nueva aproximación del mínimo de la función objetivo. Luego se reemplaza el peor de los puntos y se repite el proceso.")

    qx1 = st.sidebar.number_input(r"$x_1$", value=0.0, step=0.1)
    qx2 = st.sidebar.number_input(r"$x_2$", value=1.0, step=0.1)
    qx3 = st.sidebar.number_input(r"$x_3$", value=2.0, step=0.1)
    iters = st.sidebar.number_input("Iteraciones", value=20, step=1, max_value=500)
    if st.sidebar.button("Calcular"):
        st.session_state.df_res = run_quadratic(qx1, qx2, qx3, int(iters))

# ===== Visualización Principal =====

if 'df_res' in st.session_state and not st.session_state.df_res.empty:
    df_res = st.session_state.df_res
    max_iter = len(df_res) - 1
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown(f"**Iteraciones halladas:** {max_iter + 1}")
    with col2:
        paso_actual = st.slider("Visualizar paso", 0, max_iter, 0)
        
    step_data = df_res.iloc[paso_actual]
    
    # Crear Figura
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=X_BASE, y=Y_BASE, mode='lines', name='f(x)',
                             line=dict(color='#3b82f6', width=2), hoverinfo='skip'))
    
    if metodo == "Newton-Raphson":
        sx, sfx, sgrad = step_data['x'], step_data['f(x)'], step_data['f\'(x)']
        
        # Punto actual
        fig.add_trace(go.Scatter(x=[sx], y=[sfx], mode='markers', name=f"Punto $x_{paso_actual}$",
                                 marker=dict(color='#ef4444', size=12)))
        
        # Linea tangente
        tX = np.array([sx - 1, sx + 1])
        tY = sfx + sgrad * (tX - sx)
        fig.add_trace(go.Scatter(x=tX, y=tY, mode='lines', name='Tangente',
                                 line=dict(color='#ef4444', dash='dash')))
                                 
    elif metodo == "Sección Dorada":
        sxl, sxu, sx1, sx2 = step_data['xl'], step_data['xu'], step_data['x1'], step_data['x2']
        sf1, sf2 = step_data['f(x1)'], step_data['f(x2)']
        
        fig.add_trace(go.Scatter(x=[sx1, sx2], y=[sf1, sf2], mode='markers', name='Puntos Internos',
                                 marker=dict(color='#f59e0b', size=12)))
        # Líneas verticales
        fig.add_vline(x=sxl, line_dash="dot", line_color="#10b981", name="Límite Inf")
        fig.add_vline(x=sxu, line_dash="dot", line_color="#ef4444", name="Límite Sup")
        
    elif metodo == "Aproximación Cuadrática":
        pxs = [step_data['x1'], step_data['x2'], step_data['x3']]
        pys = [step_data['f1'], step_data['f2'], step_data['f3']]
        cx, cy = step_data['x4_nuevo'], step_data['f4']
        
        fig.add_trace(go.Scatter(x=pxs, y=pys, mode='markers', name='3 Puntos',
                                 marker=dict(color='#8b5cf6', size=10)))
        fig.add_trace(go.Scatter(x=[cx], y=[cy], mode='markers', name='Vértice aproxmado (Nuevo mínimo)',
                                 marker=dict(color='#10b981', size=14, symbol='star')))

    fig.update_layout(
        template='plotly_dark',
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="x",
        yaxis_title="f(x)",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Historial de Iteraciones")
    st.dataframe(df_res.style.highlight_max(axis=0), use_container_width=True)
else:
    st.info("Presiona **Calcular** en la barra lateral para generar los datos.")
