"""
Clasificador Automático de Calidad en Papas Nativas Peruanas
============================================================
Aplicación Streamlit - Semana 1: Arquitectura y UI (Integrante 3)

Este módulo contiene la interfaz de usuario y la integración con la cámara web.
En semanas futuras se integrará el pipeline de visión por computadora (vision.py)
y el modelo CNN de clasificación.
"""

import streamlit as st
from streamlit_webrtc import webrtc_streamer
import av
import numpy as np
from PIL import Image, UnidentifiedImageError


# =============================================================================
# CONFIGURACIÓN DE PÁGINA
# =============================================================================

st.set_page_config(
    page_title="Clasificador de Papas Nativas",
    page_icon="🥔",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =============================================================================
# FUNCIONES PLACEHOLDER (Semana 3)
# =============================================================================

def procesar_imagen(imagen: Image.Image) -> None:
    """
    Placeholder para el procesamiento de imágenes estáticas.
    
    TODO (Semana 3): Esta función recibirá los resultados del modelo CNN
    (bounding boxes, clases, confianza) y los dibujará sobre la imagen.
    Por ahora, solo muestra un mensaje informativo.
    """
    st.info("🔧 Procesamiento de imagen pendiente de implementación (Semana 3)")
    st.write("**Dimensiones de la imagen:**", f"{imagen.size[0]}x{imagen.size[1]} píxeles")


def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    """
    Callback para procesamiento de video en tiempo real.
    
    Recibe cada frame de la cámara, lo convierte a un array NumPy en formato BGR24,
    y lo devuelve sin modificaciones.
    
    TODO (Semana 3): Insertar pipeline de OpenCV y predicción del modelo aquí.
    - Aplicar segmentación HSV para aislar las papas del fondo
    - Aplicar algoritmo Watershed para separar papas superpuestas
    - Pasar las regiones segmentadas al modelo CNN para clasificación
    - Dibujar bounding boxes y etiquetas sobre el frame
    """
    # Convertir el frame a un array NumPy en formato BGR (compatible con OpenCV)
    img = frame.to_ndarray(format="bgr24")
    
    # TODO (Semana 3): Aquí irá el procesamiento de visión por computadora
    # Ejemplo de lo que se hará:
    # img_procesado = vision.procesar_frame(img)
    
    # Por ahora, devolver el frame intacto
    return av.VideoFrame.from_ndarray(img, format="bgr24")


# =============================================================================
# BARRA LATERAL (SIDEBAR)
# =============================================================================

st.sidebar.title("🥔 Clasificador de Papas Nativas")
st.sidebar.markdown("---")

st.sidebar.subheader("📋 Información del Proyecto")
st.sidebar.markdown("""
**Objetivo:** Sistema de visión por computadora y Deep Learning para clasificar 
papas nativas peruanas y detectar enfermedades (rancha) o defectos.

**Aplicación:** Control de calidad automatizado en mercados mayoristas.
""")

st.sidebar.markdown("---")

st.sidebar.subheader("👥 Equipo")
st.sidebar.markdown("""
- Integrante 1: Visión por Computadora
- Integrante 2: Modelo CNN (TensorFlow/Keras)
- **Integrante 3: Arquitectura y UI** ← Este módulo
""")

st.sidebar.markdown("---")

st.sidebar.subheader("📅 Cronograma")
st.sidebar.markdown("""
- **Semana 1:** Arquitectura y UI ✅ (actual)
- Semana 2: Segmentación clásica (HSV, Watershed)
- Semana 3: Modelo CNN e integración
- Semana 4: Pruebas y despliegue
""")

st.sidebar.markdown("---")

# Menú de navegación
modo_seleccionado = st.sidebar.radio(
    "🎯 Modo de Captura",
    ["Cargar Imagen Estática", "Cámara en Tiempo Real"],
    index=0
)


# =============================================================================
# MODO: CARGAR IMAGEN ESTÁTICA
# =============================================================================

if modo_seleccionado == "Cargar Imagen Estática":
    st.title("📷 Cargar Imagen Estática")
    st.markdown("Sube una imagen de papas nativas para análisis de calidad.")
    
    # Componente de carga de archivos
    archivo_subido = st.file_uploader(
        "Selecciona una imagen (JPG, JPEG o PNG)",
        type=["jpg", "jpeg", "png"],
        help="Formatos aceptados: JPG, JPEG, PNG. Tamaño máximo recomendado: 10 MB"
    )
    
    if archivo_subido is not None:
        try:
            # Intentar abrir y validar la imagen
            imagen = Image.open(archivo_subido)
            imagen.verify()  # Verificar integridad del archivo
            
            # Reabrir la imagen después de verify() (necesario para mostrarla)
            archivo_subido.seek(0)
            imagen = Image.open(archivo_subido)
            
            # Mostrar la imagen con ancho controlado
            st.markdown("### Vista Previa")
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.image(imagen, use_container_width=True, caption="Imagen cargada")
            
            # Llamar a la función placeholder de procesamiento
            st.markdown("### Resultados del Análisis")
            procesar_imagen(imagen)
            
        except UnidentifiedImageError:
            st.error("❌ Error: El archivo subido no es una imagen válida o está corrupto.")
            st.info("Por favor, intenta con otro archivo en formato JPG, JPEG o PNG.")
            
        except Exception as e:
            st.error(f"❌ Error inesperado al procesar la imagen: {str(e)}")
            st.info("Por favor, intenta con otro archivo o contacta al administrador.")
    
    else:
        st.info("👆 Esperando que subas una imagen para comenzar el análisis...")


# =============================================================================
# MODO: CÁMARA EN TIEMPO REAL
# =============================================================================

elif modo_seleccionado == "Cámara en Tiempo Real":
    st.title("📹 Cámara en Tiempo Real")
    st.markdown("Captura video en vivo desde tu webcam para análisis continuo.")
    
    st.info("""
    **Instrucciones:**
    1. Haz clic en el botón "START" para iniciar la cámara
    2. Permite el acceso a la cámara cuando el navegador lo solicite
    3. Coloca las papas frente a la cámara para su análisis
    4. Haz clic en "STOP" para detener la captura
    """)
    
    # Configuración STUN para despliegue remoto (necesario para NAT traversal)
    rtc_config = {
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    }
    
    try:
        # Iniciar el streamer WebRTC con el callback de procesamiento de frames
        webrtc_ctx = webrtc_streamer(
            key="camara_papas_nativas",
            video_frame_callback=video_frame_callback,
            rtc_configuration=rtc_config,
            media_stream_constraints={
                "video": True,
                "audio": False
            }
        )
        
        if webrtc_ctx.state.playing:
            st.success("✅ Cámara activa - Capturando video en tiempo real")
            st.caption("El procesamiento de visión por computadora se integrará en la Semana 3")
        else:
            st.warning("⏸️ Cámara detenida - Haz clic en START para comenzar")
            
    except Exception as e:
        st.error(f"❌ Error al inicializar la cámara: {str(e)}")
        st.info("""
        **Posibles soluciones:**
        - Verifica que tu navegador tenga permisos para acceder a la cámara
        - Asegúrate de que la página se cargue mediante HTTPS (requerido para getUserMedia)
        - Cierra otras aplicaciones que puedan estar usando la cámara
        - Recarga la página e intenta nuevamente
        """)


# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <p><strong>Clasificador Automático de Calidad en Papas Nativas Peruanas</strong></p>
        <p>Proyecto de Visión por Computadora y Deep Learning | Semana 1 - Arquitectura y UI</p>
        <p>Desarrollado con Streamlit + streamlit-webrtc</p>
    </div>
    """,
    unsafe_allow_html=True
)
