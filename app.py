import streamlit as st
import cv2
import os
import numpy as np
from PIL import Image
from ultralytics import YOLO
import pandas as pd

st.set_page_config(page_title="Conteo de Platanos IA", layout="wide")
st.title("🍌 Conteo de Plantas de Plátano con IA")

@st.cache_resource
def cargar_modelo():
    ruta = os.path.join(os.path.dirname(__file__), "best.pt")
    return YOLO(ruta)

model = cargar_modelo()

CONF_GRANDES = 0.25
CONF_PEQUENAS = 0.18
IOU = 0.30
DIST_CENTROS = 15
SOLAPE = 80

def preparar_imagen(archivo):
    pil = Image.open(archivo)
    arr = np.array(pil)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6) * 255
        arr = arr.astype(np.uint8)
    if arr.ndim == 2:
        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.shape[2] == 4:
        rgb = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    else:
        rgb = arr[:, :, :3].copy()
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    fondo = ((r > 215) & (g > 215) & (b < 210)) | ((r > 240) & (g > 240) & (b > 240))
    rgb[fondo] = [35, 35, 35]
    return rgb

def posiciones(dim, tesela, paso):
    if dim <= tesela:
        return [0]
    p = list(range(0, dim - tesela + 1, paso))
    if p[-1] != dim - tesela:
        p.append(dim - tesela)
    return p

def verde_suficiente(rgb, x1, y1, x2, y2):
    h, w = rgb.shape[:2]
    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(w, int(x2)), min(h, int(y2))
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    parche = rgb[iy1:iy2, ix1:ix2].astype(np.float32)
    r, g, b = parche[:, :, 0], parche[:, :, 1], parche[:, :, 2]
    exg = 2 * g - r - b
    return (exg > 15).mean() >= 0.12

def correr_escala(rgb, tesela, imgsz, conf, filtrar_verde=False):
    h, w = rgb.shape[:2]
    paso = max(32, tesela - SOLAPE)
    xs = posiciones(w, tesela, paso)
    ys = posiciones(h, tesela, paso)
    cajas, scores = [], []
    for y in ys:
        for x in xs:
            t = rgb[y:min(h, y + tesela), x:min(w, x + tesela)]
            if t.shape[0] < 32 or t.shape[1] < 32:
                continue
            gris = ((t[:, :, 0] < 42) & (t[:, :, 1] < 42) & (t[:, :, 2] < 42)).mean()
            if gris > 0.90:
                continue
            res = model.predict(t, conf=conf, imgsz=imgsz, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                cf = res.boxes.conf.cpu().numpy()
                for b, sc in zip(xyxy, cf):
                    gx1, gy1 = float(b[0] + x), float(b[1] + y)
                    gx2, gy2 = float(b[2] + x), float(b[3] + y)
                    cxi = int(min(w - 1, max(0, (gx1 + gx2) / 2)))
                    cyi = int(min(h - 1, max(0, (gy1 + gy2) / 2)))
                    if rgb[cyi, cxi].mean() < 35:
                        continue
                    if filtrar_verde and not verde_suficiente(rgb, gx1, gy1, gx2, gy2):
                        continue
                    cajas.append([gx1, gy1, gx2 - gx1, gy2 - gy1])
                    scores.append(float(sc))
    return cajas, scores

archivo = st.file_uploader("Sube la imagen (JPG, PNG, TIFF)", type=["jpg", "jpeg", "png", "tif", "tiff"])

if archivo is not None:
    rgb = preparar_imagen(archivo)
    with st.spinner("Analizando imagen..."):
        c1, s1 = correr_escala(rgb, tesela=640, imgsz=640, conf=CONF_GRANDES, filtrar_verde=False)
        c2, s2 = correr_escala(rgb, tesela=320, imgsz=640, conf=CONF_PEQUENAS, filtrar_verde=True)
    cajas = c1 + c2
    scores = s1 + s2

    indices = []
    if cajas:
        idx = cv2.dnn.NMSBoxes(cajas, scores, min(CONF_GRANDES, CONF_PEQUENAS), IOU)
        cand = np.array(idx).flatten().tolist() if len(idx) > 0 else []
        cand = sorted(cand, key=lambda i: scores[i], reverse=True)
        for i in cand:
            x, y, bw, bh = cajas[i]
            cx, cy = x + bw / 2.0, y + bh / 2.0
            radio = max(DIST_CENTROS, 0.38 * min(bw, bh))
            if all(
                (cx - (cajas[j][0] + cajas[j][2] / 2.0)) ** 2 +
                (cy - (cajas[j][1] + cajas[j][3] / 2.0)) ** 2 >= radio ** 2
                for j in indices
            ):
                indices.append(i)

    salida = rgb.copy()
    regs = []
    for n, i in enumerate(indices, 1):
        x, y, bw, bh = cajas[i]
        cv2.rectangle(salida, (int(x), int(y)), (int(x + bw), int(y + bh)), (255, 0, 0), 2)
        cv2.putText(salida, str(n), (int(x), max(12, int(y) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        regs.append({"ID": n, "X_centro": int(x + bw / 2), "Y_centro": int(y + bh / 2), "Confianza": round(scores[i], 2)})

    st.metric("🌿 Total de plantas detectadas", len(indices))
    c_a, c_b = st.columns(2)
    with c_a:
        st.image(rgb, caption="Imagen preparada", width="stretch")
    with c_b:
        st.image(salida, caption=f"Detecciones ({len(indices)} plantas)", width="stretch")

    df = pd.DataFrame(regs)
    st.dataframe(df, width="stretch")
    st.download_button("⬇️ Descargar CSV", data=df.to_csv(index=False).encode("utf-8"), file_name="conteo_final.csv", mime="text/csv")