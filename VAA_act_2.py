"""
Actividad 2 - Vision Artificial (UNIR)
Filtros espaciales y morfologicos en tres dominios reales.
Autores: Wilmer Hernandez Alvarez, Maria Camila Alvarez Barreto
"""

import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import os
matplotlib.use('Agg')

BASE    = "img"
OUT     = "resultados_act2"
OUT_TXT = "resultados_act2/resumen"
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT_TXT, exist_ok=True)


# ================================================================
# UTILIDADES
# ================================================================
def carga(p):
    img = cv2.imread(p)
    if img is None:
        raise FileNotFoundError(p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64))**2)
    return round(10 * np.log10(255**2 / mse), 2) if mse > 0 else float('inf')

def C(img):
    """Contraste RMS = std de intensidades."""
    return round(float(img.std()), 2)

def N(img):
    """Nitidez = varianza del Laplaciano."""
    lap = cv2.Laplacian(img, cv2.CV_64F)
    return round(float(lap.var()), 1)

def R(img):
    """Ruido estimado = std del residuo imagen - Gauss5."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    return round(float((img.astype(np.float32) -
                        blur.astype(np.float32)).std()), 2)

def densidad_bordes(img, low=50, high=150):
    """% de pixeles de borde detectados por Canny."""
    edges = cv2.Canny(img, low, high)
    return round(100.0 * np.count_nonzero(edges) / edges.size, 2)

def se(forma, tam):
    m = {'rect': cv2.MORPH_RECT,
         'elip': cv2.MORPH_ELLIPSE,
         'cruz': cv2.MORPH_CROSS}[forma]
    return cv2.getStructuringElement(m, (tam, tam))

def gamma(img, gv):
    lut = np.array([((i / 255.0)**gv) * 255
                    for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)

def guardar(fig, nombre):
    p = os.path.join(OUT, nombre)
    fig.savefig(p, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> {p}")

def fig_comp(titulo, pasos, nombre):
    n = len(pasos)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.2))
    if n == 1:
        axes = [axes]
    fig.suptitle(titulo, fontsize=10, fontweight='bold')
    for ax, (lbl, img) in zip(axes, pasos):
        ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        ax.set_title(f"{lbl}\nC={C(img)} N={N(img)}", fontsize=7)
        ax.axis('off')
    plt.tight_layout()
    guardar(fig, nombre)

def fig_hist(titulo, pares, nombre):
    fig, axes = plt.subplots(1, len(pares), figsize=(4.5 * len(pares), 3.2))
    if len(pares) == 1:
        axes = [axes]
    fig.suptitle(titulo, fontsize=9, fontweight='bold')
    for ax, (lbl, img) in zip(axes, pares):
        ax.hist(img.ravel(), bins=256, range=[0, 256],
                color='steelblue', alpha=0.8)
        ax.set_title(lbl, fontsize=7)
        ax.set_xlabel("Intensidad")
        ax.set_ylabel("Frecuencia")
    plt.tight_layout()
    guardar(fig, nombre)


# ================================================================
# PIPELINE A - MEDICAS
# Diagnostico: oscuras (media 72-93), ruido moderado (est. 1.7-2.4)
# Problema:    bajo contraste, detalle anatomico poco visible
# Pipeline:    Bilateral(d=9) -> CLAHE(clip=2.0) ->
#              Cierre elip.5x5 -> Top-Hat elip.3x3 -> suma
# Metrica de mejora: C (contraste RMS) y densidad de bordes
# ================================================================
def pipeline_medica():
    print("\n=== PIPELINE A - MEDICAS ===")
    rutas = [
        f"{BASE}/medical/PMC140039.png",
        f"{BASE}/medical/PMC2800109_1.png",
        f"{BASE}/medical/PMC2800109_2.png",
    ]
    etiq = [
        "Med-1: CT abdominal PMC140039",
        "Med-2: Abdominal PMC2800109-1",
        "Med-3: Abdominal PMC2800109-2",
    ]
    tabla = []

    for idx, (ruta, et) in enumerate(zip(rutas, etiq)):
        g = carga(ruta)
        n = idx + 1
        print(f"\n  {et}  |  C={C(g)}  N={N(g)}  R={R(g)}")

        # Paso 1: comparar suavizadores
        # Bilateral conserva bordes anatomicos mejor que Gaussian
        ga3 = cv2.GaussianBlur(g, (3, 3), 0)
        ga7 = cv2.GaussianBlur(g, (7, 7), 0)
        bil = cv2.bilateralFilter(g, 9, 75, 75)
        print("    P1 suavizadores - PSNR | C | N:")
        for nm, im in [("Gauss3", ga3), ("Gauss7", ga7), ("Bilateral", bil)]:
            print(f"      {nm}: PSNR={psnr(g, im)} C={C(im)} N={N(im)}")
        fig_comp(f"[Med-{n}] P1 Suavizadores\n{et}",
                 [("Original", g), ("Gauss 3x3", ga3),
                  ("Gauss 7x7", ga7), ("Bilateral d=9", bil)],
                 f"med{n}_p1_suavizadores.png")

        # Paso 2: CLAHE sobre bilateral - comparar clipLimit
        # CLAHE expande histograma localmente sin sobreecualizacion
        # Bilateral previo reduce ruido que CLAHE amplificaria
        cl1 = cv2.createCLAHE(1.0, (8, 8)).apply(bil)
        cl2 = cv2.createCLAHE(2.0, (8, 8)).apply(bil)
        cl4 = cv2.createCLAHE(4.0, (8, 8)).apply(bil)
        print("    P2 CLAHE - C | N:")
        for nm, im in [("clip1", cl1), ("clip2", cl2), ("clip4", cl4)]:
            print(f"      {nm}: C={C(im)} N={N(im)}")
        fig_comp(f"[Med-{n}] P2 CLAHE: variacion clipLimit\n{et}",
                 [("Bilateral base", bil), ("CLAHE 1.0", cl1),
                  ("CLAHE 2.0", cl2), ("CLAHE 4.0", cl4)],
                 f"med{n}_p2_clahe.png")
        fig_hist(f"[Med-{n}] Histogramas CLAHE\n{et}",
                 [("Original", g), ("CLAHE 1.0", cl1),
                  ("CLAHE 2.0", cl2), ("CLAHE 4.0", cl4)],
                 f"med{n}_p2_hist.png")

        # Paso 3: morfologia sobre CLAHE 2.0
        # Cierre: rellena microgaps en bordes anatomicos (vasos, organos)
        # Top-Hat: extrae estructuras brillantes finas (nodulos, vasos finos)
        # Gradiente: contornos anatomicos precisos (de PyCharm)
        base   = cl2
        cierre = cv2.morphologyEx(base,   cv2.MORPH_CLOSE,    se('elip', 5))
        tophat = cv2.morphologyEx(cierre, cv2.MORPH_TOPHAT,   se('elip', 3))
        grad   = cv2.morphologyEx(base,   cv2.MORPH_GRADIENT, se('elip', 3))
        print("    P3 morfologia - C | N | bordes%:")
        for nm, im in [("Cierre5", cierre), ("TopHat3", tophat), ("Grad3", grad)]:
            print(f"      {nm}: C={C(im)} N={N(im)} B={densidad_bordes(im)}%")
        fig_comp(f"[Med-{n}] P3 Morfologia\n{et}",
                 [("CLAHE 2.0 base", base), ("Cierre elip.5x5", cierre),
                  ("Top-Hat elip.3x3", tophat), ("Gradiente elip.3x3", grad)],
                 f"med{n}_p3_morfologia.png")

        # Pipeline final: cierre + top-hat realza bordes de estructuras
        final = cv2.add(cierre, tophat)
        print(f"    FINAL: C {C(g)}->{C(final)} | "
              f"N {N(g)}->{N(final)} | R {R(g)}->{R(final)} | "
              f"B {densidad_bordes(g)}->{densidad_bordes(final)}%")
        fig_comp(f"[Med-{n}] Pipeline final\n{et}",
                 [("Original", g), ("1.Bilateral", bil), ("2.CLAHE 2.0", cl2),
                  ("3.Cierre 5x5", cierre), ("4.+TopHat (final)", final)],
                 f"med{n}_pipeline_final.png")
        fig_hist(f"[Med-{n}] Hist: Original vs Final\n{et}",
                 [("Original", g), ("Final", final)],
                 f"med{n}_hist_final.png")

        tabla.append({"id": f"Med-{n}", "tipo": "medica",
                      "C_orig": C(g),    "C_final": C(final),
                      "N_orig": N(g),    "N_final": N(final),
                      "R_orig": R(g),    "R_final": R(final),
                      "B_orig": densidad_bordes(g),
                      "B_final": densidad_bordes(final)})
    return tabla


# ================================================================
# PIPELINE B - INDUSTRIALES
# Diagnostico: sobreexpuestas (media 190-204), sin ruido (0.34-0.97)
#              Ind-1: casi sin nitidez (N=23.9), Ind-2: N=113
# Problema:    textura de defectos latente, invisible por sobreexposicion
# Pipeline:    Bilateral(s=75) -> Gamma(0.5) -> Unsharp(a=2.0) ->
#              Canny(50/150) -> Cierre rect.3x3 en bordes ->
#              Top-Hat rect.9x9 -> Gradiente rect.3x3
# NOTA: metrica primaria = NITIDEZ (N) y densidad de bordes (B).
#       C baja (imagen mas oscura) pero N y B suben: correcto.
# ================================================================
def pipeline_industrial():
    print("\n=== PIPELINE B - INDUSTRIALES ===")
    rutas = [
        f"{BASE}/industrial/interruptor.jpeg",
        f"{BASE}/industrial/motor.jpeg",
    ]
    etiq = [
        "Ind-1: Interruptor industrial",
        "Ind-2: Motor industrial",
    ]
    tabla = []

    for idx, (ruta, et) in enumerate(zip(rutas, etiq)):
        g = carga(ruta)
        n = idx + 1
        print(f"\n  {et}  |  C={C(g)}  N={N(g)}  R={R(g)}")

        # Paso 1: normalizacion tonal
        # Bilateral: suaviza preservando bordes de componentes
        # Gamma<1: comprime brillos, redistribuye tonos medios
        # donde la textura de defectos es mas visible
        bil  = cv2.bilateralFilter(g, 9, 75, 75)
        gam5 = gamma(g, 0.5)
        gam6 = gamma(g, 0.6)
        cl3  = cv2.createCLAHE(3.0, (8, 8)).apply(g)
        print("    P1 normalizacion tonal - C | N:")
        for nm, im in [("Bilat", bil), ("Gamma0.5", gam5),
                       ("Gamma0.6", gam6), ("CLAHE3", cl3)]:
            print(f"      {nm}: C={C(im)} N={N(im)}")

        # Barrido sigma bilateral (de PyCharm)
        bil25  = cv2.bilateralFilter(g, 9, 25,  25)
        bil50  = cv2.bilateralFilter(g, 9, 50,  50)
        bil150 = cv2.bilateralFilter(g, 9, 150, 150)
        fig_comp(f"[Ind-{n}] P1a Variacion sigma Bilateral\n{et}",
                 [("Original", g), ("Bilat s=25", bil25), ("Bilat s=50", bil50),
                  ("Bilat s=75", bil), ("Bilat s=150", bil150)],
                 f"ind{n}_p1a_bilateral.png")
        fig_comp(f"[Ind-{n}] P1b Normalizacion tonal\n{et}",
                 [("Original", g), ("Bilateral s=75", bil),
                  ("Gamma g=0.5", gam5), ("Gamma g=0.6", gam6),
                  ("CLAHE 3.0", cl3)],
                 f"ind{n}_p1b_normalizacion.png")
        fig_hist(f"[Ind-{n}] Histogramas normalizacion\n{et}",
                 [("Original", g), ("Gamma g=0.5", gam5), ("CLAHE 3.0", cl3)],
                 f"ind{n}_p1_hist.png")

        # Paso 2: Unsharp Masking para revelar textura latente
        # Amplifica variaciones de alta frecuencia = irregularidades
        # superficiales (grietas, manchas, desgaste)
        base  = gam5
        blur9 = cv2.GaussianBlur(base, (9, 9), 10)
        u15 = np.uint8(np.clip(cv2.addWeighted(base, 1.5, blur9, -0.5, 0), 0, 255))
        u20 = np.uint8(np.clip(cv2.addWeighted(base, 2.0, blur9, -1.0, 0), 0, 255))
        u25 = np.uint8(np.clip(cv2.addWeighted(base, 2.5, blur9, -1.5, 0), 0, 255))
        print("    P2 Unsharp Masking - C | N:")
        for nm, im in [("a=1.5", u15), ("a=2.0", u20), ("a=2.5", u25)]:
            print(f"      {nm}: C={C(im)} N={N(im)}")
        fig_comp(f"[Ind-{n}] P2 Unsharp Masking: variacion alpha\n{et}",
                 [("Gamma 0.5 base", base), ("Unsharp a=1.5", u15),
                  ("Unsharp a=2.0", u20), ("Unsharp a=2.5", u25)],
                 f"ind{n}_p2_unsharp.png")

        # Paso 3: deteccion de defectos con morfologia (de PyCharm)
        # Canny: detecta bordes de componentes con dos sensibilidades
        # Cierre en bordes Canny: conecta bordes fragmentados
        # Top-Hat: extrae protuberancias/manchas sobre fondo local
        # Gradiente: contornos de componentes electricos
        base_mor   = u20
        e_soft     = cv2.Canny(base_mor, 30, 100)
        e_hard     = cv2.Canny(base_mor, 80, 200)
        canny_cierre = cv2.morphologyEx(e_soft, cv2.MORPH_CLOSE, se('rect', 3))
        th9        = cv2.morphologyEx(base_mor, cv2.MORPH_TOPHAT,   se('rect', 9))
        grad3      = cv2.morphologyEx(base_mor, cv2.MORPH_GRADIENT, se('rect', 3))

        # Barrido umbrales Canny (de PyCharm)
        fig_comp(f"[Ind-{n}] P3a Variacion umbrales Canny\n{et}",
                 [("Canny 20/60",  cv2.Canny(base_mor, 20,  60)),
                  ("Canny 30/100", e_soft),
                  ("Canny 50/150", cv2.Canny(base_mor, 50, 150)),
                  ("Canny 80/200", e_hard)],
                 f"ind{n}_p3a_canny.png")

        print("    P3 morfologia - C | N | B%:")
        for nm, im in [("CannyCierre", canny_cierre),
                       ("TopHat9", th9), ("Grad3", grad3)]:
            print(f"      {nm}: C={C(im)} N={N(im)} B={densidad_bordes(im)}%")
        fig_comp(f"[Ind-{n}] P3b Gradiente y Top-Hat\n{et}",
                 [("Unsharp 2.0 base", base_mor),
                  ("Canny+Cierre rect.3", canny_cierre),
                  ("Top-Hat rect.9x9", th9),
                  ("Gradiente rect.3x3", grad3)],
                 f"ind{n}_p3b_morfologia.png")

        # Pipeline final: Gamma->Unsharp->+TopHat 15%
        # El resultado final mantiene la imagen visible (no solo bordes)
        final = np.uint8(np.clip(
            cv2.addWeighted(base_mor, 0.85, th9, 0.15, 0), 0, 255))
        print(f"    FINAL: C {C(g)}->{C(final)} | "
              f"N {N(g)}->{N(final)} | B {densidad_bordes(g)}->{densidad_bordes(final)}%")
        fig_comp(f"[Ind-{n}] Pipeline final\n{et}",
                 [("Original", g), ("1.Gamma 0.5", base),
                  ("2.Unsharp 2.0", base_mor),
                  ("3.Top-Hat 9x9", th9), ("4.Suma 85/15 (final)", final)],
                 f"ind{n}_pipeline_final.png")
        fig_hist(f"[Ind-{n}] Hist: Original vs Final\n{et}",
                 [("Original", g), ("Final", final)],
                 f"ind{n}_hist_final.png")

        tabla.append({"id": f"Ind-{n}", "tipo": "industrial",
                      "C_orig": C(g),    "C_final": C(final),
                      "N_orig": N(g),    "N_final": N(final),
                      "R_orig": R(g),    "R_final": R(final),
                      "B_orig": densidad_bordes(g),
                      "B_final": densidad_bordes(final)})
    return tabla


# ================================================================
# PIPELINE C - SATELITALES
# Diagnostico:
#   Sat-1 (Landsat Villavicencio): ruido muy alto (R=8.63), N=3524
#   Sat-2 (Landsat Colombia Costa): ruido medio (R=5.04),  N=2406
#   Sat-3 (Sentinel Cartagena):    oscura, rango comprimido, N=35
#   Sat-4 (Sentinel Medellin):     oscura, rango comprimido, N=569
#
# Pipeline Landsat:  Bilateral(d=7,s=50) -> Apertura elip.3x3 ->
#                    Top-Hat elip.7x7 -> Black-Hat rect.21 ->
#                    suma 75/25 -> CLAHE(2.5)
# Pipeline Sentinel: Stretch lineal min-max -> CLAHE(4.0) ->
#                    Top-Hat elip.11x11 -> suma 80/20 -> CLAHE(2.0)
# Metrica Landsat:   R (ruido de sensor reducido)
# Metrica Sentinel:  C + N (rango expandido, estructuras visibles)
# ================================================================
def pipeline_satelital():
    print("\n=== PIPELINE C - SATELITALES ===")

    config = [
        {"ruta": f"{BASE}/satelital/eos/eos_1.jpeg",
         "et": "Sat-1: Landsat-8 Villavicencio Feb-2026",
         "tipo": "landsat", "n": 1},
        {"ruta": f"{BASE}/satelital/eos/eos_2.jpeg",
         "et": "Sat-2: Landsat-8 Colombia Costa May-2026",
         "tipo": "landsat", "n": 2},
        {"ruta": f"{BASE}/satelital/sentinel/sentinel_cartagena.jpg",
         "et": "Sat-3: Sentinel-2 Cartagena Ene-2025",
         "tipo": "sentinel", "n": 3},
        {"ruta": f"{BASE}/satelital/sentinel/sentinel_medellin.jpg",
         "et": "Sat-4: Sentinel-2 Medellin Ene-2025",
         "tipo": "sentinel", "n": 4},
    ]
    tabla = []

    for cfg in config:
        g  = carga(cfg["ruta"])
        n  = cfg["n"]
        et = cfg["et"]
        print(f"\n  {et}  |  C={C(g)}  N={N(g)}  R={R(g)}")

        if cfg["tipo"] == "landsat":
            # Paso 1: filtro bilateral - comparar parametros
            # d pequeno + sigma bajo: elimina ruido puntual preservando
            # bordes de cobertura terrestre (vegetacion/urbano/agua)
            bi5 = cv2.bilateralFilter(g, 5, 35,  35)
            bi7 = cv2.bilateralFilter(g, 7, 50,  50)
            bi9 = cv2.bilateralFilter(g, 9, 75,  75)
            print("    P1 bilateral - PSNR | C | N | R:")
            for nm, im in [("d=5,s=35", bi5), ("d=7,s=50", bi7),
                           ("d=9,s=75", bi9)]:
                print(f"      {nm}: PSNR={psnr(g,im)} C={C(im)} "
                      f"N={N(im)} R={R(im)}")
            fig_comp(f"[Sat-{n}] P1 Bilateral: variacion d y sigma\n{et}",
                     [("Original", g), ("Bilat d=5 s=35", bi5),
                      ("Bilat d=7 s=50", bi7), ("Bilat d=9 s=75", bi9)],
                     f"sat{n}_p1_bilateral.png")

            # Paso 2: apertura morfologica
            # Elimina artefactos puntuales: hot pixels, ruido de sensor residual
            base = bi7
            ap3e = cv2.morphologyEx(base, cv2.MORPH_OPEN, se('elip', 3))
            ap5e = cv2.morphologyEx(base, cv2.MORPH_OPEN, se('elip', 5))
            print("    P2 apertura - PSNR | C | N:")
            for nm, im in [("Aper elip.3x3", ap3e), ("Aper elip.5x5", ap5e)]:
                print(f"      {nm}: PSNR={psnr(g,im)} C={C(im)} N={N(im)}")
            fig_comp(f"[Sat-{n}] P2 Apertura morfologica\n{et}",
                     [("Bilateral d=7 base", base),
                      ("Apertura elip.3x3", ap3e),
                      ("Apertura elip.5x5", ap5e)],
                     f"sat{n}_p2_apertura.png")

            # Paso 3: Top-Hat y Black-Hat (de PyCharm)
            # Top-Hat: realza estructuras lineales brillantes (carreteras, rios)
            # Black-Hat: resalta elementos oscuros lineales (rios, carreteras)
            # Variacion de forma y tamano (de PyCharm)
            th7   = cv2.morphologyEx(ap3e, cv2.MORPH_TOPHAT,  se('elip', 7))
            th11  = cv2.morphologyEx(ap3e, cv2.MORPH_TOPHAT,  se('elip', 11))
            bh11  = cv2.morphologyEx(ap3e, cv2.MORPH_BLACKHAT, se('rect', 11))
            bh21  = cv2.morphologyEx(ap3e, cv2.MORPH_BLACKHAT, se('rect', 21))
            grad  = cv2.morphologyEx(ap3e, cv2.MORPH_GRADIENT, se('rect', 3))
            fig_comp(f"[Sat-{n}] P3a Variacion TopHat y BlackHat\n{et}",
                     [("Aper.3 base", ap3e),
                      ("TopHat elip.7", th7), ("TopHat elip.11", th11),
                      ("BlackHat rect.11", bh11), ("BlackHat rect.21", bh21)],
                     f"sat{n}_p3a_tophat_blackhat.png")
            print("    P3 TopHat/BlackHat/Grad - C | N:")
            for nm, im in [("TH7", th7), ("TH11", th11),
                           ("BH11", bh11), ("Grad3", grad)]:
                print(f"      {nm}: C={C(im)} N={N(im)}")
            fig_comp(f"[Sat-{n}] P3b Top-Hat y Gradiente\n{et}",
                     [("Aper.3 base", ap3e), ("Top-Hat elip.7x7", th7),
                      ("Top-Hat elip.11x11", th11), ("Gradiente rect.3x3", grad)],
                     f"sat{n}_p3b_tophat.png")

            # Pipeline final: apertura + TopHat 25% -> CLAHE recupera contraste
            suma  = cv2.addWeighted(ap3e, 0.75, th7, 0.25, 0)
            final = cv2.createCLAHE(2.5, (8, 8)).apply(suma)
            p1lbl, p1im = "1.Bilat d=7", bi7
            p2lbl, p2im = "2.Aper elip.3", ap3e
            p3lbl, p3im = "3.TopHat 7x7", th7

        else:  # sentinel: oscura, rango comprimido
            # Paso 1: expansion de rango dinamico
            # Sentinel-2 comprimido: solo usa 85% del rango [0-255]
            # Stretch lineal lleva [min,max] -> [0,255]
            mn, mx = int(g.min()), int(g.max())
            stretch = np.uint8(np.clip(
                (g.astype(np.float32) - mn) / (mx - mn + 1e-9) * 255,
                0, 255))
            lut  = np.array([((i / 255.0)**0.5) * 255
                             for i in range(256)], dtype=np.uint8)
            gam5 = cv2.LUT(g, lut)
            print(f"    P1 expansion (min={mn} max={mx}) - C | N:")
            for nm, im in [("Stretch", stretch), ("Gamma raiz", gam5)]:
                print(f"      {nm}: C={C(im)} N={N(im)}")
            fig_comp(f"[Sat-{n}] P1 Expansion de rango dinamico\n{et}",
                     [("Original", g), ("Stretch lineal", stretch),
                      ("Gamma g=0.5", gam5)],
                     f"sat{n}_p1_expansion.png")
            fig_hist(f"[Sat-{n}] Histogramas expansion\n{et}",
                     [("Original", g), ("Stretch", stretch),
                      ("Gamma g=0.5", gam5)],
                     f"sat{n}_p1_hist.png")

            # Paso 2: CLAHE sobre stretch - comparar clipLimit
            # clipLimit alto: imagen expandida aun tiene poca varianza local
            base = stretch
            cl3 = cv2.createCLAHE(3.0, (8, 8)).apply(base)
            cl4 = cv2.createCLAHE(4.0, (8, 8)).apply(base)
            cl5 = cv2.createCLAHE(5.0, (8, 8)).apply(base)
            print("    P2 CLAHE - C | N:")
            for nm, im in [("clip3", cl3), ("clip4", cl4), ("clip5", cl5)]:
                print(f"      {nm}: C={C(im)} N={N(im)}")
            fig_comp(f"[Sat-{n}] P2 CLAHE: variacion clipLimit\n{et}",
                     [("Stretch base", base), ("CLAHE 3.0", cl3),
                      ("CLAHE 4.0", cl4), ("CLAHE 5.0", cl5)],
                     f"sat{n}_p2_clahe.png")
            fig_hist(f"[Sat-{n}] Histogramas CLAHE\n{et}",
                     [("Stretch", base), ("CLAHE 3.0", cl3),
                      ("CLAHE 4.0", cl4), ("CLAHE 5.0", cl5)],
                     f"sat{n}_p2_hist.png")

            # Paso 3: Top-Hat + Black-Hat (de PyCharm) para estructuras finas
            # Top-Hat elip.11: estructuras urbanas, costas, bordes de parcelas
            # Black-Hat rect.21: rios, carreteras oscuras sobre fondo claro
            # Variacion de forma y tamano (de PyCharm)
            base_mor = cl4
            th7   = cv2.morphologyEx(base_mor, cv2.MORPH_TOPHAT,  se('elip', 7))
            th11  = cv2.morphologyEx(base_mor, cv2.MORPH_TOPHAT,  se('elip', 11))
            bh11  = cv2.morphologyEx(base_mor, cv2.MORPH_BLACKHAT, se('rect', 11))
            bh21  = cv2.morphologyEx(base_mor, cv2.MORPH_BLACKHAT, se('rect', 21))
            grad  = cv2.morphologyEx(base_mor, cv2.MORPH_GRADIENT, se('elip', 3))
            fig_comp(f"[Sat-{n}] P3a Variacion TopHat y BlackHat\n{et}",
                     [("CLAHE4 base", base_mor),
                      ("TopHat elip.7", th7), ("TopHat elip.11", th11),
                      ("BlackHat rect.11", bh11), ("BlackHat rect.21", bh21)],
                     f"sat{n}_p3a_tophat_blackhat.png")
            print("    P3 TopHat/BlackHat/Grad - C | N:")
            for nm, im in [("TH7", th7), ("TH11", th11),
                           ("BH21", bh21), ("Grad3", grad)]:
                print(f"      {nm}: C={C(im)} N={N(im)}")
            fig_comp(f"[Sat-{n}] P3b Top-Hat y Gradiente\n{et}",
                     [("CLAHE 4.0 base", base_mor), ("Top-Hat elip.7x7", th7),
                      ("Top-Hat elip.11x11", th11), ("Gradiente elip.3x3", grad)],
                     f"sat{n}_p3b_tophat.png")

            # Pipeline final: CLAHE + TopHat 20% -> CLAHE 2.0
            suma  = cv2.addWeighted(base_mor, 0.80, th11, 0.20, 0)
            final = cv2.createCLAHE(2.0, (8, 8)).apply(suma)
            p1lbl, p1im = "1.Stretch", stretch
            p2lbl, p2im = "2.CLAHE 4.0", cl4
            p3lbl, p3im = "3.TopHat 11x11", th11

        print(f"    FINAL: C {C(g)}->{C(final)} | "
              f"N {N(g)}->{N(final)} | R {R(g)}->{R(final)} | "
              f"B {densidad_bordes(g)}->{densidad_bordes(final)}%")
        fig_comp(f"[Sat-{n}] Pipeline final\n{et}",
                 [("Original", g), (p1lbl, p1im),
                  (p2lbl, p2im), (p3lbl, p3im), ("Final", final)],
                 f"sat{n}_pipeline_final.png")
        fig_hist(f"[Sat-{n}] Hist: Original vs Final\n{et}",
                 [("Original", g), ("Final", final)],
                 f"sat{n}_hist_final.png")

        tabla.append({"id": f"Sat-{n}", "tipo": "satelital",
                      "C_orig": C(g),    "C_final": C(final),
                      "N_orig": N(g),    "N_final": N(final),
                      "R_orig": R(g),    "R_final": R(final),
                      "B_orig": densidad_bordes(g),
                      "B_final": densidad_bordes(final)})
    return tabla


# ================================================================
# TABLA RESUMEN
# ================================================================
def tabla_resumen(filas):
    notas = {
        "Med-1": "C+: bajo contraste tonal corregido",
        "Med-2": "C+: bajo contraste tonal corregido",
        "Med-3": "C+: bajo contraste tonal corregido",
        "Ind-1": "N+ B+: textura de defectos revelada",
        "Ind-2": "N+ B+: textura superficial visible",
        "Sat-1": "R-: ruido de sensor reducido (metrica primaria)",
        "Sat-2": "R-: ruido de sensor reducido (metrica primaria)",
        "Sat-3": "C+ N+: rango expandido, estructuras visibles",
        "Sat-4": "C+ N+: rango expandido, estructuras visibles",
    }

    lineas = []
    sep = "=" * 120
    lineas.append(sep)
    lineas.append("TABLA RESUMEN  C=contraste RMS  N=nitidez (var.Lap.)  "
                  "R=ruido estimado (Gauss5)  B=densidad bordes Canny (%)")
    lineas.append(sep)
    lineas.append(
        f"{'ID':<10}{'Tipo':<13}{'C orig':>8}{'C fin':>8}{'DC%':>7}"
        f"{'N orig':>10}{'N fin':>9}{'DN%':>8}"
        f"{'R orig':>8}{'R fin':>7}{'DR%':>7}"
        f"{'B orig':>8}{'B fin':>7}{'DB%':>7}  Objetivo verificado"
    )
    lineas.append("-" * 120)
    for m in filas:
        dc = round((m['C_final'] / m['C_orig'] - 1) * 100, 1)
        dn = round((m['N_final'] / m['N_orig'] - 1) * 100, 1)
        dr = round((m['R_final'] / m['R_orig'] - 1) * 100, 1)
        db = round((m['B_final'] / m['B_orig'] - 1) * 100, 1) \
             if m['B_orig'] > 0 else 0.0
        lineas.append(
            f"{m['id']:<10}{m['tipo']:<13}"
            f"{m['C_orig']:>8}{m['C_final']:>8}{dc:>6}%"
            f"{m['N_orig']:>10}{m['N_final']:>9}{dn:>7}%"
            f"{m['R_orig']:>8}{m['R_final']:>7}{dr:>6}%"
            f"{m['B_orig']:>8}{m['B_final']:>7}{db:>6}%"
            f"  {notas.get(m['id'], '')}"
        )

    tabla_txt = "\n".join(lineas)
    print("\n" + tabla_txt)

    ruta_txt = os.path.join(OUT_TXT, "tabla_resumen.txt")
    with open(ruta_txt, "w", encoding="utf-8") as f:
        f.write(tabla_txt + "\n")
    print(f"\n  -> {ruta_txt}")


if __name__ == "__main__":
    t1 = pipeline_medica()
    t2 = pipeline_industrial()
    t3 = pipeline_satelital()
    tabla_resumen(t1 + t2 + t3)
    n_figs = len([f for f in os.listdir(OUT) if f.endswith('.png')])
    print(f"\n{n_figs} figuras guardadas en: {OUT}/")
