"""Comprueba que dos modelos de 6 pistas suenan igual: misma entrada, diferencia por pista en dB.

Uso: python tools/comparar_modelos.py viejo.onnx nuevo.onnx [minimo_dB]
Sale con error si alguna pista con sonido difiere menos de minimo_dB (45 por defecto) de la del modelo viejo.
La entrada es sintética (bombo, bajo, acordes y ruido) para no depender de canciones con derechos."""
import sys

import numpy as np
import onnxruntime as ort

N = 171_990
SR = 44_100


def senal() -> np.ndarray:
    t = np.arange(N * 3) / SR
    bombo = np.sin(2 * np.pi * 55 * t) * np.exp(-((t % 0.5) * 12))
    bajo = 0.4 * np.sign(np.sin(2 * np.pi * 82.4 * t))
    acorde = sum(0.15 * np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0))
    ruido = 0.05 * np.random.default_rng(1).standard_normal(t.size)
    x = (bombo + bajo + acorde + ruido) * 0.3
    return np.stack([x, np.roll(x, 100)]).astype(np.float32)


def correr(ruta: str, x: np.ndarray) -> np.ndarray:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # como en la app
    s = ort.InferenceSession(ruta, so)
    nombre = s.get_inputs()[0].name
    return np.concatenate([s.run(None, {nombre: x[None, :, i:i + N]})[0][0] for i in range(0, x.shape[1], N)], -1)


def main() -> int:
    minimo = float(sys.argv[3]) if len(sys.argv) > 3 else 45.0
    x = senal()
    a, b = correr(sys.argv[1], x), correr(sys.argv[2], x)
    mal = False
    for i, nombre in enumerate(["batería", "bajo", "otras", "voz", "guitarra", "piano"]):
        s = float(np.sum(a[i] ** 2))
        e = float(np.sum((a[i] - b[i]) ** 2)) + 1e-20
        nivel = 10 * np.log10(s / a[i].size + 1e-20)
        dif = 10 * np.log10(s / e + 1e-20)
        print(f"{nombre:9s} nivel {nivel:6.1f} dB  diferencia {dif:6.1f} dB por debajo")
        if nivel > -60 and dif < minimo:
            mal = True
    return 1 if mal else 0


if __name__ == "__main__":
    sys.exit(main())
