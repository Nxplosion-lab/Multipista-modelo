"""Exporta Demucs de 6 pistas (htdemucs_6s: batería, bajo, otras, voz, guitarra, piano) a ONNX para el móvil.
modelo-5, el motor de NXtract desde la 0.4.0 (Juan, 08-12-2026: siempre 6 pistas). Copia de exportar_modelo.py del repo
de la app (htdemucs de 4 pistas), cambiando solo el modelo y el orden de pistas.

Se lanza a mano en GitHub Actions («Exportar el modelo») o en un PC con Python:
    pip install demucs onnx onnxruntime
    python tools/exportar_demucs6.py

Saca modelos/htdemucs6.onnx y su huella SHA-256, que va en GestorDeModelo.SHA256.
Al final comprueba con ONNX Runtime que el modelo exportado da lo mismo que el original
(diferencia máxima por debajo de 1e-3), porque un modelo mal exportado separa mal sin dar error.
"""
import hashlib
from fractions import Fraction
import pathlib
import sys

import math

import numpy as np
import torch
import torch.nn.functional as F
import demucs.hdemucs as hd
import demucs.htdemucs as ht
import demucs.transformer as tr
import onnx
from onnx import TensorProto, helper
from demucs.pretrained import get_model
import os
import time

# Trozo de 3,9 s (antes 7,8, el de entrenamiento): con 7,8 s el modelo pedía 2,3 GB al separar y Android cerraba
# la app; con 3,9 s son ~0,8 GB y va más rápido por segundo de canción (medido 07-12-2026). Igual que SeparadorDemucs.TAM_TROZO.
SEGMENTO = Fraction(39, 10)
TAM_TROZO = int(44100 * SEGMENTO)  # 171_990
SALIDA = pathlib.Path(__file__).resolve().parent.parent / "modelos" / "htdemucs6.onnx"
FUENTES = ["drums", "bass", "other", "vocals", "guitar", "piano"]


def _pad1d(x, paddings, mode="constant", value=0.0):
    """Igual que el de Demucs, sin su assert final: compara datos y torch.export no admite eso."""
    length = x.shape[-1]
    padding_left, padding_right = paddings
    if mode == "reflect":
        max_pad = max(padding_left, padding_right)
        if length <= max_pad:
            extra_pad = max_pad - length + 1
            extra_pad_right = min(padding_right, extra_pad)
            extra_pad_left = extra_pad - extra_pad_right
            paddings = (padding_left - extra_pad_left, padding_right - extra_pad_right)
            x = F.pad(x, (extra_pad_left, extra_pad_right))
    return F.pad(x, paddings, mode, value)


def _ispec(self, z, length=None, scale=0):
    """Igual que HTDemucs._ispec, pero rellenando la parte real y la imaginaria por separado:
    el exportador de ONNX no sabe rellenar tensores complejos (fallo del 02-12-2026)."""
    hl = self.hop_length // (4 ** scale)
    r = torch.view_as_real(z)            # [..., Fr, T, 2]
    r = F.pad(r, (0, 0, 0, 0, 0, 1))     # una frecuencia más
    r = F.pad(r, (0, 0, 2, 2))           # dos tramas a cada lado
    z = torch.view_as_complex(r.contiguous())
    pad = hl // 2 * 3
    le = hl * int(math.ceil(length / hl)) + 2 * pad
    *otras, fr, tr_ = z.shape
    x = _istft(z.reshape(-1, fr, tr_), hl, le).reshape(*otras, le)
    return x[..., pad: pad + length]


def _istft(z, hop, length):
    """Igual que torch.istft(normalized=True, center=True, ventana Hann), que es lo que usa Demucs.
    El exportador convertía el solapar-y-sumar de torch.istft en 4.097 ScatterND que copian el tensor entero
    cada vez: era el 51 % del tiempo en PC y en el móvil tardaba 20 min en un 3 % de canción (07-12-2026).
    Aquí se suma con k desplazamientos (k = n_fft / hop = 4) y la envolvente de las ventanas es una constante.
    Medido contra torch.istft: diferencia máxima 9,5e-7."""
    b, fr, t = z.shape
    n = 2 * fr - 2
    k = n // hop
    # La ventana se calcula con numpy para que en ONNX quede como constante (igual que torch.hann_window)
    wn_np = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)
    w = torch.from_numpy(wn_np * np.float32(n ** 0.5))
    tramas = torch.fft.irfft(z, n=n, dim=1) * w[None, :, None]   # [b, n, t]
    tramas = tramas.transpose(1, 2).reshape(b, t, k, hop)
    total = t + k - 1
    out = 0
    for j in range(k):  # el bloque j de cada trama cae j saltos más tarde
        out = out + F.pad(tramas[:, :, j, :], (0, 0, j, k - 1 - j))
    out = out.reshape(b, total * hop)
    wn = (wn_np ** 2).reshape(k, hop)
    env = np.zeros((total, hop), np.float32)
    for j in range(k):
        env[j:j + t] += wn[j]
    env = env.reshape(-1)
    env[env < 1e-11] = 1.0
    out = out / torch.from_numpy(env)
    return out[:, n // 2: n // 2 + length]


def _sin_2d(d_model, height, width, device="cpu", max_period=10000):
    """Igual que transformer.create_2d_sin_embedding, calculado con numpy: solo depende del tamaño y en ONNX
    queda como constante. El original salía con arange de tipos mezclados y ONNX Runtime no cargaba el modelo.
    Medido: diferencia máxima con el original 2,3e-5."""
    pe = np.zeros((d_model, height, width), dtype=np.float32)
    half = int(d_model / 2)
    div = np.exp(np.arange(0, half, 2, dtype=np.float64) * -(math.log(max_period) / half))
    pw = np.arange(width, dtype=np.float64)[:, None] * div
    ph = np.arange(height, dtype=np.float64)[:, None] * div
    pe[0:half:2] = np.sin(pw).T[:, None, :]
    pe[1:half:2] = np.cos(pw).T[:, None, :]
    pe[half::2] = np.sin(ph).T[:, :, None]
    pe[half + 1::2] = np.cos(ph).T[:, :, None]
    return torch.from_numpy(pe)[None].to(device)


def _indices_a_int64(ruta: pathlib.Path) -> None:
    """El exportador sin optimizar deja índices int32 en ScatterND/GatherND, que ONNX exige en int64:
    se pone un Cast delante de cada uno. Y se guarda todo en un solo fichero, que es lo que descarga la app."""
    m = onnx.load(str(ruta))
    nodos = []
    for i, n in enumerate(list(m.graph.node)):
        if n.op_type in ("ScatterND", "GatherND"):
            sal = f"{n.input[1]}_i64_{i}"
            nodos.append(helper.make_node("Cast", [n.input[1]], [sal], to=TensorProto.INT64, name=f"cast_i64_{i}"))
            n.input[1] = sal
        nodos.append(n)
    del m.graph.node[:]
    m.graph.node.extend(nodos)
    for f in ruta.parent.glob(ruta.name + ".data"):
        f.unlink()
    onnx.save(m, str(ruta), save_as_external_data=False)


tr.create_2d_sin_embedding = _sin_2d
hd.pad1d = _pad1d
ht.pad1d = _pad1d
ht.HTDemucs._ispec = _ispec


def _modelo():
    # PRUEBA_LOCAL=1: pesos al azar con la misma forma, para medir tiempos sin descargar los pesos de Meta
    if os.environ.get("PRUEBA_LOCAL"):
        torch.manual_seed(0)
        return ht.HTDemucs(FUENTES, segment=SEGMENTO, bottom_channels=512).eval()
    m = get_model("htdemucs_6s").models[0].eval()
    m.segment = SEGMENTO  # si no, Demucs rellena cada trozo hasta 7,8 s y se pierde lo ganado
    return m


def prueba_808(ses):
    """Base de trap sintética (808 que baja de tono, bombo, charles y pad): ¿el 808 cae en la pista de bajo?
    Con SCNet (0.3.5) el bajo de algunas canciones urbanas salía vacío (Juan, 08-12-2026)."""
    fs = 44100; t = np.arange(TAM_TROZO) / fs
    b808 = np.zeros_like(t)
    for k, f in enumerate([49.0, 49.0, 41.2, 55.0]):
        a = k * 0.97; m = (t >= a) & (t < a + 0.95); tt = t[m] - a
        fase = 2 * np.pi * np.cumsum(f * (1 + 0.6 * np.exp(-tt * 30))) / fs
        b808[m] = np.tanh(1.8 * np.sin(fase)) * np.exp(-tt * 1.2) * 0.45
    bombo = sum(np.where((t >= a) & (t < a + .12), np.sin(2 * np.pi * 90 * (t - a) * np.exp(-(t - a) * 18)) * np.exp(-(t - a) * 30), 0) for a in np.arange(0, 3.9, 0.485)) * .5
    hat = np.random.default_rng(0).normal(0, 1, len(t)) * sum(np.where((t >= a) & (t < a + .02), 1, 0) for a in np.arange(0, 3.9, 0.121)) * .04
    pad = sum(np.sin(2 * np.pi * f * t) for f in [196, 233.1, 293.7]) * .03
    mez = (b808 + bombo + hat + pad).astype(np.float32)
    x = np.stack([mez, mez])[None]
    y = ses.run(None, {ses.get_inputs()[0].name: x})[0][0]
    rms = lambda v: 20 * np.log10(np.sqrt(np.mean(v ** 2)) + 1e-9)
    print(f"Prueba 808: 808 real {rms(b808):.1f} dB · " + " · ".join(f"{n} {rms(y[i]):.1f} dB" for i, n in enumerate(FUENTES)))


def main() -> int:
    modelo = _modelo()
    fuentes = list(modelo.sources)
    if fuentes != FUENTES:
        print(f"Orden de pistas inesperado: {fuentes}. Revisa Pista en el núcleo.")
        return 1
    x = torch.randn(1, 2, TAM_TROZO) * 0.1
    SALIDA.parent.mkdir(exist_ok=True)
    with torch.no_grad():
        ref = modelo(x).numpy()
    with torch.no_grad():
        torch.onnx.export(modelo, (x,), str(SALIDA), input_names=["mezcla"], output_names=["pistas"],
                          opset_version=18, dynamo=True,
                          optimize=False)  # la optimización se colgaba más de 20 min sin terminar
    _indices_a_int64(SALIDA)

    import onnxruntime as ort
    # Se guarda ya optimizado (nivel básico, vale para cualquier móvil): si no, el móvil tarda minutos en cargarlo
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = str(SALIDA)
    ort.InferenceSession(str(SALIDA), so, providers=["CPUExecutionProvider"])
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.enable_cpu_mem_arena = False
    so.intra_op_num_threads = 4
    ses = ort.InferenceSession(str(SALIDA), so, providers=["CPUExecutionProvider"])
    t0 = time.time()
    out = ses.run(None, {ses.get_inputs()[0].name: x.numpy()})[0]
    print(f"Un trozo de {TAM_TROZO / 44100:.1f} s tarda {time.time() - t0:.1f} s en este PC (4 hilos)")
    dif = float(np.abs(out - ref).max())
    huella = hashlib.sha256(SALIDA.read_bytes()).hexdigest()
    mb = SALIDA.stat().st_size / 1e6
    print(f"Modelo: {SALIDA} · {mb:.1f} MB · SHA-256 {huella}")
    print(f"Diferencia máxima con PyTorch: {dif:.2e}")
    escatter = sum(1 for n in onnx.load(str(SALIDA)).graph.node if n.op_type == "ScatterND")
    print(f"ScatterND en el modelo: {escatter}")
    if dif > 1e-3:
        print("FALLO: el modelo exportado no da lo mismo que el original")
        return 1
    if not os.environ.get("PRUEBA_LOCAL"):
        prueba_808(ses)
    print("1 de 1 comprobaciones pasan")
    return 0


if __name__ == "__main__":
    sys.exit(main())
