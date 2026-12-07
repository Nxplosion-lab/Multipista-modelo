"""Exporta SCNet (pequeño, 4 pistas; Starry Tong, licencia MIT) a ONNX para la app NXtract, en GitHub Actions.
Si CALIDAD=1, además mide la calidad en MUSDB (lo que se hizo el 07-12-2026 para elegirlo).

    python tools/probar_scnet.py CARPETA_CODIGO_SCNET PESOS.th

1. Exporta SCNet a ONNX con trozos de SEGUNDOS (por defecto 5,5 s; el modelo se entrenó con 11 s).
2. Comprueba que el ONNX da lo mismo que PyTorch.
3. Mide la calidad (SDR, en dB: más es mejor) en las 50 canciones de prueba de MUSDB (fragmentos de 7 s)
   con el modelo original entero y con el ONNX troceado como lo hará la app, para ver si trocear lo estropea.
Los pesos no se pueden bajar desde la sesión de trabajo; por eso esto corre aquí.
"""
import hashlib, os, pathlib, sys, time, types
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, sys.argv[1])
import scnet.SCNet as S
import scnet.separation as SEP

SEGUNDOS = [float(s) for s in os.environ.get("SEGUNDOS", "5.5").split(",")]
SOLAPE = 22_050  # medio segundo, igual que la app
SALIDA = pathlib.Path("modelos")


def _istft(z, hop, length):
    """torch.istft(normalized=True, center=True, ventana rectangular, que es la que usa SCNet) sin ScatterND:
    el exportador convertía el solapar-y-sumar en miles de copias del tensor (lección de Demucs, 07-12-2026)."""
    b, fr, t = z.shape
    n = 2 * fr - 2
    k = n // hop
    tramas = torch.fft.irfft(z, n=n, dim=1) * np.float32(n ** 0.5)
    tramas = tramas.transpose(1, 2).reshape(b, t, k, hop)
    total = t + k - 1
    out = 0
    for j in range(k):
        out = out + F.pad(tramas[:, :, j, :], (0, 0, j, k - 1 - j))
    out = out.reshape(b, total * hop)
    env = np.zeros((total, hop), np.float32)
    for j in range(k):
        env[j:j + t] += 1.0
    env = env.reshape(-1)
    out = out / torch.from_numpy(env)
    return out[:, n // 2: n // 2 + length]


def _mats(T):
    """DFT real de longitud T como matrices: el DFT de ONNX Runtime con longitudes que no son potencia de 2
    se llevaba la mitad del tiempo (medido 07-12-2026). T es fijo para un tamaño de trozo: queda como constante."""
    k = np.arange(T // 2 + 1); t = np.arange(T)
    ang = 2 * np.pi * np.outer(t, k) / T
    c = np.cos(ang) / np.sqrt(T); s = -np.sin(ang) / np.sqrt(T)
    w = np.full(T // 2 + 1, 2.0); w[0] = 1.0
    if T % 2 == 0: w[-1] = 1.0
    ic = (np.cos(ang) * w).T / np.sqrt(T); is_ = (-np.sin(ang) * w).T / np.sqrt(T)
    is_[0] = 0
    if T % 2 == 0: is_[-1] = 0
    f = lambda a: torch.from_numpy(a.astype(np.float32))
    return f(c), f(s), f(ic), f(is_)


def _fc_forward(self, x):
    x = x.float()
    if self.inverse:
        h = self.channels // 2
        _, _, ic, is_ = _mats(2 * (x.shape[3] - 1))
        return x[:, :h] @ ic + x[:, h:] @ is_
    c, s, _, _ = _mats(x.shape[3])
    return torch.cat([x @ c, x @ s], dim=1)


def _forward(self, x):
    """Igual que SCNet.forward, con la iSTFT de arriba."""
    B = x.shape[0]
    padding = self.hop_length - x.shape[-1] % self.hop_length
    if (x.shape[-1] + padding) // self.hop_length % 2 == 0:
        padding += self.hop_length
    x = F.pad(x, (0, padding))
    L = x.shape[-1]
    x = x.reshape(-1, L)
    x = torch.view_as_real(torch.stft(x, **self.stft_config, return_complex=True))
    x = x.permute(0, 3, 1, 2).reshape(x.shape[0] // self.audio_channels, x.shape[3] * self.audio_channels, x.shape[1], x.shape[2])
    B, C, Fr, T = x.shape
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) / (1e-5 + std)
    sk, sl, so = deque(), deque(), deque()
    for sd in self.encoder:
        x, skip, lengths, ol = sd(x); sk.append(skip); sl.append(lengths); so.append(ol)
    x = self.separation_net(x)
    for fu, su in self.decoder:
        x = fu(x, sk.pop()); x = su(x, sl.pop(), so.pop())
    x = x.view(B, self.dims[0], -1, Fr, T)
    x = x * std[:, None] + mean[:, None]
    x = x.reshape(-1, 2, Fr, T).permute(0, 2, 3, 1)
    x = _istft(torch.view_as_complex(x.contiguous()), self.hop_length, L)
    return x.reshape(B, len(self.sources), self.audio_channels, -1)[:, :, :, :-padding]


def trocear(fn, mezcla, n):
    """Como Troceador.separar de la app: trozos de n muestras, medio segundo de solape con rampas lineales."""
    largo = mezcla.shape[-1]
    out = np.zeros((4, 2, largo), np.float32)
    paso = n - SOLAPE
    rampa = np.linspace(0, 1, SOLAPE, dtype=np.float32)
    ini = 0
    while True:
        trozo = np.zeros((1, 2, n), np.float32)
        fin = min(ini + n, largo)
        trozo[0, :, :fin - ini] = mezcla[:, ini:fin]
        p = fn(trozo)[0][:, :, :fin - ini]
        if ini > 0:
            s = min(SOLAPE, fin - ini)
            p[:, :, :s] *= rampa[:s]
            out[:, :, ini:ini + s] *= 1 - rampa[:s]
        out[:, :, ini:fin] += p
        if fin >= largo:
            return out
        ini += paso


def sdr(ref, est):
    return 10 * np.log10((np.sum(ref ** 2) + 1e-8) / (np.sum((ref - est) ** 2) + 1e-8))


def main():
    torch.manual_seed(0)
    m = S.SCNet().eval()
    ck = torch.load(sys.argv[2], map_location="cpu")
    m.load_state_dict({k.removeprefix("module."): v for k, v in ck["best_state"].items()})
    print(f"SCNet: {sum(p.numel() for p in m.parameters()) / 1e6:.1f} M parámetros, pistas {m.sources}")
    original = types.MethodType(S.SCNet.forward, m)
    SEP.FeatureConversion.forward = _fc_forward
    m.forward = types.MethodType(_forward, m)

    import onnx, onnxruntime as ort
    SALIDA.mkdir(exist_ok=True)
    sesiones = {}
    for seg in SEGUNDOS:
        n = int(44100 * seg)
        ruta = SALIDA / f"scnet-{seg:g}s.onnx"
        x = torch.randn(1, 2, n) * 0.1
        with torch.no_grad():
            ref = original(x).numpy()
            torch.onnx.export(m, (x,), str(ruta), input_names=["mezcla"], output_names=["pistas"],
                              opset_version=18, dynamo=True, optimize=False)
        onnx.save(onnx.load(str(ruta)), str(ruta), save_as_external_data=False)
        for f in SALIDA.glob(ruta.name + ".data"): f.unlink()
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = str(ruta)
        ort.InferenceSession(str(ruta), so, providers=["CPUExecutionProvider"])
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.enable_cpu_mem_arena = False
        ses = ort.InferenceSession(str(ruta), so, providers=["CPUExecutionProvider"])
        t0 = time.time(); out = ses.run(None, {"mezcla": x.numpy()})[0]
        dif = float(np.abs(out - ref).max())
        print(f"Trozo {seg:g} s: {ruta.stat().st_size / 1e6:.1f} MB, SHA-256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}, "
              f"{time.time() - t0:.2f} s, diferencia con PyTorch {dif:.2e}")
        if dif > 1e-3:
            print("FALLO: el ONNX no da lo mismo que el original"); return 1
        sesiones[seg] = (ses, n)
    if not os.environ.get("CALIDAD"):
        print("1 de 1 comprobaciones pasan")
        return 0

    import musdb
    db = musdb.DB(download=True, subsets="test")
    orden = ["drums", "bass", "other", "vocals"]
    notas = {k: [] for k in ["original"] + [f"{s:g}" for s in SEGUNDOS]}
    for pista in db:
        mezcla = pista.audio.T.astype(np.float32)
        refs = np.stack([pista.targets[o].audio.T for o in orden]).astype(np.float32)
        with torch.no_grad():
            est = original(torch.from_numpy(mezcla)[None]).numpy()[0]
        notas["original"].append([sdr(refs[i], est[i]) for i in range(4)])
        for seg, (ses, n) in sesiones.items():
            est = trocear(lambda t: ses.run(None, {"mezcla": t})[0], mezcla, n)
            notas[f"{seg:g}"].append([sdr(refs[i], est[i]) for i in range(4)])
    print(f"\nCalidad en {len(db)} fragmentos de MUSDB (mediana de SDR en dB: batería, bajo, otros, voz · media)")
    for k, v in notas.items():
        med = np.median(np.array(v), axis=0)
        nombre = "Modelo original entero" if k == "original" else f"ONNX en trozos de {k} s"
        print(f"  {nombre:28s} " + " ".join(f"{x:5.2f}" for x in med) + f"  · {med.mean():.2f}")
    print("1 de 1 comprobaciones pasan")
    return 0


if __name__ == "__main__":
    sys.exit(main())
