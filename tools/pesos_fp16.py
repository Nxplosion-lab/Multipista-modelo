"""modelo-6: el mismo motor que modelo-5 (Demucs de 6 pistas) con los pesos guardados en 16 bits.

Por qué: la descarga baja de 113 MB a 57 MB y el sonido no cambia. Los pesos vuelven a 32 bits con un Cast
al empezar cada trozo (27 M de números, unos milisegundos) y todo el cálculo sigue en 32 bits.
Medido con una canción real (09-12-2026): la diferencia con modelo-5 queda entre 53 y 84 dB por debajo de
cada pista (inaudible) y la velocidad es la misma.

Uso: python tools/pesos_fp16.py entrada.onnx salida.onnx
La app abre el modelo sin optimizar (NO_OPT): así ONNX Runtime no vuelve a juntar los Cast con los pesos.
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main(entrada: str, salida: str) -> None:
    m = onnx.load(entrada)
    g = m.graph
    nuevos, casts = [], []
    for ini in list(g.initializer):
        # Solo los pesos grandes: los pequeños (escalas, formas) no ahorran nada y así no se tocan
        if ini.data_type == TensorProto.FLOAT and int(np.prod(ini.dims)) >= 1024:
            medio = numpy_helper.from_array(numpy_helper.to_array(ini).astype(np.float16), ini.name + "__h")
            g.initializer.remove(ini)
            nuevos.append(medio)
            casts.append(helper.make_node("Cast", [medio.name], [ini.name], to=TensorProto.FLOAT, name=ini.name + "__cast"))
    g.initializer.extend(nuevos)
    nodos = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodos)  # los Cast primero: el grafo tiene que quedar en orden
    onnx.save(m, salida)
    print(f"pesos pasados a 16 bits: {len(casts)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
