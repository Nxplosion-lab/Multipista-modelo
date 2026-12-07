# Multipista · modelo de separación

Aquí solo está el modelo que usa la app Multipista para separar las canciones en voz, batería, bajo y otros.
El código de la app está en otro repositorio, privado.

- Modelo: Demucs `htdemucs` de Meta (licencia MIT), exportado a ONNX.
- `modelo-3` (desde MPX 0.2.3): `htdemucs-3.onnx` (175,2 MB), separa unas 2 veces más rápido; SHA-256 `99299433588fcd7af49b684b8bdfe92fb099282f50d9ba0b406a16d766da8501`
- `modelo-2` (0.2.2): `htdemucs-2.onnx` (254,2 MB), ya optimizado; SHA-256 `37a4aeecb8eb4b8cf693c92c8f480cd861a826ae5e3e6a6c3ccb6c5d9577c15c`
- `modelo-1` (0.2.0 y 0.2.1): `htdemucs.onnx` (294,6 MB); SHA-256 `8e5d8f8c949526582fe4365f28161c16f5aa71b7ba2108d7cba36dd3f9f11c4a`
