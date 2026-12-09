"""Web demo 4 model pada dataset gabungan 10 kecamatan (E15-E18).

Halaman:
  /cuaca      E15  LSTM prakiraan cuaca 6 x 30 hari
  /lstm       E16  LSTM prediksi varietas
  /rf         E17  Random Forest prediksi varietas
  /hybrid     E18  prakiraan musim LSTM + Random Forest

Persiapan (sekali, sesudah E15 & E18):  python -m pipelines.gabungan.buat_bundle_demo
Jalankan:                              python -m apps.app_demo_gabungan   -> http://127.0.0.1:8002
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.app.gabungan_inference import DemoGabungan

STATIC = Path(__file__).parent / "demo_gabungan"
app = FastAPI(title="Demo model varietas - 10 kecamatan Aceh")
ENGINE = DemoGabungan()
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class VarietasRequest(BaseModel):
    model: str
    id_lokasi: str
    musim_tanam: str
    varian: str = "2"
    tanah: dict[str, Any] | None = None


@app.get("/api/meta")
def meta():
    return ENGINE.meta()


@app.get("/api/cuaca")
def cuaca(lokasi: str, tanggal: str):
    try:
        return ENGINE.cuaca(lokasi, tanggal)
    except (ValueError, KeyError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/varietas")
def varietas(req: VarietasRequest):
    try:
        return ENGINE.varietas(req.model, req.id_lokasi, req.musim_tanam, req.tanah, req.varian)
    except (ValueError, KeyError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.get("/")
def beranda():
    return RedirectResponse("/cuaca")


@app.get("/{halaman}")
def halaman(halaman: str):
    if halaman not in {"cuaca", "lstm", "rf", "hybrid"}:
        return JSONResponse({"error": "halaman tidak ada"}, status_code=404)
    return FileResponse(STATIC / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8002)
