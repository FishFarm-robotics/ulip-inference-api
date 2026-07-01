# ULIP Inference API

A small **FastAPI** serving layer for point-cloud ↔ text inference built on
[ULIP](https://github.com/salesforce/ULIP) (a PointBERT-based multimodal model).
It exposes two endpoints used by a fish-farm perception pipeline to match a
natural-language prompt against reconstructed `.ply` objects.

## Endpoints (`Fastapi_INF.py`)

- **`POST /infer`** — given a folder of `.ply` files and a text prompt, returns
  the best-matching file, its similarity score, and the object's center `xyz`.
  (via `Gemini_ULIP_inference`)
- **`POST /embed`** — given a single `.ply` and a prompt, extracts and saves the
  text/point embeddings to an output directory. (via `Embbeding_inf`)

Models and tokenizers are loaded once at import and reused across requests.

## Run

```bash
uvicorn Fastapi_INF:app --host 0.0.0.0 --port 550
```

## Note

This is the **serving layer only**. The inference modules it imports
(`Gemini_ULIP`, `Embedding_inf`, `models.ULIP_models39`, `utils.tokenizer`) and
the model weights live in the ULIP project and are not vendored here — drop this
file into a ULIP checkout to run it.
