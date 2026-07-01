from fastapi import FastAPI
from pydantic import BaseModel
import torch
import os
import json
from collections import OrderedDict

# --- 외부 함수 불러오기 ---
from Gemini_ULIP import Gemini_ULIP_inference, model as gemini_model, tokenizer as gemini_tokenizer
from Embedding_inf import Embbeding_inf, emb_model, tokenizer as embed_tokenizer
from utils.tokenizer import SimpleTokenizer
from models.ULIP_models39 import ULIP_PointBERT
from easydict import EasyDict


# ------------------ FastAPI 앱 시작 ------------------
app = FastAPI()


# ------------------ Request 타입 정의 ------------------
class InferenceRequest(BaseModel):
    ply_dir: str  # ply "폴더" 위치
    prompt: str  # 요청 프롬프트


class EmbeddingRequest(BaseModel):
    ply_path: str  # ply "파일" 위치
    prompt: str  # 텍스트 임베딩 벡터 생성용 프롬프트
    output_dir: str  # 결과 저장 위치


# ------------------ /infer: 텍스트 기반 ply 유사도 매칭 ------------------
@app.post("/infer")
def run_inference(req: InferenceRequest):
    try:
        best_ply, score, center = Gemini_ULIP_inference(
            model=gemini_model,
            tokenizer=gemini_tokenizer,
            ply_dir=req.ply_dir,
            request=req.prompt
        )
        return {
            "matched_file": best_ply,
            "similarity_score": round(score, 2),
            "center_xyz": [round(float(x), 4) for x in center]
        }
    except Exception as e:
        return {"error": str(e)}


# ------------------ /embed: 텍스트+PLY 임베딩 추출 ------------------
@app.post("/embed")
def run_embedding(req: EmbeddingRequest):
    try:
        Embbeding_inf(
            model=emb_model,
            tokenizer=embed_tokenizer,
            ply_path=req.ply_path,
            prompt=req.prompt,
            output_dir=req.output_dir
        )
        return {"status": "success", "saved_to": req.output_dir}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("Fastapi_INF:app", host="0.0.0.0", port=550, reload=True)