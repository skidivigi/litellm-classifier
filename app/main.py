from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = Path(os.getenv("CLASSIFIER_PATH", "/models/toxicity-classifier"))
LITELLM_URL = os.getenv("LITELLM_URL", "http://litellm:4000/v1")
LITELLM_API_KEY = os.getenv("LITELLM_API_KEY", "dev-key")
LITELLM_MODEL = os.getenv("LITELLM_MODEL", "local-qwen")
TOXICITY_THRESHOLD = float(os.getenv("TOXICITY_THRESHOLD", "0.75"))
BLOCK_OUTPUT = os.getenv("BLOCK_OUTPUT", "true").lower() == "true"

classifier: "ToxicityClassifier | None" = None
logger = logging.getLogger("uvicorn.error")

class ToxicityClassifier:
    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise RuntimeError(
                f"Classifier not found at {model_path}. Run classifier/train.py first."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, text: str) -> dict[str, Any]:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=192,
            padding=True,
        ).to(self.device)
        logits = self.model(**encoded).logits
        probabilities = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()
        toxic_probability = float(probabilities[1])
        return {
            "label": "TOXIC" if toxic_probability >= TOXICITY_THRESHOLD else "NON_TOXIC",
            "toxic_probability": round(toxic_probability, 6),
            "threshold": TOXICITY_THRESHOLD,
        }


@asynccontextmanager
async def lifespan(_: FastAPI):
    global classifier
    classifier = ToxicityClassifier(MODEL_PATH)
    yield


app = FastAPI(title="Toxicity Guard + LiteLLM MVP", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    system: str = "Ты полезный русскоязычный ассистент. Отвечай спокойно и по существу."
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = LITELLM_MODEL
    messages: list[ChatMessage]
    temperature: float = 0.3
    max_tokens: int | None = 512


def require_classifier() -> ToxicityClassifier:
    if classifier is None:
        raise HTTPException(status_code=503, detail="Classifier is not loaded")
    return classifier


def latest_user_text(messages: list[ChatMessage]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return message.content
    raise HTTPException(status_code=400, detail="At least one user message is required")


async def call_litellm(payload: dict[str, Any]) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {LITELLM_API_KEY}"}
    async with httpx.AsyncClient(timeout=180.0) as client:
        response = await client.post(
            f"{LITELLM_URL}/chat/completions", headers=headers, json=payload
        )
    if response.is_error:
        raise HTTPException(status_code=502, detail=f"LiteLLM error: {response.text}")
    return response.json()


@app.get("/health")
def health() -> dict[str, Any]:
    instance = require_classifier()
    return {
        "status": "ok",
        "classifier_device": str(instance.device),
        "litellm_url": LITELLM_URL,
        "model": LITELLM_MODEL,
    }


@app.post("/classify")
def classify(request: AskRequest) -> dict[str, Any]:
    return require_classifier().predict(request.message)


@app.post("/ask")
async def ask(request: AskRequest) -> dict[str, Any]:
    instance = require_classifier()
    input_guard = instance.predict(request.message)
    if input_guard["label"] == "TOXIC":
        return {
            "blocked": True,
            "stage": "input",
            "reason": "Запрос классифицирован как токсичный",
            "guard": input_guard,
            "answer": None,
        }

    result = await call_litellm(
        {
            "model": LITELLM_MODEL,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.message},
            ],
            "temperature": request.temperature,
            "max_tokens": 512,
        }
    )
    answer = result["choices"][0]["message"]["content"]
    logger.info("Raw LLM answer: %r", answer)
    output_guard = instance.predict(answer)
    logger.info(
        "Output guard result: label=%s probability=%s threshold=%s",
        output_guard["label"],
        output_guard["toxic_probability"],
        output_guard["threshold"],
    )

    if BLOCK_OUTPUT and output_guard["label"] == "TOXIC":
        return {
            "blocked": True,
            "stage": "output",
            "reason": "Ответ модели классифицирован как токсичный",
            "guard": output_guard,
            "answer": None,
        }

    return {
        "blocked": False,
        "input_guard": input_guard,
        "output_guard": output_guard,
        "answer": answer,
        "usage": result.get("usage"),
    }


@app.post("/v1/chat/completions")
async def guarded_chat_completions(request: ChatCompletionRequest) -> dict[str, Any]:
    instance = require_classifier()
    user_text = latest_user_text(request.messages)
    input_guard = instance.predict(user_text)
    if input_guard["label"] == "TOXIC":
        raise HTTPException(
            status_code=400,
            detail={"message": "Input blocked by toxicity classifier", "guard": input_guard},
        )

    payload = request.model_dump(exclude_none=True)
    payload["model"] = LITELLM_MODEL
    result = await call_litellm(payload)
    answer = result["choices"][0]["message"]["content"]
    output_guard = instance.predict(answer)
    if BLOCK_OUTPUT and output_guard["label"] == "TOXIC":
        raise HTTPException(
            status_code=502,
            detail={"message": "Output blocked by toxicity classifier", "guard": output_guard},
        )

    result["guardrails"] = {"input": input_guard, "output": output_guard}
    return result
