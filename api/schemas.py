from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    model: str | None = Field(None, description="SimpleRNN, LSTM or GRU. Defaults to the best model.")
    text: str = Field(..., max_length=2000, description="Seed word, phrase or partial sentence.")
    top_k: int = Field(5, ge=1, le=20, description="How many ranked next-word candidates to return.")
    num_words: int = Field(0, ge=0, le=100, description="Words to generate after the seed (0 = prediction only).")
    temperature: float = Field(0.8, ge=0.0, le=2.0, description="0 = greedy decoding.")
    sample_top_k: int = Field(40, ge=0, le=1000, description="Top-k filter for sampling (0 = off).")
    top_p: float = Field(0.9, gt=0.0, le=1.0, description="Nucleus sampling threshold.")
    repetition_penalty: float = Field(1.3, ge=1.0, le=3.0)
    seed: int | None = Field(None, description="Set for reproducible sampling.")

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be empty")
        return v


class Candidate(BaseModel):
    word: str
    probability: float


class PredictResponse(BaseModel):
    model: str
    input_text: str
    tokens: list[str]
    oov_tokens: list[str]
    predicted_word: str
    probability: float
    predictions: list[Candidate]
    generated_text: str | None = None
    full_text: str | None = None
    warnings: list[str] = []


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    detail: str | None = None


class CompareResponse(BaseModel):
    input_text: str
    seed: int | None = None  # one shared seed so differences come from the models, not from sampling luck
    results: list[PredictResponse]


class ModelSummary(BaseModel):
    name: str
    is_default: bool
    parameters: int
    perplexity: float | None = None
    top_1_accuracy: float | None = None
    top_5_accuracy: float | None = None
