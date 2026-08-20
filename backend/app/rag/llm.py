"""
llm.py – LLM generation via HuggingFace Inference API.
"""
import base64
import logging
from pathlib import Path

from google import genai
from google.genai import types
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

logger = logging.getLogger(__name__)

CLINICAL_DISCLAIMER = (
    "Educational evidence summary only; it is not a diagnosis or a treatment plan. "
    "Consult a qualified eye-care professional for patient-specific decisions."
)

RAG_PROMPT = PromptTemplate.from_template(
    """You are a grounded medical-information assistant specialising in glaucoma.
Use ONLY the information in the context below to answer the question.
If the answer is not available in the context, respond with:
"Not enough evidence in the provided documents."

Question:
{question}

Context:
{context}

Answer:"""
)


def build_llm_chain(llm_client: genai.Client, model_name: str, max_tokens: int = 256):
    """Return a Gemini runnable that can include relevant PDF page images."""

    def _generate(prompt) -> str:
        prompt_text = RAG_PROMPT.format(
            question=prompt["question"],
            context=prompt["context"],
        )
        contents = [prompt_text]
        for image_path in prompt.get("image_paths", []):
            path = Path(image_path)
            if path.exists():
                contents.append(types.Part.from_bytes(data=path.read_bytes(), mime_type="image/png"))
        response = llm_client.models.generate_content(model=model_name, contents=contents)
        return response.text

    return RunnableLambda(_generate) | StrOutputParser()


def build_rewrite_chain(llm_client: genai.Client, model_name: str):
    """Return a callable that rewrites a follow-up question into standalone form."""

    REWRITE_TEMPLATE = (
        "You are a question-reformulation assistant.\n"
        "Given the conversation history and the user's latest question, "
        "rewrite the latest question into a fully self-contained, standalone question "
        "that can be understood without the history.\n"
        "If the latest question is already self-contained, return it unchanged.\n"
        "Return ONLY the rewritten question – no explanation, no prefix.\n\n"
        "Conversation history:\n{history}\n\n"
        "Latest question: {question}\n\n"
        "Standalone question:"
    )

    def _rewrite(history: str, question: str) -> str:
        prompt = REWRITE_TEMPLATE.format(history=history, question=question)
        try:
            response = llm_client.models.generate_content(model=model_name, contents=prompt)
            rewritten = response.text.strip()
            if rewritten and len(rewritten.split()) <= 80:
                return rewritten
            return question
        except Exception as exc:
            logger.warning("Rewrite call failed: %s", exc)
            return question

    return _rewrite
