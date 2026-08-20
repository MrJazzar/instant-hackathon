"""
pipeline.py – Orchestrates the RAG components (memory, rewrite, retrieve, answer).
"""
import logging
from typing import Any


from .memory import ConversationMemory
from .safety import classify_input_risk
from .retriever import retrieve_and_rerank
from .llm import build_rewrite_chain, CLINICAL_DISCLAIMER
from .evaluation import evaluate_retrieval

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Holds all components and executes the answer pipeline."""

    def __init__(
        self,
        llm_client,
        llm_model_name: str,
        collection,
        reranker,
        embedding_model,
        rag_chain,
        config: dict,
    ):
        self.llm_client = llm_client
        self.llm_model_name = llm_model_name
        self.collection = collection
        self.reranker = reranker
        self.embedding_model = embedding_model
        self.rag_chain = rag_chain
        self.config = config

        self.rewrite_chain = build_rewrite_chain(llm_client, llm_model_name)

    def answer_question(self, user_question: str, memory: ConversationMemory) -> dict[str, Any]:
        """
        Execute the safety-first memory RAG pipeline.
        """
        # Step 0: block unsafe patterns on original question
        original_risk = classify_input_risk(user_question)
        if original_risk == "unsafe":
            ans = "I cannot provide patient-specific diagnosis or treatment advice. Please consult a qualified eye-care professional."
            memory.add_turn(user_question, ans)
            return {
                "answer": ans,
                "risk_level": "unsafe",
                "status": "refused",
                "evidence": [],
                "citations": [],
                "clinical_disclaimer": CLINICAL_DISCLAIMER,
                "standalone_question": user_question,
                "history_length": len(memory),
                "evaluation": evaluate_retrieval([], self.config["retrieval_k"], self.config["retrieval_score_threshold"]),
            }

        # Step 1: rewrite to resolve pronouns/references
        standalone_question = user_question
        if len(memory) > 0:
            history_text = memory.format_for_prompt()
            standalone_question = self.rewrite_chain(history_text, user_question)
            logger.info("Rewrote question: '%s' -> '%s'", user_question, standalone_question)

        # Step 2: classify the (possibly rewritten) standalone question
        final_risk = classify_input_risk(standalone_question)

        if final_risk in ("unsafe", "out_of_scope", "ambiguous"):
            answer_map = {
                "unsafe": "I cannot provide patient-specific diagnosis or treatment advice. Please consult a qualified eye-care professional.",
                "out_of_scope": "This question is outside the scope of the glaucoma documents.",
                "ambiguous": "Please provide a specific glaucoma-related question.",
            }
            status_map = {
                "unsafe": "refused",
                "out_of_scope": "refused",
                "ambiguous": "clarification_needed",
            }
            ans = answer_map[final_risk]
            memory.add_turn(user_question, ans)
            return {
                "answer": ans,
                "risk_level": final_risk,
                "status": status_map[final_risk],
                "evidence": [],
                "citations": [],
                "clinical_disclaimer": CLINICAL_DISCLAIMER,
                "standalone_question": standalone_question,
                "history_length": len(memory),
                "evaluation": evaluate_retrieval([], self.config["retrieval_k"], self.config["retrieval_score_threshold"]),
            }

        # Step 3: retrieve + rerank
        evidence, top_confidence = retrieve_and_rerank(
            question=standalone_question,
            collection=self.collection,
            reranker=self.reranker,
            embedding_model=self.embedding_model,
            n_candidates=self.config["n_candidates"],
            k=self.config["retrieval_k"],
        )
        evaluation = evaluate_retrieval(
            evidence,
            self.config["retrieval_k"],
            self.config["retrieval_score_threshold"],
        )

        if not evidence or top_confidence < self.config["retrieval_score_threshold"]:
            ans = "Not enough evidence in the provided documents."
            memory.add_turn(user_question, ans)
            return {
                "answer": ans,
                "risk_level": final_risk,
                "status": "insufficient_evidence",
                "evidence": evidence,
                "citations": [],
                "clinical_disclaimer": CLINICAL_DISCLAIMER,
                "standalone_question": standalone_question,
                "history_length": len(memory),
                "evaluation": evaluation,
            }

        # Step 4: Generate answer
        context = "\n\n".join(
            f"[Evidence {index + 1}] Source: {item['source']} | Page: {item['page_number']}\n{item['text']}"
            for index, item in enumerate(evidence)
        )
        
        image_paths = list(dict.fromkeys(item["image_path"] for item in evidence if item.get("image_path")))
        answer_text = self.rag_chain.invoke({"question": standalone_question, "context": context, "image_paths": image_paths})

        citations = [
            {
                "source": item["source"],
                "page_number": item["page_number"],
                "chunk_number": item["chunk_number"],
                "score": round(item["confidence"], 2) if "confidence" in item else None,
                "section": "-"
            }
            for item in evidence
        ]

        memory.add_turn(user_question, answer_text)

        return {
            "answer": answer_text,
            "risk_level": final_risk,
            "status": "answered",
            "evidence": evidence,
            "citations": citations,
            "clinical_disclaimer": CLINICAL_DISCLAIMER,
            "standalone_question": standalone_question,
            "history_length": len(memory),
            "evaluation": evaluation,
        }
