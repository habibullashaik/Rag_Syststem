"""
RAGAS evaluation of the RAG pipeline.

Measures:
  - faithfulness:        does the answer stick to the retrieved context (no hallucination)?
  - answer_relevancy:    does the answer actually address the question?
  - context_precision:   are the retrieved chunks relevant to the question?
  - context_recall:      did retrieval find the chunks needed to answer correctly?

Uses Groq as the judge LLM for RAGAS metrics and the same local embedding model
used by the pipeline, so no extra paid dependency is introduced.

Run with:  python -m app.evaluation.ragas_eval
"""
from typing import List

from datasets import Dataset
from langchain_groq import ChatGroq
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from loguru import logger

from app.config import get_settings
from app.core.embeddings import get_embedding_model
from app.core.rag_pipeline import run_rag_query

settings = get_settings()


# A small hand-labeled eval set. In a real project this would grow to
# 30-100+ examples covering edge cases, and ideally be reviewed by a human.
EVAL_SET = [
    {
        "question": "What is Retrieval-Augmented Generation?",
        "ground_truth": (
            "Retrieval-Augmented Generation (RAG) is a technique that combines "
            "information retrieval with text generation, where relevant documents "
            "are retrieved from a knowledge base and used as context for a language "
            "model to generate more accurate, grounded answers."
        ),
    },
    {
        "question": "Why is reranking used in RAG systems?",
        "ground_truth": (
            "Reranking is used because initial vector similarity search (bi-encoder "
            "retrieval) is fast but approximate. A cross-encoder reranker scores "
            "query-document pairs more precisely, improving the relevance of the "
            "final chunks passed to the LLM."
        ),
    },
    {
        "question": "What vector database does this system use?",
        "ground_truth": "This system uses ChromaDB as its vector database for storing and retrieving document embeddings.",
    },
]


def build_eval_dataset(eval_set: List[dict]) -> Dataset:
    questions, answers, contexts, ground_truths = [], [], [], []

    for item in eval_set:
        result = run_rag_query(question=item["question"], use_reranker=True)
        questions.append(result["question"])
        answers.append(result["answer"])
        contexts.append([s["content"] for s in result["sources"]])
        ground_truths.append(item["ground_truth"])

    return Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )


def run_evaluation(eval_set: List[dict] = None):
    eval_set = eval_set or EVAL_SET
    logger.info(f"Running RAGAS evaluation on {len(eval_set)} examples...")

    dataset = build_eval_dataset(eval_set)

    judge_llm = LangchainLLMWrapper(
        ChatGroq(api_key=settings.GROQ_API_KEY, model=settings.GROQ_MODEL, temperature=0)
    )
    judge_embeddings = LangchainEmbeddingsWrapper(get_embedding_model())

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    df = result.to_pandas()
    logger.info(f"\n{df.to_string()}")

    scores = {
        "faithfulness": float(df["faithfulness"].mean()),
        "answer_relevancy": float(df["answer_relevancy"].mean()),
        "context_precision": float(df["context_precision"].mean()),
        "context_recall": float(df["context_recall"].mean()),
    }
    logger.info(f"Aggregate scores: {scores}")
    return scores, df


if __name__ == "__main__":
    run_evaluation()
