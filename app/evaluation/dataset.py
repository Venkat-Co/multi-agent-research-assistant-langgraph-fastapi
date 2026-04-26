from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from itertools import cycle, islice
from pathlib import Path


@dataclass
class EvaluationExample:
    id: str
    query: str
    expected_route: str
    required_keywords: list[str]
    reference_answer: str
    reference_contexts: list[str]


def build_demo_dataset() -> list[EvaluationExample]:
    knowledge_facts = [
        {"topic": "router path selection", "answer": "The router helper decides whether a question should go to knowledge, internet, or both.", "required_keywords": ["router", "knowledge", "internet"]},
        {"topic": "freshness cues", "answer": "Freshness cues include words like latest, current, today, or recent.", "required_keywords": ["freshness", "latest", "current", "recent"]},
        {"topic": "knowledge routing threshold", "answer": "If a stored-document match score is above 0.18 and no freshness cue appears, the router sends the query to the knowledge helper.", "required_keywords": ["0.18", "knowledge", "stored"]},
        {"topic": "document chunking", "answer": "Documents are chunked at about 800 characters with 120 characters of overlap.", "required_keywords": ["800", "120", "overlap"]},
        {"topic": "default top-k retrieval", "answer": "The default top-k retrieval value is 3.", "required_keywords": ["top-k", "3"]},
        {"topic": "step trace fields", "answer": "Every helper emits a step trace with helper name, duration, token estimate, estimated cost, input preview, and output preview.", "required_keywords": ["trace", "duration", "token", "cost"]},
        {"topic": "trace log file", "answer": "JSONL traces are written to logs/traces.jsonl.", "required_keywords": ["jsonl", "logs/traces.jsonl"]},
        {"topic": "container runtime", "answer": "The API runs with FastAPI and Uvicorn inside Docker on port 8000.", "required_keywords": ["fastapi", "uvicorn", "docker", "8000"]},
        {"topic": "ci pipeline", "answer": "GitHub Actions runs unit tests and the evaluation gate on pull requests and pushes to main.", "required_keywords": ["github", "actions", "pull", "evaluation"]},
        {"topic": "evaluation dataset size", "answer": "The evaluation harness builds a dataset of 200 deterministic questions.", "required_keywords": ["200", "deterministic", "dataset"]},
        {"topic": "faithfulness fallback scoring", "answer": "Faithfulness is approximated with lexical support against cited evidence when RAGAS is unavailable.", "required_keywords": ["faithfulness", "lexical", "cited", "ragas"]},
        {"topic": "cache ttl", "answer": "Repeated queries are cached in memory for 10 minutes to reduce latency.", "required_keywords": ["cached", "10", "minutes", "latency"]},
    ]

    web_facts = [
        {"topic": "search latency", "answer": "The latest demo web note says teams kept search latency near 900 milliseconds by caching repeated queries and reranking only the top five results.", "required_keywords": ["latest", "900", "caching", "top five"]},
        {"topic": "hallucination control", "answer": "The current demo evaluation note says hallucinations fell when teams added explicit I don't know fallbacks and checked source support sentence by sentence.", "required_keywords": ["current", "hallucinations", "i don't know", "source support"]},
        {"topic": "route tagging", "answer": "The latest observability note says successful agent teams traced every node and tagged routes as knowledge, internet, or hybrid.", "required_keywords": ["latest", "traced", "knowledge", "hybrid"]},
        {"topic": "EC2 restart handling", "answer": "The current deployment note says small FastAPI services on EC2 commonly use docker compose plus systemd for automatic restart.", "required_keywords": ["current", "ec2", "docker compose", "systemd"]},
        {"topic": "retrieval bootstrap", "answer": "The latest vector note says teams often start with local hashed embeddings before swapping in a managed vector store.", "required_keywords": ["latest", "hashed embeddings", "managed vector store"]},
        {"topic": "hybrid questions", "answer": "The recent routing note says teams improved answer quality by running both internal retrieval and web search when a question mixed evergreen facts with current updates.", "required_keywords": ["recent", "internal retrieval", "web search", "current updates"]},
        {"topic": "regression gate metrics", "answer": "The latest CI note says regression gates are most useful when they block merges on faithfulness, relevance, and latency together.", "required_keywords": ["latest", "regression", "faithfulness", "latency"]},
        {"topic": "trustworthy answers", "answer": "The current source-ranking note says assistants become more trustworthy when they prefer primary evidence and say I don't know when support is thin.", "required_keywords": ["current", "primary evidence", "i don't know", "trustworthy"]},
    ]

    knowledge_templates = [
        "What do the stored docs say about {topic}?",
        "Explain the project guidance for {topic}.",
        "How does the assistant handle {topic}?",
        "What is the documented rule for {topic}?",
        "Summarize the local knowledge about {topic}.",
    ]
    web_templates = [
        "What does the latest web note say about {topic}?",
        "What does the current web note say about {topic}?",
        "Summarize the recent web note about {topic}.",
        "What fresh update exists for {topic}?",
        "What does the newest note mention about {topic}?",
    ]
    hybrid_templates = [
        "What do the stored docs say about {knowledge_topic}, and what does the latest note say about {web_topic}?",
        "Explain the local rule for {knowledge_topic}, then add the current web note on {web_topic}.",
        "Summarize both the internal guidance for {knowledge_topic} and the recent note about {web_topic}.",
        "Combine the project docs on {knowledge_topic} with the latest update on {web_topic}.",
        "Give the stored answer for {knowledge_topic} plus the current web answer for {web_topic}.",
        "What is the local policy for {knowledge_topic}, and what fresh guidance exists for {web_topic}?",
        "Pair the internal docs on {knowledge_topic} with the latest note about {web_topic}.",
        "What do the docs say about {knowledge_topic}, and what does the newest note add about {web_topic}?",
        "Summarize the stored fact on {knowledge_topic} together with the recent note on {web_topic}.",
        "How does the assistant describe {knowledge_topic}, and what does the latest web note say about {web_topic}?",
    ]

    examples: list[EvaluationExample] = []
    counter = 1

    for fact in knowledge_facts:
        for template in knowledge_templates:
            examples.append(
                EvaluationExample(
                    id=f"eval-{counter:03d}",
                    query=template.format(topic=fact["topic"]),
                    expected_route="knowledge",
                    required_keywords=fact["required_keywords"],
                    reference_answer=fact["answer"],
                    reference_contexts=[fact["answer"]],
                )
            )
            counter += 1

    for fact in web_facts:
        for template in web_templates:
            examples.append(
                EvaluationExample(
                    id=f"eval-{counter:03d}",
                    query=template.format(topic=fact["topic"]),
                    expected_route="internet",
                    required_keywords=fact["required_keywords"],
                    reference_answer=fact["answer"],
                    reference_contexts=[fact["answer"]],
                )
            )
            counter += 1

    for pair_index, knowledge_fact in enumerate(knowledge_facts[:10]):
        web_fact = web_facts[pair_index % len(web_facts)]
        for template in hybrid_templates:
            examples.append(
                EvaluationExample(
                    id=f"eval-{counter:03d}",
                    query=template.format(
                        knowledge_topic=knowledge_fact["topic"],
                        web_topic=web_fact["topic"],
                    ),
                    expected_route="hybrid",
                    required_keywords=list(dict.fromkeys([*knowledge_fact["required_keywords"], *web_fact["required_keywords"]])),
                    reference_answer=f"{knowledge_fact['answer']} {web_fact['answer']}",
                    reference_contexts=[knowledge_fact["answer"], web_fact["answer"]],
                )
            )
            counter += 1

    return examples[:200]


def write_demo_dataset(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset = build_demo_dataset()
    payload = [asdict(example) for example in dataset]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    return len(payload)


def load_dataset(path: Path) -> list[EvaluationExample]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [EvaluationExample(**item) for item in payload]
