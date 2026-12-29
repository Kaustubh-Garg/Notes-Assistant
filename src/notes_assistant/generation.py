"""Answer a question from retrieved chunks, or say that the notes don't cover it."""

from dataclasses import dataclass

import ollama
from pydantic import BaseModel, ValidationError

from notes_assistant.config import Settings
from notes_assistant.retrieval import SearchResult

REFUSAL = "I don't know. The notes don't cover this question."

ANSWER_PROMPT = """\
You answer questions using only the numbered excerpts from the user's notes.

- First, in "excerpts", list the numbers of all excerpts that help answer the question.
- Use only facts stated in the excerpts. Never add your own knowledge.
- Give a complete answer that includes every relevant detail, step and example from \
the excerpts. Use one sentence for a simple question, and a paragraph or a list for a \
broad one.
- If the excerpts answer only part of the question, answer that part.
- Set "answerable" to false only when no excerpt gives information that answers the \
question. An excerpt that only mentions the topic does not count. Then leave "answer" \
empty."""

CHECK_PROMPT = """\
Does the reply address the question? A direct "no", a correction or a partial answer \
still counts as addressing it. Set "answers_question" to false only if the reply is \
about a different subject or says that the information is missing."""


class GenerationError(Exception):
    """The model did not return a usable reply."""


class ModelReply(BaseModel):
    """The JSON the model must return. Ollama enforces this shape and order."""

    excerpts: list[int]
    answerable: bool
    answer: str


class ReplyCheck(BaseModel):
    answers_question: bool


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[str]  # notes the answer came from; empty when refused
    refused: bool


class Generator:
    def __init__(self, settings: Settings) -> None:
        self._client = ollama.Client(host=settings.ollama_url)
        self._model = settings.chat_model

    def answer(self, question: str, results: list[SearchResult]) -> Answer:
        if not results:
            return Answer(REFUSAL, sources=[], refused=True)

        reply = self._chat(ANSWER_PROMPT, build_prompt(question, results), ModelReply)
        answer = _to_answer(reply, results)
        if answer.refused or self._answers_question(question, answer.text):
            return answer
        return Answer(REFUSAL, sources=[], refused=True)

    def _answers_question(self, question: str, text: str) -> bool:
        """Catch off-topic replies, which small models give instead of refusing."""
        prompt = f"Question: {question}\n\nReply: {text}"
        return self._chat(CHECK_PROMPT, prompt, ReplyCheck).answers_question

    def _chat[T: BaseModel](self, system: str, prompt: str, reply_type: type[T]) -> T:
        # num_ctx is explicit because Ollama silently truncates longer prompts.
        options = {"temperature": 0, "num_ctx": 8192, "num_predict": 512}
        # The model sometimes repeats itself until it is cut off. A penalty stops
        # that but causes more unsupported answers, so it is only used to retry.
        for attempt in (options, options | {"repeat_penalty": 1.15}):
            response = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                format=reply_type.model_json_schema(),
                options=attempt,
            )
            try:
                return reply_type.model_validate_json(response.message.content)
            except ValidationError:
                continue
        raise GenerationError("The model returned an incomplete answer.")


def build_prompt(question: str, results: list[SearchResult]) -> str:
    excerpts = "\n\n".join(
        f"[{number}] {result.chunk.content}"
        for number, result in enumerate(results, start=1)
    )
    return f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"


def _to_answer(reply: ModelReply, results: list[SearchResult]) -> Answer:
    text = reply.answer.strip()
    # Small models sometimes claim an answer and then write a refusal.
    says_unknown = text.lower().replace("’", "'").startswith("i don't know")
    if not reply.answerable or not text or says_unknown:
        return Answer(REFUSAL, sources=[], refused=True)

    # The model picks excerpt numbers, not names, so it cannot invent a source.
    # Without a valid number, fall back to every retrieved note.
    cited = [results[n - 1] for n in reply.excerpts if 1 <= n <= len(results)]
    sources = dict.fromkeys(result.chunk.source for result in cited or results)
    return Answer(text, sources=list(sources), refused=False)
