import json
from types import SimpleNamespace

import pytest

from notes_assistant.chunking import Chunk
from notes_assistant.config import Settings
from notes_assistant.generation import REFUSAL, GenerationError, Generator
from notes_assistant.retrieval import SearchResult

RESULTS = [
    SearchResult(Chunk("rag.md", "RAG", "RAG retrieves text.", 0), 0.9),
    SearchResult(Chunk("lora.md", "LoRA", "LoRA trains adapters.", 0), 0.8),
    SearchResult(Chunk("rag.md", "RAG > Use", "Use it for facts.", 1), 0.7),
]


def answer(reply, results=RESULTS, on_topic=True):
    """Run the generator with a fake Ollama client that returns `reply`.

    `on_topic` is the result of the second call, which checks the reply.
    """
    generator = Generator(Settings(_env_file=None))
    calls = []
    replies = [reply] if isinstance(reply, str) else list(reply)

    def chat(**kwargs):
        calls.append(kwargs)
        check = json.dumps({"answers_question": on_topic})
        is_check = "answers_question" in kwargs["format"]["properties"]
        content = check if is_check else replies.pop(0)
        return SimpleNamespace(message=SimpleNamespace(content=content))

    generator._client = SimpleNamespace(chat=chat)
    return generator.answer("What is RAG?", results), calls


def test_answer_names_only_the_cited_notes_once():
    result, _ = answer(
        '{"answerable": true, "answer": "It retrieves.", "excerpts": [1, 3]}'
    )

    assert result.text == "It retrieves."
    assert result.sources == ["rag.md"]
    assert not result.refused


@pytest.mark.parametrize("excerpts", ["[]", "[0, 9]"])
def test_invalid_citations_fall_back_to_all_retrieved_notes(excerpts):
    result, _ = answer(
        f'{{"answerable": true, "answer": "Yes.", "excerpts": {excerpts}}}'
    )

    assert result.sources == ["rag.md", "lora.md"]


@pytest.mark.parametrize(
    "reply",
    [
        '{"answerable": false, "answer": "Maybe 42.", "excerpts": [1]}',
        '{"answerable": true, "answer": "I don’t know.", "excerpts": [1]}',
        '{"answerable": true, "answer": " ", "excerpts": [1]}',
    ],
)
def test_refusals_use_the_standard_text_and_name_no_source(reply):
    result, _ = answer(reply)

    assert (result.text, result.sources, result.refused) == (REFUSAL, [], True)


def test_no_results_refuses_without_calling_the_model():
    result, calls = answer("unused", results=[])

    assert result.refused
    assert calls == []


def test_prompt_contains_the_question_and_numbered_excerpts():
    _, calls = answer('{"answerable": true, "answer": "Yes.", "excerpts": [1]}')
    prompt = calls[0]["messages"][-1]["content"]

    assert "Question: What is RAG?" in prompt
    assert "[2] lora > LoRA\n\nLoRA trains adapters." in prompt


CUT_OFF = '{"excerpts": [1], "answerable": true, "answer": "It retr'


def test_cut_off_reply_is_retried_with_a_repeat_penalty():
    good = '{"excerpts": [1], "answerable": true, "answer": "It retrieves."}'
    result, calls = answer([CUT_OFF, good])

    assert result.text == "It retrieves."
    assert "repeat_penalty" not in calls[0]["options"]
    assert calls[1]["options"]["repeat_penalty"] > 1


def test_two_cut_off_replies_are_a_clear_error():
    with pytest.raises(GenerationError):
        answer([CUT_OFF, CUT_OFF])


def test_off_topic_reply_becomes_a_refusal():
    result, calls = answer(
        '{"excerpts": [1], "answerable": true, "answer": "GGUF is a file format."}',
        on_topic=False,
    )

    assert (result.text, result.sources, result.refused) == (REFUSAL, [], True)
    assert "Reply: GGUF is a file format." in calls[1]["messages"][-1]["content"]
