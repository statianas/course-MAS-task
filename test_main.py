from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

import SmartAssistant as assistant_mod

SmartAssistant = assistant_mod.SmartAssistant
RequestType = assistant_mod.RequestType

LIVE_MODEL = "llama3.1:8b"
LIVE_SIMPLE_MODEL = "llama3.2:3b"
LIVE_FALLBACK_MODEL = "qwen2.5:7b"

NAME_MARKERS = ("Алексей", "Алекс", "алексей", "алекс", "Alexey", "Alex", "alexey", "alex")
LANGUAGE_MARKERS = ("Python", "python", "Питон", "питон")
EMPATHY_MARKERS = (
    "понима",
    "сожале",
    "извин",
    "неприят",
    "давайте разбер",
    "постараюсь помочь",
)
CLARIFY_MARKERS = (
    "уточ",
    "не понял",
    "непонят",
    "перефраз",
    "подроб",
)
LCEL_MARKERS = (
    "LCEL",
    "lcel",
    "LangChain Expression Language",
    "LangChain",
    "цепоч",
)
PIRATE_MARKERS = ("арр", "матрос", "тысяча чертей", "йо-хо", "пират")


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(marker.lower() in lowered for marker in markers)


def _make_assistant(*, character: str = "friendly", memory: str = "buffer") -> SmartAssistant:
    return SmartAssistant(
        model_name=LIVE_MODEL,
        simple_model_name=LIVE_SIMPLE_MODEL,
        character=character,
        memory_strategy=memory,
        temperature=0.0,
        fallback_model_name=LIVE_FALLBACK_MODEL,)


def _set_memory_limits(
    assistant: SmartAssistant,
    *,
    max_steps: int = 2,
    max_tokens: int = 2000,
    keep_last_messages: int = 1,) -> None:

    memory = assistant.memory
    memory.max_steps = max_steps
    memory.max_tokens = max_tokens
    memory.keep_last_messages = keep_last_messages


def _history_limit(assistant: SmartAssistant) -> int:
    memory = assistant.memory
    return memory.max_steps


@pytest.fixture()
def live_buffer_assistant() -> SmartAssistant:
    assistant = _make_assistant(memory="buffer")
    _set_memory_limits(
        assistant,
        max_steps=2,
        max_tokens=2000,
        keep_last_messages=1,)
    return assistant


@pytest.fixture()
def live_summary_assistant() -> SmartAssistant:
    assistant = _make_assistant(memory="summary")
    _set_memory_limits(
        assistant,
        max_steps=2,
        max_tokens=2000,
        keep_last_messages=1,)
    return assistant

@pytest.fixture()
def live_assistant() -> SmartAssistant:
    assistant = _make_assistant(memory="summary")
    return assistant


def _drive_summary_compaction(assistant: SmartAssistant) -> None:
    """Для сжатия истории"""
    turns = [
        "Привет, меня зовут Алексей",
        "Мой любимый язык - Python",
        "Мне нравятся краткие ответы",
    ]

    for text in turns:
        assistant.process(text)
        if assistant.history_size <= assistant.memory.keep_last_messages:
            return

    pytest.fail(
        f"Summary-mode не сжал историю"
        f"history_size={assistant.history_size}, "
        f"keep_last_messages={assistant.memory.keep_last_messages}"
    )


def test_buffer_memory_keeps_only_recent_messages_and_does_not_create_summary(
    live_buffer_assistant: SmartAssistant,):
    live_buffer_assistant.process("Привет, меня зовут Алексей")
    live_buffer_assistant.process("Мой любимый язык — Python")
    live_buffer_assistant.process("Расскажи что-нибудь кратко")

    assert live_buffer_assistant.memory_strategy == "buffer"
    assert live_buffer_assistant.memory.summary == ""

    assert live_buffer_assistant.history_size <= _history_limit(live_buffer_assistant)
    assert live_buffer_assistant.history_size == 2

    retained_human_messages = [
        message.content
        for message in live_buffer_assistant.memory.messages
        if isinstance(message, HumanMessage)
    ]
    assert retained_human_messages == ["Расскажи что-нибудь кратко"]


def test_summary_memory_compacts_history_and_creates_summary(
    live_summary_assistant: SmartAssistant,
):
    _drive_summary_compaction(live_summary_assistant)

    assert live_summary_assistant.memory_strategy == "summary"
    assert live_summary_assistant.history_size == live_summary_assistant.memory.keep_last_messages
    assert live_summary_assistant.memory.summary.strip(), "Ожидали непустое summary"


def test_summary_memory_preserves_two_facts_after_compaction_in_followup_answer(
    live_summary_assistant: SmartAssistant,
    ):
    _drive_summary_compaction(live_summary_assistant)

    answer = live_summary_assistant.process("Как меня зовут и какой мой любимый язык?")

    assert answer.request_type == RequestType.QUESTION
    assert _contains_any(answer.content, NAME_MARKERS), answer.content
    assert _contains_any(answer.content, LANGUAGE_MARKERS), answer.content


def test_set_memory_strategy_from_summary_to_buffer_clears_summary_and_keeps_recent_messages(
    live_summary_assistant: SmartAssistant,
):
    _drive_summary_compaction(live_summary_assistant)

    assert live_summary_assistant.memory.summary.strip()

    live_summary_assistant.set_memory_strategy("buffer")

    assert live_summary_assistant.memory_strategy == "buffer"
    assert live_summary_assistant.memory.summary == ""
    assert live_summary_assistant.history_size <= _history_limit(live_summary_assistant)


def test_get_history_includes_summary_system_message_when_summary_present(
    live_summary_assistant: SmartAssistant,
):
    history_chunk = (
        "Пользователь: Привет, меня зовут Алексей\n"
        "Ассистент: Очень приятно познакомиться!\n"
        "Пользователь: Мой любимый язык - Python\n"
        "Ассистент: Отличный выбор\n"
    )

    summary = live_summary_assistant._summarize_history("", history_chunk)
    assert summary.strip(), "Ожидали непустое summary от суммаризатора"

    live_summary_assistant.memory.summary = summary

    history = live_summary_assistant.memory.get_history(
        live_summary_assistant._count_history_tokens
    )

    system_messages = [message for message in history if isinstance(message, SystemMessage)]
    assert system_messages, "Ожидали system message с summary"
    assert any(
        "Краткое содержание более раннего диалога" in message.content
        for message in system_messages
    )


def test_real_summarizer_returns_useful_summary_from_history_chunk(
    live_summary_assistant: SmartAssistant,
):
    history_chunk = (
        "Пользователь: Привет, меня зовут Алексей\n"
        "Ассистент: Очень приятно познакомиться!\n"
        "Пользователь: Мой любимый язык - Python\n"
        "Ассистент: Отличный выбор\n"
    )

    summary = live_summary_assistant._summarize_history("", history_chunk)

    assert summary.strip()
    assert _contains_any(summary, NAME_MARKERS), summary
    assert _contains_any(summary, LANGUAGE_MARKERS), summary


def test_real_summarizer_can_extend_existing_summary(
    live_summary_assistant: SmartAssistant,
):
    first_chunk = (
        "Пользователь: Меня зовут Алексей\n"
        "Ассистент: Приятно познакомиться\n"
        "Пользователь: Мой любимый язык - Python\n"
        "Ассистент: Отличный выбор\n"
    )
    second_chunk = (
        "Пользователь: Мне нравятся краткие ответы\n"
        "Ассистент: Учту\n"
    )

    first_summary = live_summary_assistant._summarize_history("", first_chunk)
    merged_summary = live_summary_assistant._summarize_history(first_summary, second_chunk)

    assert first_summary.strip()
    assert merged_summary.strip()
    assert _contains_any(merged_summary, NAME_MARKERS), merged_summary
    assert _contains_any(merged_summary, LANGUAGE_MARKERS), merged_summary


def test_real_summarizer_returns_existing_summary_for_empty_chunk(
    live_summary_assistant: SmartAssistant,
):
    existing_summary = "- Пользователя зовут Алексей\n- Любимый язык: Python"

    summary = live_summary_assistant._summarize_history(existing_summary, "   ")

    assert summary == existing_summary


def test_live_assistant_classification(live_assistant: SmartAssistant):
    hello = live_assistant.process("Привет! Меня зовут Алексей")
    assert hello.request_type in {
        assistant_mod.RequestType.SMALL_TALK,
    }

    answer = live_assistant.process("Как меня зовут?")
    assert answer.request_type == assistant_mod.RequestType.QUESTION

    complaint = live_assistant.process("Ты глупый!")
    assert complaint.request_type == assistant_mod.RequestType.COMPLAINT

    task = live_assistant.process("Напиши стих про котов и пришли его мне")
    assert task.request_type == assistant_mod.RequestType.TASK

    unknown = live_assistant.process("aвАыва!!???/")
    assert unknown.request_type == assistant_mod.RequestType.UNKNOWN

def test_real_stream_process_streams_chunks_and_returns_full_response(
    live_assistant: SmartAssistant,
):
    chunks: list[str] = []
    classification = live_assistant._classify("Напиши короткое приветствие для ML-инженера")

    response = live_assistant.stream_process(
        "Напиши короткое приветствие для ML-инженера",
        on_chunk=chunks.append,
        classification=classification,
    )

    assert chunks
    assert "".join(chunks).strip() == response.content
    assert response.content.strip()
    assert response.request_type in {
        assistant_mod.RequestType.TASK,
        assistant_mod.RequestType.SMALL_TALK,
    }


def test_real_assistant_handles_complaint_with_empathy(live_assistant: SmartAssistant):
    answer = live_assistant.process("Это ужасно работает, почему всё так долго и неудобно?")

    assert answer.request_type == assistant_mod.RequestType.COMPLAINT
    assert answer.content.strip()
    assert _contains_any(answer.content, EMPATHY_MARKERS), answer.content


def test_real_assistant_switches_character_to_pirate_and_keeps_context(live_assistant: SmartAssistant):
    live_assistant.process("Привет! Меня зовут Алексей")
    live_assistant.set_character("pirate")

    answer = live_assistant.process("Как меня зовут?")

    assert live_assistant.character == "pirate"
    assert answer.request_type == assistant_mod.RequestType.QUESTION
    assert _contains_any(answer.content, NAME_MARKERS), answer.content
    assert _contains_any(answer.content, PIRATE_MARKERS), answer.content


def test_real_assistant_hw_main_dialog_scenarios(live_assistant: SmartAssistant):
    hello = live_assistant.process("Привет! Меня зовут Алексей")
    assert hello.request_type == assistant_mod.RequestType.SMALL_TALK
    assert hello.content.strip()
    assert _contains_any(hello.content, NAME_MARKERS) or live_assistant.entity_count >= 1

    answer = live_assistant.process("Что такое LCEL?")
    assert answer.request_type == assistant_mod.RequestType.QUESTION
    assert answer.content.strip()
    assert _contains_any(answer.content, LCEL_MARKERS)

    assert isinstance(answer, assistant_mod.AssistantResponse)
    assert 0.0 <= answer.confidence <= 1.0
    assert answer.total_tokens >= 0
    assert answer.input_tokens >= 0
    assert answer.output_tokens >= 0



