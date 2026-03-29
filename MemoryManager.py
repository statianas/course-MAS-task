from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, trim_messages

class MemoryStrategy(str, Enum):
    """Стратегии хранения памяти"""
    BUFFER = "buffer"
    SUMMARY = "summary"


@dataclass
class MemoryManager:
    """Менеджер истории диалога с разными стратегиями хранения и 
    запоминанием некоторых сущностей"""

    summarizer: Callable[[str, str], str]
    strategy: MemoryStrategy = MemoryStrategy.BUFFER
    max_steps: int = 10
    max_tokens: int = 2000
    keep_last_messages: int = 6
    messages: list[BaseMessage] = field(default_factory=list)
    summary: str = ""
    entities: dict[str, str] = field(default_factory=dict)

    def set_strategy(self, strategy: str | MemoryStrategy) -> None:
        """Сменить стратегию хранения памяти"""

        self.strategy = MemoryStrategy(strategy)
        if self.strategy == MemoryStrategy.BUFFER:
            self.summary = ""
            self.messages = self.messages[-self.max_steps:]

    def append(self, user_text: str, assistant_text: str) -> None:
        """Добавить новый диалоговый ход и обновить память"""

        self.messages.append(HumanMessage(content=user_text))
        self.messages.append(AIMessage(content=assistant_text))

        if self.strategy == MemoryStrategy.BUFFER:
            self.messages = self.messages[-self.max_steps:]
            return

        if self.strategy == MemoryStrategy.SUMMARY:
            if len(self.messages) <= self.max_steps:
                return

            old_messages = self.messages[:-self.keep_last_messages]
            if not old_messages:
                return

            new_chunk = self._messages_to_text(old_messages)
            self.summary = self.summarizer(self.summary, new_chunk).strip()
            self.messages = self.messages[-self.keep_last_messages :]

    def clear(self) -> None:
        """Очистить историю диалога и summary, сохранив entity"""

        self.messages.clear()
        self.summary = ""

    def get_history(self, token_counter: Callable) -> list[BaseMessage]:
        """Получить историю для подстановки в prompt"""

        history: list[BaseMessage] = []

        if self.summary:
            history.append(
                SystemMessage(
                    content=(
                        "Краткое содержание более раннего диалога:\n"
                        f"{self.summary}"
                    )
                )
            )

        if self.entities:
            facts = "\n".join(f"- {key}: {value}" for key, value in sorted(self.entities.items()))
            history.append(
                SystemMessage(
                    content=(
                        "Известные факты о пользователе из предыдущих сообщений:\n"
                        f"{facts}"
                    )
                )
            )

        history.extend(self.messages)

        return trim_messages(
            history,
            max_tokens=self.max_tokens,
            strategy="last",
            token_counter=token_counter,
            include_system=True,
            start_on="human",
        )

    @property
    def history_size(self) -> int:
        """Количество физически хранимых сообщений"""

        return len(self.messages)

    @staticmethod
    def _messages_to_text(messages: list[BaseMessage]) -> str:
        """Преобразовать список сообщений в текст"""

        rows: list[str] = []
        for message in messages:
            role = "Пользователь" if isinstance(message, HumanMessage) else "Ассистент"
            rows.append(f"{role}: {message.content}")
        return "\n".join(rows)

    def merge_entities(self, updates: dict[str, str]) -> None:
        """Частично обновить entity"""
        for key, value in updates.items():
            cleaned = str(value).strip()
            if cleaned:
                self.entities[key] = cleaned
