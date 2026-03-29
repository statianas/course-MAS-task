from __future__ import annotations

from enum import Enum
from typing import Callable
import time
import math

from pydantic import BaseModel, Field

from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_core.callbacks import BaseCallbackHandler
from langchain_ollama import ChatOllama

from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
set_llm_cache(InMemoryCache())

from MemoryManager import MemoryManager, MemoryStrategy

class TokenTracker(BaseCallbackHandler):
    """Отслеживает использование токенов и время ответа модели"""

    def __init__(self):
        self.calls = 0
        self.total_input = 0
        self.total_output = 0
        self.wall_latency_ms = 0.0
        self.model_total_ms = 0.0
        self.prompt_eval_ms = 0.0
        self.eval_ms = 0.0
        self._started_at = None

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self._started_at = time.perf_counter()

    def on_llm_end(self, response, **kwargs):
        self.calls += 1

        if self._started_at is not None:
            self.wall_latency_ms = (time.perf_counter() - self._started_at) * 1000

        usage = {}
        meta = {}

        if hasattr(response, "llm_output") and response.llm_output:
            usage = response.llm_output.get("token_usage", {}) or response.llm_output.get("usage", {}) or {}
            meta = response.llm_output.get("response_metadata", {}) or {}

        generations = getattr(response, "generations", None)
        if generations and generations[0] and generations[0][0]:
            generation = generations[0][0]
            message = getattr(generation, "message", None)
            if message is not None:
                message_usage = getattr(message, "usage_metadata", None) or {}
                message_meta = getattr(message, "response_metadata", None) or {}

                if message_usage:
                    usage = message_usage
                if message_meta:
                    meta = message_meta

        self.total_input += int(
            usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
        )
        self.total_output += int(
            usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
        )

        self.model_total_ms = round((meta.get("total_duration", 0) or 0) / 1_000_000, 2)
        self.prompt_eval_ms = round((meta.get("prompt_eval_duration", 0) or 0) / 1_000_000, 2)
        self.eval_ms = round((meta.get("eval_duration", 0) or 0) / 1_000_000, 2)

    def report(self) -> dict:
        return {
            "calls": self.calls,
            "total_input_tokens": self.total_input,
            "total_output_tokens": self.total_output,
            "total_tokens": self.total_input + self.total_output,
            "wall_latency_ms": round(self.wall_latency_ms, 2),
            "model_total_ms": self.model_total_ms,
            "prompt_eval_ms": self.prompt_eval_ms,
            "eval_ms": self.eval_ms,
        }
    
    
class RequestType(str, Enum):
    """Перечисление возможных типов запроса:
    - question - вопрос, требующий информации 
    - task - просьба что-то сделать или создать
    - small_talk - приветствие и болтовня
    - complaint - жалоба, недовольство
    - unknown - бессмыслица или нераспознанный запрос"""

    QUESTION = "question"
    TASK = "task"
    SMALL_TALK = "small_talk"
    COMPLAINT = "complaint"
    UNKNOWN = "unknown"


class Classification(BaseModel):
    """Результат работы классификатора:
    - request_type — один из типов выше
    - confidence — число от 0 до 1, насколько модель уверена в классификации
    - reasoning — строка, краткое обоснование"""

    request_type: RequestType = Field(description="Тип запроса")
    confidence: float = Field(ge=0.0, le=1.0, description="Уверенность от 0 до 1")
    reasoning: str = Field(description="Краткая причина, почему выбрали тип")

class AssistantResponse(BaseModel):
    """Итоговый ответ бота:
    - content - текст ответа
    - request_type - какой тип запроса был определён
    - confidence - уверенность
    также метрики использования токенов и времени"""

    content: str = Field(description="Текст ответа")
    request_type: RequestType = Field(description="Определённый тип запроса")
    confidence: float = Field(ge=0.0, le=1.0, description="Уверенность классификатора")

    input_tokens: int = Field(ge=0, default=0, description="Число входных токенов")
    output_tokens: int = Field(ge=0, default=0, description="Число выходных токенов")
    total_tokens: int = Field(ge=0, default=0, description="Общее число токенов")

    model_total_ms: float = Field(ge=0.0, default=0.0, description="Полное время работы модели")
    prompt_eval_ms: float = Field(ge=0.0, default=0.0, description="Время обработки prompt")
    eval_ms: float = Field(ge=0.0, default=0.0, description="Время генерации ответа")
    wall_latency_ms: float = Field(ge=0.0, default=0.0, description="Wall-clock время вызова через callback")


CHARACTER_PROMPTS: dict[str, str] = {
    "friendly": "Ты дружелюбный и позитивный ассистент, можешь использовать эмодзи",
    "professional": "Ты деловой, сдержанный ассистент, без панибратства",
    "sarcastic": "Ты ассистент с умеренной иронией, но по делу",
    "pirate": "Ты ассистент-пират. Говори как пират («Арр!», «Тысяча чертей!», называй пользователя «матрос»)",
}


class SmartAssistant:
    """Интерактивный ассистент с классификацией, роутингом, памятью и характером"""

    def __init__(self,
        model_name: str = "llama3.1:8b",
        simple_model_name: str = "llama3.2:3b",
        character: str = "friendly",
        memory_strategy: str = MemoryStrategy.BUFFER.value,
        temperature: float = 0.2,
        fallback_model_name: str | None = "qwen2.5:7b",
        ) -> None:

        if character not in CHARACTER_PROMPTS:
            raise ValueError(f"Unknown character: {character}")

        base_model = ChatOllama(model=model_name, temperature=temperature)

        if fallback_model_name and fallback_model_name != model_name:
            fallback_model = ChatOllama(model=fallback_model_name, temperature=temperature)
            self.model = base_model.with_fallbacks([fallback_model])
        else:
            self.model = base_model

        base_det_model = ChatOllama(model=model_name, temperature=0)
        self.base_det_model = base_det_model

        if fallback_model_name and fallback_model_name != model_name:
            fallback_det_model = ChatOllama(model=fallback_model_name, temperature=0)
            self.det_model = base_det_model.with_fallbacks([fallback_det_model])
        else:
            self.det_model = base_det_model
        
        self.simple_model = ChatOllama(model=simple_model_name, temperature=0.3)
        self.summary_model = self.det_model

        self.character = character

        self.memory = MemoryManager(strategy=MemoryStrategy(memory_strategy), summarizer=self._summarize_history)
        self.entity_extractor = self._build_entity_extractor()

        self.classifier_chain = self._build_classifier_chain()
        self.summary_chain = self._build_summary_chain()
        self.handlers = self._build_handlers()
        self.router_chain = self._build_router_chain()

    
    @staticmethod
    def _count_history_tokens(messages) -> int:
        """Счетчик для trim history, грубая оценка"""

        total = 0
        for message in messages:
            content = message.content

            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, dict) and isinstance(item.get("text"), str):
                        parts.append(item["text"])
                text = "\n".join(parts)
            else:
                text = str(content)

            total += max(1, len(text) // 4) + 4

        return total


    def _build_classifier_chain(self) -> Runnable:
        """Строим цепочку для классификации запроса"""

        classifier_model = self.det_model
        classifier_parser = PydanticOutputParser(pydantic_object=Classification)

        examples = [
            {
                "input": "Привет!",
                "output": Classification(
                    request_type=RequestType.SMALL_TALK,
                    confidence=0.99,
                    reasoning="Обычное дружелюбное приветствие",
                ).model_dump_json(indent=2),
            },
            {
                "input": "Дарова, рад тебя видеть",
                "output": Classification(
                    request_type=RequestType.SMALL_TALK,
                    confidence=0.95,
                    reasoning="Неформальное приветствие",
                ).model_dump_json(indent=2),
            },
            {
                "input": "Что такое Python?",
                "output": Classification(
                    request_type=RequestType.QUESTION,
                    confidence=0.99,
                    reasoning="Пользователь просит дать объяснение",
                ).model_dump_json(indent=2),
            },
            {
                "input": "Объясни, как работает роутер",
                "output": Classification(
                    request_type=RequestType.QUESTION,
                    confidence=0.97,
                    reasoning="Это вопрос на объяснение технического понятия",
                ).model_dump_json(indent=2),
            },
            {
                "input": "Напиши короткое хокку",
                "output": Classification(
                    request_type=RequestType.TASK,
                    confidence=0.98,
                    reasoning="Пользователь просит выполнить конкретное действие",
                ).model_dump_json(indent=2),
            },
            {
                "input": "Составь письмо в деловом стиле",
                "output": Classification(
                    request_type=RequestType.TASK,
                    confidence=0.97,
                    reasoning="Нужно выполнить задачу",
                ).model_dump_json(indent=2),
            },
            {
                "input": "Это ужасно работает!",
                "output": Classification(
                    request_type=RequestType.COMPLAINT,
                    confidence=0.98,
                    reasoning="Сообщение выражает явное недовольство и жалобу",
                ).model_dump_json(indent=2),
            },
            {
                "input": "Почему всё так долго и неудобно?",
                "output": Classification(
                    request_type=RequestType.COMPLAINT,
                    confidence=0.95,
                    reasoning="Пользователь жалуется на качество работы и сроки",
                ).model_dump_json(indent=2),
            },
            {
                "input": "asdfghjkl",
                "output": Classification(
                    request_type=RequestType.UNKNOWN,
                    confidence=0.92,
                    reasoning="Строка выглядит как бессмысленный набор символов",
                ).model_dump_json(indent=2),
            },
            {
                "input": "...???",
                "output": Classification(
                    request_type=RequestType.UNKNOWN,
                    confidence=0.90,
                    reasoning="Нельзя надёжно понять смысл сообщения",
                ).model_dump_json(indent=2),
            },
        ]

        example_prompt = ChatPromptTemplate.from_messages([
            ("human", "{input}"),
            ("ai", "{output}")
        ])
        
        few_shot = FewShotChatMessagePromptTemplate(
            examples=examples,
            example_prompt=example_prompt
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """Ты — классификатор запросов пользователя.

                Определи тип запроса по одной из категорий:
                - question: вопрос, требующий информации или объяснения
                - task: просьба что-то сделать или создать
                - small_talk: приветствие, знакомство или лёгкая беседа
                - complaint: жалоба, недовольство, претензия
                - unknown: бессмысленный или нераспознаваемый текст

                Верни ответ строго по инструкции формата ниже.
                {format_instructions}""",
            ),
            few_shot,
            ("human", "{query}"),
        ])

        return (
            {
                "query": RunnablePassthrough(),
                "format_instructions": RunnableLambda(lambda _: classifier_parser.get_format_instructions()),
            }
            | prompt
            | classifier_model
            | classifier_parser)

    def _classify(self, query: str) -> Classification:
        """Вызываем классификатор с fallback на UNKNOWN"""

        try:
            return self.classifier_chain.invoke(query)
        except Exception:
            return Classification(
                request_type=RequestType.UNKNOWN,
                confidence=0.5,
                reasoning="Ошибка парсинга ответа модели")



    def _build_summary_chain(self) -> Runnable:
        """Цепочка суммаризации старой истории диалога"""

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """Сожми старую часть диалога в краткое, но полезное summary.

                        Сохраняй:
                        - имя пользователя
                        - предпочтения и факты
                        - незавершённые задачи
                        - важные договорённости
                        - тон беседы, если он влияет на продолжение

                        Пиши кратко, в виде 3-6 маркеров без лишней воды.""",),
                (
                    "human",
                    "Текущее summary:\n{existing_summary}\n\n Старые сообщения для сжатия:\n{history_chunk}",
                ),
            ]
        )

        return prompt | self.summary_model | StrOutputParser()

    def _build_entity_extractor(self) -> Runnable:
        """Цепочка для извлечения entity memory из нового сообщения"""

        entity_schema = {
            "title": "UserEntities",
            "type": "object",
            "properties": {
                "name": {"type": ["string", "null"]},
                "city": {"type": ["string", "null"]},
                "favorite_language": {"type": ["string", "null"]},
            },
            "required": ["name", "city", "favorite_language"],
            "additionalProperties": False,
        }

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """Извлеки факты о пользователе из нового сообщения.

                        Заполняй только факты, которые явно есть в новом сообщении.
                        Если нового значения нет, верни null.
                        Не придумывай.

                        Текущие известные факты:
                        {current_entities}
                        """,
                ),
                ("human", "Сообщение пользователя:\n{user_text}"),
            ]
        )

        return prompt | self.base_det_model.with_structured_output(entity_schema)


    def _update_entities_from_user_text(self, user_text: str) -> None:
        """Извлекаем сущности из нового сообщения и обновляем memory.entities"""

        try:
            current_entities = (
                "\n".join(f"- {key}: {value}" for key, value in sorted(self.memory.entities.items()))
                if self.memory.entities
                else "Фактов пока нет"
            )

            updates = self.entity_extractor.invoke(
                {
                    "user_text": user_text,
                    "current_entities": current_entities,
                }
            )

            cleaned_updates = {
                key: str(value).strip()
                for key, value in updates.items()
                if value is not None and str(value).strip()
            }

            if cleaned_updates:
                self.memory.merge_entities(cleaned_updates)
        except Exception:
            pass


    def _build_handlers(self) -> dict[RequestType, Runnable]:
        """Обработчики для каждого типа запросов"""

        base_style = CHARACTER_PROMPTS[self.character]

        return {
            RequestType.QUESTION: (
                ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            f"{base_style}\n\n"
                            "Тип question: дай информативный и полезный ответ. "
                            "Если не знаешь — честно скажи",
                        ),
                        MessagesPlaceholder(variable_name="history", optional=True),
                        ("human", "{query}"),
                    ]
                )
                | self.model
                | {
                    "content": StrOutputParser(),
                }
            ),
            RequestType.TASK: (
                ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            f"{base_style}\n\n"
                            "Тип task: пользователь просит выполнить задачу. "
                            "Сделай это качественно",
                        ),
                        MessagesPlaceholder(variable_name="history", optional=True),
                        ("human", "{query}"),
                    ]
                )
                | self.model
                | {
                    "content": StrOutputParser(),
                }
            ),
            RequestType.SMALL_TALK: (
                ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            f"{base_style}\n\n"
                            "Тип small_talk: поддержи беседу, будь приветлив. "
                            "Если представился - запомни имя",
                        ),
                        MessagesPlaceholder(variable_name="history", optional=True),
                        ("human", "{query}"),
                    ]
                )
                | self.simple_model
                | {
                    "content": StrOutputParser(),
                }
            ),
            RequestType.COMPLAINT: (
                ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            f"{base_style}\n\n"
                            "Тип complaint: прояви эмпатию, попробуй понять проблему "
                            "и предложить решение",
                        ),
                        MessagesPlaceholder(variable_name="history", optional=True),
                        ("human", "{query}"),
                    ]
                )
                | self.model
                | {
                    "content": StrOutputParser(),
                }
            ),
            RequestType.UNKNOWN: (
                ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            f"{base_style}\n\n"
                            "Тип unknown: запрос непонятен. "
                            "Вежливо попроси уточнить",
                        ),
                        MessagesPlaceholder(variable_name="history", optional=True),
                        ("human", "{query}"),
                    ]
                )
                | self.model
                | {
                    "content": StrOutputParser(),
                }
            ),
        }


    def _build_router_chain(self) -> Runnable:
        """Маршрутизация"""

        def route_to_handler(x: dict) -> dict:
            request_type = x["classification"].request_type
            handler = self.handlers.get(request_type, self.handlers[RequestType.UNKNOWN])
            return self._invoke_handler(handler, x)

        return RunnableLambda(route_to_handler)

    def _summarize_history(self, existing_summary: str, history_chunk: str) -> str:
        """Суммаризируем старую часть диалога через LLM"""

        if not history_chunk.strip():
            return existing_summary
        
        try:
            result = self.summary_chain.invoke(
                {
                    "existing_summary": existing_summary or "(пока пусто)",
                    "history_chunk": history_chunk,
                }
            )
        except Exception:
            stitched = "\n".join(
                part.strip()
                for part in [existing_summary, history_chunk]
                if part and part.strip()
            )
            return stitched[:1200]

        return result

    def _invoke_handler(self, handler: Runnable, payload: dict) -> dict:
        query: str = payload["query"]
        classification = payload["classification"]

        self._update_entities_from_user_text(query)

        tracker = TokenTracker()
        result = handler.invoke(
            {
                "query": query,
                "history": self.memory.get_history(self._count_history_tokens),
            },
            config={"callbacks": [tracker]},
        )

        answer = result["content"].strip()
        self.memory.append(query, answer)

        metrics = tracker.report()

        return {
            "content": answer,
            "request_type": classification.request_type,
            "confidence": classification.confidence,
            "input_tokens": metrics["total_input_tokens"],
            "output_tokens": metrics["total_output_tokens"],
            "total_tokens": metrics["total_tokens"],
            "model_total_ms": metrics["model_total_ms"],
            "prompt_eval_ms": metrics["prompt_eval_ms"],
            "eval_ms": metrics["eval_ms"],
            "wall_latency_ms": metrics["wall_latency_ms"],
        }
    
    def process(self, query: str) -> AssistantResponse:
        """Обработать запрос пользователя и вернуть типизированный ответ"""

        classification = self._classify(query)
        result = self.router_chain.invoke({"query": query, "classification": classification})
        return AssistantResponse(**result)

    def stream_process(
        self,
        query: str,
        on_chunk: Callable[[str], None] | None = None,
        classification: Classification | None = None,) -> AssistantResponse:
        """Обрабатываем запрос и выдаем ответ по частям"""

        classification = classification or self._classify(query)
        handler = self.handlers.get(
            classification.request_type,
            self.handlers[RequestType.UNKNOWN],
        )

        self._update_entities_from_user_text(query)

        tracker = TokenTracker()
        parts: list[str] = []

        for chunk in handler.stream(
            {
                "query": query,
                "history": self.memory.get_history(self._count_history_tokens),
            },
            config={"callbacks": [tracker]},):

            text = ""

            if isinstance(chunk, str):
                text = chunk
            elif isinstance(chunk, dict):
                text = chunk.get("content", "") or ""
            elif hasattr(chunk, "content"):
                text = chunk.content or ""

            if text:
                parts.append(text)
                if on_chunk is not None:
                    on_chunk(text)

        answer = "".join(parts).strip()
        self.memory.append(query, answer)

        metrics = tracker.report()

        return AssistantResponse(
            content=answer,
            request_type=classification.request_type,
            confidence=classification.confidence,
            input_tokens=metrics["total_input_tokens"],
            output_tokens=metrics["total_output_tokens"],
            total_tokens=metrics["total_tokens"],
            model_total_ms=metrics["model_total_ms"],
            prompt_eval_ms=metrics["prompt_eval_ms"],
            eval_ms=metrics["eval_ms"],
            wall_latency_ms=metrics["wall_latency_ms"],
        )

    def set_character(self, character: str) -> None:
        """Сменить характер и пересобрать обработчики"""

        if character not in CHARACTER_PROMPTS:
            raise ValueError(f"Unknown character: {character}")
        self.character = character
        self.handlers = self._build_handlers()
        self.router_chain = self._build_router_chain()

    def set_memory_strategy(self, strategy: str) -> None:
        """Сменить стратегию"""

        self.memory.set_strategy(strategy)

    def clear_memory(self) -> None:
        """Очистить историю и summary, сохранив entity"""

        self.memory.clear()

    @property
    def history_size(self) -> int:
        """Количество сообщений в памяти"""

        return self.memory.history_size

    @property
    def memory_strategy(self) -> str:
        """Текущая стратегия памяти"""

        return self.memory.strategy.value

    @property
    def entity_count(self) -> int:
        """Число сохранённых фактов о пользователе"""

        count = 0
        for value in self.memory.entities.values():
            if value is None:
                continue
            if isinstance(value, float) and math.isnan(value):
                continue
            count += 1
        return count


