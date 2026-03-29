from __future__ import annotations

import argparse
import time
from typing import Callable

from MemoryManager import MemoryStrategy
from SmartAssistant import SmartAssistant, CHARACTER_PROMPTS

import warnings
warnings.filterwarnings("ignore")

def build_parser() -> argparse.ArgumentParser:
    """CLI аргументы запуска"""

    parser = argparse.ArgumentParser(description="Умный ассистент с характером")
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--fallback-model", default="qwen2.5:7b")
    parser.add_argument("--character", default="friendly", choices=list(CHARACTER_PROMPTS))
    parser.add_argument("--memory", default=MemoryStrategy.BUFFER.value, choices=[item.value for item in MemoryStrategy])
    parser.add_argument("--stream", action="store_true", help="Печатать ответ потоково")
    return parser


def print_help() -> None:
    """Печать help по CLI-командам."""

    print(
        """
            Команды:
            /help
            /status
            /clear
            /character <friendly|professional|sarcastic|pirate>
            /memory <buffer|summary>
            /quit
        """.strip()
    )


def handle_command(raw: str, assistant: SmartAssistant) -> bool:
    """Обработать команду; вернуть False если нужно завершить цикл"""

    parts = raw.split(maxsplit=1)
    cmd = parts[0]
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "/quit":
        print("Пока!")
        return False
    if cmd == "/help":
        print_help()
        return True
    if cmd == "/status":
        print(
            " | ".join(
                [
                    f"character={assistant.character}",
                    f"memory={assistant.memory_strategy}",
                    f"history_messages={assistant.history_size}",
                    f"saved_facts={assistant.entity_count}",
                ]
            )
        )
        return True
    if cmd == "/clear":
        assistant.clear_memory()
        print("✓ История очищена")
        return True
    if cmd == "/character":
        if not arg:
            raise ValueError("Укажи character: friendly, professional, sarcastic или pirate")
        assistant.set_character(arg)
        print(f"✓ Характер изменён на: {assistant.character}")
        return True
    if cmd == "/memory":
        if not arg:
            raise ValueError("Укажи memory strategy: buffer или summary")
        assistant.set_memory_strategy(arg)
        print(f"✓ Стратегия памяти изменена на: {assistant.memory_strategy}")
        return True

    print("Неизвестная команда. /help")
    return True


def run_cli(input_fn: Callable[[str], str] = input) -> None:
    """Интерактивный CLI-цикл."""

    args = build_parser().parse_args()
    assistant = SmartAssistant(
        model_name=args.model,
        character=args.character,
        memory_strategy=args.memory,
        fallback_model_name=args.fallback_model,
    )

    print("🤖 Умный ассистент с характером")
    print(f"Характер: {assistant.character} | Память: {assistant.memory_strategy}")
    print("─" * 36)

    while True:
        user_text = input_fn("\n> ").strip()
        if not user_text:
            continue

        if user_text.startswith("/"):
            try:
                keep_running = handle_command(user_text, assistant)
            except Exception as exc:
                print(f"Ошибка команды: {exc}")
                keep_running = True
            if not keep_running:
                break
            continue

        started_at = time.perf_counter()

        if args.stream:
            classification = assistant._classify(user_text)
            print(f"[{classification.request_type.value}] ", end="", flush=True)
            response = assistant.stream_process(
                user_text,
                on_chunk=lambda chunk: print(chunk, end="", flush=True),
                classification=classification,
            )
            print()
        else:
            response = assistant.process(user_text)
            print(f"[{response.request_type.value}] {response.content}")

        turn_elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)

        print(
            " | ".join(
                [
                    f"confidence={response.confidence:.2f}",
                    f"input_tokens={response.input_tokens}",
                    f"output_tokens={response.output_tokens}",
                    f"total_tokens={response.total_tokens}",
                    f"model_total_ms={response.model_total_ms}",
                    f"prompt_eval_ms={response.prompt_eval_ms}",
                    f"eval_ms={response.eval_ms}",
                    f"callback_wall_ms={response.wall_latency_ms}",
                    f"turn_elapsed_ms={turn_elapsed_ms}",
                ]
            )
        )


if __name__ == "__main__":
    run_cli()
