"""
Главный модуль запуска голосового ассистента Агата.

Интерактивный цикл:
1. Нажмите Enter для начала записи речи (или введите текст вручную при необходимости/тестировании).
2. STT: запись с микрофона и распознавание в текст через faster-whisper.
3. Agent loop: обработка запроса с памятью и вызовом инструментов.
4. Вывод ответа в консоль и озвучивание через TTS.
"""

import logging
import sys
from time import perf_counter

from agent import Agent
import config
import stt
import tts
from voice_interrupt import listen_during_reply
from tools.reminder import ensure_reminders_table

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Главный интерактивный цикл работы с Агатой."""
    print("=" * 60)
    print(f"  Голосовой ассистент {config.ASSISTANT_NAME} запущен.")
    print("  Убедитесь, что Ollama запущена на localhost:11434")
    print("  Нажмите Ctrl+C для выхода.")
    print("=" * 60)
    print()

    ensure_reminders_table()
    agent = Agent()
    try:
        tts.start()
    except Exception as tts_start_exc:
        logger.warning("[TTS] Предварительный запуск TTS завершился с предупреждением: %s", tts_start_exc)

    followup = None
    while True:
        try:
            if followup:
                text, followup = followup, None
                voice_turn = True
                print(f"[Вы (голос)]: {text}")
            else:
                print("\nENTER для записи или введите текст. Во время голосового ответа можно сказать «Стоп» или «Подожди, я про завтра».")
                user_input = input("> ").strip()
                voice_turn = not user_input
                text = None
            if text is None and not voice_turn:
                # Введён текст напрямую (для удобства отладки без микрофона)
                text = user_input
                print(f"[Вы (текст)]: {text}")
            elif text is None:
                # Нажат Enter -> Запись с микрофона
                text = stt.record_and_transcribe()
                if not text:
                    print("[Речь не распознана или тишина, попробуйте ещё раз]")
                    continue
                print(f"[Вы (голос)]: {text}")

            print(f"Размышляю...")
            request_started_at = perf_counter()
            answer = agent.run(text)
            agent_elapsed = perf_counter() - request_started_at
            print(f"\n{config.ASSISTANT_NAME}: {answer}\n")

            # Озвучивание через TTS (асинхронно, не блокирует цикл действий)
            try:
                tts.enqueue(answer)
                if voice_turn:
                    followup = listen_during_reply(answer, tts, stt)
            except Exception as tts_exc:
                logger.error("[TTS] Ошибка при постановке ответа в очередь TTS: %s", tts_exc)

            logger.info(
                "[PERF] action_latency_ms=%.1fms total=%.3fs (tts enqueued asynchronously)",
                agent_elapsed * 1000.0,
                perf_counter() - request_started_at,
            )

        except (KeyboardInterrupt, EOFError):
            print(f"\nДо встречи! {config.ASSISTANT_NAME} отключается.")
            break
        except Exception as exc:
            logger.error("Непредвиденная ошибка в главном цикле: %s", exc, exc_info=True)
            print(f"\nПроизошла ошибка: {exc}\n")

    tts.stop()


if __name__ == "__main__":
    main()
