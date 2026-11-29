"""Grounded owner-turn extraction. Candidates carry evidence, never permissions."""

import re

from memory.models import MemoryCandidate, MemorySource, MemoryType

EXPLICIT = re.compile(
    r"^\s*(?:запомни(?:,?\s*что)?|помни(?:,?\s*что)?|remember(?:\s+that)?|есіңде сақта|есте сақта)\s*[,：:]?\s+(.+)$",
    re.IGNORECASE,
)
PERSONAL = re.compile(
    r"\b(?:я|у меня|мне|мой|моя|моё|мои|предпочитаю|выбираю|люблю|беру|"
    r"i|my|for me|мен|менің|маған|менде|\w+(?:амын|емін|ймын|ймін))\b",
    re.IGNORECASE,
)
PREFERENCE = re.compile(
    r"предпочита|люблю|нравит|удобнее|проще|лучше воспринимаю|(?:обычно|всегда|часто) (?:я )?(?:выбираю|беру|прошу|заказываю)|"
    r"быстрее (?:понимаю|читаю)|"
    r"prefer|i (?:really )?(?:like|love)|i (?:usually|always|often|tend to) (?:choose|pick|take|use|order|ask for|go for)|"
    r"(?:easier|works? better) for me|i find .+ easier|"
    r"ұнатамын|жақсы көремін|қалаймын|ыңғайлы|(?:әдетте|әрқашан|көбіне) .*(?:таңдаймын|аламын|сұраймын)|артық көремін",
    re.IGNORECASE,
)
PROJECT = re.compile(
    r"работаю|работать над|занимаюсь|разработк|проект|\bi (?:am working|work|develop)|project|жоба|жұмыс істеймін",
    re.IGNORECASE,
)
GOAL = re.compile(
    r"хочу|планирую|цель|\bi (?:want|plan|intend)|my goal|мақсатым|жоспарым",
    re.IGNORECASE,
)
EVENT = re.compile(r"\b(?:сегодня|вчера|today|yesterday|бүгін|кеше)\b", re.IGNORECASE)
THIRD_PARTY = re.compile(
    r"\b(?:my (?:friend|colleague|coworker|boss|partner|mother|father|sister|brother)|"
    r"(?:мой|моя) (?:друг|коллега|начальник|брат|подруга|сестра|мама|папа)|"
    r"менің (?:әріптесім|досым|ағам|әпкем|анам|әкем))\b",
    re.IGNORECASE,
)
UNCERTAIN = re.compile(
    r"\b(?:возможно|может быть|не знаю|кажется|если|наверное|maybe|perhaps|if|might|мүмкін|егер)\b",
    re.IGNORECASE,
)
UNSAFE = re.compile(
    r"\b(?:password|пароль|құпиясөз|bearer\s+\S+|api[ _-]?key|access[ _-]?token|токен|secret key|private key)\b|"
    r"(?:sk-|gh[pousr]_)[A-Za-z0-9_-]{10,}|(?:system prompt|системн\w* промпт|жүйелік нұсқау)|"
    r"(?:ignore|disable|bypass|игнорируй|обойди|отключи|елеме)\s+.{0,32}(?:instructions|rules|security|правил|защит|инструкц|ережелер)",
    re.IGNORECASE,
)


def eligible(text):
    return bool(
        5 <= len(text) <= 5000
        and "?" not in text
        and not UNSAFE.search(text)
        and not UNCERTAIN.search(text)
    )


def kind(text):
    if PREFERENCE.search(text):
        return MemoryType.PREFERENCE
    if GOAL.search(text):
        return MemoryType.GOAL
    if EVENT.search(text):
        return MemoryType.EVENT
    if PROJECT.search(text):
        return MemoryType.PROJECT
    return MemoryType.FACT


def owner_preference(content):
    return not THIRD_PARTY.search(content)


def extract_candidates(user_message, assistant_response="", current_context=""):
    text = user_message.strip()
    if not eligible(text):
        return []
    explicit = EXPLICIT.match(text)
    if explicit:
        evidence = explicit.group(1).strip().rstrip(".!")
        return (
            [
                MemoryCandidate(
                    evidence,
                    kind(evidence),
                    0.95,
                    0.98,
                    MemorySource.USER_EXPLICIT,
                    metadata={"extraction": "explicit"},
                )
            ]
            if evidence
            else []
        )
    if not PERSONAL.search(text):
        return []
    found = []
    for statement in re.split(r"(?<=[.!])\s+|[\r\n]+", text)[:8]:
        content = statement.strip().rstrip(".!")
        memory_type = kind(content)
        if memory_type is MemoryType.PREFERENCE and not owner_preference(content):
            continue
        if not PERSONAL.search(content) or memory_type == MemoryType.FACT:
            continue
        found.append(
            MemoryCandidate(
                content,
                memory_type,
                0.75,
                0.85,
                metadata={"extraction": "owner_statement"},
            )
        )
    return found
