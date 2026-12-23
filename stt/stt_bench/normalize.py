"""Text normalization for pt-BR commands, and the references a spoken hesitation allows.

Both sides (reference and transcript) go through `normalize`, so "às 7h" equals "às sete horas" and
"50%" equals "cinquenta por cento". Accents are kept; `strip_accents` gives the looser variant.
"""
from __future__ import annotations

import re
import unicodedata

from num2words import num2words

# Sounds of hesitation that are never a word of the command. "é" and "tipo" are words too, so they
# only leave a reference where the recording marks them (see `references`).
SOUNDS = {"hã", "ã", "ãh", "hãm", "ahn", "ah", "eh", "ehh", "hum", "hmm", "hm", "uh", "uhm", "um-hum"}

SAME = [  # spelling variants of the same spoken word
    (r"\btv\b", "tevê"),
    (r"\byou tube\b", "youtube"),
    (r"\bplay list\b", "playlist"),
    (r"\bokay\b", "ok"),
    (r"\bpra\b", "para"),
    (r"\bpro\b", "para o"),
    (r"\bpros\b", "para os"),
    (r"\bpras\b", "para as"),
    (r"\btá\b", "está"),
]

HOURS = "uma|duas|três|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|treze|quatorze|quinze|dezesseis|" \
    "dezessete|dezoito|dezenove|vinte(?: e (?:uma|duas|três))?"


def _number(match: re.Match) -> str:
    text = match.group()
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", text):  # 1.000
        text = text.replace(".", "")
    text = text.replace(",", ".")
    value = float(text) if "." in text else int(text)
    return f" {num2words(value, lang='pt_BR')} "


def _ordinal(match: re.Match) -> str:
    words = num2words(int(match["n"] or match["m"]), lang="pt_BR", to="ordinal")
    return f" {re.sub(r'o\b', 'a', words) if match['n'] else words} "


def _hour(match: re.Match) -> str:
    hour, minute = int(match["h"]), int(match["m"] or 0)
    spoken = {1: "uma", 2: "duas", 21: "vinte e uma", 22: "vinte e duas"}
    words = spoken.get(hour) or num2words(hour, lang="pt_BR")
    return f" {words} e {num2words(minute, lang='pt_BR')} " if minute else f" {words} horas "


def normalize(text: str) -> str:
    # "1º" is an ordinal, but "23º" is how a temperature is written too: only from 1º to 9º, and any ª
    text = re.sub(r"\b(?:(?P<n>\d+)ª|(?P<m>[1-9])º(?!\s?[cC]\b))", _ordinal, text)
    text = unicodedata.normalize("NFKC", text.replace("º", "°")).lower()
    text = re.sub(r"<[^>]*>|\[[^\]]*\]", " ", text)
    text = re.sub(r"\bum-hum\b", " ", text)  # a sound, but its hyphen goes away below
    text = re.sub(r"(?<=\d)\s*[x×*]\s*(?=\d)", " vezes ", text)
    text = re.sub(r"\b(?P<h>[01]?\d|2[0-4])\s?(?:h|:)\s?(?P<m>[0-5]\d)?(?:min|h)?\b", _hour, text)
    text = re.sub(r"%", " por cento ", text)
    text = re.sub(r"°\s?c?\b|°", " graus ", text)
    text = re.sub(r"\d+(?:\.\d{3})+(?!\d)|\d+(?:[.,]\d+)?", _number, text)
    text = re.sub(r"[^\w\s]|_", " ", text)
    text = " ".join(text.split())
    for pattern, word in SAME:
        text = re.sub(pattern, word, text)
    text = re.sub(rf"\b((?:às|as|à|a) (?:{HOURS})) horas?\b", r"\1", text)
    return " ".join(w for w in text.split() if w not in SOUNDS)


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


FILLERS = {"é", "hã", "tipo", "como é o nome", "deixa eu ver"}


def mark(shown: str) -> str:
    """The text shown while recording -> reference: "luz do … é… do quarto" -> "luz do {é} do quarto"."""
    parts = []
    for part in shown.split("…"):
        part = re.sub(r"([aeiouáéíóúâêô])\1{2,}", r"\1", part.strip())  # tevêêê -> tevê
        if part:
            parts.append(f"{{{part}}}" if part in FILLERS else part)
    text = " ".join(parts)
    return re.sub(rf"\bas ((?:{HOURS}) horas?)\b", r"às \1", text)


def references(marked: str) -> list[str]:
    """Every fair way to write it: hesitation kept, dropped, or dropped with the restart ("do {é} do").
    "|" separates texts that are all accepted."""
    if "|" in marked:
        return list(dict.fromkeys(r for text in marked.split("|") for r in references(text)))
    kept = re.sub(r"[{}]", "", marked)
    dropped = re.sub(r"\{[^}]*\}", " ", marked)
    out = [kept, dropped]
    if "{" in marked:
        pieces = [p.split() for p in re.split(r"\{[^}]*\}", marked)]
        merged = pieces[0]
        for piece in pieces[1:]:
            overlap = max((n for n in range(1, len(piece) + 1) if merged[-n:] == piece[:n]), default=0)
            merged = merged + piece[overlap:]
        out.append(" ".join(merged))
    return list(dict.fromkeys(normalize(t) for t in out))
