"""Fase D, passo 3: compara políticas de detector + verificador sobre dados/avaliacao.json.

Cada linha conta, para uma política, quantos eventos seriam aceitos em cada conjunto. A nota de pico dos
3 disparos do T3 vem do máximo do arquivo (um disparo por arquivo). Grava dados/politicas.json.

uso (intérprete do sherpa-onnx): python -I -X utf8 resumir.py
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

from verificar import DADOS

RES = Path(__file__).resolve().parents[2] / "fontes" / "testes" / "resultados"
HORAS_T3 = 16.38


def tem_luna(t):
    t = unicodedata.normalize("NFD", t.lower())
    return "luna" in re.sub(r"[^a-z]", "", "".join(c for c in t if unicodedata.category(c) != "Mn"))


CONJUNTOS = {
    "reservadas: positivas (112)": lambda x: x["fonte"] == "reservadas" and x["esperado"] == "aceitar",
    "reservadas: TV (17)": lambda x: x["fonte"] == "reservadas" and x["esperado"] == "aceitar" and x.get("sessao") == "tv",
    "reservadas: confusáveis (43)": lambda x: x["fonte"] == "reservadas" and x["esperado"] == "recusar",
    "T4 perto (20)": lambda x: x["fonte"] == "t4" and x.get("sessao") == "perto" and x["esperado"] == "aceitar",
    "T4 TV (20)": lambda x: x["fonte"] == "t4" and x.get("sessao") == "tv" and x["esperado"] == "aceitar",
    "T4 confusas (19)": lambda x: x["fonte"] == "t4" and x["esperado"] == "recusar",
    "ao vivo (21)": lambda x: x["fonte"] == "ao_vivo" and x["esperado"] == "aceitar",
    "T3 FA/h": lambda x: x["fonte"] == "t3",
}

POLITICAS = {
    "r1 @0,45 (em uso)": lambda x: x["nota"] >= 0.45,
    "r1 @0,4": lambda x: x["nota"] >= 0.4,
    "r1 @0,3": lambda x: True,
    "@0,3; <0,45 só com voz ≥0,25": lambda x: x["nota"] >= 0.45 or x["voz_campp"] >= 0.25,
    "@0,3; <0,4 só com voz ≥0,25 (escolhida)": lambda x: x["nota"] >= 0.4 or x["voz_campp"] >= 0.25,
    "@0,3; voz ≥0,3 sempre": lambda x: x["voz_campp"] >= 0.3,
    "@0,3; <0,45 com voz ≥0,25 ou Whisper grande \"luna\"": lambda x: x["nota"] >= 0.45 or x["voz_campp"] >= 0.25 or tem_luna(x["txt_grande"]),
    "@0,3; <0,45 com voz ≥0,25 e Whisper base \"luna\"": lambda x: x["nota"] >= 0.45 or (x["voz_campp"] >= 0.25 and tem_luna(x["txt_base"])),
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ev = json.loads((DADOS / "avaliacao.json").read_text(encoding="utf-8"))
    picos = {}
    for parte in "ab":
        for r in json.loads((RES / f"t3_ei_luna_r1_{parte}.json").read_text(encoding="utf-8"))["resultados"]:
            picos[Path(r["arquivo"]).stem] = r["nota"]["max"]
    for x in ev:
        if x["fonte"] == "t3":
            x["nota"] = picos[x["arquivo"].split("/")[1].rsplit("_", 1)[0]]
    tabela = {}
    for nome, pol in POLITICAS.items():
        linha = {}
        for c, f in CONJUNTOS.items():
            n = sum(1 for x in ev if f(x) and pol(x))
            linha[c] = round(n / HORAS_T3, 2) if c == "T3 FA/h" else n
        tabela[nome] = linha
    cab = list(CONJUNTOS)
    print("| política | " + " | ".join(cab) + " |")
    print("|---" * (len(cab) + 1) + "|")
    for nome, linha in tabela.items():
        print(f"| {nome} | " + " | ".join(str(linha[c]).replace(".", ",") for c in cab) + " |")
    (DADOS / "politicas.json").write_text(json.dumps(tabela, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
