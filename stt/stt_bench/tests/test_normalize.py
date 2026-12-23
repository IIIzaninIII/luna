import pytest

from normalize import mark, normalize, references, strip_accents


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("Coloca um alarme para às 7h.", "coloca um alarme para às sete horas"),
        ("Me lembra amanhã às 9:00 da manhã", "me lembra amanhã às nove da manhã"),
        ("alarme às 7:30", "alarme às sete e trinta"),
        ("Quanto é 12 x 8?", "quanto é doze vezes oito"),
        ("Aumenta o volume para 50%.", "aumenta o volume para cinquenta por cento"),
        ("liga o ar-condicionado em 23°C", "liga o ar condicionado em vinte e três graus"),
        ("em 23 graus", "em vinte e três graus"),
        ("Liga a TV da sala", "liga a tevê da sala"),
        ("Abre no You Tube", "abre no youtube"),
        ("custa 1.500 reais", "custa mil e quinhentos reais"),
        ("Hã, procura uma receita", "procura uma receita"),
        ("pra sala", "para sala"),
        ("alarme às 12:30h", "alarme às doze e trinta"),
        ("toca a 3ª música", "toca a terceira música"),
        ("a 21ª faixa", "a vigésima primeira faixa"),
        ("no dia 1º", "no dia primeiro"),
        ("ar em 23º na sala", "ar em vinte e três graus na sala"),
        ("ar em 23 ºC", "ar em vinte e três graus"),
        ("cerveja a 5ºC", "cerveja a cinco graus"),
        ("quanto é 10.5 mais 1", "quanto é 10,5 mais um"),
        ("Um-hum, liga a luz", "liga a luz"),
    ],
)
def test_same_command(written, spoken):
    assert normalize(written) == normalize(spoken)


def test_keeps_what_differs():
    assert normalize("está") != normalize("esta")
    assert strip_accents(normalize("está")) == "esta"
    assert normalize("quanto é") == "quanto é"  # the verb is not a hesitation
    assert normalize("a luz da sala") != normalize("a luz na sala")


def test_mark():
    assert mark("desliga a luz do … é… do quarto") == "desliga a luz do {é} do quarto"
    assert mark("liga a tevêêê… da sala") == "liga a tevê da sala"
    assert mark("coloca para tocar o próóóximo… episódio") == "coloca para tocar o próximo episódio"
    assert mark("abre o navegadooor… no youtube") == "abre o navegador no youtube"
    assert mark("coloca um alarme para … as sete horas") == "coloca um alarme para às sete horas"


def test_references():
    assert references("desliga a luz do {é} do quarto") == [
        "desliga a luz do é do quarto",
        "desliga a luz do do quarto",
        "desliga a luz do quarto",
    ]
    assert references("agenda uma reunião com o {hã} com o gerente")[-1] == "agenda uma reunião com o gerente"
    assert references("liga a luz da sala") == ["liga a luz da sala"]
    assert references("em 5 minutos|em uns 5 minutos") == ["em cinco minutos", "em uns cinco minutos"]
