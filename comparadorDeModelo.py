import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

pastaJsons = Path(r"C:\Users\vinic\PycharmProjects\ModeloProduto\FotosAprovadas")

correcoesDiretas = {
    "ColaAdv6]": "ColaAdv600ml",
    "FardoAguaTonicaMineiroLata": "FardoAguaTonicaMineiraLata",
    "FardoGuaranaAdv1": "FardoGuaranaAdv1L",
    "FrutaAdv500mL": "FrutaAdv500ml",
    "MineiroZero600mL": "MineiroZero600ml",
}

vocabularioTokens = (
    r"\d+(?:,\d+)?(?:ml|l)|"
    r"fardo|agua|gas|tonica|mineiro|mineira|cola|guarana|fruta|zap|"
    r"zero|mini|pet|baby|garrafa|lata|adv"
)

def gerarChaveCanonica(tag: str) -> tuple:
    tagBase = correcoesDiretas.get(tag, tag).replace("]", "")
    semAcento = "".join(
        c for c in unicodedata.normalize("NFD", tagBase)
        if unicodedata.category(c) != "Mn"
    ).lower()
    tokens = [
        "mineiro" if t == "mineira" else t
        for t in re.findall(vocabularioTokens, semAcento)
    ]
    if "".join(tokens) == semAcento:
        return tuple(sorted(tokens))
    return (semAcento,)

arquivosJson = list(pastaJsons.rglob("*.json"))
contagemTags = Counter()

for caminho in arquivosJson:
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    for shape in dados.get("shapes", []):
        contagemTags[shape["label"]] += 1

grupos = defaultdict(Counter)
for tag, qtd in contagemTags.items():
    tagResolvida = correcoesDiretas.get(tag, tag)
    grupos[gerarChaveCanonica(tagResolvida)][tagResolvida] += qtd

vencedorPorChave = {
    chave: contagem.most_common(1)[0][0]
    for chave, contagem in grupos.items()
}

mapaSubstituicao = {}
for tag in contagemTags:
    tagResolvida = correcoesDiretas.get(tag, tag)
    tagVencedora = vencedorPorChave[gerarChaveCanonica(tagResolvida)]
    if tag != tagVencedora:
        mapaSubstituicao[tag] = tagVencedora

for tagAntiga, tagNova in sorted(mapaSubstituicao.items()):
    print(f"{tagAntiga} -> {tagNova}")

alterados = 0
for caminho in arquivosJson:
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    modificou = False
    for shape in dados.get("shapes", []):
        labelAtual = shape["label"]
        if labelAtual in mapaSubstituicao:
            shape["label"] = mapaSubstituicao[labelAtual]
            modificou = True
    if modificou:
        caminho.write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")
        alterados += 1

print(f"Arquivos atualizados: {alterados}")