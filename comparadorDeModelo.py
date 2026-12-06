import json
from collections import Counter
from pathlib import Path

pastaJsons = Path(r"C:\Users\vinic\PycharmProjects\ModeloProduto\FotosAprovadas")

conversaoTagsBruta = {
    "AguaAdv5L": "AguaAdvGarrafa5L",
    "AguaGasAdv500ml": "AguaGasAdvGarrafa500ml",
    "AguaMineiro1,5L": "AguaMineiroGarrafa1.5L",
    "AguaMineiroBaby": "AguaMineiroGarrafaBaby",
    "AguaTonicaAdv1,5L": "TonicaAdvGarrafa1.5L",
    "AguaTonicaAdvLata": "TonicaAdvLataPadrao",
    "AguaTonicaMineiroLata": "TonicaMineiroLataPadrao",
    "AguaTonicaZeroAdvLata": "TonicaAdvLataPadrao",
    "ColaAdv2L": "ColaAdvGarrafa2L",
    "ColaAdv600ml": "ColaAdvGarrafa600ml",
    "ColaAdv6]": "ColaAdvGarrafa600ml",
    "ColaAdvLata": "ColaAdvLataPadrao",
    "FardoAguaAdv1,5L": "AguaAdvFardoGarrafa1.5L",
    "FardoAguaAdv500ml": "AguaAdvFardoGarrafa500ml",
    "FardoAguaGasAdv1,5L": "AguaGasAdvFardoGarrafa1.5L",
    "FardoAguaGasAdv500ml": "AguaGasAdvFardoGarrafa500ml",
    "FardoAguaGasMineiro1,5L": "AguaGasMineiroFardoGarrafa1.5L",
    "FardoAguaGasMineiro500ml": "AguaGasMineiroFardoGarrafa500ml",
    "FardoAguaMineiro": "AguaMineiroFardoGarrafa500ml",
    "FardoAguaMineiro1,5L": "AguaMineiroFardoGarrafa1.5L",
    "FardoAguaMineiroBaby": "AguaMineiroFardoGarrafaBaby",
    "FardoAguaTonicaAdv": "TonicaAdvFardoLataPadrao",
    "FardoAguaTonicaAdvLata": "TonicaAdvFardoLataPadrao",
    "FardoAguaTonicaMineiraLata": "TonicaMineiroFardoLataPadrao",
    "FardoAguaTonicaMineiroLata": "TonicaMineiroFardoLataPadrao",
    "FardoAguaTonicaZeroAdv": "TonicaAdvFardoLataPadrao",
    "FardoColaAdv2L": "ColaAdvFardoGarrafa2L",
    "FardoColaAdv600ml": "ColaAdvFardoGarrafa600ml",
    "FardoColaAdvLata": "ColaAdvFardoLataPadrao",
    "FardoFrutaAdv1L": "FrutaAdvFardoGarrafa1L",
    "FardoFrutaAdv2L": "FrutaAdvFardoGarrafa2L",
    "FardoFrutaAdvLata": "FrutaAdvFardoLataPadrao",
    "FardoFrutaAdvMiniPet": "FrutaAdvFardoGarrafaMiniPet",
    "FardoFrutaMineiro": "FrutaMineiroFardoGarrafa2L",
    "FardoFrutaMineiro2L": "FrutaMineiroFardoGarrafa2L",
    "FardoGuaranaAdv1": "GuaranaAdvFardoGarrafa1L",
    "FardoGuaranaAdv1L": "GuaranaAdvFardoGarrafa1L",
    "FardoGuaranaAdv2L": "GuaranaAdvFardoGarrafa2L",
    "FardoGuaranaAdv600ml": "GuaranaAdvFardoGarrafa600ml",
    "FardoGuaranaAdvLata": "GuaranaAdvFardoLataPadrao",
    "FardoGuaranaMineiro2L": "GuaranaMineiroFardoGarrafa2L",
    "FardoGuaranaMineiro600ml": "GuaranaMineiroFardoGarrafa600ml",
    "FardoGuaranaMineiroBaby": "GuaranaMineiroFardoGarrafaBaby",
    "FardoGuaranaMineiroBabyZero": "GuaranaZeroMineiroFardoGarrafaBaby",
    "FardoGuaranaMineiroLata": "GuaranaMineiroFardoLataPadrao",
    "FardoGuaranaMineiroZero2L": "GuaranaZeroMineiroFardoGarrafa2L",
    "FardoGuaranaMineiroZeroLata": "GuaranaZeroMineiroFardoLataPadrao",
    "FardoGuaranaZeroAdv2L": "GuaranaAdvFardoGarrafa2L",
    "FardoGuaranaZeroAdvLata": "GuaranaAdvFardoLataPadrao",
    "FardoGuaranaZeroMineiroLata": "GuaranaZeroMineiroFardoLataPadrao",
    "FardoMineiroBaby": "GuaranaMineiroFardoGarrafaBaby",
    "FardoMineiroZero2L": "GuaranaZeroMineiroFardoGarrafa2L",
    "FardoMineiroZeroBaby": "GuaranaZeroMineiroFardoGarrafaBaby",
    "FardoMiniPetColaAdv": "ColaAdvFardoGarrafaMiniPet",
    "FardoMiniPetFrutaAdv": "FrutaAdvFardoGarrafaMiniPet",
    "FardoMiniPetGuaranaAdv": "GuaranaAdvFardoGarrafaMiniPet",
    "FardoMiniPetMineiro": "GuaranaMineiroFardoGarrafaBaby",
    "FardoZap2L": "ColaZapFardoGarrafa2L",
    "FardoZapLata": "ColaZapFardoLataPadrao",
    "FrutaAdv1L": "FrutaAdvGarrafa1L",
    "FrutaAdv2L": "FrutaAdvGarrafa2L",
    "FrutaAdv500ml": "FrutaAdvGarrafa500ml",
    "FrutaAdvLata": "FrutaAdvLataPadrao",
    "FrutaMineiro2L": "FrutaMineiroGarrafa2L",
    "FrutaMineiroLata": "FrutaMineiroLataPadrao",
    "FrutaMiniPetAdv": "FrutaAdvGarrafaMiniPet",
    "GuaranaAdv1L": "GuaranaAdvGarrafa1L",
    "GuaranaAdv2L": "GuaranaAdvGarrafa2L",
    "GuaranaAdv600ml": "GuaranaAdvGarrafa600ml",
    "GuaranaLataAdv": "GuaranaAdvLataPadrao",
    "GuaranaMineiro2L": "GuaranaMineiroGarrafa2L",
    "GuaranaMineiro600ml": "GuaranaMineiroGarrafa600ml",
    "GuaranaMineiroGarrafa200ml": "GuaranaMineiroKS200ml",
    "GuaranaMineiroLata": "GuaranaMineiroLataPadrao",
    "GuaranaMineiroZero600ml": "GuaranaZeroMineiroGarrafa600ml",
    "GuaranaMiniPetAdv": "GuaranaAdvGarrafaMiniPet",
    "GuaranaZeroAdv2L": "GuaranaAdvGarrafa2L",
    "GuaranaZeroAdvLata": "GuaranaAdvLataPadrao",
    "GuaranaZeroMiniPetAdv": "GuaranaAdvGarrafaMiniPet",
    "MineiroZero2L": "GuaranaZeroMineiroGarrafa2L",
    "MineiroZero600ml": "GuaranaZeroMineiroGarrafa600ml",
    "MineiroZeroLata": "GuaranaZeroMineiroLataPadrao",
    "Zap2L": "ColaZapGarrafa2L",
    "ZapLata": "ColaZapLataPadrao",
    "aguaAdv1,5L": "AguaAdvGarrafa1.5L",
    "aguaAdv500ml": "AguaAdvGarrafa500ml",
    "aguaGasAdv1,5L": "AguaGasAdvGarrafa1.5L",
    "aguaGasAdv500ml": "AguaGasAdvGarrafa500ml",
    "aguaGasMineiro500ml": "AguaGasMineiroGarrafa500ml",
    "aguaMineiro1,5L": "AguaMineiroGarrafa1.5L",
    "aguaMineiroBaby": "AguaMineiroGarrafaBaby",
    "mineiroBaby": "GuaranaMineiroGarrafaBaby",
    "mineiroBabyZero": "GuaranaZeroMineiroGarrafaBaby",
    "mineiroFardobaby": "GuaranaMineiroFardoGarrafaBaby",
    "miniPetColaAdv": "ColaAdvGarrafaMiniPet",
    "miniPetGuaranaAdv": "GuaranaAdvGarrafaMiniPet",
    "águamineiro": "AguaMineiroGarrafa500ml",
}

conversaoTags = {chave.lower(): valor for chave, valor in conversaoTagsBruta.items()}

mapaTamanhos = [
    ("1.5l", "1.5L"),
    ("1,5l", "1.5L"),
    ("5l", "5L"),
    ("2l", "2L"),
    ("1l", "1L"),
    ("600ml", "600ml"),
    ("500ml", "500ml"),
    ("200ml", "200ml"),
    ("minipet", "MiniPet"),
    ("baby", "Baby"),
    ("lata", "Lata"),
]


def extrairFlags(tag):
    flags = {}
    tagLower = tag.lower()

    if "cola" in tagLower or "zap" in tagLower:
        flags["cola"] = True
    elif "fruta" in tagLower:
        flags["fruta"] = True
    elif "guarana" in tagLower or (
        "mineiro" in tagLower
        and "agua" not in tagLower
        and "tonica" not in tagLower
        and "fruta" not in tagLower
    ):
        flags["guarana"] = True
    elif "tonica" in tagLower:
        flags["tonica"] = True
    elif "agua" in tagLower or "água" in tagLower:
        flags["agua"] = True

    if "fardo" in tagLower:
        flags["fardo"] = True

    for chave, valorFlag in mapaTamanhos:
        if chave in tagLower:
            flags[valorFlag] = True
            break

    return flags


def converterJsons():
    arquivosJson = list(pastaJsons.rglob("*.json"))
    conversoesFeitas = Counter()
    alterados = 0

    for caminho in arquivosJson:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        modificou = False

        for shape in dados.get("shapes", []):
            labelOriginal = shape.get("label", "").strip()
            chaveBusca = labelOriginal.lower()
            tagFinal = conversaoTags.get(chaveBusca, labelOriginal)
            novasFlags = extrairFlags(tagFinal)

            if (
                shape.get("label") != tagFinal
                or shape.get("group_id") is not None
                or shape.get("flags") != novasFlags
            ):
                if tagFinal != labelOriginal:
                    conversoesFeitas[(labelOriginal, tagFinal)] += 1
                shape["label"] = tagFinal
                shape["group_id"] = None
                shape["flags"] = novasFlags
                modificou = True

        if modificou:
            caminho.write_text(
                json.dumps(dados, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            alterados += 1

    for (antiga, nova), qtd in sorted(conversoesFeitas.items()):
        print(f"{antiga} -> {nova} ({qtd})")

    print(f"Arquivos atualizados: {alterados}/{len(arquivosJson)}")


if __name__ == "__main__":
    converterJsons()