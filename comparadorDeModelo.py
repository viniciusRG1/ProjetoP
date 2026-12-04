import json
from collections import Counter
from pathlib import Path

pastaJsons = Path(r"C:\Users\vinic\PycharmProjects\ModeloProduto\FotosAprovadas")

CONVERSAO_INVERTIDA = {
    "AguaAdvFardoGarrafa1.5L": "FardoAguaAdv1,5L",
    "AguaAdvFardoGarrafa500ml": "FardoAguaAdv500ml",
    "AguaAdvGarrafa1.5L": "aguaAdv1,5L",
    "AguaAdvGarrafa500ml": "aguaAdv500ml",
    "AguaAdvGarrafa5L": "AguaAdv5L",
    "AguaGasAdvFardoGarrafa1.5L": "FardoAguaGasAdv1,5L",
    "AguaGasAdvFardoGarrafa500ml": "FardoAguaGasAdv500ml",
    "AguaGasAdvGarrafa1.5L": "aguaGasAdv1,5L",
    "AguaGasAdvGarrafa500ml": "AguaGasAdv500ml",
    "AguaGasMineiroFardoGarrafa1.5L": "FardoAguaGasMineiro1,5L",
    "AguaGasMineiroFardoGarrafa500ml": "FardoAguaGasMineiro500ml",
    "AguaGasMineiroGarrafa500ml": "aguaGasMineiro500ml",
    "AguaMineiroFardoGarrafa1.5L": "FardoAguaMineiro1,5L",
    "AguaMineiroFardoGarrafa500ml": "FardoAguaMineiro",
    "AguaMineiroFardoGarrafaBaby": "FardoAguaMineiroBaby",
    "AguaMineiroGarrafa1.5L": "AguaMineiro1,5L",
    "AguaMineiroGarrafa500ml": "águamineiro",
    "AguaMineiroGarrafaBaby": "AguaMineiroBaby",
    "ColaAdvFardoGarrafa2L": "FardoColaAdv2L",
    "ColaAdvFardoGarrafa600ml": "FardoColaAdv600ml",
    "ColaAdvFardoGarrafaMiniPet": "FardoMiniPetColaAdv",
    "ColaAdvFardoLataPadrao": "FardoColaAdvLata",
    "ColaAdvGarrafa2L": "ColaAdv2L",
    "ColaAdvGarrafa600ml": "ColaAdv600ml",
    "ColaAdvGarrafaMiniPet": "miniPetColaAdv",
    "ColaAdvLataPadrao": "ColaAdvLata",
    "ColaZapFardoGarrafa2L": "FardoZap2L",
    "ColaZapFardoLataPadrao": "FardoZapLata",
    "ColaZapGarrafa2L": "Zap2L",
    "ColaZapLataPadrao": "ZapLata",
    "FrutaAdvFardoGarrafa1L": "FardoFrutaAdv1L",
    "FrutaAdvFardoGarrafa2L": "FardoFrutaAdv2L",
    "FrutaAdvFardoGarrafaMiniPet": "FardoFrutaAdvMiniPet",
    "FrutaAdvFardoLataPadrao": "FardoFrutaAdvLata",
    "FrutaAdvGarrafa1L": "FrutaAdv1L",
    "FrutaAdvGarrafa2L": "FrutaAdv2L",
    "FrutaAdvGarrafa500ml": "FrutaAdv500ml",
    "FrutaAdvGarrafaMiniPet": "FrutaMiniPetAdv",
    "FrutaAdvLataPadrao": "FrutaAdvLata",
    "FrutaMineiroFardoGarrafa2L": "FardoFrutaMineiro2L",
    "FrutaMineiroGarrafa2L": "FrutaMineiro2L",
    "FrutaMineiroLataPadrao": "FrutaMineiroLata",
    "GuaranaAdvFardoGarrafa1L": "FardoGuaranaAdv1L",
    "GuaranaAdvFardoGarrafa2L": "FardoGuaranaAdv2L",
    "GuaranaAdvFardoGarrafa600ml": "FardoGuaranaAdv600ml",
    "GuaranaAdvFardoGarrafaMiniPet": "FardoMiniPetGuaranaAdv",
    "GuaranaAdvFardoLataPadrao": "FardoGuaranaAdvLata",
    "GuaranaAdvGarrafa1L": "GuaranaAdv1L",
    "GuaranaAdvGarrafa2L": "GuaranaAdv2L",
    "GuaranaAdvGarrafa600ml": "GuaranaAdv600ml",
    "GuaranaAdvGarrafaMiniPet": "GuaranaMiniPetAdv",
    "GuaranaAdvLataPadrao": "GuaranaLataAdv",
    "GuaranaMineiroFardoGarrafa2L": "FardoGuaranaMineiro2L",
    "GuaranaMineiroFardoGarrafa600ml": "FardoGuaranaMineiro600ml",
    "GuaranaMineiroFardoGarrafaBaby": "FardoGuaranaMineiroBaby",
    "GuaranaMineiroFardoLataPadrao": "FardoGuaranaMineiroLata",
    "GuaranaMineiroGarrafa2L": "GuaranaMineiro2L",
    "GuaranaMineiroGarrafa600ml": "GuaranaMineiro600ml",
    "GuaranaMineiroGarrafaBaby": "mineirobaby",
    "GuaranaMineiroKS200ml": "GuaranaMineiroGarrafa200ml",
    "GuaranaMineiroLataPadrao": "GuaranaMineiroLata",
    "GuaranaZeroMineiroFardoGarrafa2L": "FardoGuaranaMineiroZero2L",
    "GuaranaZeroMineiroFardoGarrafaBaby": "FardoGuaranaMineiroBabyZero",
    "GuaranaZeroMineiroFardoLataPadrao": "FardoGuaranaMineiroZeroLata",
    "GuaranaZeroMineiroGarrafa2L": "MineiroZero2L",
    "GuaranaZeroMineiroGarrafa600ml": "GuaranaMineiroZero600ml",
    "GuaranaZeroMineiroGarrafaBaby": "mineiroBabyZero",
    "GuaranaZeroMineiroLataPadrao": "MineiroZeroLata",
    "TonicaAdvFardoLataPadrao": "FardoAguaTonicaAdvLata",
    "TonicaAdvGarrafa1.5L": "AguaTonicaAdv1,5L",
    "TonicaAdvLataPadrao": "AguaTonicaAdvLata",
    "TonicaMineiroFardoLataPadrao": "FardoAguaTonicaMineiroLata",
    "TonicaMineiroLataPadrao": "AguaTonicaMineiroLata",
}

arquivosJson = list(pastaJsons.rglob("*.json"))
conversoesFeitas = Counter()
alterados = 0

for caminho in arquivosJson:
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    modificou = False

    for shape in dados.get("shapes", []):
        labelAtual = shape["label"]
        novaTag = CONVERSAO_INVERTIDA.get(labelAtual)
        if novaTag is not None and novaTag != labelAtual:
            shape["label"] = novaTag
            conversoesFeitas[(labelAtual, novaTag)] += 1
            modificou = True

    if modificou:
        caminho.write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")
        alterados += 1

for (antiga, nova), qtd in sorted(conversoesFeitas.items()):
    print(f"{antiga} -> {nova} ({qtd})")

print(f"\nArquivos atualizados: {alterados}")