import faulthandler
import os

faulthandler.enable()
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from ultralytics import YOLO

pastaOrigem = Path(r"C:\Users\vinic\PycharmProjects\ModeloProduto\FotosAprovadas")
pastaDataset = Path(r"C:\Users\vinic\PycharmProjects\ModeloProduto\dataset_yolo")
splitTreino = 0.8

classesProdutos = [
    "AguaAdvGarrafa5L",
    "AguaGasAdvGarrafa500ml",
    "AguaMineiroGarrafa1.5L",
    "AguaMineiroGarrafaBaby",
    "TonicaAdvGarrafa1.5L",
    "TonicaAdvLataPadrao",
    "TonicaMineiroLataPadrao",
    "ColaAdv",
    "ColaAdvGarrafa2L",
    "ColaAdvGarrafa600ml",
    "ColaAdvLataPadrao",
    "FardoAguaAdv",
    "AguaAdvFardoGarrafa1.5L",
    "AguaAdvFardoGarrafa500ml",
    "AguaGasAdvFardoGarrafa1.5L",
    "AguaGasAdvFardoGarrafa500ml",
    "AguaGasMineiroFardoGarrafa1.5L",
    "AguaGasMineiroFardoGarrafa500ml",
    "AguaMineiroFardoGarrafa500ml",
    "AguaMineiroFardoGarrafa1.5L",
    "AguaMineiroFardoGarrafaBaby",
    "TonicaAdvFardoLataPadrao",
    "TonicaMineiroFardoLataPadrao",
    "FardoColaAdv",
    "ColaAdvFardoGarrafa2L",
    "ColaAdvFardoGarrafa600ml",
    "ColaAdvFardoLataPadrao",
    "FardoFruta",
    "FardoFrutaAdv",
    "FrutaAdvFardoGarrafa1L",
    "FrutaAdvFardoGarrafa2L",
    "FrutaAdvFardoLataPadrao",
    "FrutaAdvFardoGarrafaMiniPet",
    "FrutaMineiroFardoGarrafa2L",
    "GuaranaAdvFardoGarrafa1L",
    "GuaranaAdvFardoGarrafa2L",
    "GuaranaAdvFardoGarrafa600ml",
    "GuaranaAdvFardoLataPadrao",
    "GuaranaMineiroFardoGarrafa2L",
    "GuaranaMineiroFardoGarrafa600ml",
    "GuaranaMineiroFardoGarrafaBaby",
    "GuaranaZeroMineiroFardoGarrafaBaby",
    "GuaranaMineiroFardoLataPadrao",
    "GuaranaZeroMineiroFardoGarrafa2L",
    "GuaranaZeroMineiroFardoLataPadrao",
    "FardoMiniPetAdv",
    "ColaAdvFardoGarrafaMiniPet",
    "GuaranaAdvFardoGarrafaMiniPet",
    "FardoZap",
    "ColaZapFardoGarrafa2L",
    "ColaZapFardoLataPadrao",
    "FrutaAdvGarrafa1L",
    "FrutaAdvGarrafa2L",
    "FrutaAdvGarrafa500ml",
    "FrutaAdvLataPadrao",
    "FrutaMineiro",
    "FrutaMineiroGarrafa2L",
    "FrutaMineiroLataPadrao",
    "FrutaAdvGarrafaMiniPet",
    "GuaranaAdvGarrafa1L",
    "GuaranaAdvGarrafa2L",
    "GuaranaAdvGarrafa600ml",
    "GuaranaAdvLataPadrao",
    "GuaranaMineiroGarrafa2L",
    "GuaranaMineiroGarrafa600ml",
    "GuaranaMineiroKS200ml",
    "GuaranaMineiroLataPadrao",
    "GuaranaZeroMineiroGarrafa600ml",
    "GuaranaAdvGarrafaMiniPet",
    "MineiroFruta",
    "GuaranaZeroMineiroGarrafa2L",
    "GuaranaZeroMineiroLataPadrao",
    "ColaZapGarrafa2L",
    "ColaZapLataPadrao",
    "ZeroAdv2L",
    "AguaAdvGarrafa1.5L",
    "AguaAdvGarrafa500ml",
    "AguaGasAdvGarrafa1.5L",
    "AguaGasMineiroGarrafa500ml",
    "GuaranaMineiroGarrafaBaby",
    "GuaranaZeroMineiroGarrafaBaby",
    "ColaAdvGarrafaMiniPet",
    "AguaMineiroGarrafa500ml",
]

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
    "GuaranaMineiroGarrafa600ml": "GuaranaMineiroGarrafa600ml",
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

conversaoTags = {k.lower(): v for k, v in conversaoTagsBruta.items()}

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
    arquivosJson = list(pastaOrigem.rglob("*.json"))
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

    print(f"JSONs atualizados: {alterados}/{len(arquivosJson)}")


def converterBbox(pontos, larguraImg, alturaImg):
    xs = [p[0] for p in pontos]
    ys = [p[1] for p in pontos]
    xMin, xMax = min(xs), max(xs)
    yMin, yMax = min(ys), max(ys)

    xCentro = max(0.0, min(1.0, (xMin + xMax) / 2.0 / larguraImg))
    yCentro = max(0.0, min(1.0, (yMin + yMax) / 2.0 / alturaImg))
    largura = max(0.0, min(1.0, (xMax - xMin) / larguraImg))
    altura = max(0.0, min(1.0, (yMax - yMin) / alturaImg))

    return xCentro, yCentro, largura, altura


def prepararDataset():
    if pastaDataset.exists():
        shutil.rmtree(pastaDataset)

    for split in ["train", "val"]:
        (pastaDataset / "images" / split).mkdir(parents=True, exist_ok=True)
        (pastaDataset / "labels" / split).mkdir(parents=True, exist_ok=True)

    arquivosJson = sorted(pastaOrigem.rglob("*.json"))
    random.seed(42)
    random.shuffle(arquivosJson)

    indiceSplit = int(len(arquivosJson) * splitTreino)
    conjuntos = [
        ("train", arquivosJson[:indiceSplit]),
        ("val", arquivosJson[indiceSplit:]),
    ]

    contagemClasses = Counter()
    ignoradas = set()

    for split, listaJsons in conjuntos:
        for caminhoJson in listaJsons:
            dados = json.loads(caminhoJson.read_text(encoding="utf-8"))
            pastaAtual = caminhoJson.parent
            nomeImagem = dados.get("imagePath", f"{caminhoJson.stem}.jpg")
            caminhoImagem = pastaAtual / Path(nomeImagem).name

            if not caminhoImagem.exists():
                for ext in [".jpg", ".png", ".jpeg", ".JPG", ".PNG"]:
                    candidato = pastaAtual / f"{caminhoJson.stem}{ext}"
                    if candidato.exists():
                        caminhoImagem = candidato
                        break

            if not caminhoImagem.exists():
                continue

            larguraImg = dados["imageWidth"]
            alturaImg = dados["imageHeight"]
            linhas = []

            for shape in dados.get("shapes", []):
                label = shape["label"]
                if label not in classesProdutos:
                    ignoradas.add(label)
                    continue

                xc, yc, w, h = converterBbox(shape["points"], larguraImg, alturaImg)
                if w <= 0.002 or h <= 0.002:
                    continue

                idClasse = classesProdutos.index(label)
                linhas.append(f"{idClasse} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                contagemClasses[label] += 1

            nomeUnico = (
                f"{pastaAtual.name}_{caminhoImagem.name}"
                if pastaAtual != pastaOrigem
                else caminhoImagem.name
            )
            stemUnico = Path(nomeUnico).stem

            shutil.copy2(caminhoImagem, pastaDataset / "images" / split / nomeUnico)
            caminhoTxt = pastaDataset / "labels" / split / f"{stemUnico}.txt"
            caminhoTxt.write_text("".join(linhas), encoding="utf-8")

    totalCaixas = sum(contagemClasses.values())
    print(f"Total de caixas validas: {totalCaixas}")
    if ignoradas:
        print(f"Tags fora de classesProdutos: {ignoradas}")

    conteudoYaml = f"path: {pastaDataset.resolve()}\ntrain: images/train\nval: images/val\n\nnames:\n"
    for idx, nome in enumerate(classesProdutos):
        conteudoYaml += f"  {idx}: {nome}\n"

    caminhoYaml = pastaDataset / "data.yaml"
    caminhoYaml.write_text(conteudoYaml, encoding="utf-8")
    return caminhoYaml


def treinar(caminhoYaml):
    modelo = YOLO("yolo11n.pt")
    modelo.train(
        data=str(caminhoYaml),
        epochs=600,
        patience=60,
        imgsz=640,
        batch=8,
        workers=0,
        cache=False,
        amp=False,
        name="treino_garrafas",
        exist_ok=False,
        device=0,
        val=True,
        plots=False,
        optimizer="AdamW",
        lr0=0.001,
    )


def enviarParaGit():
    comandos = [
        ["git", "init"],
        ["git", "add", "."],
        ["git", "commit", "-m", "envio"],
        ["git", "push"],
    ]
    for comando in comandos:
        subprocess.run(comando, check=False)


def main():
    converterJsons()
    caminhoYaml = prepararDataset()
    treinar(caminhoYaml)
    enviarParaGit()


if __name__ == "__main__":
    main()