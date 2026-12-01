import json
import random
import shutil
from pathlib import Path

CLASSES = [
    "AguaAdv5L",
    "AguaGasAdv500ml",
    "AguaMineiro1,5L",
    "AguaMineiroBaby",
    "AguaTonicaAdv1,5L",
    "AguaTonicaAdvLata",
    "AguaTonicaMineiroLata",
    "AguaTonicaZeroAdvLata",
    "ColaAdv",
    "ColaAdv2L",
    "ColaAdv600mL",
    "ColaAdv600ml",
    "ColaAdvLata",
    "FardoAguaAdv",
    "FardoAguaAdv1,5L",
    "FardoAguaAdv500ml",
    "FardoAguaGasAdv1,5L",
    "FardoAguaGasAdv500ml",
    "FardoAguaGasMineiro1,5L",
    "FardoAguaGasMineiro500ml",
    "FardoAguaMineiro",
    "FardoAguaMineiro1,5L",
    "FardoAguaMineiroBaby",
    "FardoAguaTonicaAdv",
    "FardoAguaTonicaAdvLata",
    "FardoAguaTonicaMineiroLata",
    "FardoAguaTonicaZeroAdv",
    "FardoColaAdv",
    "FardoColaAdv600ml",
    "FardoColaAdvLata",
    "FardoFrutaAdv1L",
    "FardoFrutaAdv2L",
    "FardoFrutaAdvLata",
    "FardoFrutaMineiro2L",
    "FardoGuaranaAdv1",
    "FardoGuaranaAdv2L",
    "FardoGuaranaAdv600ml",
    "FardoGuaranaAdvLata",
    "FardoGuaranaMineiro2L",
    "FardoGuaranaMineiro600ml",
    "FardoGuaranaMineiroBaby",
    "FardoGuaranaMineiroBabyZero",
    "FardoGuaranaMineiroLata",
    "FardoGuaranaMineiroZero2L",
    "FardoGuaranaMineiroZeroLata",
    "FardoGuaranaZeroAdv2L",
    "FardoGuaranaZeroMineiroLata",
    "FardoMineiroBaby",
    "FardoMineiroZero2L",
    "FardoMineiroZeroBaby",
    "FardoMiniPetAdv",
    "FardoMiniPetColaAdv",
    "FardoMiniPetFrutaAdv",
    "FardoMiniPetGuaranaAdv",
    "FardoMiniPetMineiro",
    "FardoZap2L",
    "FardoZapLata",
    "FrutaAdv1L",
    "FrutaAdv2L",
    "FrutaAdv500mL",
    "FrutaAdvLata",
    "FrutaMineiro2L",
    "FrutaMineiroLata",
    "FrutaMiniPetAdv",
    "GuaranaAdv2L",
    "GuaranaAdv600ml",
    "GuaranaLataAdv",
    "GuaranaMineiro2L",
    "GuaranaMineiro600ml",
    "GuaranaMineiroGarrafa200ml",
    "GuaranaMineiroGarrafa600ml",
    "GuaranaMineiroLata",
    "GuaranaMineiroZero600ml",
    "GuaranaMiniPetAdv",
    "GuaranaZeroAdv2L",
    "GuaranaZeroAdvLata",
    "MineiroFruta",
    "MineiroZero2L",
    "MineiroZero600mL",
    "MineiroZeroLata",
    "Zap2L",
    "ZapLata",
    "ZeroAdv2L",
    "aguaAdv1,5L",
    "aguaAdv500ml",
    "aguaGasAdv1,5L",
    "aguaGasAdv500ml",
    "aguaGasMineiro500ml",
    "aguaMineiro1,5L",
    "aguaMineiroBaby",
    "mineiroBaby",
    "mineiroBabyZero",
    "mineiroFardobaby",
    "mineirobaby",
    "miniPetColaAdv",
    "miniPetGuaranaAdv",
    "águamineiro",
]


def converterCaixaYolo(pontos, larguraImagem, alturaImagem):
    xs = [ponto[0] for ponto in pontos]
    ys = [ponto[1] for ponto in pontos]
    xMinimo = max(0.0, min(xs))
    xMaximo = min(float(larguraImagem), max(xs))
    yMinimo = max(0.0, min(ys))
    yMaximo = min(float(alturaImagem), max(ys))
    xCentro = ((xMinimo + xMaximo) / 2.0) / larguraImagem
    yCentro = ((yMinimo + yMaximo) / 2.0) / alturaImagem
    largura = (xMaximo - xMinimo) / larguraImagem
    altura = (yMaximo - yMinimo) / alturaImagem
    return xCentro, yCentro, largura, altura


def localizarImagem(caminhoJson, dadosJson):
    nomeImagem = dadosJson.get("imagePath")
    if nomeImagem:
        caminhoDireto = caminhoJson.parent / Path(nomeImagem).name
        if caminhoDireto.exists():
            return caminhoDireto
    for extensao in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        candidato = caminhoJson.with_suffix(extensao)
        if candidato.exists():
            return candidato
    return None


def gerarDatasetYolo(pastaOrigem, pastaDestino, proporcaoTreino=0.8):
    origem = Path(pastaOrigem)
    destino = Path(pastaDestino)

    if destino.exists():
        shutil.rmtree(destino)

    for subpasta in ("images/train", "images/val", "labels/train", "labels/val"):
        (destino / subpasta).mkdir(parents=True, exist_ok=True)

    mapaIndices = {nome: indice for indice, nome in enumerate(CLASSES)}
    paresValidos = []
    tagsIgnoradas = set()

    for caminhoJson in sorted(origem.glob("*.json")):
        with open(caminhoJson, "r", encoding="utf-8") as arquivo:
            dadosJson = json.load(arquivo)

        caminhoImagem = localizarImagem(caminhoJson, dadosJson)
        if caminhoImagem is None:
            continue

        larguraImagem = dadosJson["imageWidth"]
        alturaImagem = dadosJson["imageHeight"]
        linhasYolo = []

        for forma in dadosJson.get("shapes", []):
            rotulo = forma.get("label", "").strip()
            pontos = forma.get("points", [])
            if rotulo not in mapaIndices:
                if rotulo:
                    tagsIgnoradas.add(rotulo)
                continue
            if len(pontos) < 2:
                continue
            indiceClasse = mapaIndices[rotulo]
            xCentro, yCentro, largura, altura = converterCaixaYolo(
                pontos, larguraImagem, alturaImagem
            )
            if largura > 0 and altura > 0:
                linhasYolo.append(
                    f"{indiceClasse} {xCentro:.6f} {yCentro:.6f} {largura:.6f} {altura:.6f}"
                )

        if linhasYolo:
            paresValidos.append((caminhoImagem, linhasYolo))

    random.seed(42)
    random.shuffle(paresValidos)

    indiceCorte = int(len(paresValidos) * proporcaoTreino)
    divisoes = {
        "train": paresValidos[:indiceCorte],
        "val": paresValidos[indiceCorte:],
    }

    for nomeDivisao, listaPares in divisoes.items():
        for caminhoImagem, linhasYolo in listaPares:
            shutil.copy2(caminhoImagem, destino / "images" / nomeDivisao / caminhoImagem.name)
            caminhoTxt = destino / "labels" / nomeDivisao / f"{caminhoImagem.stem}.txt"
            with open(caminhoTxt, "w", encoding="utf-8") as arquivo:
                arquivo.write("\n".join(linhasYolo))

    caminhoYaml = destino / "data.yaml"
    with open(caminhoYaml, "w", encoding="utf-8") as arquivo:
        arquivo.write(f"path: {destino.resolve().as_posix()}\n")
        arquivo.write("train: images/train\n")
        arquivo.write("val: images/val\n")
        arquivo.write(f"nc: {len(CLASSES)}\n")
        arquivo.write("names:\n")
        for indice, nomeClasse in enumerate(CLASSES):
            arquivo.write(f"  {indice}: {nomeClasse}\n")

    caminhoClassesTxt = destino / "classes.txt"
    with open(caminhoClassesTxt, "w", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(CLASSES))

    print(f"Train: {len(divisoes['train'])} | Val: {len(divisoes['val'])} | Classes: {len(CLASSES)}")
    if tagsIgnoradas:
        print(f"Tags ignoradas: {sorted(tagsIgnoradas)}")


if __name__ == "__main__":
    gerarDatasetYolo("FotosAprovadas", "dataset_yolo", proporcaoTreino=0.8)