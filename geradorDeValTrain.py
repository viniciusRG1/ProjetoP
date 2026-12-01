import json
import random
import shutil
from pathlib import Path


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

    paresValidos = []
    conjuntoClasses = set()

    for caminhoJson in sorted(origem.glob("*.json")):
        with open(caminhoJson, "r", encoding="utf-8") as arquivo:
            dadosJson = json.load(arquivo)

        caminhoImagem = localizarImagem(caminhoJson, dadosJson)
        if caminhoImagem is None:
            continue

        formas = dadosJson.get("shapes", [])
        if not formas:
            continue

        for forma in formas:
            rotulo = forma.get("label", "").strip()
            if rotulo:
                conjuntoClasses.add(rotulo)

        paresValidos.append((caminhoImagem, dadosJson))

    listaClasses = sorted(conjuntoClasses)
    mapaIndices = {nome: indice for indice, nome in enumerate(listaClasses)}

    random.seed(42)
    random.shuffle(paresValidos)

    indiceCorte = int(len(paresValidos) * proporcaoTreino)
    divisoes = {
        "train": paresValidos[:indiceCorte],
        "val": paresValidos[indiceCorte:],
    }

    for nomeDivisao, listaPares in divisoes.items():
        for caminhoImagem, dadosJson in listaPares:
            larguraImagem = dadosJson["imageWidth"]
            alturaImagem = dadosJson["imageHeight"]
            linhasYolo = []

            for forma in dadosJson.get("shapes", []):
                rotulo = forma.get("label", "").strip()
                pontos = forma.get("points", [])
                if rotulo not in mapaIndices or len(pontos) < 2:
                    continue
                indiceClasse = mapaIndices[rotulo]
                xCentro, yCentro, largura, altura = converterCaixaYolo(
                    pontos, larguraImagem, alturaImagem
                )
                if largura > 0 and altura > 0:
                    linhasYolo.append(
                        f"{indiceClasse} {xCentro:.6f} {yCentro:.6f} {largura:.6f} {altura:.6f}"
                    )

            if not linhasYolo:
                continue

            shutil.copy2(caminhoImagem, destino / "images" / nomeDivisao / caminhoImagem.name)
            caminhoTxt = destino / "labels" / nomeDivisao / f"{caminhoImagem.stem}.txt"
            with open(caminhoTxt, "w", encoding="utf-8") as arquivo:
                arquivo.write("\n".join(linhasYolo))

    caminhoYaml = destino / "data.yaml"
    with open(caminhoYaml, "w", encoding="utf-8") as arquivo:
        arquivo.write(f"path: {destino.resolve().as_posix()}\n")
        arquivo.write("train: images/train\n")
        arquivo.write("val: images/val\n")
        arquivo.write(f"nc: {len(listaClasses)}\n")
        arquivo.write("names:\n")
        for indice, nomeClasse in enumerate(listaClasses):
            arquivo.write(f"  {indice}: {nomeClasse}\n")

    caminhoClassesTxt = destino / "classes.txt"
    with open(caminhoClassesTxt, "w", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(listaClasses))

    print(f"Train: {len(divisoes['train'])} | Val: {len(divisoes['val'])} | Classes: {len(listaClasses)}")


if __name__ == "__main__":
    gerarDatasetYolo("FotosAprovadas", "dataset_yolo", proporcaoTreino=0.8)