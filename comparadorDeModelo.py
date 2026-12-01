from pathlib import Path
import yaml
from ultralytics import YOLO
from gerar_dataset import CLASSES

CONJUNTO_PERMITIDO = set(CLASSES)


def carregarNomesYaml(caminhoYaml):
    with open(caminhoYaml, "r", encoding="utf-8") as arquivo:
        dados = yaml.safe_load(arquivo)
    nomes = dados.get("names", {})
    if isinstance(nomes, list):
        return {indice: nome for indice, nome in enumerate(nomes)}
    return {int(chave): valor for chave, valor in nomes.items()}


def converterParaCantos(caixa):
    xCentro, yCentro, largura, altura = caixa
    x1 = xCentro - (largura / 2.0)
    y1 = yCentro - (altura / 2.0)
    x2 = xCentro + (largura / 2.0)
    y2 = yCentro + (altura / 2.0)
    return x1, y1, x2, y2


def calcularIoU(caixaA, caixaB):
    ax1, ay1, ax2, ay2 = converterParaCantos(caixaA)
    bx1, by1, bx2, by2 = converterParaCantos(caixaB)

    interX1 = max(ax1, bx1)
    interY1 = max(ay1, by1)
    interX2 = min(ax2, bx2)
    interY2 = min(ay2, by2)

    larguraInter = max(0.0, interX2 - interX1)
    alturaInter = max(0.0, interY2 - interY1)
    areaInter = larguraInter * alturaInter

    areaA = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    areaB = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    areaUniao = areaA + areaB - areaInter

    if areaUniao <= 0.0:
        return 0.0
    return areaInter / areaUniao


def lerGabarito(caminhoTxt, mapaNomesYaml):
    itens = []
    if not caminhoTxt.exists():
        return itens
    with open(caminhoTxt, "r", encoding="utf-8") as arquivo:
        for linha in arquivo:
            partes = linha.strip().split()
            if len(partes) == 5:
                classeId = int(partes[0])
                nomeClasse = mapaNomesYaml.get(classeId, "")
                if nomeClasse not in CONJUNTO_PERMITIDO:
                    continue
                caixa = [float(valor) for valor in partes[1:5]]
                itens.append((nomeClasse, caixa))
    return itens


def avaliarModelo(caminhoPesos, mapaNomesYaml, pastaImagens, pastaLabels):
    modelo = YOLO(caminhoPesos)
    nomesModelo = modelo.names

    totalObjetos = 0
    objetosAchados = 0
    tagsCorretas = 0
    falsosPositivos = 0
    somaIoU = 0.0

    for caminhoImg in sorted(Path(pastaImagens).glob("*.*")):
        if caminhoImg.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue

        caminhoTxt = Path(pastaLabels) / f"{caminhoImg.stem}.txt"
        gabarito = lerGabarito(caminhoTxt, mapaNomesYaml)
        totalObjetos += len(gabarito)

        resultado = modelo.predict(source=str(caminhoImg), conf=0.25, device=0, verbose=False)[0]
        caixasPrev = resultado.boxes.xywhn.cpu().numpy().tolist()
        classesPrev = resultado.boxes.cls.cpu().numpy().astype(int).tolist()

        previsoes = []
        for clsId, box in zip(classesPrev, caixasPrev):
            nomePrev = nomesModelo.get(clsId, "")
            if nomePrev in CONJUNTO_PERMITIDO:
                previsoes.append((nomePrev, box))

        pares = []
        for idxReal, (nomeReal, boxReal) in enumerate(gabarito):
            for idxPrev, (nomePrev, boxPrev) in enumerate(previsoes):
                iou = calcularIoU(boxReal, boxPrev)
                if iou >= 0.5:
                    pares.append((iou, idxReal, idxPrev, nomeReal, nomePrev))

        pares.sort(key=lambda item: item[0], reverse=True)
        reaisUsados = set()
        prevsUsados = set()

        for iou, idxReal, idxPrev, nomeReal, nomePrev in pares:
            if idxReal in reaisUsados or idxPrev in prevsUsados:
                continue
            reaisUsados.add(idxReal)
            prevsUsados.add(idxPrev)
            objetosAchados += 1
            somaIoU += iou
            if nomeReal == nomePrev:
                tagsCorretas += 1

        falsosPositivos += len(previsoes) - len(prevsUsados)

    iouMedio = (somaIoU / max(1, objetosAchados)) * 100.0
    acertoTag = (tagsCorretas / max(1, objetosAchados)) * 100.0
    acertoGeral = (tagsCorretas / max(1, totalObjetos)) * 100.0

    return {
        "iouMedio": iouMedio,
        "acertoTag": acertoTag,
        "acertoGeral": acertoGeral,
        "falsosPositivos": falsosPositivos,
    }


def compararModelos(caminhoModeloA, caminhoModeloB, caminhoYaml, pastaImagensVal, pastaLabelsVal):
    mapaNomesYaml = carregarNomesYaml(caminhoYaml)
    resA = avaliarModelo(caminhoModeloA, mapaNomesYaml, pastaImagensVal, pastaLabelsVal)
    resB = avaliarModelo(caminhoModeloB, mapaNomesYaml, pastaImagensVal, pastaLabelsVal)

    print(f"{'Metrica':<20} | {'Modelo A':<12} | {'Modelo B':<12}")
    print("-" * 50)
    print(f"{'IoU Medio (%)':<20} | {resA['iouMedio']:<12.2f} | {resB['iouMedio']:<12.2f}")
    print(f"{'Acerto Tag (%)':<20} | {resA['acertoTag']:<12.2f} | {resB['acertoTag']:<12.2f}")
    print(f"{'Acerto Geral (%)':<20} | {resA['acertoGeral']:<12.2f} | {resB['acertoGeral']:<12.2f}")
    print(f"{'Falsos Positivos':<20} | {resA['falsosPositivos']:<12} | {resB['falsosPositivos']:<12}")


if __name__ == "__main__":
    compararModelos(
        caminhoModeloA="runs/detect/treino_garrafas-15/weights/best.pt",
        caminhoModeloB="runs/detect/treino_garrafas-22/weights/best.pt",
        caminhoYaml="dataset_yolo/data.yaml",
        pastaImagensVal="dataset_yolo/images/val",
        pastaLabelsVal="dataset_yolo/labels/val",
    )