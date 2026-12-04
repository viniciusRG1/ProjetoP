import json
import random
import shutil
import subprocess
from pathlib import Path

from ultralytics import YOLO

ORIGEM_DIR = Path("FotosAprovadas")
DATASET_DIR = Path("dataset_yolo")
CLASSES = [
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
SPLIT_TREINO = 0.8


def converter_bbox(points, img_w, img_h):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    x_center = (x_min + x_max) / 2.0 / img_w
    y_center = (y_min + y_max) / 2.0 / img_h
    w = (x_max - x_min) / img_w
    h = (y_max - y_min) / img_h

    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    w = max(0.0, min(1.0, w))
    h = max(0.0, min(1.0, h))

    return x_center, y_center, w, h


def preparar_dataset():
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    for split in ["train", "val"]:
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    json_files = list(ORIGEM_DIR.rglob("*.json"))
    random.seed(42)
    random.shuffle(json_files)

    split_idx = int(len(json_files) * SPLIT_TREINO)
    treino_jsons = json_files[:split_idx]
    val_jsons = json_files[split_idx:]

    total_caixas = 0
    ignoradas = set()

    for split, arquivos in [("train", treino_jsons), ("val", val_jsons)]:
        for jf in arquivos:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)

            pasta_atual = jf.parent
            img_nome = data.get("imagePath", jf.stem + ".jpg")
            img_path = pasta_atual / Path(img_nome).name
            if not img_path.exists():
                for ext in [".jpg", ".png", ".jpeg", ".JPG", ".PNG"]:
                    temp_p = pasta_atual / (jf.stem + ext)
                    if temp_p.exists():
                        img_path = temp_p
                        break

            if not img_path.exists():
                continue

            img_w = data["imageWidth"]
            img_h = data["imageHeight"]

            linhas = []
            for shape in data["shapes"]:
                label = shape["label"]
                if label not in CLASSES:
                    ignoradas.add(label)
                    continue
                cls_id = CLASSES.index(label)
                xc, yc, w, h = converter_bbox(shape["points"], img_w, img_h)
                linhas.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

            total_caixas += len(linhas)
            nome_unico = f"{jf.parent.name}_{img_path.name}" if pasta_atual != ORIGEM_DIR else img_path.name
            stem_unico = Path(nome_unico).stem

            shutil.copy2(img_path, DATASET_DIR / "images" / split / nome_unico)
            txt_path = DATASET_DIR / "labels" / split / f"{stem_unico}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.writelines(linhas)

    print(f"Total de caixas válidas geradas: {total_caixas}")
    if ignoradas:
        print(f"Tags ignoradas (fora de CLASSES): {ignoradas}")

    yaml_conteudo = f"""path: {DATASET_DIR.resolve()}
train: images/train
val: images/val

names:
"""
    for idx, nome in enumerate(CLASSES):
        yaml_conteudo += f"  {idx}: {nome}\n"

    yaml_path = DATASET_DIR / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_conteudo)

    return yaml_path


def treinar(yaml_path):
    modelo = YOLO("yolo11n.pt")
    modelo.train(
        data=str(yaml_path),
        epochs=600,
        patience=50,
        imgsz=640,
        batch=8,
        workers=0,
        name="treino_garrafas",
        exist_ok=False,
        device=0,
        val=True,
        plots=False,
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


if __name__ == "__main__":
    caminho_yaml = preparar_dataset()
    treinar(caminho_yaml)
    enviarParaGit()