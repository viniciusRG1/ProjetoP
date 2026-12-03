import json
import os
import random
import shutil
import subprocess
from pathlib import Path

from ultralytics import YOLO

ORIGEM_DIR = Path("FotosAprovadas")
DATASET_DIR = Path("dataset_yolo")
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
    "ColaAdv6]",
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
    "FardoAguaTonicaMineiraLata",
    "FardoAguaTonicaMineiroLata",
    "FardoAguaTonicaZeroAdv",
    "FardoColaAdv",
    "FardoColaAdv2L",
    "FardoColaAdv600ml",
    "FardoColaAdvLata",
    "FardoFruta",
    "FardoFrutaAdv",
    "FardoFrutaAdv1L",
    "FardoFrutaAdv2L",
    "FardoFrutaAdvLata",
    "FardoFrutaAdvMiniPet",
    "FardoFrutaMineiro",
    "FardoFrutaMineiro2L",
    "FardoGuaranaAdv1",
    "FardoGuaranaAdv2L",
    "FardoGuaranaAdv600ml",
    "FardoGuaranaAdvLata",
    "FardoGuaranaMineiro2L",
    "FardoGuaranaMineiro600mL",
    "FardoGuaranaMineiro600ml",
    "FardoGuaranaMineiroBaby",
    "FardoGuaranaMineiroBabyZero",
    "FardoGuaranaMineiroLata",
    "FardoGuaranaMineiroZero2L",
    "FardoGuaranaMineiroZeroLata",
    "FardoGuaranaZeroAdv2L",
    "FardoGuaranaZeroAdvLata",
    "FardoGuaranaZeroMineiroLata",
    "FardoMineiroBaby",
    "FardoMineiroZero2L",
    "FardoMineiroZeroBaby",
    "FardoMiniPetAdv",
    "FardoMiniPetColaAdv",
    "FardoMiniPetFrutaAdv",
    "FardoMiniPetGuaranaAdv",
    "FardoMiniPetMineiro",
    "FardoZap",
    "FardoZap2L",
    "FardoZapLata",
    "FrutaAdv1L",
    "FrutaAdv2L",
    "FrutaAdv500mL",
    "FrutaAdvLata",
    "FrutaMineiro",
    "FrutaMineiro2L",
    "FrutaMineiroLata",
    "FrutaMiniPetAdv",
    "GuaranaAdv1L",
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
    "GuaranaZeroMiniPetAdv",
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
    for split in ["train", "val"]:
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    json_files = list(ORIGEM_DIR.glob("*.json"))
    random.seed(42)
    random.shuffle(json_files)

    split_idx = int(len(json_files) * SPLIT_TREINO)
    treino_jsons = json_files[:split_idx]
    val_jsons = json_files[split_idx:]

    for split, arquivos in [("train", treino_jsons), ("val", val_jsons)]:
        for jf in arquivos:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)

            img_nome = data.get("imagePath", jf.stem + ".jpg")
            img_path = ORIGEM_DIR / Path(img_nome).name
            if not img_path.exists():
                for ext in [".jpg", ".png", ".jpeg", ".JPG", ".PNG"]:
                    temp_p = ORIGEM_DIR / (jf.stem + ext)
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
                    continue
                cls_id = CLASSES.index(label)
                xc, yc, w, h = converter_bbox(shape["points"], img_w, img_h)
                linhas.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

            shutil.copy2(img_path, DATASET_DIR / "images" / split / img_path.name)
            txt_path = DATASET_DIR / "labels" / split / f"{jf.stem}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.writelines(linhas)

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
        degrees=25.0,
        perspective = 0.0005,
        shear = 5.0,
        hsv_v=0.4,
        hsv_s=0.7,
        scale=0.5,
        fliplr=0.5,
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