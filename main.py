import faulthandler
import os

faulthandler.enable()
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from ultralytics import YOLO
from ultralytics.engine import trainer
from ultralytics.utils import plotting

plotting.plot_images = lambda *args, **kwargs: None
trainer.plot_images = lambda *args, **kwargs: None

caminhoYaml = Path(r"C:\Users\vinic\PycharmProjects\ModeloProduto\dataset_yolo\data.yaml")


def treinar(caminhoYaml):
    modelo = YOLO("yolo11s.pt")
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
        optimizer="SGD",
        momentum=0.9

        ,
        lr0=0.001,
    )


def main():
    treinar(caminhoYaml)


if __name__ == "__main__":
    main()