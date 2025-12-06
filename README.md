
# TCC — Fusão Multimodel Supervisionada (RGB) no FieldSAFE

Repositório do TCC de Osvaldo Jeronymo (UFPR — Data Science & Big Data).  
Objetivo: adaptar o framework de Mujkic et al. (2023) para um cenário **unimodal (RGB)** do dataset **FieldSAFE**, 
implementando uma **ensemble layer supervisionada e interpretável** que combina YOLOv5, SegNet e Autoencoder.

> **Pergunta central:** Como melhorar a **precisão** e a **confiabilidade** das decisões quando se dispõe **apenas de uma câmera RGB**?

## Estrutura

```
.
├── README.md
├── LICENSE                # MIT (código)
├── LICENSE.docs           # CC BY 4.0 (textos/figuras)
├── requirements.txt
├── environment.yml
├── Makefile
├── CITATION.cff
├── pyproject.toml
├── .gitignore
├── .github/workflows/ci.yml
├── docs/
│   ├── metodologia.md
│   └── figuras/
├── notebooks/
│   ├── 01_exploracao_fieldsafe_rgb.ipynb
│   ├── 02_preprocessamento_rgb.ipynb
│   ├── 03_predicoes_modelos.ipynb
│   └── 04_fusao_ensemble.ipynb
├── src/
│   ├── data/
│   │   ├── extract_rosbag.py
│   │   └── prepare_rgb_subset.py
│   ├── models/
│   │   ├── segnet.py
│   │   ├── autoencoder.py
│   │   └── ensemble.py
│   └── utils/
│       ├── metrics.py
│       └── viz.py
├── docker/
│   └── ros_noetic_extractor.Dockerfile
└── experiments/
    ├── configs/
    │   ├── dataset.yml
    │   └── ensemble.yml
    └── runs/
```

## Quickstart

```bash
# 1) Clone
git clone https://github.com/<usuario>/tcc-fieldsafe-rgb-ensemble.git
cd tcc-fieldsafe-rgb-ensemble

# 2) Ambiente (conda recomendado)
conda env create -f environment.yml
conda activate tcc-fieldsafe

# 3) (Opcional) ROS via Docker para extração de RGB de .bag
docker build -t fieldsafe:ros -f docker/ros_noetic_extractor.Dockerfile .
# Exemplo (ajuste caminhos e tópico):
docker run --rm -it -v $PWD:/work -v /path/to/bags:/bags fieldsafe:ros   bash -lc "python3 /work/src/data/extract_rosbag.py --bag /bags/2016-10-25-11-41-21.bag --topic /camera/rgb/image_color --outdir /work/datasets/extract_114121"

# 4) Preparar subset RGB (normalização + split 70/15/15)
python -m src.data.prepare_rgb_subset --input datasets/extract_114121 --output datasets/fieldsafe_rgb_ready

## Execução

- `show_final_summary.py`: gera sumário de resultados finais (a ser conectado aos artefatos de predição reais).
- `src/ensemble_runner_placeholder.py`: gera um resumo de cobertura de sinais usando `manifest.csv`.
- `run_ensemble.py`: wrapper para o `fusion/engine.py` consumindo predições em formato simples.

### Formatos de entrada (predições)

- YOLO (`preds/yolo/<seq>/<image_id>.json`):
  - `{ "image_id": "<id>", "boxes": [{"x1": 10, "y1": 20, "x2": 100, "y2": 180, "cls": "tractor", "conf": 0.71}] }`
- SegNet (`preds/segnet/<seq>/<image_id>.png`):
  - PNG máscara semântica por pixel.
- Autoencoder (`preds/autoencoder/<seq>/<image_id>.json`):
  - `{ "image_id": "<id>", "anom_boxes": [{"x1": 30, "y1": 50, "x2": 70, "y2": 90, "score": 0.6}] }`

### Executar ensemble

```
SEQ="2016-10-25-11-09-42" \
YOLO_PREDS_DIR="preds/yolo/${SEQ}" \
SEGNET_MASKS_DIR="preds/segnet/${SEQ}" \
AE_PREDS_DIR="preds/autoencoder/${SEQ}" \
OUT_SUMMARY="preds/ensemble/${SEQ}_summary.json" \
python run_ensemble.py
```
```

## Dataset

- FieldSAFE (Kragh et al., 2017): https://github.com/mikkelkh/FieldSAFE  
- **Atenção:** Não versionar dados brutos no Git. Use **DVC** (opcional) ou mantenha os dados em Google Drive:
  - `/datasets/` (local) — sincronizado com Drive
  - Link privado do autor: (preencher)

## Citação
Ver `CITATION.cff`.

## Licenças
- Código: MIT
- Documentação (textos, figuras): CC BY 4.0
