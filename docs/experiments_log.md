# Diário de Experimentos Computacionais (Research Log)
**Projeto:** TCC - FieldSAFE RGB Ensemble
**Autor:** Osvaldo Jeronymo Neto
**Repositório:** tcc-fieldsafe-ensemble

---

## Como usar este diário
Cada vez que um script de validação ou inferência for executado, uma nova entrada deve ser adicionada abaixo. Isso garante a rastreabilidade dos resultados apresentados na monografia.

---

## [EXEMPLO] Experimento 00: Baseline YOLOv5 (Resolução Nativa)
**Data:** 05/12/2025 - 14:30
**Commit:** `a1b2c3d` (Versão inicial do pipeline de teste)
**Ambiente:** Ubuntu 20.04 | Python 3.9 | PyTorch 1.12 (CPU Mode)

**Objetivo:**
Estabelecer a linha de base (baseline) de performance do YOLOv5 nas imagens originais do FieldSAFE (sem degradação) para comparação futura.

**Comando Executado:**
```bash
python src/utils/metrics.py --model yolo --data ../tcc-fieldsafe-data/processed/Q1_native --conf 0.25

[INFO] Loading YOLOv5 model... Done.
[INFO] Dataset: FieldSAFE Q1 (1080p) | Total Frames: 450
[RESULT] Processing complete.
--------------------------------------------------
Metrics for Class 'Obstacle':
- True Positives (TP): 385
- False Negatives (FN): 22
- False Positives (FP): 15
--------------------------------------------------
FINAL SCORES:
> Precision: 0.962
> Recall: 0.945
> F1-Score: 0.953

Análise/Observações: O modelo performou conforme o esperado para imagens de alta qualidade. A maioria dos Falsos Negativos (FN) foram manequins parcialmente ocultos pela grama alta. Este valor de Recall (94.5%) será a meta que o Ensemble tentará atingir nas imagens de baixa qualidade.

Experimento 01: [INSIRA O TÍTULO AQUI]
Data: DD/MM/AAAA Commit: hash_do_git Objetivo: [O que você quer descobrir?]

Comando Executado:

# Cole seu comando aqui

Saída do Terminal:

# Cole os resultados aqui

Análise: [Sua conclusão sobre os números]

## YOLO treino (placeholder) — 2025-12-05T19:38:42
- raiz: `/home/osvaldo/Área de Trabalho/TCC_FieldSAFE/datasets/preprocessed_yolo`
- imagens: 1086
- com rótulos: 1
- mAP@0.5 (fake): 0.101
- mAP@0.5:0.95 (fake): 0.05

## SegNet treino (placeholder) — 2025-12-05T19:38:50
- raiz: `/home/osvaldo/Área de Trabalho/TCC_FieldSAFE/datasets/preprocessed_segnet`
- imagens: 1086
- com rótulos: 1
- mIoU (fake): 0.101
- Pixel Acc (fake): 0.201

## Ensemble (placeholder) — 2025-12-05T19:40:02
- sequência: `2016-10-25-11-09-42`
- sinais: dets=1, masks=0, anomalies=0/66
- cobertura sinais: 0.333
- risco (fake): 0.0
