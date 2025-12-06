import os
import csv
import json
from datetime import datetime


def load_yolo_preds(manifest_path: str):
    # Placeholder: derive detections count from presence of label_path
    dets = 0
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lp = row.get("label_path") or ""
            if lp and os.path.isfile(lp):
                dets += 1
    return dets


def load_segnet_masks(manifest_path: str):
    # Placeholder: count masks available (semantic labels)
    masks = 0
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lp = row.get("label_path") or ""
            if lp and os.path.isfile(lp):
                masks += 1
    return masks


def load_autoencoder_flags(manifest_path: str):
    # Placeholder: infer anomalies proportion from compression/noise params
    anomalies = 0
    total = 0
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            noise = float(row.get("noise_sigma", "0") or 0)
            jpeg_q = int(row.get("jpeg_quality", "0") or 0)
            if noise > 0 or (jpeg_q and jpeg_q < 90):
                anomalies += 1
    return anomalies, total


def ensemble_logic(dets: int, masks: int, anomalies: int, total: int):
    # Placeholder ensemble: weight decisions by available signals
    signals = 0
    if dets: signals += 1
    if masks: signals += 1
    if anomalies: signals += 1
    coverage = signals / 3.0
    # Fake risk score scales with anomalies proportion, mitigated by masks/dets
    anomaly_ratio = anomalies / max(1, total)
    risk_score = max(0.0, anomaly_ratio * (1.0 - min(1.0, (dets + masks) / max(1, total))))
    return {
        "signals_coverage": round(coverage, 3),
        "risk_score": round(risk_score, 3),
        "anomaly_ratio": round(anomaly_ratio, 3),
    }


def main():
    root_yolo = os.environ.get("PREPROCESSED_YOLO_ROOT", 
                               "/home/osvaldo/Área de Trabalho/TCC_FieldSAFE/datasets/preprocessed_yolo")
    root_segnet = os.environ.get("PREPROCESSED_SEGNET_ROOT", 
                                 "/home/osvaldo/Área de Trabalho/TCC_FieldSAFE/datasets/preprocessed_segnet")
    out_log = os.environ.get("EXPERIMENTS_LOG_MD",
                             "/home/osvaldo/Área de Trabalho/TCC_FieldSAFE/tcc-fieldsafe-ensemble/docs/experiments_log.md")
    # pick a shared sequence name present in both roots
    seqs = sorted([s for s in os.listdir(root_yolo) if os.path.isdir(os.path.join(root_yolo, s))])
    if not seqs:
        print("No sequences found in YOLO root.")
        return
    seq = seqs[0]
    man_y = os.path.join(root_yolo, seq, "manifest.csv")
    man_s = os.path.join(root_segnet, seq, "manifest.csv")
    dets = load_yolo_preds(man_y) if os.path.isfile(man_y) else 0
    masks = load_segnet_masks(man_s) if os.path.isfile(man_s) else 0
    anomalies, total = load_autoencoder_flags(man_y) if os.path.isfile(man_y) else (0, 0)
    metrics = ensemble_logic(dets, masks, anomalies, total)
    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "task": "Ensemble runner (placeholder)",
        "sequence": seq,
        "signals": {"detections": dets, "masks": masks, "anomalies": anomalies, "total": total},
        "metrics": metrics,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    os.makedirs(os.path.dirname(out_log), exist_ok=True)
    with open(out_log, "a", encoding="utf-8") as f:
        f.write(f"\n## Ensemble (placeholder) — {result['timestamp']}\n")
        f.write(f"- sequência: `{seq}`\n")
        f.write(f"- sinais: dets={dets}, masks={masks}, anomalies={anomalies}/{total}\n")
        f.write(f"- cobertura sinais: {metrics['signals_coverage']}\n")
        f.write(f"- risco (fake): {metrics['risk_score']}\n")


if __name__ == "__main__":
    main()
