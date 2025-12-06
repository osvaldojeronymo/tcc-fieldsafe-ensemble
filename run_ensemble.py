import os
import json
from datetime import datetime

from src.fusion.engine import EnsembleEngine  # assume API provides a class to fuse predictions


def load_yolo_preds(pred_dir: str, image_id: str):
    # Expect JSON per image: {"boxes": [{"x1":...,"y1":...,"x2":...,"y2":...,"cls":"tractor","conf":0.71}], "image_id": "..."}
    path = os.path.join(pred_dir, f"{image_id}.json")
    if not os.path.isfile(path):
        return {"boxes": [], "image_id": image_id}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_segnet_mask_path(mask_dir: str, image_id: str):
    # Expect PNG mask per image id
    png = os.path.join(mask_dir, f"{image_id}.png")
    return png if os.path.isfile(png) else None


def load_autoencoder_preds(pred_dir: str, image_id: str):
    # Expect JSON per image: {"anom_boxes": [{"x1":...,"y1":...,"x2":...,"y2":...,"score":0.6}], "image_id": "..."}
    path = os.path.join(pred_dir, f"{image_id}.json")
    if not os.path.isfile(path):
        return {"anom_boxes": [], "image_id": image_id}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    seq = os.environ.get("SEQ", "2016-10-25-11-09-42")
    # Inputs
    yolo_preds = os.environ.get("YOLO_PREDS_DIR", f"preds/yolo/{seq}")
    segnet_masks = os.environ.get("SEGNET_MASKS_DIR", f"preds/segnet/{seq}")
    ae_preds = os.environ.get("AE_PREDS_DIR", f"preds/autoencoder/{seq}")
    # Outputs
    out_summary = os.environ.get("OUT_SUMMARY", f"preds/ensemble/{seq}_summary.json")

    engine = EnsembleEngine()
    # Discover image ids by YOLO predictions directory
    image_ids = []
    if os.path.isdir(yolo_preds):
        for name in sorted(os.listdir(yolo_preds)):
            if name.endswith(".json"):
                image_ids.append(os.path.splitext(name)[0])

    results = []
    for image_id in image_ids[:50]:  # limit for quick run
        yolo = load_yolo_preds(yolo_preds, image_id)
        mask_path = load_segnet_mask_path(segnet_masks, image_id)
        ae = load_autoencoder_preds(ae_preds, image_id)
        fused = engine.fuse(
            yolo_boxes=yolo.get("boxes", []),
            segnet_mask_path=mask_path,
            ae_boxes=ae.get("anom_boxes", []),
            params={"iou_thresh": 0.3, "bbox_dilate": 0.2}
        )
        results.append({
            "image_id": image_id,
            "detections": fused.get("detections", []),
            "unknowns": fused.get("unknowns", []),
            "in_field": fused.get("in_field", []),
        })

    os.makedirs(os.path.dirname(out_summary), exist_ok=True)
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "sequence": seq,
        "count": len(results),
        "results": results,
    }
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(json.dumps({"wrote": out_summary, "images": len(results)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
