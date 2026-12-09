"""Phase 2 IR-1024 YOLO trainer (`ir_smoke` and full runs).

Trains Ultralytics YOLO on `1024x1024` temporal IR PNGs exported by `app.vision.dataset`,
with RGB color-scrambling augmentations (`hsv_h`, `hsv_s`, `mosaic`) disabled so temporal
channel order `[I_{t-2dt}, I_{t-dt}, I_t]` is never corrupted.

Usage:
    uv run python -m app.vision.train_yolo --data app/temp/yolo_ir_ds/data.yaml --epochs 30 --name ir_smoke
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from app.vision.config import VISION_CLASS_NAMES, VisionConfig


def resolve_device(device: str = "auto") -> str:
    """Resolve `'auto'` to CUDA GPU `'0'` when available, else `'cpu'`."""
    if device == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return device


def load_dataset_vision_config(data_yaml: str | Path) -> VisionConfig:
    """Read sibling `dataset_manifest.json` next to `data.yaml` so training matches export settings."""
    yaml_path = Path(data_yaml)
    manifest_path = yaml_path.parent / "dataset_manifest.json"
    if not manifest_path.is_file():
        return VisionConfig()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return VisionConfig()
    cfg_raw = manifest.get("config") if isinstance(manifest, dict) else None
    if not isinstance(cfg_raw, dict):
        return VisionConfig()
    active = cfg_raw.get("active_class_ids", (0, 3))
    return VisionConfig(
        img_size=int(cfg_raw.get("img_size", 1024)),
        modality=str(cfg_raw.get("modality", "ir")),
        input_mode=str(cfg_raw.get("input_mode", "ir_triplet")),
        temporal_dt_s=float(cfg_raw.get("temporal_dt_s", 0.10)),
        sample_stride_s=float(cfg_raw.get("sample_stride_s", 0.33)),
        active_class_ids=tuple(int(c) for c in active),
        max_range_m=float(cfg_raw.get("max_range_m", 3500.0)),
    )


def build_train_kwargs(
    data_yaml: str | Path,
    cfg: VisionConfig,
    *,
    epochs: int = 30,
    batch: int = 8,
    device: str = "auto",
    project: str | Path = Path("runs/vision"),
    name: str = "ir_smoke",
    workers: int = 4,
    patience: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Build IR-safe Ultralytics `.train()` kwargs (`hsv_h=0`, `hsv_s=0`, `mosaic=0`, `imgsz=1024`)."""
    return {
        "data": str(Path(data_yaml).resolve()),
        "imgsz": int(cfg.img_size),
        "epochs": int(epochs),
        "batch": int(batch),
        "device": resolve_device(device),
        "project": str(project),
        "name": str(name),
        "workers": int(workers),
        "patience": int(patience),
        "seed": int(seed),
        "exist_ok": True,
        "deterministic": True,
        "rect": False,
        # IR-safe augmentations: never rotate hue/saturation (would scramble temporal channel order)
        # and disable mosaic so tiny 5x5 px targets are never shrunk 2x into sub-pixel noise.
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.15,
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.25,
        "fliplr": 0.5,
        "flipud": 0.0,
    }


def save_run_config(
    save_dir: str | Path,
    cfg: VisionConfig,
    *,
    model_name: str,
    data_yaml: str | Path,
    epochs: int,
    batch: int,
    best_weights: str | Path | None = None,
) -> Path:
    """Persist `run_config.json` alongside weights so `YoloIRDetector` reproduces exact preprocessing."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model_name,
        "data_yaml": str(Path(data_yaml).resolve()),
        "epochs": int(epochs),
        "batch": int(batch),
        "best_weights": str(best_weights) if best_weights is not None else None,
        "class_names": VISION_CLASS_NAMES,
        "vision_config": asdict(cfg),
    }
    cfg_path = out_dir / "run_config.json"
    cfg_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def _extract_metrics(results: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    rd = getattr(results, "results_dict", None)
    if isinstance(rd, dict):
        for k, v in rd.items():
            try:
                val = float(v)
            except (TypeError, ValueError):
                continue
            clean = k.replace("(", "_").replace(")", "").replace("/", "_")
            out[clean] = round(val, 6)
    return out


def _log_mlflow(
    *,
    name: str,
    model_name: str,
    cfg: VisionConfig,
    epochs: int,
    batch: int,
    metrics: dict[str, float],
    run_config_path: Path,
) -> None:
    try:
        import mlflow

        mlflow.set_experiment("vision_yolo_ir")
        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "img_size": cfg.img_size,
                    "input_mode": cfg.input_mode,
                    "temporal_dt_s": cfg.temporal_dt_s,
                    "epochs": epochs,
                    "batch": batch,
                }
            )
            if metrics:
                mlflow.log_metrics(metrics)
            if run_config_path.exists():
                mlflow.log_artifact(str(run_config_path))
    except Exception as exc:
        print(f"[vision.train] warning: MLflow logging skipped ({exc})")


def train_yolo_ir(
    data_yaml: str | Path,
    *,
    model_name: str = "yolo11s.pt",
    epochs: int = 30,
    batch: int = 8,
    device: str = "auto",
    project: str | Path = Path("runs/vision"),
    name: str = "ir_smoke",
    workers: int = 4,
    patience: int = 20,
    seed: int = 0,
    export_onnx: bool = False,
    log_mlflow: bool = True,
    cfg: VisionConfig | None = None,
) -> dict[str, Any]:
    """Train an IR-1024 YOLO model and write `run_config.json` + optional ONNX."""
    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is not installed in this Python env; run `uv sync` or install ultralytics."
        ) from exc

    yaml_path = Path(data_yaml)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"data.yaml not found: {yaml_path}")

    eff_cfg = cfg if cfg is not None else load_dataset_vision_config(yaml_path)
    kwargs = build_train_kwargs(
        yaml_path,
        eff_cfg,
        epochs=epochs,
        batch=batch,
        device=device,
        project=project,
        name=name,
        workers=workers,
        patience=patience,
        seed=seed,
    )

    model = YOLO(model_name)
    results = model.train(**kwargs)

    save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", Path(project) / name))
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        last_weights = save_dir / "weights" / "last.pt"
        if last_weights.exists():
            best_weights = last_weights

    run_config_path = save_run_config(
        save_dir,
        eff_cfg,
        model_name=model_name,
        data_yaml=yaml_path,
        epochs=epochs,
        batch=batch,
        best_weights=best_weights if best_weights.exists() else None,
    )

    onnx_path: Path | None = None
    if export_onnx and best_weights.exists():
        exported = YOLO(str(best_weights)).export(format="onnx", imgsz=eff_cfg.img_size)
        onnx_path = Path(str(exported))

    metrics = _extract_metrics(results)
    if log_mlflow:
        _log_mlflow(
            name=name,
            model_name=model_name,
            cfg=eff_cfg,
            epochs=epochs,
            batch=batch,
            metrics=metrics,
            run_config_path=run_config_path,
        )

    return {
        "save_dir": save_dir,
        "best_weights": best_weights,
        "run_config": run_config_path,
        "onnx_path": onnx_path,
        "metrics": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train IR-1024 YOLO detector on temporal IR dataset.")
    parser.add_argument("--data", required=True, help="Path to data.yaml from app.vision.dataset")
    parser.add_argument("--model", default="yolo11s.pt", help="Base YOLO checkpoint or YAML (e.g. yolo11s.pt)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto", help="'auto', '0', or 'cpu'")
    parser.add_argument("--project", default="runs/vision")
    parser.add_argument("--name", default="ir_smoke")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    out = train_yolo_ir(
        args.data,
        model_name=args.model,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        export_onnx=args.export_onnx,
        log_mlflow=not args.no_mlflow,
    )
    print(f"[vision.train] done -> best={out['best_weights']}  run_config={out['run_config']}")
    if out["metrics"]:
        print(f"  metrics: {out['metrics']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
