import csv, time
from pathlib import Path
import pandas as pd

LOG_FIELDS = ["timestamp", "source", "latency_ms", "n_detections", "mean_conf", "max_conf", "top_class"]

def log_prediction(log_path, source, latency_ms, dets):
    log_path = Path(log_path)
    new = not log_path.exists()
    confs = [d["confidence"] for d in dets]
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_FIELDS)
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), source, round(latency_ms, 1), len(dets),
                    round(sum(confs) / len(confs), 4) if confs else "",
                    round(max(confs), 4) if confs else "",
                    max(dets, key=lambda d: d["confidence"])["class"] if dets else ""])

def monitored_detect(detect_fn, image_bgr, source, log_path, conf=0.25):
    t = time.time()
    dets = detect_fn(image_bgr, conf)
    log_prediction(log_path, source, (time.time() - t) * 1000, dets)
    return dets

def baseline_from(df):
    return {"mean_conf": float(df["mean_conf"].mean()),
            "no_det_rate": float((df["n_detections"] == 0).mean()),
            "p95_latency": float(df["latency_ms"].quantile(0.95))}

def check_alerts(df, base, window=50):
    out = pd.DataFrame(index=df.index)
    out["roll_conf"] = df["mean_conf"].rolling(window, min_periods=window // 2).mean()
    out["roll_nodet"] = (df["n_detections"] == 0).astype(float).rolling(window, min_periods=window).mean()
    out["roll_p95"] = df["latency_ms"].rolling(window, min_periods=window).quantile(0.95)
    out["alert_conf"] = out["roll_conf"] < base["mean_conf"] - 0.10
    out["alert_nodet"] = out["roll_nodet"] > base["no_det_rate"] + 0.15
    out["alert_latency"] = out["roll_p95"] > 2 * base["p95_latency"]
    return out
