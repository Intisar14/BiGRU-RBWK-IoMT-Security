"""End-to-end verification script for the IoMT BiGRU/RBWK FastAPI server and SPA."""

import json
import subprocess
import sys
import time
import urllib.request


def main() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8011"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                r = urllib.request.urlopen("http://127.0.0.1:8011/", timeout=2)
                html = r.read().decode("utf-8")
                assert r.status == 200 and "BiGRU / RBWK" in html
                print(f"GET / -> {r.status} ({len(html)} bytes)")
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Server failed to start")

        ov = json.loads(urllib.request.urlopen("http://127.0.0.1:8011/api/overview").read().decode())
        print("Overview datasets:", list(ov["datasets"].keys()))

        for ds in ("wustl_ehms", "ecu_ioht"):
            samples = json.loads(
                urllib.request.urlopen(f"http://127.0.0.1:8011/api/samples/{ds}").read().decode()
            )["samples"]
            print(f"\n{ds}: {len(samples)} sample bank rows")
            seen = set()
            for s in samples:
                tc = s["true_class"]
                if tc in seen:
                    continue
                seen.add(tc)
                req = urllib.request.Request(
                    "http://127.0.0.1:8011/api/predict",
                    data=json.dumps({"dataset_key": ds, "features": s["features"], "threshold": 0.5}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                pred = json.loads(urllib.request.urlopen(req).read().decode())
                print(
                    f"  true={tc:16s} -> pred={pred['predicted_class']:16s} "
                    f"(conf={pred['confidence']:.4f}, latency={pred['latency_ms']:.2f}ms, seq={pred['sequence_shape']})"
                )

            batch_req = urllib.request.Request(
                "http://127.0.0.1:8011/api/predict_batch",
                data=json.dumps({"dataset_key": ds, "rows": [s["features"] for s in samples[:5]], "threshold": 0.5}).encode(),
                headers={"Content-Type": "application/json"},
            )
            batch_out = json.loads(urllib.request.urlopen(batch_req).read().decode())
            print(
                f"  batch(5) -> total={batch_out['total_latency_ms']:.2f}ms, dist={batch_out['class_distribution']}"
            )
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
