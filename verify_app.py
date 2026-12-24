"""End-to-end verification script for the simplified IoMT BiGRU/RBWK FastAPI server and UI."""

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
                assert r.status == 200 and "IoMT Intrusion Detection" in html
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
            print(f"\n{ds}: {len(samples)} test samples, key_features={ov['datasets'][ds]['key_features']}")
            seen = set()
            for s in samples:
                tc = s["true_class"]
                if tc in seen:
                    continue
                seen.add(tc)
                req = urllib.request.Request(
                    "http://127.0.0.1:8011/api/predict",
                    data=json.dumps({"dataset_key": ds, "features": s["features"]}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                pred = json.loads(urllib.request.urlopen(req).read().decode())
                print(
                    f"  true={tc:16s} -> pred={pred['predicted_class']:16s} "
                    f"(conf={pred['confidence']:.4f}, latency={pred['latency_ms']:.2f}ms)"
                )
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
