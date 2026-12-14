"""Local selection receiver. Rojo serves the last verified model to Studio."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from sdsl_compilers import compile_scene
from sdsl_core import dump_dsl
from sdsl_eval.benchmark import verify_prediction
from sdsl_ingest import ingest_rojo


def publish(payload, root):
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as folder:
        source = Path(folder) / "selection.model.json"
        source.write_bytes(payload)
        scene = ingest_rojo(source)
        verify_prediction(scene)
        path = compile_scene(scene, "rojo", Path(folder) / "Verified.model.json")
        (root / "selection.sdsl").write_text(dump_dsl(scene), encoding="utf8")
        path.replace(root / path.name)
    return f"Verified {len(scene.entities)} entities"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if (
            self.path != "/selection"
            or self.headers.get("X-Scene-DSL") != "studio"
            or "Origin" in self.headers
        ):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4_000_000:
                raise ValueError("Invalid selection size")
            result = publish(self.rfile.read(size), self.server.root)
        except (ValueError, RuntimeError, OSError) as exc:
            self.send_error(400, explain=str(exc))
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(result.encode())


if __name__ == "__main__":
    root = Path("artifacts/studio")
    root.mkdir(parents=True, exist_ok=True)
    project = {
        "name": "SceneSync",
        "tree": {
            "$className": "DataModel",
            "Workspace": {"Verified": {"$path": "Verified.model.json"}},
        },
    }
    (root / "sync.project.json").write_text(json.dumps(project), encoding="utf8")
    with HTTPServer(("127.0.0.1", 41981), Handler) as server:
        server.root = root
        server.serve_forever()
