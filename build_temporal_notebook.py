"""Build the self-contained Stage 2.5 Colab notebook from the existing Drive workflow."""

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"


def build():
    notebook = json.loads((NOTEBOOKS / "train_tinycd_colab.ipynb").read_text())
    intro, settings, runner = notebook["cells"]
    intro["source"] = """# TinyCD · Aşama 2.5 · Görüntü sırası deneyi

Bu defter proje kodunu içerir. Aynı koşuda aynı defteri ve RUN_ID değerini kullan.

1. **review** ile iki kod hücresini çalıştır. Paket kurulmaz, Drive açılmaz, eğitim yapılmaz.
2. Colab T4 seç. **pilot** için benzersiz bir RUN_ID ver ve iki hücreyi yeniden çalıştır.
   **auto** yalnız train ve val arşivlerini indirir. Drive'daki kendi arşivlerin için zip seç.
3. Üç deneme adımından sonra sıfırdan 10 epoch eğitilir. 9. epoch sonrasında yeni süreç açılır.
   Kesinti olursa aynı ayarlarla tekrar çalıştır. Özet, eğriler, checkpoints.json ve resume_probe.json dosyalarını incele.
4. Yalnız devam onayından sonra **continue** ile aynı koşuyu 40 epoch'a tamamla.

Çıktılar MyDrive/change-detection-runs/stage25/RUN_ID/tinycd-training altında.
Her iki doğrulama sırasında eşik p > 0,5. Pilot sonunda demo seçilmez.
"""
    s = settings["source"].replace("stage1", "stage25").replace("tinycd-pilot-01", "swap-01")
    s = s[:s.index("PROJECT_REF =")] + s[s.index("RUN_ID ="):]
    s = s[:s.index("REPO_URL =")] + s[s.index("PYTHON ="):]
    s = s[:s.index("if not re.fullmatch")] + s[s.index("if DATA_SOURCE not"):]
    settings["source"] = s
    r = runner["source"]
    files = ast.literal_eval(r.split("PROJECT_FILES = ", 1)[1].splitlines()[0])
    sources = {name: (ROOT / name).read_text() for name in files}
    payload = json.dumps(sources, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    unpack = f'''SOURCE_JSON = {payload!r}
SOURCE_SHA256 = "{digest}"


def checkout_project(directory):
    import json
    if sha256(SOURCE_JSON.encode()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Kaynak dosyaların özeti değişti.")
    directory.mkdir()
    for name, source in json.loads(SOURCE_JSON).items():
        if Path(name).name != name:
            raise ValueError(name)
        if name.endswith(".py"):
            compile(source, name, "exec")
        (directory / name).write_bytes(source.encode())
    print("Kaynak SHA-256", SOURCE_SHA256)
    return "bundle-" + SOURCE_SHA256


'''
    r = r[:r.index("PROJECT_FILES =")] + unpack + r[r.index("def python_env"):]
    r = r.replace("GitHub kaynakları", "Gömülü kaynaklar").replace(
        'str(project / "train_tinycd.py"), "--mode"', 'str(project / "train_tinycd.py"), "--temporal-swap", "--mode"')
    assert '"--temporal-swap"' in r
    runner["source"] = r
    for cell in (settings, runner):
        cell["outputs"] = []
        cell["execution_count"] = None
        compile(cell["source"], "cell", "exec")
    target = NOTEBOOKS / "train_tinycd_stage25_colab.ipynb"
    target.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n")
    print(target, digest)


if __name__ == "__main__":
    build()
