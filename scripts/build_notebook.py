"""Generate the self-contained Kaggle notebook from src/pawid."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def module(name):
    return code(f"%%writefile src/pawid/{name}.py\n{(ROOT / f'src/pawid/{name}.py').read_text().rstrip()}")


RUN = '''import json, os, subprocess, sys, time
from pathlib import Path

import pandas as pd

GPUS = max(1, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU "))
STARTED = time.time()

def run(*steps):
    """Run steps side by side, each in its own process, spread over the GPUs."""
    jobs = []
    for i, step in enumerate(steps):
        env = os.environ | {"PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": str(i % GPUS),
                            "PAWID_WORKERS": str(os.cpu_count())}
        log = open(f"step_{i}.log", "w+")
        cmd = [sys.executable, "-W", "ignore", "-m", *(str(x) for x in step)]
        jobs.append((step[0], log, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)))
    failed = []
    for name, log, p in jobs:
        if p.wait():
            log.seek(0)
            print(f"--- {name}\\n{log.read()[-4000:]}")
            failed.append(name)
        log.close()
    if failed:
        raise RuntimeError(f"Failed: {failed}")
    print(f"{', '.join(s[0] for s in steps)} done, {(time.time() - STARTED) / 60:.1f} min since start")

def table(rows, **kw):
    return pd.DataFrame(rows, **kw).style.format(precision=3).hide(axis="index")

work = Path(os.environ.get("PAWID_WORK", "/kaggle/working"))
os.chdir(work)
Path("src/pawid").mkdir(parents=True, exist_ok=True)
Path("artifacts/weights").mkdir(parents=True, exist_ok=True)
root = Path(os.environ.get("PAWID_INPUT", "/kaggle/input"))
found = [p for p in root.glob("**/train/train.csv") if (p.parents[1] / "train_images").is_dir()]
assert found, "Add the competition data to this notebook first"
DATA = found[0].parents[1]
try:
    import onnx, onnxruntime, onnxscript
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxscript"], check=True)'''

WEIGHTS = '''import urllib.request
W = {
    "deeplabv3_mobilenet_v3_large-fc3c493d.pth": "https://download.pytorch.org/models/deeplabv3_mobilenet_v3_large-fc3c493d.pth",
    "dinov2_small.safetensors": "https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/main/model.safetensors",
}
for name, url in W.items():
    if not Path("artifacts/weights", name).exists():
        urllib.request.urlretrieve(url, Path("artifacts/weights", name))'''

cells = [
    md("""# PawID: can a photo bring a lost pet home?

PawID is a pet safety membership that funds rescues. Owners register their pet's photos. If the pet goes missing, a finder's photo is matched against missing pets, in the finder's browser. This notebook builds and tests the matching model.

**Questions**
1. Does a model recognise the *animal*, or only the *room* it was photographed in?
2. Does fine-tuning help, and does pasting animals onto new backgrounds help further?
3. When does matching fail, and how should the app respond?
4. Does it still work once shrunk to run in a browser?

Sections 1 to 4 use validation rescuers. Section 5 is a single final score on rescuers held back until every choice was made."""),
    code(RUN), code(WEIGHTS),
    md("""## The code
Each file is written out so the notebook is self-contained. Skip to **Data** for the results."""),
    *[module(m) for m in ("__init__", "data", "dedupe", "metrics", "baseline", "gonogo", "cache", "train", "check", "export", "analysis", "final")],
    md("""## Data
Adoption Prediction listings with one animal and two or more photos give "same pet" labels for free. Two problems need fixing first:

- **Near-duplicates** within a listing make matching trivially easy, so they are removed.
- **Reposts**: some photos appear in several listings, so the animal's identity is unclear. Those pets are dropped.

Pets are split **by rescuer**, so a home seen in training never appears in validation."""),
    code("run(('pawid.baseline', '--data', DATA))\nb = json.loads(Path('artifacts/baseline.json').read_text())\ntable([b['cleaning']])"),
    md("""## 1. The animal or the room?
The first photo of each pet is registered and the last one is the search. Each photo is scored as uploaded, with only the animal visible, and with the animal hidden. "New scene" is the third of pets whose two backgrounds look least alike. It is chosen using the pretrained model's background score, so that model's background-only result there is near zero by construction."""),
    code("# Photo preparation for training runs alongside, on the second GPU.\nrun(('pawid.gonogo',), ('pawid.cache', '--splits', 'train'), ('pawid.cache', '--splits', 'val'),\n    ('pawid.cache', '--splits', 'test'))\nr = json.loads(Path('artifacts/gonogo.json').read_text())\ntable(r['rows'])"),
    md("""Hiding the animal still leaves far-above-chance accuracy, so **backgrounds do leak identity** and a single headline score would mislead. With only the animal visible, the pretrained model still clearly beats colour matching, so it does see the animal."""),
    md("""## 2. Fine-tuning, and a test of our own idea
DINOv2-small is trained to pull two photos of one pet together, and away from other pets of that species in the batch. Batches keep a rescuer's pets together, because pets sharing a home are the hardest to separate.

We expected that pasting animals onto other photos' backgrounds during training would help with scene changes. To check, we train once without it (`plain`) and once with it (`swap`)."""),
    code("run(('pawid.train', '--name', 'plain', '--p-move', 0), ('pawid.train', '--name', 'swap'))\nlogs = {n: json.loads(Path(f'artifacts/{n}_log.json').read_text())['log'][-1] for n in ('plain', 'swap')}\ntable([{'model': n, 'queries': k} | v[k] for n, v in logs.items() for k in ('original', 'moved')])"),
    code("run(('pawid.analysis', '--data', DATA, '--names', 'pretrained', 'swap', 'plain'), ('pawid.check', '--names', 'pretrained', 'swap', 'plain'),\n    ('pawid.export', '--name', 'plain', '--pets', 400))\na = json.loads(Path('artifacts/analysis.json').read_text())\ntable(a['models'])"),
    code("table(a['gaps'])"),
    md("""Intervals are 95% bootstrap ranges that resample rescuers, because one rescuer's pets are not independent. Each model was trained with one seed, so training randomness is not included.

**Read the gaps, not the headline scores.** Background pasting helps a lot on pasted images (`moved` above), but that partly rewards having trained on pasted images. Compare the `plain - swap` rows: unless their range lies below zero, pasting has not been shown to help on real photos. We therefore kept the simpler `plain` model. It also did better on a separate check with 31 pets photographed a median of 18 months apart (24 against 21 ranked first), which is too small to settle it alone."""),
    md("## 3. Where it fails\n### More registered pets make it harder"),
    code("table(a['gallery'])"),
    md("""This is why the app shows a shortlist and never says "this is your pet". A live service should also narrow the search by area, which keeps each search small.

### Which animals are hard"""),
    code("table(a['groups'])"),
    md("### Uncropped photos\nPeople will not always frame the animal well, so the app asks them to place a square over it."),
    code("table(json.loads(Path('artifacts/check.json').read_text()))"),
    md("## 4. Small enough for a browser\nThe model is exported to ONNX with 8-bit weights. Both versions are scored on the same 400 random validation pets, so compare them with each other and not with the tables above."),
    code("e = json.loads(Path('artifacts/export.json').read_text())\ndisplay(table([{'version': k} | e[k] for k in ('torch', 'int8')]))\nprint(e['size_mb'])"),
    md("""## 5. Final score on held-back rescuers
The model, crop and alert rates were fixed before this step. The cut-offs for the app's "strong" and "possible" labels are set on validation pets, for a search among 100 registered pets, and then checked on test pets."""),
    code("run(('pawid.final', '--name', 'plain'))\nf = json.loads(Path('artifacts/final.json').read_text())\ntable(f['rows'])"),
    code("display(table(f['gallery']))\ntable(f['alerts'])"),
    code("# Competition data must not be redistributed, so remove every photo and listing table from the output.\nimport shutil\nshutil.rmtree('artifacts/small')\nfor f in ('photos.csv', 'gonogo_emb.npz'):\n    Path('artifacts', f).unlink()\nassert not [p for p in Path('.').rglob('*') if p.suffix in ('.jpg', '.png', '.csv')]\nsorted(str(p) for p in Path('artifacts').rglob('*') if p.is_file())"),
    md("""## Limitations
- Listing photos are often taken close together. A lost pet may be dirty, thinner or photographed at night, so expect lower real-world accuracy.
- "New scene" pets are still from the same listing. They only approximate a lost pet.
- Some listings show several animals or collages although they say one animal, which adds label noise.
- Each model was trained once, so results would shift slightly with another random seed."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
for i, c in enumerate(nb.cells):
    c["id"] = f"c{i:02}"
nbf.validate(nb)
nbf.write(nb, ROOT / "notebooks/pawid.ipynb")
