"""Bangun notebook utama dari sel-sel di bawah (agar notebook mudah di-review & diregenerasi).

    python scripts/build_notebook.py          # tulis notebooks/Smart_Bank_Sampah.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

import re

SRC = ROOT / "src"


def module_code(path, header):
    """Salin isi modul ke sel notebook: buang import relatif agar notebook mandiri."""
    txt = Path(path).read_text(encoding="utf8")
    txt = re.sub(r"^from \.\w+ import .*\n", "", txt, flags=re.M)
    txt = re.sub(r"^from src\.\w+ import .*\n", "", txt, flags=re.M)
    txt = txt.replace('ROOT = Path(__file__).resolve().parents[1]',
                      'ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()')
    return f"# ==== {header} ====\n" + txt.strip("\n")


def prepare_code():
    txt = (ROOT / "scripts" / "prepare_data.py").read_text(encoding="utf8")
    txt = txt.split('if __name__ == "__main__":')[0]
    txt = txt.replace("import argparse\n", "")
    txt = re.sub(r"^ROOT = Path\(__file__\).*\n", "", txt, flags=re.M)
    txt = txt.replace("def main(zip_path: Path):", "def prepare_dataset(zip_path: Path):")
    return "# ==== Akuisisi & pembersihan data (sumber: scripts/prepare_data.py) ====\n" + txt.strip("\n")

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Smart Bank Sampah: Klasifikasi Citra Sampah Daur Ulang dengan Transfer Learning EfficientNet-B0

**Tugas Besar Deep Learning — Mini Project Berbasis Studi Kasus Bisnis Nyata**

| Peran | Anggota | Tanggung jawab utama |
|---|---|---|
| Data engineer | Willyansyah | Akuisisi data, deduplikasi, split anti-kebocoran, EDA |
| Model engineer | Ahmad Zacky Albaqri | Baseline CNN, EfficientNet-B0, fine-tuning |
| Model engineer | Nama Anggota 3 | Augmentasi, studi ablasi, eksperimen multi-seed |
| Evaluator | Nama Anggota 4 | Metrik, analisis galat, Grad-CAM, dampak bisnis |
| System engineer | Nama Anggota 5 | FastAPI, Streamlit, Docker, README/GitHub |

**Notebook mandiri**: seluruh kode ada di dalam notebook ini (tidak bergantung pada folder `src/`).

**Isi notebook**
1. Masalah bisnis & dataset
2. Setup & reproduktibilitas
3. Eksplorasi data (EDA)
4. Pra-pemrosesan & augmentasi
5. Arsitektur model (baseline vs usulan)
6. Pelatihan (3 seed per eksperimen)
7. Evaluasi & perbandingan model
8. Studi ablasi
9. Analisis galat & explainability (Grad-CAM)
10. Kebijakan *human-in-the-loop* (ambang keyakinan)
11. Analisis dampak bisnis
12. Ekspor model ke prototipe
13. Kesimpulan
""")

md(r"""
## 1. Masalah Bisnis & Dataset

**Konteks.** Bank sampah menerima setoran sampah anorganik dari nasabah, memilahnya per jenis material,
mencatat nilai tabungan nasabah, lalu menjual material terpilah ke pengepul/industri daur ulang.
Pemilahan & identifikasi saat ini dilakukan **manual** oleh petugas sehingga:
* lambat (antrian saat jam setor), bergantung pada pengalaman petugas;
* rawan salah pilah → material tercampur (mis. kaca beda warna, kertas–kardus) dihargai lebih rendah atau ditolak pengepul;
* limbah B3 (baterai) bisa lolos tercampur dan berbahaya di gudang.

**Formulasi tugas DL.** Klasifikasi citra multi-kelas (10 kelas) dari foto satu item sampah:
`battery, biological, brown-glass, cardboard, green-glass, metal, paper, plastic, trash, white-glass`.
Pengguna utama: **petugas bank sampah** saat menerima setoran.

**Dataset.** *Garbage Classification (12 classes)* — Mostafa Mohamed (Kaggle, 2021), lisensi ODbL v1.0,
diunduh dari mirror Hugging Face `UdaraChamidu/Garbage-Classification-with-12-classes`.
Dua kelas (*clothes*, *shoes*) tidak dipakai karena bukan komoditas utama bank sampah dan sangat tidak seimbang
(5.325 & 1.977 gambar). Skrip `scripts/prepare_data.py` melakukan: deduplikasi MD5, resize, pengelompokan
near-duplicate (dHash, jarak Hamming ≤ 4), dan split **stratified-group** 70/15/15 agar gambar yang nyaris identik
tidak terpecah ke train dan test (**mencegah kebocoran data**).
""")

code(r"""
# Notebook ini MANDIRI: seluruh kode (data, model, pelatihan, evaluasi, Grad-CAM, inferensi)
# ditulis di dalam sel-sel notebook. Folder src/ di repo hanya dipakai oleh prototipe (API/Streamlit).
import os, sys, json, time, math, random, platform, warnings, hashlib, io, zipfile, urllib.request
from pathlib import Path
from dataclasses import dataclass, asdict, replace
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt, seaborn as sns
from PIL import Image
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9})
sns.set_style("whitegrid")
def savefig(name):
    plt.savefig(FIG_DIR / f"{name}.png"); plt.show()

print("Python  :", platform.python_version())
print("PyTorch :", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU     :", torch.cuda.get_device_name(0))
print("CPU     :", platform.processor())
print("Mode cepat (SBS_QUICK):", os.environ.get("SBS_QUICK") == "1")
""")

md("### Konfigurasi proyek")
code(module_code(SRC / "config.py", "Konfigurasi"))

md(r"""
### Akuisisi & pembersihan data
Sel berikut mengunduh dataset (±251 MB) **hanya jika** `data/splits.csv` belum ada, lalu:
deduplikasi MD5 → resize sisi pendek 256 → pengelompokan near-duplicate (dHash) → split stratified-group 70/15/15.
""")
code(prepare_code())
code(r"""
DATA_URL = ("https://huggingface.co/datasets/UdaraChamidu/Garbage-Classification-with-12-classes/"
            "resolve/main/garbage_classification.zip")
if not SPLITS_CSV.exists():
    zip_path = ROOT / "raw_download" / "garbage_classification.zip"
    zip_path.parent.mkdir(exist_ok=True)
    if not zip_path.exists():
        print("Mengunduh dataset ..."); urllib.request.urlretrieve(DATA_URL, zip_path)
    prepare_dataset(zip_path)
else:
    print("Dataset siap:", SPLITS_CSV)
""")

md("## 2. Eksplorasi Data (EDA)")
md("### Kode pipeline data (cache RAM, augmentasi GPU, loader)")
code(module_code(SRC / "data.py", "Pipeline data"))
code(r"""
df = load_splits()
dist = pd.crosstab(df["label"], df["split"])[["train", "val", "test"]]
dist["total"] = dist.sum(1)
dist.loc["Total"] = dist.sum()
dist.to_csv(RESULTS_DIR / "tabel2_distribusi.csv")
print("Tabel 2. Distribusi data per kelas")
display(dist)
dedup = pd.read_csv(DATA_DIR / "dedup_report.csv")
print(f"Duplikat persis yang dibuang: {len(dedup)} | kelompok near-duplicate: "
      f"{(df.groupby('group').size() > 1).sum()} (semua anggota satu kelompok berada di split yang sama)")
assert df.groupby("group")["split"].nunique().max() == 1, "kebocoran: grup terpecah antar split"
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
order = df["label"].value_counts().index
sns.countplot(data=df, y="label", order=order, ax=ax[0], color="#4C72B0")
ax[0].set(title="Jumlah gambar per kelas", xlabel="jumlah", ylabel="")
ax[1].scatter(df["width"], df["height"], s=3, alpha=.3)
ax[1].set(title="Ukuran gambar (setelah resize sisi pendek ≤256)", xlabel="lebar (px)", ylabel="tinggi (px)")
savefig("eda_distribusi_ukuran")
""")
code(r"""
fig, axes = plt.subplots(len(CLASSES), 6, figsize=(9, 15))
for r, c in enumerate(CLASSES):
    for k, p in enumerate(df[df.label == c].sample(6, random_state=0)["path"]):
        axes[r, k].imshow(Image.open(DATA_DIR / p)); axes[r, k].axis("off")
    axes[r, 0].set_title(CLASS_NAME_ID[c], loc="left", fontsize=9)
plt.tight_layout(); savefig("eda_contoh_per_kelas")
""")
code(r"""
# Statistik warna sederhana per kelas (rerata intensitas RGB) — membantu memahami kelas kaca
images = build_cache(df)
rgb = images[:, ::4, ::4].reshape(len(images), -1, 3).mean(1, dtype=np.float32)  # subsampel 64x64 agar hemat RAM
stat = pd.DataFrame(rgb, columns=["R", "G", "B"]).assign(label=df["label"]).groupby("label").mean().round(1)
display(stat)
""")

md(r"""
## 3. Pra-pemrosesan & Augmentasi

* **Pembersihan**: buang duplikat persis (MD5) & berkas rusak; near-duplicate dikelompokkan (lihat §1).
* **Resize**: sisi pendek 256 px → center crop 256×256 (di-cache di RAM sebagai `uint8`).
* **Normalisasi**: mean/std ImageNet (sama untuk baseline & usulan).
* **Augmentasi (train)**, dikerjakan per-sampel di GPU: *random resized crop* 224 (area 0,6–1,0; rasio 0,8–1,25),
  rotasi ±20°, flip horizontal & vertikal (p=0,5), *color jitter* brightness/contrast/saturation ±20%.
* **Evaluasi**: center crop 224×224 tanpa augmentasi.
""")
code(r"""
tr, va, te = make_loaders(batch_size=8, augment=True, seed=0)
idx = torch.arange(8) * 700
raw = torch.from_numpy(images[df.index[df.split == "train"][idx.numpy()]]).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
g = torch.Generator(device=DEVICE).manual_seed(0)
fig, axes = plt.subplots(4, 8, figsize=(13, 6.6))
for k in range(8):
    axes[0, k].imshow(center_crop(raw[k]).permute(1, 2, 0).cpu()); axes[0, k].axis("off")
for r in range(1, 4):
    aug = gpu_augment(raw, g)
    for k in range(8):
        axes[r, k].imshow(aug[k].permute(1, 2, 0).cpu()); axes[r, k].axis("off")
axes[0, 0].set_title("asli (center crop)", loc="left"); axes[1, 0].set_title("3× augmentasi acak", loc="left")
savefig("augmentasi")
""")

md(r"""
## 4. Arsitektur Model

| | **Baseline** | **Usulan** |
|---|---|---|
| Arsitektur | CNN 4 blok (2×Conv3×3-BN-ReLU + MaxPool; 32-64-128-256 filter) + GAP + Dropout 0,3 + FC | EfficientNet-B0 (MBConv + Squeeze-Excitation) pretrained ImageNet-1K, kepala baru Dropout 0,3 + FC-10 |
| Inisialisasi | acak (dari nol) | bobot ImageNet |
| Strategi | latih seluruh jaringan | *transfer learning* 2 tahap: 2 epoch hanya kepala (backbone beku) → *fine-tuning* seluruh jaringan dengan LR diskriminatif (backbone 1e-4, kepala 1e-3) |

Alasan pemilihan EfficientNet-B0: akurasi ImageNet tinggi dengan parameter kecil (±4 M) sehingga
cocok di-*deploy* pada komputer kasir/laptop bank sampah tanpa GPU.
""")
code(module_code(SRC / "models.py", "Arsitektur model"))
code(r"""
arch_rows = []
for name in ["baseline_cnn", "efficientnet_b0", "mobilenet_v3_large"]:
    m = build_model(name)
    arch_rows.append({"model": name, "param_M": round(count_params(m), 3),
                      "trainable_M": round(sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6, 3)})
display(pd.DataFrame(arch_rows))
print(build_model("baseline_cnn"))
""")

md(r"""
## 5. Pengaturan Eksperimen & Pelatihan

Protokol sama untuk semua model: split identik, CrossEntropy + *label smoothing* 0,1, AdamW (weight decay 1e-4),
cosine LR per-iterasi, batch 32, presisi fp32, *early stopping* pada macro-F1 validasi, bobot terbaik dievaluasi pada data uji.
Tiap eksperimen dijalankan dengan **3 seed** (42, 123, 2024).

> Sel di bawah melewati eksperimen yang hasilnya sudah ada di `reports/results/` (pelatihan penuh ±4–5 jam di GTX 1650).
> Hapus berkas JSON terkait atau set `FORCE_RETRAIN = True` untuk melatih ulang dari awal.
""")
code(module_code(SRC / "engine.py", "Loop pelatihan & evaluasi"))
code(module_code(SRC / "experiments.py", "Daftar eksperimen"))
code(r"""
from dataclasses import asdict
hp = pd.DataFrame({k: asdict(v) for k, v in EXPERIMENTS.items()}).drop(["name", "seed"])
display(hp)
hp.to_csv(RESULTS_DIR / "tabel3_hyperparameter.csv")
""")
code(r"""
FORCE_RETRAIN = False
results = {}
for key in EXPERIMENTS:
    for seed in RUN_SEEDS:
        cfg = get_config(key, seed)
        path = RESULTS_DIR / f"{cfg.name}_s{seed}.json"
        if path.exists() and not FORCE_RETRAIN:
            res = json.loads(path.read_text())
            h = res["history"]
            print(f"[{res['tag']}] dimuat dari cache: {res['epochs_run']} epoch, "
                  f"val-F1 terbaik {res['best_val_f1']:.4f}, test-F1 {res['test_f1']:.4f}, "
                  f"waktu latih {res['train_time_s']/60:.1f} menit")
        else:
            res = train_experiment(cfg)
        results[(key, seed)] = res
""")
code(r"""
# Log per-epoch ringkas (seed 42) untuk setiap eksperimen
for key in EXPERIMENTS:
    h = pd.DataFrame(results[(key, RUN_SEEDS[0])]["history"]).set_index("epoch").round(4)
    print(f"\n=== {key} (seed {RUN_SEEDS[0]}) ==="); display(h)
""")

md("## 6. Evaluasi & Perbandingan Model")
code(r"""
# Waktu inferensi 1 gambar (batch=1): GPU (GTX 1650) & CPU (i7-9750H)
torch.set_num_threads(6)
speed = {}
for name in ["baseline_cnn", "efficientnet_b0", "mobilenet_v3_large"]:
    m = build_model(name)
    speed[name] = {"gpu_ms": inference_ms(m, "cuda") if torch.cuda.is_available() else np.nan,
                   "cpu_ms": inference_ms(m, "cpu", n=30)}
display(pd.DataFrame(speed).T.round(2))
pd.DataFrame(speed).T.to_csv(RESULTS_DIR / "kecepatan_inferensi.csv")
""")
code(r"""
rows = []
for (key, seed), r in results.items():
    rows.append({"exp": key, "seed": seed, "model": r["model"], "acc": r["test_acc"], "prec": r["test_prec"],
                 "rec": r["test_rec"], "f1": r["test_f1"], "params_M": r["params_M"],
                 "epochs": r["epochs_run"], "train_min": r["train_time_s"] / 60})
runs = pd.DataFrame(rows)
runs.to_csv(RESULTS_DIR / "semua_run.csv", index=False)

def mean_std(g):
    out = {}
    for m in ["acc", "prec", "rec", "f1"]:
        out[m] = f"{g[m].mean():.4f} ± {g[m].std(ddof=1) if len(g) > 1 else 0:.4f}"
    out["params_M"] = round(g["params_M"].iloc[0], 2)
    out["gpu_ms"] = round(speed[g["model"].iloc[0]]["gpu_ms"], 2)
    out["cpu_ms"] = round(speed[g["model"].iloc[0]]["cpu_ms"], 2)
    out["train_min"] = round(g["train_min"].mean(), 1)
    return pd.Series(out)

summary = runs.groupby("exp", sort=False).apply(mean_std)
summary.to_csv(RESULTS_DIR / "ringkasan_mean_std.csv")
print("Tabel 4. Perbandingan kinerja pada data uji (rerata ± simpangan baku, 3 seed)")
display(summary.loc[["baseline", "proposed"]])
b, p = runs[runs.exp == "baseline"]["f1"].mean(), runs[runs.exp == "proposed"]["f1"].mean()
print(f"Peningkatan macro-F1 usulan vs baseline: +{(p - b) * 100:.2f} poin ({(p / b - 1) * 100:.1f}% relatif)")
""")
code(r"""
# Uji signifikansi McNemar (exact) baseline vs usulan, per seed, pada data uji yang sama
from scipy.stats import binomtest
mc_rows = []
for seed in RUN_SEEDS:
    pb = np.load(RESULTS_DIR / f"baseline_s{seed}_test_preds.npz")
    pp = np.load(RESULTS_DIR / f"proposed_s{seed}_test_preds.npz")
    cb, cp = pb["probs"].argmax(1) == pb["y"], pp["probs"].argmax(1) == pp["y"]
    n01, n10 = int((cb & ~cp).sum()), int((~cb & cp).sum())
    pval = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    print(f"seed {seed}: baseline benar & usulan salah = {n01}, baseline salah & usulan benar = {n10}, p = {pval:.2e}")
    mc_rows.append({"seed": seed, "n01_baseline_benar_usulan_salah": n01, "n10_baseline_salah_usulan_benar": n10, "p_value": pval})
pd.DataFrame(mc_rows).to_csv(RESULTS_DIR / "mcnemar.csv", index=False)
""")
code(r"""
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
for col, key in enumerate(["baseline", "proposed"]):
    for seed in RUN_SEEDS:
        h = pd.DataFrame(results[(key, seed)]["history"])
        axes[0, col].plot(h.epoch, h.train_loss, "-", alpha=.8, label=f"train s{seed}")
        axes[0, col].plot(h.epoch, h.val_loss, "--", alpha=.8, label=f"val s{seed}")
        axes[1, col].plot(h.epoch, h.train_acc, "-", alpha=.8, label=f"train s{seed}")
        axes[1, col].plot(h.epoch, h.val_acc, "--", alpha=.8, label=f"val s{seed}")
    title = "Baseline CNN" if key == "baseline" else "Usulan: EfficientNet-B0"
    axes[0, col].set(title=f"{title} — loss", xlabel="epoch", ylabel="loss")
    axes[1, col].set(title=f"{title} — akurasi", xlabel="epoch", ylabel="akurasi")
    for a in axes[:, col]: a.legend(fontsize=6, ncol=2)
plt.tight_layout(); savefig("kurva_pelatihan")
""")

md("## 7. Studi Ablasi")
code(r"""
abl_names = {"proposed": "Usulan lengkap (EfficientNet-B0, augmentasi, fine-tuning)",
             "abl_no_augmentation": "− tanpa augmentasi",
             "abl_no_finetuning": "− tanpa fine-tuning (backbone beku)",
             "abl_mobilenetv3": "backbone diganti MobileNetV3-Large",
             "baseline": "Baseline CNN dari nol (tanpa transfer learning)"}
abl = summary.loc[list(abl_names)][["acc", "f1", "params_M", "cpu_ms", "train_min"]]
abl.insert(0, "konfigurasi", [abl_names[k] for k in abl.index])
f1_mean = runs.groupby("exp")["f1"].mean()
abl["ΔF1 vs usulan"] = [(f1_mean[k] - f1_mean["proposed"]) * 100 for k in abl.index]
abl["ΔF1 vs usulan"] = abl["ΔF1 vs usulan"].map(lambda v: f"{v:+.2f}")
abl.to_csv(RESULTS_DIR / "tabel_ablasi.csv")
display(abl)
""")

md("## 8. Analisis Galat & Explainability")
code(module_code(SRC / "gradcam.py", "Grad-CAM"))
code(r"""
from sklearn.metrics import classification_report, confusion_matrix
best_seed = max(RUN_SEEDS, key=lambda s: results[("proposed", s)]["best_val_f1"])  # dipilih via validasi, bukan test
print("Seed model usulan terbaik (berdasarkan val-F1):", best_seed)
pp = np.load(RESULTS_DIR / f"proposed_s{best_seed}_test_preds.npz")
probs, y = pp["probs"], pp["y"]; yhat = probs.argmax(1)
rep = pd.DataFrame(classification_report(y, yhat, target_names=CLASSES, output_dict=True, digits=4)).T
rep.to_csv(RESULTS_DIR / "laporan_per_kelas_usulan.csv")
display(rep.round(4))
pb = np.load(RESULTS_DIR / f"baseline_s{best_seed}_test_preds.npz")
rep_b = pd.DataFrame(classification_report(pb["y"], pb["probs"].argmax(1), target_names=CLASSES, output_dict=True)).T
comp = pd.DataFrame({"F1 baseline": rep_b.loc[CLASSES, "f1-score"], "F1 usulan": rep.loc[CLASSES, "f1-score"]}).round(4)
comp.to_csv(RESULTS_DIR / "f1_per_kelas.csv"); display(comp)
""")
code(r"""
labels_id = [CLASS_NAME_ID[c] for c in CLASSES]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, (pr, yy, t) in zip(axes, [(pb["probs"], pb["y"], "Baseline CNN"), (probs, y, "Usulan EfficientNet-B0")]):
    cm = confusion_matrix(yy, pr.argmax(1), normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels_id, yticklabels=labels_id,
                ax=ax, cbar=False, annot_kws={"size": 7})
    ax.set(title=f"Confusion matrix (ternormalisasi) — {t}", xlabel="prediksi", ylabel="aktual")
plt.tight_layout(); savefig("confusion_matrix")
cm_raw = confusion_matrix(y, yhat)
pairs = [(CLASSES[i], CLASSES[j], cm_raw[i, j]) for i in range(10) for j in range(10) if i != j and cm_raw[i, j] > 0]
top_pairs = pd.DataFrame(sorted(pairs, key=lambda t: -t[2])[:8], columns=["aktual", "prediksi", "jumlah"])
top_pairs.to_csv(RESULTS_DIR / "pasangan_galat_teratas.csv", index=False); display(top_pairs)
""")
code(r"""
model = build_model("efficientnet_b0")
model.load_state_dict(torch.load(MODELS_DIR / f"proposed_s{best_seed}.pt", map_location="cpu"))
model.to(DEVICE).eval()
test_df = df[df.split == "test"].reset_index(drop=True)
test_imgs = images[df.index[df.split == "test"]]
cam = GradCAM(model, gradcam_layer(model))

def show_cam_grid(indices, title, fname):
    fig, axes = plt.subplots(2, len(indices), figsize=(2.1 * len(indices), 4.6))
    for k, i in enumerate(indices):
        rgb = center_crop(torch.from_numpy(test_imgs[i]).permute(2, 0, 1)).permute(1, 2, 0).numpy()
        x = ((torch.from_numpy(rgb).permute(2, 0, 1).float() / 255).unsqueeze(0) - _MEAN) / _STD
        heat, c, pr = cam(x.to(DEVICE))
        axes[0, k].imshow(rgb); axes[0, k].axis("off")
        axes[0, k].set_title(f"aktual: {CLASS_NAME_ID[CLASSES[y[i]]]}", fontsize=7)
        axes[1, k].imshow(overlay(rgb, heat)); axes[1, k].axis("off")
        axes[1, k].set_title(f"prediksi: {CLASS_NAME_ID[CLASSES[c]]} ({pr:.2f})", fontsize=7,
                             color="green" if c == y[i] else "red")
    fig.suptitle(title); plt.tight_layout(); savefig(fname)

rng = np.random.default_rng(0)
correct = [rng.choice(np.where((y == k) & (yhat == k))[0]) for k in range(0, 10, 2)]
wrong = np.where(yhat != y)[0]
wrong = wrong[np.argsort(-probs[wrong].max(1))][:6]   # salah prediksi dengan keyakinan tertinggi
show_cam_grid(correct, "Grad-CAM — contoh prediksi benar", "gradcam_benar")
show_cam_grid(wrong, "Grad-CAM — salah prediksi dengan keyakinan tertinggi", "gradcam_salah")
cam.remove()
""")
code(r"""
# Galeri salah prediksi (acak) untuk analisis penyebab galat
wr = rng.choice(np.where(yhat != y)[0], size=min(12, (yhat != y).sum()), replace=False)
fig, axes = plt.subplots(2, 6, figsize=(13, 5))
for a, i in zip(axes.flat, wr):
    a.imshow(test_imgs[i]); a.axis("off")
    a.set_title(f"{CLASS_NAME_ID[CLASSES[y[i]]]} → {CLASS_NAME_ID[CLASSES[yhat[i]]]}\n({probs[i].max():.2f})", fontsize=7)
plt.tight_layout(); savefig("galeri_salah_prediksi")
""")

md(r"""
## 9. Kebijakan *Human-in-the-Loop*

Di prototipe, prediksi dengan keyakinan < τ ditandai **"perlu cek manual"**. Kurva di bawah menunjukkan
trade-off antara cakupan otomatis (persentase item yang diterima langsung) dan akurasi pada item tersebut.
τ dipilih menggunakan **data validasi** lalu dilaporkan pada data uji.
""")
code(r"""
_, val_dl, _ = make_loaders(batch_size=64, augment=False)
vprobs, vy = predict(model, val_dl)
taus = np.round(np.arange(0.3, 0.96, 0.05), 2)
def coverage_table(pr, yy):
    conf, ok = pr.max(1), pr.argmax(1) == yy
    return pd.DataFrame([{"tau": t, "cakupan": (conf >= t).mean(), "akurasi_otomatis": ok[conf >= t].mean(),
                          "galat_lolos": (~ok & (conf >= t)).mean()} for t in taus])
cov_val, cov_test = coverage_table(vprobs, vy), coverage_table(probs, y)
# pilih tau terkecil di validasi yang memberi akurasi otomatis >= 98%
cand = cov_val[cov_val.akurasi_otomatis >= 0.98].tau
TAU = float(cand.min()) if len(cand) else 0.6
print("τ terpilih (validasi):", TAU)
display(cov_test.round(4))
cov_test.to_csv(RESULTS_DIR / "cakupan_vs_akurasi.csv", index=False)
plt.figure(figsize=(5.2, 3.3))
plt.plot(cov_test.tau, cov_test.cakupan, "o-", label="cakupan otomatis (uji)")
plt.plot(cov_test.tau, cov_test.akurasi_otomatis, "s-", label="akurasi item otomatis (uji)")
plt.axvline(TAU, ls="--", c="gray"); plt.xlabel("ambang keyakinan τ"); plt.legend(); plt.ylim(0.5, 1.01)
savefig("human_in_the_loop")
hitl = cov_test[cov_test.tau == round(TAU, 2)].iloc[0]
(RESULTS_DIR / "hitl.json").write_text(json.dumps({"tau": TAU, **{k: float(v) for k, v in hitl.items()}}, indent=2))
print(f"Pada τ={TAU}: {hitl.cakupan:.1%} item diterima otomatis dengan akurasi {hitl.akurasi_otomatis:.2%}; "
      f"{1 - hitl.cakupan:.1%} item diarahkan ke cek manual.")
""")

md(r"""
## 10. Analisis Dampak Bisnis

Perhitungan untuk **satu unit bank sampah**; semua asumsi dinyatakan eksplisit dan dapat diubah.
Angka galat sistem diambil langsung dari hasil uji (kebijakan human-in-the-loop di atas).
""")
code(r"""
A = dict(
    item_per_bulan = 6000,      # jumlah item yang diidentifikasi/dipilah per bulan (≈ 250 item/hari kerja × 24 hari)
    kg_per_bulan = 1500,        # volume sampah anorganik yang dijual per bulan
    detik_manual = 12,          # waktu identifikasi + pencatatan manual per item (detik)
    detik_sistem = 5,           # waktu foto + konfirmasi per item dengan sistem (detik)
    galat_manual = 0.12,        # proporsi salah pilah manual (petugas baru/antrian ramai)
    upah_per_jam = 15000,       # upah petugas (Rp/jam), mengacu kisaran UMK
    harga_rata_per_kg = 2200,   # harga jual rata-rata material terpilah (Rp/kg), dari app/harga_sampah.json berbobot
    penalti_campur = 0.30,      # potongan harga untuk material tercampur/salah kelas
)
pd.Series(A, name="asumsi").to_frame()
""")
code(r"""
def business_impact(A, auto_cov, auto_err):
    # Item bercakupan otomatis memakai waktu sistem; sisanya tetap dicek manual (waktu manual).
    t_new = auto_cov * A["detik_sistem"] + (1 - auto_cov) * (A["detik_sistem"] + A["detik_manual"])
    jam_hemat = A["item_per_bulan"] * (A["detik_manual"] - t_new) / 3600
    galat_baru = auto_err + (1 - auto_cov) * A["galat_manual"] * 0.5   # cek manual kasus sulit, asumsi galat ½
    nilai_hilang = lambda g: A["kg_per_bulan"] * g * A["harga_rata_per_kg"] * A["penalti_campur"]
    return {"waktu/item manual (s)": A["detik_manual"], "waktu/item sistem (s)": round(t_new, 2),
            "jam kerja hemat/bulan": round(jam_hemat, 1),
            "hemat biaya tenaga (Rp/bulan)": round(jam_hemat * A["upah_per_jam"]),
            "galat pilah manual": A["galat_manual"], "galat pilah sistem": round(galat_baru, 4),
            "kerugian salah pilah manual (Rp/bulan)": round(nilai_hilang(A["galat_manual"])),
            "kerugian salah pilah sistem (Rp/bulan)": round(nilai_hilang(galat_baru)),
            "tambahan nilai jual (Rp/bulan)": round(nilai_hilang(A["galat_manual"]) - nilai_hilang(galat_baru)),
            "kapasitas layanan naik": f"{A['detik_manual'] / t_new:.2f}×"}

impact = business_impact(A, hitl.cakupan, hitl.galat_lolos)
impact["total manfaat (Rp/bulan)"] = impact["hemat biaya tenaga (Rp/bulan)"] + impact["tambahan nilai jual (Rp/bulan)"]
impact_df = pd.Series(impact, name="nilai").to_frame(); display(impact_df)
impact_df.to_csv(RESULTS_DIR / "dampak_bisnis.csv")
""")
code(r"""
# Analisis sensitivitas: total manfaat per bulan untuk variasi waktu manual & galat manual
grid = []
for dm in [8, 10, 12, 15, 20]:
    for gm in [0.05, 0.08, 0.12, 0.16, 0.20]:
        B = dict(A, detik_manual=dm, galat_manual=gm)
        r = business_impact(B, hitl.cakupan, hitl.galat_lolos)
        grid.append({"detik_manual": dm, "galat_manual": gm,
                     "manfaat (Rp ribu/bulan)": (r["hemat biaya tenaga (Rp/bulan)"] + r["tambahan nilai jual (Rp/bulan)"]) / 1000})
sens = pd.DataFrame(grid).pivot(index="detik_manual", columns="galat_manual", values="manfaat (Rp ribu/bulan)")
sens.to_csv(RESULTS_DIR / "sensitivitas_dampak.csv")
plt.figure(figsize=(5.5, 3.4))
sns.heatmap(sens, annot=True, fmt=".0f", cmap="Greens", cbar_kws={"label": "Rp ribu / bulan"})
plt.title("Sensitivitas manfaat per bulan"); plt.xlabel("galat pilah manual"); plt.ylabel("detik manual per item")
savefig("sensitivitas_dampak")
""")

md("## 11. Ekspor Model ke Prototipe")
code(module_code(SRC / "inference.py", "Predictor (sama dengan yang dipakai API)"))
code(r"""
import shutil, datetime
deploy = MODELS_DIR / "deploy"; deploy.mkdir(exist_ok=True)
shutil.copy(MODELS_DIR / f"proposed_s{best_seed}.pt", deploy / "model.pt")
meta = {"arch": "efficientnet_b0", "seed": best_seed, "classes": CLASSES,
        "test_acc": results[("proposed", best_seed)]["test_acc"], "test_f1": results[("proposed", best_seed)]["test_f1"],
        "low_confidence_threshold": TAU, "exported": datetime.date.today().isoformat()}
(deploy / "model_meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))

# uji cepat predictor yang dipakai FastAPI/Streamlit
pred = WastePredictor()
sample = test_df.iloc[0]
print("Contoh:", sample.label, "→", pred.predict(Image.open(DATA_DIR / sample.path)))
""")

md(r"""
## 12. Kesimpulan

Ringkasan angka akhir dicetak oleh sel berikut (dipakai pada Abstrak & Kesimpulan laporan).
Prototipe: `uvicorn app.api:app` (REST API) dan `streamlit run app/streamlit_app.py` (antarmuka petugas).
""")
code(r"""
s = summary
print("Baseline  F1 =", s.loc["baseline", "f1"], "| Acc =", s.loc["baseline", "acc"])
print("Usulan    F1 =", s.loc["proposed", "f1"], "| Acc =", s.loc["proposed", "acc"])
print(f"Peningkatan macro-F1: +{(p - b) * 100:.2f} poin")
print("Dampak bisnis:", {k: impact[k] for k in ["jam kerja hemat/bulan", "total manfaat (Rp/bulan)", "kapasitas layanan naik"]})
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
out = ROOT / "notebooks" / "Smart_Bank_Sampah.ipynb"
nbf.write(nb, out)
print("Notebook ditulis ke", out)
