# Deep Learning Lab Project: improving the PSA-ECA skin-lesion classifier (ISIC 2019)

CS-444 Deep Learning, Fall 2026, Air University Islamabad. Muhammad Abdur Rehman, Hassan Zameer, Hamza Azeem.

- **This repository (lab project):** https://github.com/itzabdurrehman01/skin-lesion-psa-eca-improved
- **Assignment 2 (baseline re-implementation):** https://github.com/itzabdurrehman01/skin-lesion-psa-eca-reproduction

This project continues Assignment 2, where we re-implemented Liu et al. (2025), *A skin disease classification model based on multi scale combined efficient channel attention module* (Sci. Rep. 15:6116). We keep that model as the **baseline**, show four of its limitations with evidence, fix them in an **improved** model, and compare the two on the same data.

## Limitations (evidence from the Assignment-2 run) and fixes

| | Limitation | Evidence | Fix in the improved model |
|---|---|---|---|
| L1 | Class imbalance | DF and SCC recall **0.00**, AK 0.12; macro-F1 0.317 vs accuracy 0.475 | Class-balanced focal loss (Cui 2019 + Lin 2017); best epoch chosen by validation **macro-F1** |
| L2 | Weak feature learning from scratch | Train accuracy only 0.49 after 10 epochs (under-fits) | ImageNet ResNet-50 weights copied into every layer with a matching shape; PSA-ECA layers unchanged |
| L3 | Sensitivity to image variations | Augmentation is only crop + h-flip; measured by `robustness.py` | Rotation 0-180°, h+v flips, scale crop, colour jitter |
| L4 | No explainability | The model outputs a label only | Grad-CAM (report figure + app) |

These stay the same in both models: the architecture (dropout 0.3 before the classifier is the only addition), the dataset, the split (seed 42, same images as Assignment 2), image size 224, batch size 32 and 10 epochs. An **ablation** (`improved_no_pretrain`) separates the effect of transfer learning from the other changes.

## Layout

```
Lab_Project/
├── skinlesion/            Python package
│   ├── config.py          baseline / improved / ablation settings
│   ├── models.py          PSA-ECA network (same as Assignment 2) + ImageNet transfer
│   ├── data.py            ISIC 2019 manifest, Assignment-2 split, transforms
│   ├── losses.py          class-balanced focal loss
│   ├── engine.py          training, evaluation, timing, checkpoints
│   ├── metrics.py         macro metrics, per-class, malignant-vs-benign, bootstrap CI, McNemar
│   ├── robustness.py      test-time perturbations (rotation, light, noise, blur, JPEG)
│   ├── gradcam.py         Grad-CAM + inference helpers
│   ├── compare.py         comparison table + figures from saved results
│   └── run.py             runs everything from one command
├── notebooks/Lab_Project_Colab.ipynb   runs all experiments on a Colab GPU
├── app/app.py             Streamlit interface
├── scripts/build_report.py   writes the Word report from results/
├── scripts/smoke_test.py     end-to-end code check on CPU with synthetic images
└── results/               experiment outputs (created by the notebook)
```

## How to run

### 1. Train and evaluate (Google Colab, GPU, about 45-60 min)
1. Clone or download this repository (`git clone https://github.com/itzabdurrehman01/skin-lesion-psa-eca-improved Lab_Project`). Copy the `Lab_Project` folder to Google Drive as `MyDrive/DL_Lab_Project`, or zip it and upload the zip when the notebook asks.
2. Open `notebooks/Lab_Project_Colab.ipynb` in Colab, choose **Runtime → Change runtime type → T4 GPU**, and **Run all**. Enter your Kaggle username and API token if asked.
3. The notebook trains baseline, improved and ablation, then evaluates them, runs the robustness test, draws Grad-CAM maps and builds the comparison. Results are saved on Drive; if Colab disconnects, run it again and finished models are skipped.
4. Download `lab_project_results.zip` and unzip it into `Lab_Project/`, so that `Lab_Project/results/improved/best_model.pt` exists.

With your own GPU instead: `python -m skinlesion.run --download --out results` (or `--data-root <ISIC folder>`).

### 2. Interface
```powershell
pip install -r requirements.txt
streamlit run app/app.py
```
On Windows you can instead double-click `run_app.bat`: it installs any missing libraries the first time and opens the app in your browser.

* **Analyse an image**: upload a dermoscopy image, or pick a held-out test image. Both models' predictions, class probabilities and Grad-CAM maps are shown side by side.
* **Original vs improved**: headline metrics, the comparison table, per-class charts, confusion matrices, learning curves and compute cost.
* **Robustness**: macro-F1 under each image perturbation.
* **Method**: limitations, fixes and references.

### 3. Report
```powershell
python scripts/build_report.py
```
writes `Lab_Project_Report.docx`. Every number comes from `results/summary.json`.

### Code check without a GPU or the dataset
```powershell
python scripts/smoke_test.py
```
trains every configuration for 1 epoch on synthetic images, then runs the evaluation, robustness test, figures, report and app imports. Its numbers mean nothing; it only checks the code path.

## Data
ISIC 2019 Challenge training data, © International Skin Imaging Collaboration (https://challenge.isic-archive.com/landing/2019/), via the Kaggle mirror `alifshahariar/isic-2019-dataset-full`. The images are not included in this project.

*Research and teaching prototype. Not a medical device.*
