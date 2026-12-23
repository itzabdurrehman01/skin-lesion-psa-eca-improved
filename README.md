# Deep Learning Lab Project: improving the PSA-ECA skin-lesion classifier (ISIC 2019)

CS-444 Deep Learning, Fall 2026, Air University Islamabad. Muhammad Abdur Rehman, Hassan Zameer, Hamza Azeem.

- **This repository (lab project):** https://github.com/itzabdurrehman01/skin-lesion-psa-eca-improved
- **Assignment 2 (baseline re-implementation):** https://github.com/itzabdurrehman01/skin-lesion-psa-eca-reproduction

This project continues Assignment 2, where we re-implemented Liu et al. (2025), *A skin disease classification model based on multi scale combined efficient channel attention module* (Sci. Rep. 15:6116). We keep that model as the **baseline**, show four of its limitations with evidence, fix them in an **improved** model, and compare the two on the same data.

The project has two parts:

1. **The lab project (ISIC 2019):** the original and improved full-size PSA-ECA models, trained on a Colab GPU.
2. **The deep learning lab (DermaMNIST):** six architectures and seven one-factor experiments that train on a laptop CPU, plus app pages to inspect each network and train your own. See [Deep learning lab](#deep-learning-lab-dermamnist).

## Limitations (evidence from the Assignment-2 run) and fixes

| | Limitation | Evidence | Fix in the improved model |
|---|---|---|---|
| L1 | Class imbalance | DF and SCC recall **0.00**, AK 0.12; macro-F1 0.317 vs accuracy 0.475 | Class-balanced focal loss (Cui 2019 + Lin 2017); best epoch chosen by validation **macro-F1** |
| L2 | Weak feature learning from scratch | Train accuracy only 0.49 after 10 epochs (under-fits) | ImageNet ResNet-50 weights copied into every layer with a matching shape; PSA-ECA layers unchanged |
| L3 | Sensitivity to image variations | Augmentation is only crop + h-flip; measured by `robustness.py` | Rotation 0-180°, h+v flips, scale crop, colour jitter |
| L4 | No explainability | The model outputs a label only | Grad-CAM (report figure + app) |

These stay the same in both models: the architecture (dropout 0.3 before the classifier is the only addition), the dataset, the split (seed 42, same images as Assignment 2), image size 224, batch size 32 and 10 epochs. An **ablation** (`improved_no_pretrain`) separates the effect of transfer learning from the other changes.

## Results (ISIC 2019, Colab GPU, 2,723 test images)

| | Original | Improved, no ImageNet weights | Improved |
|---|---:|---:|---:|
| Accuracy | 0.477 | 0.478 | **0.553** |
| Balanced accuracy | 0.334 | 0.413 | **0.539** |
| Macro-F1 (95% CI) | 0.330 (0.307-0.353) | 0.386 (0.362-0.410) | **0.501** (0.474-0.523) |
| Macro AUC | 0.798 | 0.820 | **0.885** |
| Malignant sensitivity / specificity | 0.683 / 0.661 | 0.671 / 0.688 | 0.691 / 0.793 |
| Recall AK / DF / VASC / SCC | 0.16 / 0.04 / 0.34 / 0.00 | 0.29 / 0.17 / 0.66 / 0.16 | 0.42 / 0.54 / 0.80 / 0.26 |
| Training time | 10.4 min | 14.7 min | 15.1 min |

Same network, images and 10-epoch budget. The improvement over the original is significant (McNemar p = 1e-12).

What did not improve: melanoma recall went from 0.48 to 0.46 and BCC from 0.60 to 0.56. The improved model also handles light and contrast changes better but is fragile to noise (macro-F1 0.16, original 0.26) and blur (0.30, original 0.31). The version without ImageNet weights is not (0.37 and 0.38), and noise and blur were not part of the training augmentation. Liu et al. report macro-F1 0.654 after 100 epochs on all the images.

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
│   ├── run.py             runs everything from one command
│   └── lab/               deep learning lab on DermaMNIST
│       ├── data.py        DermaMNIST loading and batch augmentation
│       ├── models.py      softmax regression, MLP, CNN, ResNet-20, compact PSA-ECA
│       ├── train.py       training loop, schedules, losses, calibration, FGSM
│       ├── gate.py        "is this a skin lesion at all?": turns away posters, documents and ordinary photos
│       ├── diagnose.py    reads one uploaded photo: decoding, ensemble, alert level, "not a lesion" check, similar images
│       └── introspect.py  layer table, filters, feature maps, Grad-CAM, SmoothGrad, PCA, FGSM
├── scripts/train_gate.py      trains the skin-lesion check
├── scripts/build_analyser.py  fits the analyser on the validation set and tests it
├── scripts/test_uploads.py    checks uploads: broken files, formats, real lesions, non-skin pictures
├── scripts/train_lab.py   trains the lab's model zoo and experiments on a CPU
├── notebooks/Lab_Project_Colab.ipynb   runs all experiments on a Colab GPU
├── app/                   Streamlit interface (app.py, nav.py = sidebar map, ui.py = design, views/ = one file per page)
├── scripts/build_report.py   writes the Word report from results/
├── scripts/smoke_test.py     end-to-end code check on CPU with synthetic images
├── results/               ISIC outputs from the Colab run (the 48 MB model weights are not in git)
├── data/                  dermamnist_64.npz (downloaded, not in git)
└── results_lab/           DermaMNIST outputs (created by scripts/train_lab.py)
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

Deep learning lab pages:

* **Overview**: headline results, and links from each course concept to the page that shows it.
* **Analyse an image**: upload one or more photos (JPG, PNG, WebP, BMP). Two 64×64 px networks read each from eight orientations and give the diagnosis, confidence, a malignancy alert, Grad-CAM and saliency under a lens, the most similar training images and a downloadable reading.
* **Model zoo**: leaderboard, accuracy against balanced accuracy and macro-F1, size against skill, learning curves, per-class recall, our improvement repeated on DermaMNIST, confusion matrix, reliability diagram with temperature scaling, and FGSM robustness.
* **Experiments**: optimiser, learning rate, schedule, class imbalance, regularisation, batch normalisation and batch size, each changing one setting of the same CNN.
* **Inside the network**: prediction, Grad-CAM and SmoothGrad saliency, feature maps, first-layer filters, PCA embedding of the test set, an FGSM attack you control, and a layer-by-layer architecture table.
* **Train a model**: choose the architecture and hyper-parameters and watch the curves update live; download the weights.

Every upload on every page first passes a separate small network that was trained to tell skin lesions from everything else. A classifier's probabilities always add up to 100%, so without this check a poster was called "melanoma, 100%". On test pictures it never trained on, it turned away 57 of 59 on its own, including all 24 posters; on *Analyse an image* a second check (distance from the training images) raises that to 58. The two checks together also wrongly turn away 1.7% of real test lesions. Known miss: a skin-pink abstract wallpaper (Windows `img34`), for which `test_uploads.py` still reports one problem.

ISIC 2019 project page (needs `results/` from the notebook):

* **Analyse an image**: upload a dermoscopy image, or pick a held-out test image. Both models' predictions, class probabilities and Grad-CAM maps are shown side by side.
* **Compare the models**: headline metrics, the comparison table, per-class charts, confusion matrices, learning curves and compute cost.
* **Robustness**: macro-F1 under each image perturbation.
* **How it works**: limitations, fixes and references.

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

## Deep learning lab (DermaMNIST)

DermaMNIST (MedMNIST v3; Yang et al., *Scientific Data* 2023) holds 10,015 HAM10000 dermatoscope images in seven classes with an official 7,007 / 1,003 / 2,005 split. The lab trains at 32×32 pixels so every model fits a laptop CPU.

```powershell
# once: download the data (about 100 MB) into data/
curl.exe -L -o data/dermamnist_64.npz "https://zenodo.org/records/10519652/files/dermamnist_64.npz?download=1"
python scripts/train_lab.py              # all runs, about 2.5 hours on a laptop CPU
python scripts/train_lab.py --part main  # only the two networks behind "Analyse an image", then:
python scripts/train_gate.py             # the skin-lesion check, about 10 minutes
python scripts/build_analyser.py         # alert level, calibration, similar images
python scripts/test_uploads.py           # upload checks
python scripts/train_lab.py --part zoo   # only the six architectures
python scripts/train_lab.py --quick      # 2 epochs on 600 images, to check the code
```

The trained lab models are included in `results_lab/`, so the app works straight after cloning; only the images need downloading. Every run keeps the epoch with the best validation score and saves `model.pt`, `history.csv`, `metrics.json` (test metrics with bootstrap intervals, calibration, FGSM curve, latency) and `test_probs.npy` in `results_lab/<run>/`.

### Image analyser (64×64 px, test set of 2,005 images)

| | Accuracy | Balanced accuracy | Macro-F1 | Macro AUC |
|---|---:|---:|---:|---:|
| Network A, cross-entropy, 8 views | 0.788 | 0.582 | 0.602 | 0.948 |
| Network B, class-balanced focal loss, 8 views | 0.747 | 0.662 | 0.576 | 0.937 |
| **Both together (used in the app)** | 0.779 | 0.631 | 0.611 | 0.947 |

The malignancy alert fires for 90.8% of malignant and 26.0% of harmless test images. Exact melanoma recall is 0.50, so half of the melanomas get another name, even when the alert fires.

### Results (CPU, 32×32 px, test set of 2,005 images)

| Model | Parameters | Accuracy | Balanced accuracy | Macro-F1 | Macro AUC | Training |
|---|---:|---:|---:|---:|---:|---:|
| Softmax regression | 21,511 | 0.633 | 0.388 | 0.367 | 0.863 | 0.6 min |
| Multilayer perceptron | 1,708,039 | 0.739 | 0.437 | 0.469 | 0.915 | 1.7 min |
| Simple CNN | 390,695 | 0.792 | 0.578 | 0.596 | 0.947 | 6.3 min |
| ResNet-20 | 272,279 | 0.775 | 0.506 | 0.521 | 0.937 | 10.3 min |
| PSA-ECA, original recipe | 380,467 | 0.762 | 0.511 | 0.537 | 0.926 | 10.9 min |
| PSA-ECA, improved recipe | 380,467 | 0.711 | 0.576 | 0.502 | 0.915 | 13.8 min |

Always predicting the majority class (nevus) scores 0.669 accuracy.

One-factor experiments on a small CNN (test macro-F1; the reference is AdamW, lr 0.001, cosine, cross-entropy, flips, dropout 0.2, BN, batch 64):

| Experiment | Variants (test macro-F1) |
|---|---|
| Optimiser | SGD 0.509; SGD + momentum 0.560; Adam 0.510; AdamW 0.504 |
| Learning rate | 0.0001 0.350; 0.001 0.504; 0.01 0.534; 0.1 0.421 |
| LR schedule | Constant 0.545; Step decay 0.522; Cosine 0.504 |
| Class imbalance | Cross-entropy 0.504; Weighted cross-entropy 0.500; Class-balanced focal loss 0.543; Balanced sampling 0.526 |
| Regularisation | None 0.571; Dropout 0.504; Augmentation 0.516; All three 0.480 |
| Batch normalisation | With BN 0.504; Without BN 0.426 |
| Batch size | 16 0.538; 64 0.504; 256 0.502 |

One seed per setting, so differences of a point or two can be noise.

## Data
DermaMNIST: Yang J. et al., MedMNIST v2, *Scientific Data* 10, 41 (2023), from HAM10000 (Tschandl et al., *Scientific Data* 5, 180161, 2018), CC BY 4.0.

ISIC 2019 Challenge training data, © International Skin Imaging Collaboration (https://challenge.isic-archive.com/landing/2019/), via the Kaggle mirror `alifshahariar/isic-2019-dataset-full`. The images are not included in this project.

*Research and teaching prototype. Not a medical device.*
