# Pneumonia classification from chest X-rays

Three classifiers were compared on paediatric chest X-rays labelled **NORMAL** or **PNEUMONIA**. The notebook also explores which parts of an X-ray influenced the predictions made with VGG16 features.

**Random Forest achieved the highest test F1 score (0.8699).** VGG16 with logistic regression missed three fewer pneumonia cases, at the cost of five additional false alarms.

## Test results

All three models were evaluated on the same 618 images. Pneumonia was the positive class, and scores of 0.5 or higher were classified as positive.

| Model | Precision | Recall | F1 | Accuracy | False positives | False negatives |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression on pixels | 0.7285 | 0.9845 | 0.8374 | 0.7605 | 142 | 6 |
| Random Forest | **0.7791** | 0.9845 | **0.8699** | **0.8155** | 108 | 6 |
| VGG16 features + logistic regression | 0.7726 | **0.9922** | 0.8688 | 0.8123 | 113 | 3 |

## Run the notebook

The saved plots and results can be viewed in the Jupyter notebook on GitHub. To rerun the analysis locally, use Python 3.12 and allow at least 4 GB of free disk space for the data and generated files.

1. Clone the repository and create a virtual environment.

   ```bash
   git clone https://github.com/ChristineFJT/Pneumonia_Classification.git
   cd Pneumonia_Classification
   python -m venv .venv
   ```

2. Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

3. Install the dependencies and start JupyterLab.

   ```bash
   python -m pip install -r requirement.txt jupyterlab
   python -m jupyterlab
   ```

4. Open the project’s `.ipynb` file and select **Run All**. The notebook runs on CPU. The first run downloads the Kaggle archive (`data.zip`, about 2.3 GB) and the [pretrained VGG16 weights](https://storage.googleapis.com/tensorflow/keras-applications/vgg16/vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5) (`vgg.h5`, about 57 MB).

If the Kaggle download fails, download [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) manually. Save the archive beside the notebook as `data.zip` and leave it compressed.

## Dataset and preprocessing

The supplied training, validation and test folders were retained. Of the 5,856 JPEG images loaded, 32 duplicate copies were removed by comparing SHA-256 hashes of the greyscale pixels before resizing. No identical images were found across splits. Patient-level separation could not be verified.

| Split | Normal (0) | Pneumonia (1) | Total |
|---|---:|---:|---:|
| Training | 1,340 | 3,850 | 5,190 |
| Validation | 8 | 8 | 16 |
| Test | 231 | 387 | 618 |
| **Total** | **1,579** | **4,245** | **5,824** |

Each image was resized to 64 × 64 pixels. For the first two models, the 4,096 pixel values were scaled to the range 0–1. For VGG16, the greyscale image was repeated across three channels and the ImageNet channel means were subtracted. The pretrained layers through `block4_conv3` were frozen, and the resulting feature maps were averaged to obtain 512 features per image.

## Explaining the predictions

Grad-CAM and occlusion sensitivity were applied to the same four VGG16 cases. One example was selected from each outcome group by taking the middle pneumonia score within that group.

- **Grad-CAM** highlights regions that supported a pneumonia prediction. Yellow indicates the strongest positive response within each image.
- **Occlusion sensitivity** measures how the score changed when each 8 × 8 patch was covered. Red indicates that the score fell after masking, blue indicates that it rose, and white indicates little change.

In one normal image, the pneumonia score fell from 0.9555 to 0.0107 when a lower-central patch was covered. In a missed pneumonia case, the score rose from 0.4013 to 0.9764 when part of the left edge was covered. The maps were scaled separately for each image, so colour intensity cannot be compared directly across cases.

## Reproducibility and outputs

The saved results were produced with Python 3.11.18. Exact library versions were not recorded in that run. The versions in [requirement.txt](requirement.txt) provide a separate Python 3.12 setup. Results and selected examples may vary across environments. Seed 42 was used for PyTorch and Random Forest.

| File | Contents |
|---|---|
| [manifest.csv](manifest.csv) | One row per retained image, with its split, filename, binary label, original width and height, and pixel hash |
| `predictions.csv` | Test labels and pneumonia scores for all three classifiers |
| `Pixel_LR.joblib`, `Forest.joblib`, `VGG16_LR.joblib` | Fitted classifiers. The VGG16 feature extractor also requires `vgg.h5`. |
| `metrics.png`, `examples.png` | Model comparison and sample X-rays |
| `cam.png`, `mask.png` | Grad-CAM and occlusion maps |

The manifest is regenerated from the archive on each run. Use `git diff -- manifest.csv` to check whether the image list or split has changed.

## Limitations

The validation set contained only 16 images. VGG16 correctly identified 384 of 387 pneumonia cases but flagged 113 of 231 normal images. The highlighted areas were not verified by a radiologist, and the occlusion results varied with the masking colour. This project is for educational use and has not been validated for clinical diagnosis or triage.
