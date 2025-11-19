# Automated Visual Defect Detection — Beginner Version

This repository contains code and a small example pipeline for training and running a 6-class surface-defect classifier using the NEU-DET dataset.

**Project goal:** classify steel surface defects into six categories (crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches) and provide a simple Streamlit demo for inference.

**Contents:**
- `neu_6class_classification.ipynb` — training notebook (Keras + small CNN; step-by-step).
- `NEU-DET/` — dataset folder (expected layout described below).
- `neu_multi_class_best.h5` — example saved Keras model (best checkpoint after training).
- `main.py` — Streamlit app entry (run with `streamlit run main.py`).
- `organize_images.py` — alternative Streamlit demo for uploading/testing images.
- `requirement.txt` — Python dependencies.

**Dataset structure (expected)**
Place your dataset under `NEU-DET` so the notebook and scripts find it automatically:

```
NEU-DET/
  train/
    images/
      crazing/...
      inclusion/...
      patches/...
      pitted_surface/...
      rolled-in_scale/...
      scratches/...
    annotations/  (optional — included for reference)
  validation/
    images/
    annotations/
```

If your folders differ, update the `train_dir` and `val_dir` variables in `neu_6class_classification.ipynb`.

**Quick start**

1. Create a Python environment and install requirements:

```powershell
python -m venv .venv
; .\.venv\Scripts\Activate.ps1
; pip install -r requirement.txt
```

2. Run the training notebook:

```powershell
# Start Jupyter Notebook/Lab and open the notebook
jupyter notebook neu_6class_classification.ipynb
```

The notebook will:
- check dataset counts
- create `ImageDataGenerator` train/validation generators
- build a small CNN and save the best weights to `neu_multi_class_best.h5`

3. Run the Streamlit demo (inference):

```powershell
streamlit run main.py
# or try the alternative UI
streamlit run organize_images.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`) to use the web interface.

**Files of interest**
- `neu_6class_classification.ipynb`: training flow and evaluation (confusion matrix, classification report).
- `neu_multi_class_best.h5`: saved Keras model used by the demo apps. If you retrain, replace or point the app to your new model.
- `NEU-DET/train/images` and `NEU-DET/validation/images`: class-folders expected by the notebook's `flow_from_directory`.

**Dependencies**
- See `requirement.txt` for a minimal list (TensorFlow, OpenCV, numpy, scikit-learn, matplotlib, seaborn, streamlit).

**Tips & next steps**
- For better accuracy, try transfer learning (e.g., `MobileNetV2`, `EfficientNet`) inside the notebook.
- Increase `IMG_SIZE` and `EPOCHS` if you have a GPU.
- If classes are imbalanced, use class weights or oversample smaller classes.
- Use `ModelCheckpoint` to save the best weights (already in the notebook).

**Troubleshooting**
- If the notebook reports missing paths, verify `train_dir` and `val_dir` absolute paths.
- If Streamlit can't find the model, point the path inside `main.py` or `organize_images.py` to your `.h5` file.

---
Last updated: November 19, 2025
