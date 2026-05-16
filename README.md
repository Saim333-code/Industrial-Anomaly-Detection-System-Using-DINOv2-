# General Anomaly Detection Project

A comprehensive anomaly detection system using DINOv2 features and a cross-patch discriminator.

## Project Structure

```
GeneralAD_Project/
│
├── raw_dataset/                     # Raw collected dataset
│   ├── train/normal/
│   ├── val/normal/
│   └── test/{normal, anomaly}/
│
├── dataset_clean/                   # Preprocessed dataset (Phase 1-A)
│   ├── train/normal/
│   ├── val/normal/
│   └── test/{normal, anomaly}/
│
├── features/                        # DINOv2 feature extraction output (Phase 1-B)
│   ├── train/
│   ├── val/
│   └── test/
│
├── configs/
│   ├── model_config.json            # DINOv2 model + patch params
│   └── train_config.json            # Training hyperparameters
│
├── checkpoints/                     # Saved discriminator models
│   ├── best_model.pth
│   └── latest.pth
│
├── logs/                            # Training & evaluation logs
│   ├── tensorboard/
│   └── eval/
│
├── results/                         # Evaluation artifacts
│   ├── heatmaps/
│   ├── overlays/
│   └── metrics.json
│
└── code/
    ├── phase1/                      # Preprocessing & Feature Extraction
    │   ├── preprocess_dataset.py
    │   ├── verify_dataset.py
    │   └── extract_features_dinov2.py
    │
    ├── phase2/                      # Self-supervised Anomaly Generation
    │   ├── sag.py
    │   └── sag_visualize.ipynb
    │
    ├── phase3/                      # Discriminator Model
    │   ├── discriminator.py
    │   └── dataset_loader.py
    │
    ├── phase4/                      # Training
    │   ├── train.py
    │   └── loss_functions.py
    │
    ├── phase5/                      # Evaluation
    │   ├── eval.py
    │   ├── heatmap_utils.py
    │   └── generate_report.py
    │
    ├── phase6/                      # Inference
    │   ├── infer.py
    │   └── export_model.py
    │
    ├── backend/                     # FastAPI Backend
    │   ├── main.py
    │   ├── model_loader.py
    │   └── utils/
    │
    └── frontend/                    # Streamlit GUI
        ├── app.py
        └── ui_components.py
```

## Installation

### Requirements

Install all dependencies using:

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install torch torchvision
pip install transformers
pip install pillow
pip install numpy
pip install scikit-learn
pip install matplotlib
pip install tqdm
pip install fastapi uvicorn
pip install streamlit
pip install requests
pip install imagehash
pip install plotly
pip install tensorboard
```

## Usage

### Phase 1: Preprocessing & Feature Extraction

#### 1-A: Preprocess Dataset
```bash
python code/phase1/preprocess_dataset.py \
    --input_dir raw_dataset/ \
    --output_dir dataset_clean/ \
    --size 518
```

#### Verify Dataset
```bash
python code/phase1/verify_dataset.py \
    --dataset_dir dataset_clean/
```

#### 1-B: Extract DINOv2 Features
```bash
python code/phase1/extract_features_dinov2.py \
    --input_dir dataset_clean/ \
    --output_dir features/ \
    --model_name dinov2_vitb14 \
    --batch_size 32
```

### Phase 2: Generate Synthetic Anomalies

```bash
python code/phase2/sag.py \
    --features_dir features/train/ \
    --output_dir features/train_synthetic/ \
    --num_anomalies 1000 \
    --patch_mix_ratio 0.3
```

### Phase 3: Training

```bash
python code/phase4/train.py \
    --config configs/train_config.json \
    --model_config configs/model_config.json \
    --features_dir features/ \
    --output_dir checkpoints/
```

### Phase 4: Evaluation

```bash
python code/phase5/eval.py \
    --checkpoint checkpoints/best_model.pth \
    --features_dir features/test/ \
    --output_dir results/ \
    --model_config configs/model_config.json
```

Generate report:
```bash
python code/phase5/generate_report.py \
    --metrics results/metrics.json \
    --output_dir results/
```

### Phase 5: Single Image Inference

```bash
python code/phase6/infer.py \
    --image path/to/image.jpg \
    --checkpoint checkpoints/best_model.pth \
    --model_config configs/model_config.json \
    --output_dir results/inference/
```

### Phase 6: Backend API

Start FastAPI server:
```bash
cd code/backend
python main.py
```

Or with uvicorn:
```bash
uvicorn code.backend.main:app --host 0.0.0.0 --port 8000
```

### Phase 7: Frontend GUI

Start Streamlit app:
```bash
streamlit run code/frontend/app.py
```

## Configuration

### Model Config (`configs/model_config.json`)
- DINOv2 model settings (model name, image size, patch size)
- Feature extraction parameters

### Training Config (`configs/train_config.json`)
- Training hyperparameters (batch size, learning rate, epochs)
- SAG parameters (synthetic anomaly generation)
- Loss function weights
- Early stopping settings

## Model Architecture

1. **Feature Extraction**: DINOv2 Vision Transformer extracts patch-level features
2. **Discriminator**: Cross-patch attention network classifies patches as normal/anomalous
3. **Output**: Patch-level and image-level anomaly scores

## Results

Evaluation results are saved in `results/`:
- `metrics.json`: AUROC and other metrics
- `heatmaps/`: Pixel-level anomaly heatmaps
- `overlays/`: Heatmaps overlaid on original images
- `evaluation_report.txt`: Comprehensive evaluation report

## API Endpoints

- `GET /`: API information
- `GET /health`: Health check
- `POST /predict`: Upload image for anomaly detection
- `GET /heatmap/{filename}`: Get saved heatmap

## License

[Your License Here]

## Citation

If you use this code, please cite the relevant papers:
- DINOv2: [Paper Reference]
- Your method: [Your Paper Reference]

