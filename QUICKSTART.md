# Quick Start Guide

Follow these steps in order to run the complete pipeline.

## Step 1: Preprocess Dataset (Phase 1-A)

Clean and preprocess your raw dataset:

```bash
python code/phase1/preprocess_dataset.py \
    --input_dir raw_dataset/ \
    --output_dir dataset_clean/ \
    --size 518
```

This will:
- Remove corrupted images
- Remove duplicates (exact and perceptual)
- Resize all images to 518x518
- Apply EXIF rotation
- Save cleaned dataset to `dataset_clean/`

**Expected time**: 10-30 minutes depending on dataset size

---

## Step 2: Verify Dataset (Optional but Recommended)

Check the preprocessed dataset:

```bash
python code/phase1/verify_dataset.py \
    --dataset_dir dataset_clean/
```

This will show:
- Number of images per split/class
- Image size statistics
- File format distribution
- Any errors found

---

## Step 3: Extract DINOv2 Features (Phase 1-B)

Extract patch-level features using DINOv2:

```bash
python code/phase1/extract_features_dinov2.py \
    --input_dir dataset_clean/ \
    --output_dir features/ \
    --model_name dinov2_vitb14 \
    --batch_size 32 \
    --image_size 518
```

**Note**: 
- First run will download DINOv2 model (~330MB for vitb14)
- Use `--batch_size` based on your GPU memory (16, 32, or 64)
- For CPU, use smaller batch size (4-8)

**Expected time**: 30-60 minutes depending on GPU/CPU

---

## Step 4: Generate Synthetic Anomalies (Phase 2)

Generate synthetic anomalies for training:

```bash
python code/phase2/sag.py \
    --features_dir features/train/ \
    --output_dir features/train_synthetic/ \
    --num_anomalies 1000 \
    --patch_mix_ratio 0.3 \
    --noise_level 0.1
```

**Recommended**: Generate 20-50% of your training samples as synthetic anomalies

**Expected time**: 5-15 minutes

---

## Step 5: Train Discriminator (Phase 4)

Train the cross-patch discriminator:

```bash
python code/phase4/train.py \
    --config configs/train_config.json \
    --model_config configs/model_config.json \
    --features_dir features/ \
    --output_dir checkpoints/
```

**Monitor training**:
- Check TensorBoard: `tensorboard --logdir logs/tensorboard`
- Training logs saved to `checkpoints/`
- Best model saved as `checkpoints/best_model.pth`

**Expected time**: 1-4 hours depending on dataset size and epochs

---

## Step 6: Evaluate Model (Phase 5)

Evaluate on test set:

```bash
python code/phase5/eval.py \
    --checkpoint checkpoints/best_model.pth \
    --features_dir features/test/ \
    --output_dir results/ \
    --model_config configs/model_config.json \
    --generate_heatmaps
```

This will:
- Compute AUROC
- Generate heatmaps for all test images
- Create overlays
- Save metrics to `results/metrics.json`

**Generate report**:
```bash
python code/phase5/generate_report.py \
    --metrics results/metrics.json \
    --output_dir results/
```

---

## Step 7: Single Image Inference (Phase 6)

Test on a single image:

```bash
python code/phase6/infer.py \
    --image path/to/your/image.jpg \
    --checkpoint checkpoints/best_model.pth \
    --model_config configs/model_config.json \
    --output_dir results/inference/
```

---

## Step 8: Start Backend API (Optional)

Start the FastAPI server:

```bash
cd code/backend
python main.py
```

Or with uvicorn:
```bash
uvicorn code.backend.main:app --host 0.0.0.0 --port 8000
```

API will be available at: `http://localhost:8000`

---

## Step 9: Start Frontend GUI (Optional)

Start the Streamlit interface:

```bash
streamlit run code/frontend/app.py
```

GUI will open in your browser automatically.

---

## Troubleshooting

### Out of Memory Errors
- Reduce `--batch_size` in feature extraction (try 16 or 8)
- Reduce `batch_size` in `configs/train_config.json`

### CUDA/GPU Issues
- Check GPU availability: `python -c "import torch; print(torch.cuda.is_available())"`
- Use CPU: Add `--device cpu` to commands

### Missing Files
- Make sure you've completed previous steps
- Check that paths in commands match your directory structure

### Slow Feature Extraction
- Use smaller DINOv2 model: `dinov2_vits14` (smaller, faster)
- Reduce batch size
- Use GPU if available

---

## Next Steps After Training

1. **Analyze Results**: Check `results/metrics.json` for AUROC
2. **Visualize**: Look at heatmaps in `results/heatmaps/`
3. **Fine-tune**: Adjust hyperparameters in `configs/train_config.json`
4. **Export**: Convert to ONNX if needed: `python code/phase6/export_model.py`

