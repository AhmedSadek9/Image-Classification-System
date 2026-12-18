# Flora AI — Petals to the Metal

A local Streamlit inference and evaluation demo for the 104-class flower classification project at Alexandria National University.

## Installation on Windows

Extract the archive so that `Flower_GUI_V2` is a direct child of `Final Project`, alongside `Shared_Data_Pipeline`, `CNN_Ensemble`, and the individual model directories. No model weights or raw data are duplicated in this archive.

From the project root in the working CNN environment (PyTorch 2.5.1+cu121 / torchvision 0.20.1+cu121 was used in the original benchmark):

```powershell
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python -m pip install -r ".\Flower_GUI_V2\requirements.txt"
python ".\Flower_GUI_V2\smoke_test.py"
Set-Location ".\Flower_GUI_V2"
python -m streamlit run app.py
```

The interface normally opens at http://localhost:8501. Press Ctrl+C in the terminal to stop it. Do not reinstall PyTorch or install the merged root requirements merely to run this app. If the smoke test fails, preserve its error message and check the existing selected checkpoint paths. No training is needed.

## Features

- Image explorer: upload a photograph or select a known test example, choose one of four trained CNNs or the weighted ensemble, and view the top five flower labels, probability scores and live processing time. Compare all CNNs produces individual and ensemble results.
- Batch prediction: up to 30 images, with a downloadable CSV and per-file error reporting.
- Model results: original held-out accuracy/macro F1 and separately labeled standardized CNN benchmark. Qwen-VL's recorded results appear here; it is not loaded for interactive predictions.
- System check: file presence, runtime, and optional strict checkpoint loading.

## Inference contract

Architectures, selected checkpoint paths, model epoch checks, input sizes, ImageNet preprocessing, and soft-voting weights follow the team's executed CNN_Inference_Benchmark notebook. The VGG16 and ResNet50 original checkpoint SHA-256 hashes are checked before loading. The shared canonical class mapping is used without alphabetical sorting and its stored fingerprint is checked when configuration is present. Model weights are loaded with weights_only=True, strict=True, eval(), and inference_mode(). No downloads, training, hyperparameter changes, or test-set evaluation loops are performed by the GUI.

The GUI uses the original GoogLeNet selected model, not the supplemental weight-decay experiment. The 35/25/30/10% ensemble weights remain unchanged. All four CNNs use FP32 with the existing shared transforms. CustomCNN inputs are 160×160; VGG16, ResNet50 and GoogLeNet inputs are 224×224. The benchmarked ResNet50 is the final actual-sized best_model.pt, not the LFS pointers.

Live latency includes tensor preprocessing, transfers, forward, softmax, output transfer, voting and ranking; it excludes image decoding, initial model loading and UI rendering. It is not comparable to the offline batch-16 benchmark. Probability scores are not calibrated confidence or proof of botanical accuracy. Images outside the known classes can still be assigned a flower label.

## Testing and limitations

Run `python -m unittest discover -s Flower_GUI_V2/tests` from project root for lightweight probability, image decoding, and file contract tests. Run `python Flower_GUI_V2/smoke_test.py` on the actual Windows project to check the saved checkpoints and perform one real prediction. The package includes no trained weights, data, or library environment. The dashboard uses transcribed frozen results from Final_Master_README_2026-12-17_Updated.md; the one-image CustomCNN discrepancy between original evaluation and later benchmark is preserved. Real model inference depends on the user's local files and compatible runtime.

## Version 2

Install this version alongside the working V1 folder; no original files are overwritten.
Run from the project root:

```powershell
cd ".\Flower_GUI_V2"
python -m streamlit run app.py --server.port 8502
```

The four verified CNN inference paths remain byte-identical to V1. The updated interface adds improved styling and grouped accuracy/F1 and latency charts (no stacking). The Qwen-VL evaluation page reads the original saved 3,712 test predictions from `Hana_QwenVL/results/qwen_vl/test/test_predictions.csv`, checks ground truth against the shared manifest and verifies the recorded counts. It displays real saved labels, raw text responses and timing, not live inference or invented confidence. Live Qwen requires a separate compatible environment and cached model weights; it is deliberately not installed or loaded here.
