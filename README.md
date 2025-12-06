# Animal Classifier

Fine-tuned EfficientNetB0 models that distinguish 10 everyday animals and expose the results through a polished Streamlit experience. The notebook walks through data exploration, several transfer-learning baselines (ResNet50, MobileNetV2, EfficientNetB0), and exports the best-performing weights. The `demo.py` app consumes those weights to provide instant in-browser predictions.

## Project layout

| Path | Purpose |
| --- | --- |
| `training.ipynb` | End-to-end training notebook (data prep, augmentation, model experimentation, metric plots, weights export). |
| `efficientnetb0_finetuned_final_weights.h5` | Trained EfficientNetB0 checkpoint that powers the demo. |
| `demo.py` | Streamlit UI that loads the EfficientNetB0 backbone and serves predictions. |
| `requirements.txt` | Minimal runtime dependencies for both the notebook and the app. |
| `test_cat.png`, `test_dog.png` | Sample assets you can use to sanity-check the demo. |

## Supported classes

The project uses the Animals-10 dataset (26,179 images, Italian folder names) and predicts 10 classes: dog, horse, elephant, butterfly, chicken, cat, cow, sheep, spider, squirrel. A small translation dictionary (see `training.ipynb`) maps folder names to English labels so both training logs and the UI remain readable.

## Getting started

1. **Python**: 3.9–3.11 with GPU-enabled TensorFlow 2.10 (matches `requirements.txt`).
2. **Install deps**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # PowerShell
   pip install -r requirements.txt
   ```
3. **Weights**: keep `efficientnetb0_finetuned_final_weights.h5` in the project root, or adjust `WEIGHTS_PATH` inside `demo.py`.

## Training workflow

> The notebook expects the Animals-10 directory structure (10 folders) to be available locally. Update the `train_dir` variable in the first data-loading cell to match your path.

1. **Configure dataset**: In `training.ipynb`, edit the `train_dir` constant so it points to your extracted dataset (e.g., `...\archive_2\raw-img`). The notebook uses `ImageDataGenerator` to stream images and apply on-the-fly augmentation (rotation, flips, zoom, shifts).
2. **Explore data**: Early cells visualize class counts and sample batches to confirm label mappings before heavy training begins.
3. **Model experiments**:
   - *ResNet50*: freeze lower layers, train 15 top blocks + classifier head.
   - *EfficientNetB0*: unfreeze last 40 layers with a LeakyReLU head (best performer).
   - *MobileNetV2*: identical head for comparison.
4. **Monitor metrics**: Each experiment logs loss/accuracy per epoch and saves comparison plots plus checkpoint files.
5. **Export demo weights**: Run the final EfficientNetB0 cell—this writes `efficientnetb0_finetuned_final_weights.h5`, which `demo.py` expects.

### Reported training accuracy

| Model | Best training accuracy | Notes |
| --- | --- | --- |
| ResNet50 | ~0.57 | Baseline after unfreezing 15 layers. |
| EfficientNetB0 | ~0.99 | Final model deployed in the demo. |
| MobileNetV2 | ~0.99 | Slightly lower accuracy than EfficientNetB0, kept for comparison. |

> These numbers are on augmented training data (no held-out validation split in the notebook). For production use, add a validation generator or external benchmark.

## Running the Streamlit demo

1. Activate your environment and make sure the EfficientNet weights file is present.
2. Start the app:
   ```bash
   streamlit run demo.py
   ```
3. Upload any JPG/PNG/WEBP image. The interface shows the top class with confidence, plus a ranked list of all classes.
4. Use the included `test_cat.png` / `test_dog.png` files for quick regression tests after retraining.

### Built-in sample images

| File | Expected top class | Suggested use |
| --- | --- | --- |
| `test_cat.png` | Cat | Upload right after launching Streamlit to confirm the EfficientNet weights loaded (confidence typically >95%). |
| `test_dog.png` | Dog | Follow up with this file to demonstrate multiple consecutive predictions during a live demo. |

Drop either file into the uploader to trigger the gradient title, emoji-enhanced card, and ranked probability list without needing your own assets—handy for demos, regression tests, or onboarding teammates.

### How the app works

- Rebuilds the EfficientNetB0 + dense head architecture from the notebook, then loads the saved weights.
- Normalizes images with the same `preprocess_input` routine used during training to avoid train–test skew.
- Displays top-3 probabilities as progress bars and exposes the full distribution in an expander for debugging.

## Regenerating weights after retraining

1. Finish training in `training.ipynb`.
2. Copy the produced `.h5` file into the project root (or update `WEIGHTS_PATH`).
3. Restart `streamlit run demo.py` so the cached model reloads with the new checkpoint.

## Troubleshooting

- **TensorFlow mismatches**: Use the pinned 2.10 wheels; newer TF builds may not load the exported weights.
- **Out-of-memory while training**: Lower `batch_size` in the notebook or restrict augmentation intensity.
- **Streamlit caching stale weights**: Clear the cache with `streamlit cache clear` or restart the server after swapping checkpoints.

With these pieces in place you can iterate on the notebook, export refreshed EfficientNet weights, and instantly preview performance in the Streamlit UI. Happy experimenting!

