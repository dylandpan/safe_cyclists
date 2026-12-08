# Running CycleVision on a Mac

Everything you need is in this repository: the code, the trained models in `models/`, and the three Varia test clips in `data/varia/`. You don't need to download any datasets or retrain anything.

## 1. Set up the environment (one time)

You need Python 3.12. The project was built on 3.14, but 3.12 is the safest choice for Mac wheels. If you don't have it, run `brew install python@3.12`.

```bash
git clone https://github.com/dylandpan/safe_cyclists.git
cd safe_cyclists
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision        # the normal Mac build; Apple Silicon GPU (MPS) support is included
pip install -r requirements.txt
```

- **Skip the `--index-url .../cu126` line** in `README.md` and `requirements.txt`. That is the NVIDIA CUDA build, and it doesn't exist for Mac.
- **Apple Silicon (M1–M4)** works as shown above.
- **Intel Macs:** current PyTorch no longer ships Intel-Mac wheels. Use `pip install "torch==2.2.2" "torchvision==0.17.2"` and `pip install "numpy<2"`, then edit `torch>=2.4` to `torch` in `requirements.txt` before installing it.
- The first run downloads the RapidOCR models automatically, a few MB.
- **To match the reported numbers exactly,** install `requirements-lock.txt` instead of `requirements.txt`. It pins the versions the results were produced with. If loading `models/distance_gbr*.joblib` warns about the scikit-learn version, install `scikit-learn==1.9.1`.

To check the setup, run `python -m pytest -q`. All 18 tests should pass.

## 2. Run it

```bash
source .venv/bin/activate

# Web demo: upload a clip or image, process it, and view the result at http://127.0.0.1:7860
python app.py

# A video clip (add --device mps on Apple Silicon for the GPU)
python run.py --video data/varia/staines_1080p.mp4 --out outputs/staines --device mps

# A folder of images (the 50 street/web photos task)
python run.py --images my_photos/ --out outputs/photos --device mps

# A quick 5-second test
python run.py --video data/varia/windsor_720p.mp4 --max_seconds 5 --out outputs/test --device mps
```

Each run writes these files to `--out`:
- the annotated video or images;
- `summary.json`;
- an `incidents/` folder with one JSON file, snapshot, plate crop and short clip for each flagged vehicle.

## 3. Tips

- **If `--device mps` throws an error, use `--device cpu`.** Some operations aren't supported on MPS yet. CPU works everywhere; it's just slower.
- **Speed:** a 30 s clip can take several minutes on CPU. Use `--stride 2` (process every 2nd frame) to halve that, or `--max_seconds 10` to try just part of a clip.
- **The web demo (`app.py`) runs on CPU**, because it doesn't take a device option. Use `run.py` for long clips.
- **"Cannot be opened because the developer cannot be verified" pop-ups:** run `xattr -dr com.apple.quarantine .` in the project folder.
- **Results are in `README.md`:** all the numbers for the report (detector mAP, plate AP, OCR, distance, closing speed, Varia results).
- **`PROGRESS.md`** says where the project stands and who owns which remaining task.
- **Not included, to keep the repository small:** the training datasets (BDD100K, plates, KITTI) and the old output folders. They're only needed to retrain, and `README.md` says how to get them.
