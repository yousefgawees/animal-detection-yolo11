# Animal Detection with YOLO11s

An object detection pipeline that finds animals in photos and classifies them into **80 species and groups**. It covers the full workflow: data validation, training, evaluation, a traditional ML baseline, a deployment package and a monitoring simulation.

Built individually for a university Software Engineering for AI-Enabled Systems course.

## Results

Measured on the held-out test set of 6,505 images:

| Metric | Value |
| --- | --- |
| mAP50 | 0.620 |
| mAP50-95 | 0.532 |
| Precision / recall | 0.623 / 0.616 |

Training stopped at epoch 29 of a planned 50 because the free GPU quota ran out, and validation mAP was still rising. The best saved checkpoint was evaluated.

![Training curves](assets/training_curves.png)

**Compared with a traditional HOG + SVM baseline** on the same held-out images:

| Task | HOG + SVM | YOLO11s |
| --- | --- | --- |
| Recognition accuracy (927 cropped animals) | 6.4% | 63.4% |
| Detection precision (100 images, IoU ≥ 0.5) | 0.059 | 0.767 |
| Detection recall (100 images, IoU ≥ 0.5) | 0.246 | 0.839 |

The SVM was trained on a small sample of at most 40 crops per class, so this is a reference point and not a tuned competitor.

![Baseline comparison](assets/baseline_comparison.png)

**Robustness:** the top prediction stayed the same for 90.7% of 150 images after a horizontal flip.

**Monitoring:** in a simulation of 300 requests, alerts on falling confidence and missing detections fired 17 and 27 requests after image quality was degraded, with no false alarms beforehand.

![Monitoring dashboard](assets/monitoring_dashboard.png)

## Known weaknesses

- Rare or tiny classes perform poorly. Turtle scores 0.005 mAP50-95 and Goldfish 0.025, against 0.905 for Eagle.
- Look-alike classes are confused, such as Shark with Fish and Tortoise with Sea turtle.

## Tech

Python, PyTorch, Ultralytics YOLO11, OpenCV, scikit-learn, scikit-image, pandas, Matplotlib, Gradio, Docker, Google Colab (Tesla T4).

## How to run

**Train and evaluate**

1. Open `animal_detection_yolo11.ipynb` in Google Colab and select a T4 GPU runtime.
2. Create a Kaggle API token and upload `kaggle.json` when the notebook asks for it. Never commit this file.
3. Run the cells in order. Results and checkpoints are saved to your Google Drive under `Animal_Detection_Project/`.

The notebook downloads the [Animals Detection Images Dataset](https://www.kaggle.com/datasets/antoreepjana/animals-detection-images-dataset) (about 9 GB). It was run over several Colab sessions, so some later cells remount Drive and rebuild only the test split.

**Run the web demo**

The trained weights are not in this repository. Train the model first, then copy `best.pt` into `deployment/`.

```bash
cd deployment
pip install -r requirements.txt
python app.py        # http://localhost:7860
```

Or with Docker:

```bash
docker build -t animal-detector .
docker run -p 7860:7860 animal-detector
```

The `detect()` function was tested in Colab. The Gradio interface and Docker image were prepared but not launched during the project, so treat them as untested.

## Project structure

```text
animal_detection_yolo11.ipynb   full pipeline with recorded results
deployment/                     detector, Gradio app, monitoring, Dockerfile
assets/                         charts used in this README
```

Outputs showing dataset photos were removed from the notebook. Run it to regenerate them.
