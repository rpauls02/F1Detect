import os
import cv2
import time
from ultralytics import YOLO

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
RUNS_DIR = os.path.join(BASE_DIR, 'runs')
DATASET_DIR = os.path.join(BASE_DIR, 'dataset', 'test')
RESULTS_DIR = os.path.join(BASE_DIR, 'results_')

TRAIN_RUNS = os.path.join(RUNS_DIR, 'training')
DATA_YAML = os.path.join(BASE_DIR, 'dataset', 'data.yaml')
METRICS_DIR = os.path.join(RESULTS_DIR, 'metrics', 'iter100')

SYN_TEST_IMG_DIR = os.path.join(DATASET_DIR, 'synthetic', 'image')
SYN_TEST_CLIPS_DIR = os.path.join(DATASET_DIR, 'synthetic', 'video')
SYN_RESULTS_DIR = os.path.join(RESULTS_DIR, 'synthetic', 'iter100')
SYN_IMG_RESULTS_DIR = os.path.join(SYN_RESULTS_DIR, 'image')
SYN_CLIPS_RESULTS_DIR = os.path.join(SYN_RESULTS_DIR, 'video')

REAL_TEST_IMG_DIR = os.path.join(DATASET_DIR, 'real', 'image', 'cropped')
REAL_TEST_CLIPS_DIR = os.path.join(DATASET_DIR, 'real', 'video')
REAL_RESULTS_DIR = os.path.join(RESULTS_DIR, 'real', 'iter100')
REAL_IMG_RESULTS_DIR = os.path.join(REAL_RESULTS_DIR, 'image')
REAL_CLIPS_RESULTS_DIR = os.path.join(REAL_RESULTS_DIR, 'video')

def run_inference_on_image(model, image_path, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    image = cv2.imread(image_path)
    results = model.predict(image, verbose=True, device="cuda")

    confs = results[0].boxes.conf.cpu().numpy().tolist() if results[0].boxes is not None else []
    stats = {
        'file': os.path.basename(image_path),
        'detections': len(confs),
        'confidences': confs,
        'speed': results[0].speed,  # ms: preprocess, inference, postprocess
    }

    for result in results:
        annotated_image = result.plot()
        filename = os.path.basename(image_path)
        save_path = os.path.join(save_dir, filename)
        cv2.imwrite(save_path, annotated_image)

    return stats

def run_inference_on_video(model, video_source, save_dir):
    import numpy as np

    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Unable to open video {video_source}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    original_shape = (width, height)

    filename = os.path.basename(video_source)
    save_path = os.path.join(save_dir, filename)
    out = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, original_shape)

    preprocess_times = []
    inference_times = []
    nms_times = []
    frame_times = []
    det_counts = []
    det_confs = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_frame = time.time()
        start_preprocess = time.time()
        input_frame = frame.copy()
        end_preprocess = time.time()

        start_inference = time.time()
        results = model.predict(source=input_frame, verbose=True, device="cuda")
        end_inference = time.time()

        start_nms = time.time()
        result = results[0]
        annotated_frame = result.plot()
        end_nms = time.time()

        out.write(annotated_frame)
        frame_times.append(time.time() - start_frame)

        if result.boxes is not None:
            confs = result.boxes.conf.cpu().numpy().tolist()
        else:
            confs = []
        det_counts.append(len(confs))
        det_confs.extend(confs)

        preprocess_times.append(end_preprocess - start_preprocess)
        inference_times.append(end_inference - start_inference)
        nms_times.append(end_nms - start_nms)

    cap.release()
    out.release()

    print(f"Saved video result in {save_path}")

    # Save timings
    timing_save_path = os.path.join(save_dir, filename.replace('.mp4', '_timing.txt'))
    with open(timing_save_path, 'w', encoding='utf-8') as f:
        f.write(f"Video: {filename}\n")
        f.write(f"Frames processed: {len(preprocess_times)}\n\n")

        f.write(f"Average Preprocessing Time per Frame: {np.mean(preprocess_times)*1000:.3f} ms\n")
        f.write(f"Average Inference Time per Frame: {np.mean(inference_times)*1000:.3f} ms\n")
        f.write(f"Average NMS/Postprocess Time per Frame: {np.mean(nms_times)*1000:.3f} ms\n")
        if frame_times:
            f.write(f"Average End-to-End Time per Frame: {np.mean(frame_times)*1000:.3f} ms\n")
            f.write(f"Throughput: {1.0/np.mean(frame_times):.2f} FPS (source: {fps:.2f} FPS)\n\n")
            f.write(f"Frames with >=1 detection: {sum(c > 0 for c in det_counts)}/{len(det_counts)} "
                    f"({100*np.mean([c > 0 for c in det_counts]):.1f}%)\n")
            f.write(f"Average Detections per Frame: {np.mean(det_counts):.3f}\n")
            f.write(f"Mean Detection Confidence: {np.mean(det_confs) if det_confs else 0:.3f}\n")

    print(f"Saved timing results in {timing_save_path}")

def evaluate_model(model, split='val', save_dir=METRICS_DIR):
    """Compute accuracy metrics on a labeled split (test images are unlabeled)."""
    os.makedirs(save_dir, exist_ok=True)
    metrics = model.val(data=DATA_YAML, split=split, device="cuda", plots=True,
                        project=save_dir, name=split, exist_ok=True)

    p, r = metrics.box.mp, metrics.box.mr
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    summary = {
        'Precision': p,
        'Recall': r,
        'F1': f1,
        'mAP@50': metrics.box.map50,
        'mAP@75': metrics.box.map75,
        'mAP@50-95': metrics.box.map,
    }

    save_path = os.path.join(save_dir, f'{split}_metrics.txt')
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(f"Split: {split}\n")
        for k, v in summary.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("\nSpeed (ms/img): " + ", ".join(f"{k}={v:.2f}" for k, v in metrics.speed.items()) + "\n")

    print(f"Saved {split} metrics in {save_path}")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}")
    return summary

def save_image_stats(all_stats, save_dir, conf_thresholds=(0.25, 0.5, 0.75)):
    """Summarize detection stats for unlabeled test images."""
    import numpy as np

    if not all_stats:
        return
    os.makedirs(save_dir, exist_ok=True)
    counts = [s['detections'] for s in all_stats]
    confs = [c for s in all_stats for c in s['confidences']]
    total_ms = [sum(s['speed'].values()) for s in all_stats]

    save_path = os.path.join(save_dir, 'image_metrics.txt')
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(f"Images processed: {len(all_stats)}\n")
        f.write(f"Images with >=1 detection: {sum(c > 0 for c in counts)} "
                f"({100*np.mean([c > 0 for c in counts]):.1f}%)\n")
        f.write(f"Total detections: {sum(counts)}\n")
        f.write(f"Average detections per image: {np.mean(counts):.3f}\n")
        if confs:
            f.write(f"Mean confidence: {np.mean(confs):.3f} (min {np.min(confs):.3f}, max {np.max(confs):.3f})\n")
            for t in conf_thresholds:
                f.write(f"Detections with conf >= {t}: {sum(c >= t for c in confs)}\n")
        for key in ('preprocess', 'inference', 'postprocess'):
            f.write(f"Average {key} time: {np.mean([s['speed'][key] for s in all_stats]):.3f} ms\n")
        f.write(f"Average total time: {np.mean(total_ms):.3f} ms ({1000/np.mean(total_ms):.2f} FPS)\n\n")
        f.write("Per-image:\n")
        for s in all_stats:
            mc = np.mean(s['confidences']) if s['confidences'] else 0
            f.write(f"  {s['file']}: {s['detections']} detections, mean conf {mc:.3f}\n")

    print(f"Saved image metrics in {save_path}")

def main():
    # Load best model
    model_path = os.path.join(TRAIN_RUNS, 'iter100', 'train', 'weights', 'best.pt')
    model = YOLO(model_path)

    print("\nEvaluating accuracy metrics on labeled validation split...\n")
    evaluate_model(model, split='val')

    print("\nRunning inference on real test image data...\n")
    stats = []
    for filename in os.listdir(REAL_TEST_IMG_DIR):
        if filename.lower().endswith('.jpg'):
            image_path = os.path.join(REAL_TEST_IMG_DIR, filename)
            print(f"Image: {filename}")
            stats.append(run_inference_on_image(model, image_path, REAL_IMG_RESULTS_DIR))
    save_image_stats(stats, REAL_IMG_RESULTS_DIR)

    print("\nRunning inference on synthetic test image data...\n")
    stats = []
    for filename in os.listdir(SYN_TEST_IMG_DIR):
        if filename.lower().endswith('.jpg'):
            image_path = os.path.join(SYN_TEST_IMG_DIR, filename)
            print(f"Image: {filename}")
            stats.append(run_inference_on_image(model, image_path, SYN_IMG_RESULTS_DIR))
    save_image_stats(stats, SYN_IMG_RESULTS_DIR)

    print("\nRunning inference on real test video data...\n")
    for filename in os.listdir(REAL_TEST_CLIPS_DIR):
        if filename.lower().endswith('.mp4'):
            video_path = os.path.join(REAL_TEST_CLIPS_DIR, filename)
            print(f"Video: {filename}")
            run_inference_on_video(model, video_path, REAL_CLIPS_RESULTS_DIR)

    print("\nRunning inference on synthetic test video data...\n")
    for filename in os.listdir(SYN_TEST_CLIPS_DIR):
        if filename.lower().endswith('.mp4'):
            video_path = os.path.join(SYN_TEST_CLIPS_DIR, filename)
            print(f"Video: {filename}")
            run_inference_on_video(model, video_path, SYN_CLIPS_RESULTS_DIR)
    

if __name__ == "__main__":
    main()