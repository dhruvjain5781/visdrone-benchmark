# VisDrone Perception Benchmark: Zero-Shot Foundation Models vs. Fine-Tuned Detection

**How much labeled data do you actually need before fine-tuning beats a zero-shot
foundation model — on a genuinely hard real-world task?**

This project benchmarks object detection and segmentation approaches, from fully
zero-shot to fully supervised, on [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset):
10,209 real drone-camera images across 14 cities, full of small, dense, top-down
objects that are notoriously hard for models pretrained on ground-level photography
(like COCO).

![Benchmark comparison](assets/benchmark_comparison.png)

## Results

| Method | Paradigm | Training data | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLOv8s (COCO-pretrained) | Zero-shot | 0 images | 0.143 | 0.092 |
| Grounding DINO-base | Zero-shot, text-prompted | 0 images | 0.221 | 0.136 |
| YOLOv8s fine-tuned on VisDrone | Supervised | 6,471 images | 0.363* | 0.208* |
| Grounded-SAM (DINO + SAM) | Zero-shot, text-prompted segmentation | 0 images | qualitative** | — |

*The fine-tuned row is scored across all 10 VisDrone classes, a harder and larger
label set than the two zero-shot rows above it (see "A note on fairness" below).

**mAP requires ground-truth masks, and VisDrone only provides bounding boxes — see
"On Grounded-SAM" below for why this is a qualitative result, not a benchmarked one.

### The headline finding

Grounding DINO's zero-shot mAP50 (0.221) is **~55% higher, relative, than YOLOv8's
zero-shot mAP50 (0.143)** on the exact same images and classes, with zero training
on either side. Fine-tuning YOLOv8 on VisDrone's training set for just 20 epochs
(45 minutes on a single free-tier T4 GPU) then more than doubles that: 0.363 mAP50
across the full 10-class label set.

### Per-class breakdown (fine-tuned model)

![Per-class performance](assets/per_class_performance.png)

Large, visually distinct objects (**car: 0.764**, **bus: 0.511**) are detected
reliably. Small or visually ambiguous classes (**bicycle: 0.115**,
**awning-tricycle: 0.133**) remain hard even after fine-tuning — these are genuinely
difficult even for humans to distinguish at drone altitude, and it shows.

## A note on fairness (why the classes don't all match)

COCO — what YOLOv8 and most zero-shot vision-language models are implicitly
calibrated against — has no equivalent class for VisDrone's **van**, **tricycle**,
or **awning-tricycle**. A zero-shot COCO-style model cannot predict these classes
by construction, regardless of how good the model is. To keep the zero-shot
comparison fair, both zero-shot rows above are scored on the 6 VisDrone classes
that *do* have a reasonable COCO equivalent (merging VisDrone's `pedestrian` +
`people` into a single `person` class, since COCO doesn't distinguish them either).
The fine-tuned row has no such constraint and is scored on all 10 classes, so it
is not a perfectly apples-to-apples comparison — it's reported this way rather
than silently normalized, so the comparison stays honest.

## On Grounded-SAM

[Grounded-SAM](https://github.com/IDEA-Research/Grounded-Segment-Anything)
(Grounding DINO's zero-shot boxes fed into SAM as prompts) turns text-prompted
detection into pixel-precise segmentation, with zero training required. VisDrone's
ground truth is bounding boxes only, so there's no mask-level ground truth to
score mask IoU against — rather than force a proxy metric that doesn't really
measure segmentation quality, this is presented as a qualitative capability demo.
See `assets/grounded_sam_demo.png` for example output.

## Repo structure

```
.
├── README.md
├── results/
│   └── benchmark_results.json      # full numeric results incl. per-class AP50
├── assets/
│   ├── benchmark_comparison.png
│   ├── per_class_performance.png
│   └── grounded_sam_demo.png
└── notebooks/
    ├── 01_yolov8_zeroshot.ipynb
    ├── 02_grounding_dino_zeroshot.ipynb
    ├── 03_yolov8_finetune.ipynb
    └── 04_grounded_sam_demo.ipynb
```

## Reproducing this

All experiments were run on a free Google Colab T4 GPU. Dataset:
[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset), Task 1
(Object Detection in Images) — `valset` (0.07GB) for the zero-shot experiments,
`trainset` (1.44GB) added for fine-tuning.

Each notebook in `notebooks/` is self-contained: mount your dataset, run top to
bottom. See inline comments for the VisDrone-category-ID -> YOLO-class-ID mapping
and the COCO/VisDrone class-merging logic used for the zero-shot comparisons.

## What's next

- CLIP zero-shot classification / DINOv2 few-shot k-NN, to fill in the "how much
  data before fine-tuning wins" curve between 0 and 6,471 training examples
- LoRA-adapted CLIP or DINOv2 as an efficient middle ground between zero-shot
  and full fine-tuning
- Formal segmentation evaluation, if/when pixel-level VisDrone annotations
  become available
