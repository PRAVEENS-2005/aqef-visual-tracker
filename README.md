python3 -c '
import base64
content = """# AQEF — Adaptive Quad-Sensor Energy Field Tracker

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24622125.svg)](https://doi.org/10.5281/zenodo.24622125)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

Licensed under the GNU GPLv3. See the `LICENSE` file for details.

> *Most trackers follow a target. AQEF hunts it back.*

A novel single-object tracker built from first principles — combining four independent sensing modalities into one real-time arbitration system. Recovers from **complete target loss** where standard OpenCV trackers fail permanently.

---

## The Problem This Solves

Standard correlation trackers (MOSSE, CSRT, KCF) are one-shot systems. Once the target is occluded or leaves the frame, they drift, hallucinate, or die. They have no recovery mechanism.

AQEF solves this with a **quad-sensor pipeline** inspired by sensor fusion in robotics — where a lower-confidence signal corrects a higher-level estimator when the primary fails. Same principle. Different domain.

---

## Architecture

~~~text
┌──────────────────────────────────────────────────────────────────────┐
│                           AQEF PIPELINE                              │
│                                                                      │
│  Frame ──► Feature Extraction (Log Compress + Sobel)                 │
│                      │                                               │
│                      ▼                                               │
│         ┌────────────────────────┐                                   │
│         │   FFT Phase Correlator │ ◄── Pristine + Rolling Template   │
│         └────────────┬───────────┘                                   │
│                      │  PSR Score                                    │
│                      ▼                                               │
│         ┌────────────────────────┐                                   │
│         │  Continuous Arbitration│  gamma = σ(PSR - τ)               │
│         │  Model  (gamma gate)   │                                   │
│         └────────────┬───────────┘                                   │
│                      │                                               │
│                      ▼                                               │
│         ┌────────────────────────┐                                   │
│         │  Topological Gate (TDA)│  distractor reject (forces γ=0.1) │
│         └──────┬─────────┬───────┘                                   │
│                │         │                                           │
│          γ ≥ 0.4       γ < 0.4                                       │
│                │         │                                           │
│         FFT LOCKED    ORB-KF FUSION                                  │
│         CoM Gravity   (median keypoint → KF correct)                 │
│         Shape Morph       │                                          │
│                │       BLIND COAST                                   │
│                │       (Kalman momentum + friction)                  │
│                │         │                                          │
│                └────┬────┘                                           │
│                     ▼                                                │
│                OUTPUT bbox                                           │
└──────────────────────────────────────────────────────────────────────┘
~~~

---

## The Four Sensors

| Layer | Method | Role |
| :--- | :--- | :--- |
| **FFT Phase Correlator** | DFT cross-power spectrum + PSR confidence | Primary tracker — fast, frequency-domain lock |
| **ORB-KF Fusion** | ORB keypoints → median location → Kalman correct | Re-acquisition after target loss |
| **4-State Kinematic Kalman Filter** | Constant-velocity state model $(x, y, v_x, v_y)$ | Physics prediction + blind coasting |
| **Topological Data Analysis** | Connected component homology proxy | Distractor rejection when tracker merges onto wrong object |

---

## The Novel Re-Acquisition Method

When the FFT correlator loses confidence (PSR drops below dynamic threshold $\tau$), the system triggers an ORB global search:

1. Detect ORB keypoints across the entire frame.
2. Match against stored target descriptors.
3. Take the **spatial median** of matched keypoint locations — not centroid, not RANSAC homography.
4. Feed that median point directly into the Kalman Filter as a noisy measurement ($R = 50.0 I_2$).
5. Re-seed the FFT correlator from the corrected Kalman position.

**Why median?** It is naturally robust to outlier matches. A handful of false background matches will not corrupt the re-acquisition. This is structurally identical to how a robotics state estimator fuses GPS (low frequency, noisy) with IMU (high frequency, drifts).

---

## Key Engineering Decisions

* **Logarithmic Image Compression ("Digital Sunglasses"):**
  ~~~python
  gray = (np.log1p(gray * 5.0) / np.log1p(5.0)).astype(np.float32)
  ~~~
  Suppresses streetlight glare and specular highlights before feature extraction.

* **Subpixel Parabolic Peak Fitting:**
  1D parabola fit on the FFT response surface eliminates bounding-box jitter at subpixel precision without temporal smoothing lag.

* **Dynamic Tau (Desperation Fix):**
  ~~~python
  dynamic_tau = max(2.0, self.base_tau - (coast_frames * 0.1))
  ~~~
  As coasting duration increases, the acceptance threshold lowers so the tracker can re-lock on a weaker signal rather than coasting indefinitely.

* **2D Sparse Morphing Space:**
  Tests 3–5 aspect-ratio variants per frame to handle non-rigid target deformation (e.g., crouching, standing, spinning) with geometric "anti-spaghetti" clamps to prevent runaway drift.

* **Cubic-Gated Template Learning:**
  ~~~python
  dynamic_lr = self.learning_rate * (gamma ** 3)
  ~~~
  Learning rate is zero when confidence is low ($\gamma \le 0.80$) to prevent template pollution, and accelerates cubically when confidence is high. Updates only the rolling template while keeping the pristine template frozen.

---

## Qualitative Performance

Tested on outdoor skateboarder video footage under variable lighting, partial/complete occlusions, and glare:

| Scenario | Standard CSRT | AQEF |
| :--- | :--- | :--- |
| **Partial occlusion** | Drifts to background | Holds lock via CoM gravity |
| **Complete occlusion (>10 frames)** | Permanently lost | Re-acquires via ORB-KF |
| **High-contrast distractor enters frame** | Merges onto distractor | TDA surgery rejects distractor |
| **Target changes aspect ratio** | Loses lock | Morphing space adapts |
| **Streetlight / glare** | PSR collapses | Log compression suppresses |

---

## Usage

~~~bash
pip install -r requirements.txt
python demo.py --source path/to/video.mp4
~~~

* Pass `--source path/to/video.mp4` (or `--source 0` for live webcam).
* Click and drag to draw a bounding box around the target.
* Press **ENTER** to begin tracking; press **Q** or **ESC** to quit.

**Live Display Overlay:**
* Bounding box (color-coded by active tracker mode)
* Status label (`FFT LOCKED` / `ORB EKF FUSED` / `BLIND COASTING` / `TDA SURGERY`)
* Confidence gate ($\gamma$) and coast frame counter
* Phase-field heatmap (top-right corner) showing real-time FFT response energy

| Color | State | Meaning |
| :--- | :--- | :--- |
| 🟢 **Green** | `FFT LOCKED` | High confidence, primary tracker active |
| 🟣 **Magenta** | `ORB EKF FUSED` | Re-acquiring via global keypoint fusion |
| 🟠 **Orange** | `BLIND COASTING` | Kalman momentum active, awaiting re-lock |
| 🔴 **Red / Gate** | `TDA SURGERY` | Distractor rejected, confidence forced low ($\gamma = 0.10$) |

---

## Related Work

AQEF draws architectural inspiration from:
* **MOSSE** (Bolme et al., 2010) — FFT correlation filter baseline
* **ECO** (Danelljan et al., 2017) — Discriminative correlation with sample memory
* **Kalman & Multi-Sensor Fusion** (Thrun, Burgard, Fox) — Probabilistic state estimation parallel
* **Topological Data Analysis** (Carlsson, 2009) — Connected-component homology proxy for distractor rejection

---

## Citation

If you use AQEF in your research or robotics projects, please cite:

~~~bibtex
@misc{subramani2026aqef,
  author       = {Subramani, Praveen},
  title        = {{AQEF: Adaptive Quad-Sensor Energy Field Tracking with Topological Surgery and Cubic-Gated Recovery}},
  month        = nov,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.24622125},
  url          = {https://doi.org/10.5281/zenodo.24622125}
}
~~~

---

## Author

**Praveen Subramani** — Mechatronics Engineering, Bannari Amman Institute of Technology  
Built as part of an autonomous drone perception and target tracking project.  
[GitHub](https://github.com/PRAVEENS-2005) · [Zenodo Preprint](https://doi.org/10.5281/zenodo.24622125)

> *"Most engineers solve the problem in front of them. This tracker hunts the problem down."*
"""
open("README.md", "w").write(content)
print("README.md written successfully!")
' && git add README.md && git commit -m "docs: format README and add Zenodo DOI citation" && git push
