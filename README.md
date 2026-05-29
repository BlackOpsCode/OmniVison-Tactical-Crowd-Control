# Tactical Crowd Telemetry & Edge Security Pipeline 🚀

A high-performance, modular Computer Vision pipeline designed for real-time public safety monitoring, crowd dynamic analysis, and automated threat detection on edge devices. 

By decoupling deep learning inference from spatial analytics, this system calculates real-time human kinematics, detects crowd anomalies (such as stampedes or localized agitation), and manages localized safety threats with an ultra-low performance overhead.

---

## 🛠️ System Architecture

Unlike standard monolithic CV scripts, this repository is engineered following **SOLID design principles**, completely separating concerns into four standalone execution layers:

* **`detector.py`**: Handles hardware-accelerated deep learning object detection using YOLO architectures.
* **`tracker.py`**: A pure geometric and kinematic engine that manages unique target IDs using Euclidean distance assignment and logs historical trajectory heatmaps.
* **`analytics_manager.py`**: The statistical brain of the system. It processes raw kinematic matrices using vector quadrature and angular standard deviation to identify crowd behavior anomalies.
* **`ui_manager.py`**: An independent rendering layer optimizing user experience via dropped-shadow text arrays and throttled UI refresh windows to eliminate visual flickering.

---

## ⚡ Key Technical Features

* **Dynamic AI Brain Scalability**: Features an automated hardware profiles selector (`NANO` to `XTRA`) inside `config.py`. The pipeline dynamically recalculates the exact network input size (`IMG_SIZE`), confidence thresholds, and frame-skipping index based on the chosen model architecture.
* **Physical Kinematics Conversion**: Translates raw 2D pixel displacement over delta time ($dt$) into real-world physical metric velocity vectors ($m/s$).
* **Quadrature Behavior Classification**: Uses group vector dispersion ($\sigma_{\theta}$) to mathematically differentiate between a **Mass Stampede** (orderly, parallel high-velocity vectors) and **Crowd Agitation/Fights** (chaotic, overlapping high-velocity vectors).
* **Edge Hardware Optimization**: Implements intelligent frame-skipping alongside an Exponential Moving Average (EMA) dampening filter to deliver a highly fluid visual HUD risk gauge on resource-constrained setups (e.g., 6GB VRAM GPUs).
* **Contextual Loitering Detection**: Monitors spatial idle times for individuals detached from physical assets (e.g., unattended bags) to flag secondary security vulnerabilities.

---

## 🚀 Getting Started

### 1. Installation

Clone the repository and install the production dependencies inside your virtual environment:

```bash
# Clone the repository
git clone [https://github.com/yourusername/crowdguard-ai.git](https://github.com/yourusername/crowdguard-ai.git)
cd crowdguard-ai

# Activate your virtual environment (e.g., ai_env)
source ai_env/bin/activate

# Install required dependencies
pip install -r requirements.txt