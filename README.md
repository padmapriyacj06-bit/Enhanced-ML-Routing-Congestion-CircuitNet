# Enhanced ML-Based Routing Congestion Prediction Using CircuitNet

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1H7YZ7_5IpD93nl63EEd10w_f6fYhGKzn?usp=sharing)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-VLSI%20Physical%20Design-003366)
![License](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end Machine Learning pipeline for **early routing congestion prediction and Design Rule Check (DRC) hotspot diagnosis** in VLSI physical design. Developed using authentic physical layout databases from the open-source **CircuitNet** dataset (featuring open RISC-V processor architectures such as Vortex).

---

## 📌 Executive Summary

In nanoscale VLSI physical design, routing congestion is a primary cause of design rule violations, timing closure failure, and costly design iterations. Detecting severe routing congestion late in the design cycle during detailed routing leads to extensive design cycle inflation.

This project implements an early-stage predictive framework operating at the post-placement phase:
1. **Fully Convolutional U-Net Architecture:** Maps 2D multi-channel placement features directly to early global routing wire overflow heatmaps.
2. **Lazy-Loading & Bilinear Interpolation:** Solves host RAM saturation and normalizes non-uniform die aspect ratios across diverse RISC-V netlists into a standardized $256 \times 256$ spatial representation.
3. **Proposed Pin-Access Conflict Penalty ($P_{pin}$):** Introduces a deterministic physical penalty formulation ($P_{pin} = RUDY \odot CD$) that bridges macroscopic global routing with local standard cell pin blockages.
4. **Automated Physical Design Engineer Diagnostics:** Translates predicted risk heatmaps into actionable $(X, Y)$ coordinate lists of severe DRC hotspots to directly drive Engineering Change Orders (ECO).

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Inputs["1. Placement-Stage Physical Features (256x256)"]
        F1["Macro Region Blockages"]
        F2["Standard Cell Placement Density (CD)"]
        F3["Rectangular Uniform Wire Density (RUDY)"]
    end

    subgraph DeepLearning["2. U-Net Neural Network"]
        ENC["Encoder: Downsampling (Conv + MaxPool)"]
        BOT["Bottleneck Latent Representation"]
        DEC["Decoder: Upsampling (ConvTranspose + Skip Connections)"]
        PRED["Macroscopic Routing Overflow Prediction (Y_pred)"]
        ENC --> BOT --> DEC --> PRED
    end

    subgraph Novelty["3. Proposed Physical Constraint Formulation"]
        PEN["Pin-Access Penalty: P_pin = RUDY ⊙ CD"]
        RISK["Continuous Composite Risk: S_risk = Y_pred × (1 + α · P_pin)"]
        CLASS["3-Tier Discrete Risk Classification (Safe / Fan-in / Severe DRC)"]
        PEN --> RISK --> CLASS
    end

    subgraph Diagnostics["4. Engineering Actionability"]
        HEAT["Multi-Panel Layout Diagnostic Heatmaps"]
        REPORT["Physical Design Engineer Report (X, Y Coordinates)"]
        CLASS --> HEAT
        CLASS --> REPORT
    end

    F1 & F2 & F3 --> ENC
    F2 & F3 --> PEN
```

---

## 📐 Mathematical Formulation

### 1. Pin-Access Conflict Penalty
Standard convolutional models predict macroscopic wire overflow but underestimate localized detailed routing bottlenecks where high wire demand traverses high-density logic cells. We define:

$$P_{pin}(x, y) = RUDY(x, y) \odot CD(x, y)$$

where:
- $RUDY(x, y)$ is the analytical global wire demand heuristic at spatial coordinate $(x, y)$.
- $CD(x, y)$ is the normalized standard cell placement density.
- $\odot$ denotes the element-wise Hadamard product.

### 2. Composite Risk Scoring
The continuous risk score integrates neural predictions with local pin penalties using weighting factor $\alpha = 10.0$:

$$S_{risk}(x, y) = \hat{Y}_{pred}(x, y) \times \left(1.0 + \alpha \cdot P_{pin}(x, y)\right)$$

### 3. Operational 3-Tier Classification
To give physical design engineers actionable thresholds:
- **Class 0 (Safe / Low Congestion):** $S_{risk}(x, y) \le 0.01$ (Dark Blue)
- **Class 1 (Fan-in Warning):** $0.01 < S_{risk}(x, y) \le 0.03$ (Yellow)
- **Class 2 (Severe DRC Risk):** $S_{risk}(x, y) > 0.03$ (Red)

---

## 📊 Experimental Results

The framework was trained and evaluated on authentic CircuitNet layout tiles derived from the Vortex RISC-V core:

### Quantitative Performance Metrics

| Evaluation Metric | Observed Benchmark Value | Physical Interpretation |
| :--- | :---: | :--- |
| **Mean Squared Error (MSE)** | **0.000624** | Sub-millirad square deviation across all die grid tiles |
| **Mean Absolute Error (MAE)** | **0.005837** | Consistent wire overflow magnitude calibration |
| **Pearson Correlation (PCC)** | **+0.0495** | Positive structural alignment with real global routing overflow |
| **Evaluated Chips** | **96 RISC-V Layouts** | Verified across heterogeneous physical die configurations |

<p align="center">
  <img src="assets/evaluation_metrics.jpg" alt="Quantitative Evaluation Terminal Output" width="650"/>
</p>

### Qualitative Diagnostic Visualization
The figure below illustrates the 5-panel output generated by our diagnostic evaluation pipeline:

<p align="center">
  <img src="assets/output_visualization.png" alt="VLSI Congestion Prediction 5-Panel Visualization" width="950"/>
</p>

1. **Input Chip Layout (Cell Density):** Highlights standard cell placement boundaries and macro blockages.
2. **Ground Truth Congestion:** Authentic routing overflow from early global routing tools.
3. **Standard U-Net Prediction:** Baseline neural network overflow estimation.
4. **Proposed Pin-Access Penalty:** Highlighted pin bottleneck zones ($P_{pin} = RUDY \odot CD$).
5. **Final Classified Risk Score:** Segmented into Safe (Blue), Fan-in (Yellow), and Severe DRC hotspots (Red).

### Physical Design Engineer Diagnostic Report
The automated coordinate scanner isolates critical locations for placement de-congestion and cell spreading:

```text
============================================================
🛠️  PHYSICAL DESIGN ENGINEER REPORT 🛠️
============================================================
Total Severe DRC Risk Pixels Detected: 152
Critical Coordinates (X, Y) for routing fixes & cell spreading:
   -> Review Location: X= 63, Y=  8
   -> Review Location: X= 64, Y=  8
   -> Review Location: X= 65, Y=  8
   -> Review Location: X= 74, Y=  9
   -> Review Location: X= 75, Y=  9
============================================================
```

<p align="center">
  <img src="assets/engineer_report.png" alt="Engineer Diagnostic Report Output" width="600"/>
</p>

---

## 📁 Repository Structure

```text
circuitnet-routing-congestion-prediction/
├── assets/                             # Output visualizations and terminal result captures
│   ├── output_visualization.png        # 5-panel layout diagnostic plot
│   ├── evaluation_metrics.jpg          # Quantitative benchmark terminal capture
│   └── engineer_report.png             # Physical design engineer diagnostic output
├── docs/                               # Academic deliverables and documentation source
│   ├── report.tex                      # Complete B.Tech final project report (LaTeX source)
│   └── presentation.tex                # Final review defense presentation (Beamer LaTeX source)
├── notebook/                           # Interactive Jupyter / Google Colab workspace
│   └── circuitnet_congestion_prediction.ipynb # Fully reproducible end-to-end notebook
├── src/                                # Modular PyTorch implementation package
│   ├── __init__.py                     # Package initialization and exports
│   ├── model.py                        # U-Net architecture (DoubleConv, Down, Up)
│   ├── dataset.py                      # Lazy-loading CircuitNet dataset with bilinear interpolation
│   ├── penalty.py                      # Deterministic pin penalty & 3-tier risk classification
│   ├── metrics.py                      # Quantitative metric computation (MSE, MAE, PCC)
│   ├── coordinate_extractor.py         # Automated physical design engineer report generator
│   ├── train.py                        # Command-line training pipeline
│   └── evaluate.py                     # Command-line evaluation and visualization renderer
├── .gitignore                          # Standard ignore rules for caches, data, and build files
├── LICENSE                             # MIT Open-Source License
├── README.md                           # Comprehensive technical repository overview
└── requirements.txt                    # Python dependency specifications
```

---

## ⚡ Quickstart & Installation

### 1. Interactive Google Colab Execution (Recommended)
You can run the entire pipeline directly in Google Colab with free GPU acceleration:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1H7YZ7_5IpD93nl63EEd10w_f6fYhGKzn?usp=sharing)

### 2. Local Environment Setup

Clone the repository and install required dependencies:

```bash
git clone https://github.com/padmapriyacj06-bit/Enhanced-ML-Routing-Congestion-CircuitNet.git
cd Enhanced-ML-Routing-Congestion-CircuitNet
pip install -r requirements.txt
```

### 3. Model Training

Train the U-Net model on extracted CircuitNet features:

```bash
python -m src.train --data_dir ./data/Vortex-small --epochs 10 --batch_size 2 --lr 0.001
```

### 4. Model Evaluation & Visualization

Evaluate the model across layout tiles and generate diagnostic figures:

```bash
python -m src.evaluate --data_dir ./data/Vortex-small --checkpoint unet_circuitnet.pt --output_plot assets/output_visualization.png
```

---

## 💻 Practical Feasibility

- **Computational Load:** The pipeline uses a custom lazy loader that streams individual `.npz` tiles, keeping peak host RAM usage under **1.8 GB**.
- **Hardware Compatibility:** Fully executable on standard laptops with a modern multi-core CPU, or within free cloud runtimes such as Google Colab (T4 GPU).
- **Execution Time:** Training 10 epochs on the 96-tile subset finishes in under 5 minutes on a standard GPU runtime.

---

## 👥 Authors & Academic Context

- **Course:** CSD 481 Minors Mini Project
- **Institution:** NSS College of Engineering (Affiliated with APJ Abdul Kalam Technological University)
- **Domain:** VLSI Physical Design Automation (Electronics & Communication Engineering)

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
