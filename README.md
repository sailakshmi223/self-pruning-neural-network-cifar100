# 🧠 Self-Pruning Neural Network — CIFAR-100

> **AI Engineering Intern Case Study · Tredence**  
> Trained on Kaggle GPU (**Tesla T4**)  
> CUDA Version: **12.8**  
> PyTorch Version: **2.10.0+cu128**  
> Dataset: `torchvision.datasets.CIFAR100`

---

## What This Project Does

This project implements a **Self-Pruning Neural Network** — a classifier that learns *what to prune during training*, instead of pruning after training.

Instead of standard fully connected layers, the model uses a custom `PrunableLinear` layer where each weight has a learnable **gate score**.

During training:

```python
gates          = sigmoid(gate_scores)
pruned_weights = weight * gates
output         = F.linear(x, pruned_weights, bias)

Connections with weak gate values become inactive, allowing the model to automatically learn a sparse architecture.

Dataset Information
Property	Value
Dataset	CIFAR-100
Train Samples	50,000
Test Samples	10,000
Classes	100
Image Size	32 × 32 RGB
Environment
Component	Value
Platform	Kaggle Notebook
GPU	Tesla T4
CUDA	12.8
PyTorch	2.10.0+cu128
Model Architecture
Input (B, 3, 32, 32)
│
├── CNN Backbone
│   ConvBlock(3→64)
│   ConvBlock(64→64)
│   MaxPool
│
│   ConvBlock(64→128)
│   ConvBlock(128→128)
│   MaxPool
│
│   ConvBlock(128→256)
│   ConvBlock(256→256)
│   MaxPool
│
│   AdaptiveAvgPool2d(1,1)
│   Flatten → (B, 256)
│
└── Self-Pruning Head
    PrunableLinear(256 → 512)
    ReLU
    Dropout(0.3)

    PrunableLinear(512 → 100)
    Output logits

Model output shape: torch.Size([4, 100]) ✓
Total parameters: 1,328,932

Loss Function
Total Loss = CrossEntropyLoss + λ × SparsityLoss

Where:

SparsityLoss = sum(sigmoid(gate_scores)) across all gated layers

The regularization term encourages unnecessary connections to shrink toward zero.

Final Results
───────────────────────────────────────────────────────────────────────────
    Lambda |   Accuracy |   Sparsity |   Active W |   Pruned W |   Time
───────────────────────────────────────────────────────────────────────────
    0.0001 |    55.62%  |    43.22%  |    51,751  |    39,385  | 341.7s
    0.0010 |    56.20%  |    44.91%  |    50,203  |    40,933  | 336.5s
    0.0100 |    55.63%  |    44.53%  |    50,556  |    40,580  | 342.7s
───────────────────────────────────────────────────────────────────────────
Interpretation
Best accuracy was achieved at λ = 0.001
Around 44% weights were pruned automatically
Model maintained good performance despite significant sparsity
Shows dynamic pruning can reduce parameters during training
Why This Matters

Self-pruning models are useful for:

Faster inference
Lower memory usage
Smaller deployment size
Efficient edge AI systems
Practical production optimization
Project Structure
self_pruning_nn/
├── main.py
├── model.py
├── train.py
├── utils.py
├── kaggle_notebook.ipynb
├── README.md
├── report.md
├── requirements.txt
└── checkpoints/
Run on Kaggle
Open Kaggle Notebook
Enable GPU (Tesla T4)
Run notebook cells
CIFAR-100 downloads automatically
Run Locally
pip install -r requirements.txt
python main.py
Key Features
Custom PyTorch layer
Learnable pruning gates
End-to-end gradient optimization
Checkpoint saving
Progress bars
Logging
GPU optimized training
Author

AI Engineering Intern Candidate
Case Study Submission — Tredence
Platform: Kaggle Notebook GPU
