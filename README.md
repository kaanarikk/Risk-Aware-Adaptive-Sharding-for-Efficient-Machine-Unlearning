# Risk-Aware-Adaptive-Sharding-for-Efficient-Machine-Unlearning

# Risk-Aware Adaptive Sharding for Efficient Machine Unlearning

Machine unlearning has emerged as a critical capability for modern machine learning systems to comply with data protection regulations and user privacy rights. This repository contains code and experiments for our proposed **Risk-Aware Adaptive Sharding Framework**, which enables efficient, localized model updates without full retraining.

The core idea is to dynamically shard the training dataset based on **risk heterogeneity** and **unlearning request patterns**, allowing selective removal of datapoints with minimal computational overhead. Our method employs multi-objective optimization that balances:

- ✅ Unlearning completeness  
- ✅ Model utility preservation  
- ✅ Computational efficiency  

Across all datasets, the proposed framework achieves **up to 93% reduction in unlearning cost** while keeping model accuracy **within 0.2%** of the original performance.

---

## ✅ Key Features

✔ Dynamic sharding based on risk quantification  
✔ Localized model retraining instead of global retraining  
✔ Multi-objective optimization for accuracy vs. overhead  
✔ Scalable to large datasets and high unlearning request volume  
✔ Modular PyTorch implementation

---

## 📁 Repository Structure

