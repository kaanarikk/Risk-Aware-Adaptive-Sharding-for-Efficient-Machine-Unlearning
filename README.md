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

## 📊 Datasets Used

### ✅ 1. Purchase-100 (Membership Inference Benchmark)
- Kaggle: https://www.kaggle.com/datasets/sansuthi/purchase-100  
- GitHub mirror: https://github.com/AshwiniAnand/membership-inference-evaluation  

### ✅ 2. CIFAR-10
- Official site: https://www.cs.toronto.edu/~kriz/cifar.html  
- PyTorch dataset loader: https://pytorch.org/vision/stable/datasets.html#cifar  

### ✅ 3. Adult (Census Income)
- UCI Repository: https://archive.ics.uci.edu/ml/datasets/adult  
- Kaggle mirror: https://www.kaggle.com/datasets/wenruliu/adult-income-dataset  

All datasets are automatically downloaded by the preprocessing scripts on first run.

---

| Dataset      | Accuracy Drop After Unlearning | Computation Reduction |
| ------------ | ------------------------------ | --------------------- |
| Purchase-100 | ~0.2%                          | Up to 93%             |
| CIFAR-10     | ~0.1–0.2%                      | Up to 78%             |
| Adult Income | ~0.2%                          | Up to 81%             |


For questions or collaboration:

Burak Ağgül – burakaggul@subu.edu.tr

Kaan Arık – kaanarik@subu.edu.tr
