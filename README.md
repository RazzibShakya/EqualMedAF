#  EqualMedAF v2 - Activation Function for Imbalanced Medical Image Classification

 ### 🩺 What is EqualMedAF?
EqualMedAF (Equalizing Medical Activation Function) is a novel activation function designed specifically to handle class imbalance in medical image classification. Unlike standard activation functions (ReLU, Mish, Swish) that treat all classes equally, EqualMedAF dynamically adapts to imbalance ratios and selectively boosts minority class signals at the neuron level.

### Key Innovations
**Batch-Dynamic Adaptation** -> Recalculates imbalance ratio for each batch, not fixed globally <br>
**Selective Minority Boosting** ->	Boosts only minority class samples (w = log(1+r_b)) <br>
**Non-Saturating Gaussian Gate** ->	g(x) = x · exp(-βx²) - never saturates, maintains gradient flow <br>
**Per-Layer Learnable Parameters** ->	Each layer learns its own α and β <br>
**Mathematically Proven** ->	Minority gradients are provably larger by factor log(1+r_b)


### Formulation

EqualMedAF(x, w) = Mish(x) + α · S(r_b) · g(x) · w <br>
Where:
- Mish(x) = x · tanh(softplus(x))           # Base activation
- S(r_b) = log(1+r_b) / log(2)               # Normalized imbalance scaling  
- g(x) = x · exp(-βx²)                       # Non-saturating Gaussian gate
- w = log(1+r_b) for minority, 1 for majority # Per-sample class weight
- r_b = N_majority / N_minority (per batch)  # Dynamic imbalance ratio
- α, β = learnable parameters (per-layer)

### 🚀 Installation
#### Requirements
Python >= 3.8 <br>
PyTorch >= 1.9.0 <br>
torchvision >= 0.10.0 <br>
numpy >= 1.19.0 <br>

#### Installation
```bash
git clone https://github.com/yourusername/EqualMedAF.git 
cd EqualMedAF 
pip install -e . 
```
#### Usage
``` Python
import torch
import torch.nn as nn
from equalmedaf import EqualMedAF

# Create activation function
act = EqualMedAF(alpha_init=0.1, beta_init=1.0)

# Forward pass with class weights (during training)
x = torch.randn(32, 64)  # batch_size, features
class_weights = torch.tensor([1.0, 2.4, 1.0, ...])  # per-sample weights

output = act(x, class_weights=class_weights)

```
#### In a Neural Network
```Python
import torch.nn as nn
from equalmedaf import EqualMedAF, compute_class_weights

class MedicalImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 16 * 16, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(0.3)
        
        # Per-layer EqualMedAF instances (each learns its own α, β)
        self.act1 = EqualMedAF()
        self.act2 = EqualMedAF()
        self.act3 = EqualMedAF()
        self.act4 = EqualMedAF()
        self.act5 = EqualMedAF()
    
    def forward(self, x, class_weights=None):
        x = self.pool(self.act1(self.conv1(x), class_weights))
        x = self.pool(self.act2(self.conv2(x), class_weights))
        x = self.pool(self.act3(self.conv3(x), class_weights))
        x = x.view(x.size(0), -1)
        x = self.dropout(self.act4(self.fc1(x), class_weights))
        x = self.dropout(self.act5(self.fc2(x), class_weights))
        return self.fc3(x)

# During training
model = MedicalImageClassifier()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

for images, labels in train_loader:
    images, labels = images.to(device), labels.to(device)
    
    # Compute class weights for this batch
    w = compute_class_weights(labels, device)
    
    # Forward pass with class weights
    outputs = model(images, class_weights=w)
    
    # Loss (use pos_weight=1.0 - let activation handle imbalance)
    criterion = nn.BCEWithLogitsLoss()
    loss = criterion(outputs, labels.view(-1, 1))
    loss.backward()
    optimizer.step()
```

#### 🔧 API Reference
```Python
EqualMedAF(alpha_init: float = 0.1, beta_init: float = 1.0)
```
##### Parameters:
```
alpha_init (float): Initial value for learnable α. Controls adaptation strength.
beta_init (float): Initial value for learnable β. Controls Gaussian gate width.
```

##### Forward Parameters:
```
x (torch.Tensor): Input tensor of shape (batch_size, ...)
class_weights (torch.Tensor, optional): Per-sample weights. Shape (batch_size,) or (batch_size, 1)
```
##### Returns:
```
torch.Tensor: Activated output with same shape as input
```

### ⚠️ Important Note
Do NOT use pos_weight with EqualMedAF v2. The activation function handles imbalance internally. Using pos_weight > 1.0 causes double boosting and destabilizes training. Always set:
```Python
criterion = nn.BCEWithLogitsLoss()  # pos_weight defaults to 1.0
```
