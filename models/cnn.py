from framework import Tensor, Module, Conv2d, Linear, ReLU, MaxPool2d, flatten

class CNN(Module):
    def __init__(self, num_classes=10):
        super().__init__()
        
        # Architecture:
        # Input: 32x32x3
        # Conv1: 3->16, k=3, p=1, s=1  => 32x32x16
        # ReLU
        # Pool1: k=2, s=2              => 16x16x16
        # Flatten:                     => 4096
        # FC1:   4096 -> 128
        # ReLU
        # FC2:   128 -> num_classes
        
        self.conv1 = Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2d(kernel_size=2, stride=2)
        
        self.fc1 = Linear(in_features=16 * 16 * 16, out_features=128)
        self.relu2 = ReLU()
        self.fc2 = Linear(in_features=128, out_features=num_classes)
        
    def forward(self, x):
        # Feature extraction
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        # Flatten
        x = flatten(x)
        
        # Classification
        x = self.fc1(x)
        x = self.relu2(x)
        x = self.fc2(x)
        
        return x
    
    def count_parameters(self):
        total_params = 0
        for param in self.parameters():
            total_params += param.size
        return total_params

    def calculate_macs(self, input_shape=(1, 3, 32, 32)):
        # Calculate MACs (Multiply-Accumulate Operations)
        # 1 MAC ≈ 2 FLOPs
        
        batch, c, h, w = input_shape
        macs = 0
        
        # Conv1: 3->16, k=3x3, out=32x32
        # MACs = out_h * out_w * out_channels * in_channels * k_h * k_w
        macs += 32 * 32 * 16 * 3 * 3 * 3 
        
        # FC1: 4096 -> 128
        macs += (16 * 16 * 16) * 128
        
        # FC2: 128 -> 10
        macs += 128 * 10
        
        return macs

    def calculate_flops(self, input_shape=(1, 3, 32, 32)):
        # Rough estimation: 2 * MACs
        return 2 * self.calculate_macs(input_shape)
