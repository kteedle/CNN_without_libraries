from models.cnn import CNN
from framework.layers import Conv2d, Linear

def check_params():
    print("Initializing CNN...")
    model = CNN()
    params = model.parameters()
    print(f"Number of parameters found: {len(params)}")
    
    if len(params) == 0:
        print("FAIL: No parameters found! This confirms the bug.")
    else:
        print("SUCCESS: Parameters found.")
        for i, p in enumerate(params):
            print(f"Param {i}: shape={p.shape}")

if __name__ == "__main__":
    check_params()
