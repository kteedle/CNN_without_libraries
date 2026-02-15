import time
from models.cnn import CNN
from data.loader import ImageDataset
from framework.module_utils import load_model


def evaluate(test_path, weight_path, batch_size=128):
    dataset = ImageDataset(test_path, img_size=(32, 32))

    print(f"Loading test dataset from {test_path}...")
    dataset.load()

    stats = dataset.get_stats()
    model = CNN(num_classes=stats["num_classes"])

    load_model(model, weight_path)

    correct = 0
    total = 0

    start = time.time()

    for x, y in dataset.get_batch(batch_size, shuffle=False):
        out = model(x)

        B, C = out.shape
        for b in range(B):
            best_idx = 0
            best_val = out._flat[b * C]
            for c in range(1, C):
                v = out._flat[b * C + c]
                if v > best_val:
                    best_val = v
                    best_idx = c

            if best_idx == int(y._flat[b]):
                correct += 1

        total += B

    elapsed = time.time() - start
    acc = 100.0 * correct / total

    print(f"Evaluation Done in {elapsed:.2f}s")
    print(f"Accuracy: {acc:.2f}% ({correct}/{total})")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python evaluate.py <test_dataset_path> <weights.bin>")
        exit(1)

    evaluate(sys.argv[1], sys.argv[2])
