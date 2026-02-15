import time
import csv
import os
from framework import CrossEntropyLoss, SGD
from models.cnn import CNN
from data.loader import ImageDataset
from framework.module_utils import save_model


def train(dataset_path="datasets/data_1", epochs=2, batch_size=128, lr=0.01):
    dataset = ImageDataset(dataset_path, img_size=(32, 32))

    print(f"Loading dataset from {dataset_path}...")
    dataset.load()

    stats = dataset.get_stats()
    print(f"Dataset stats: {stats}")

    model = CNN(num_classes=stats["num_classes"])
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr=lr)

    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "train_log.csv")

    with open(log_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "time_sec", "loss", "accuracy"])

    print("\nStarting training...")
    total_start = time.time()

    for epoch in range(epochs):
        epoch_start = time.time()

        total_loss = 0.0
        correct = 0
        total = 0
        batches = 0

        for x, y in dataset.get_batch(batch_size, shuffle=True):
            optimizer.zero_grad()

            out = model(x)
            loss = criterion(out, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batches += 1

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

            if batches % 20 == 0:
                print(f"Epoch {epoch+1}/{epochs} Batch {batches} Loss={loss.item():.4f}")

        epoch_time = time.time() - epoch_start
        avg_loss = total_loss / batches
        acc = 100.0 * correct / total

        print(f"Epoch {epoch+1}/{epochs} DONE | time={epoch_time:.2f}s loss={avg_loss:.4f} acc={acc:.2f}%")

        with open(log_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, epoch_time, avg_loss, acc])

        # Save checkpoint every epoch
        save_model(model, f"model_epoch_{epoch+1}.bin")

    total_time = time.time() - total_start
    print(f"\nTraining finished in {total_time:.2f}s")
    print(f"Log saved at: {log_file}")


if __name__ == "__main__":
    train()
