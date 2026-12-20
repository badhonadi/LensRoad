
import time
import torch
from pathlib import Path

from data_loader import train_loader, val_loader, CLASSES
from model import model, criterion, optimizer, DEVICE


# ==========================================
# 1. TRAINING CONFIGURATION
# ==========================================

NUM_EPOCHS = 5

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_mobilenetv2.pth"


# ==========================================
# 2. VALIDATION FUNCTION
# ==========================================

def validate_model(model, val_loader, criterion):

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

    average_loss = total_loss / len(val_loader.dataset)

    return average_loss


# ==========================================
# 3. TRAINING FUNCTION
# ==========================================

def train_model():

    best_val_loss = float("inf")

    print("\n========== LENROAD TRAINING ==========")

    print("Model: MobileNetV2")
    print("Device:", DEVICE)
    print("Epochs:", NUM_EPOCHS)
    print("Batch size:", train_loader.batch_size)
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    print("\nTraining started...\n")

    for epoch in range(NUM_EPOCHS):

        start_time = time.time()

        model.train()

        # Keep frozen backbone BatchNorm layers in evaluation mode
        model.features.eval()

        running_loss = 0.0

        for batch_index, (images, labels) in enumerate(train_loader):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Reset gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Backpropagation
            loss.backward()

            # Update classifier weights
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        # Average training loss
        train_loss = running_loss / len(train_loader.dataset)

        # Validation
        val_loss = validate_model(
            model,
            val_loader,
            criterion
        )

        epoch_time = time.time() - start_time

        print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}]")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Time: {epoch_time:.2f} seconds")

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "classes": CLASSES
                },
                BEST_MODEL_PATH
            )

            print("Best model saved!")

        print("--------------------------------------")

    print("\n========== TRAINING COMPLETED ==========")

    print(f"Best Validation Loss: {best_val_loss:.4f}")

    print("Best model location:", BEST_MODEL_PATH)


# ==========================================
# 4. START TRAINING
# ==========================================

if __name__ == "__main__":

    train_model()
