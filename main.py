import platform
from PIL import Image
import torch

print(f"Python: {platform.python_version()} on {platform.system()} {platform.release()} ({platform.machine()})")
print(f"Torch: {torch.__version__}")
print("MPS built:", getattr(torch.backends.mps, 'is_built', lambda: False)())
print("MPS available:", getattr(torch.backends.mps, 'is_available', lambda: False)())
print("CUDA available:", torch.cuda.is_available())

DEVICE = (
    'mps' if getattr(torch.backends.mps, 'is_available', lambda: False)() else (
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
)
print("Selected device:", DEVICE)


# 1. Load the dataset
import os

class VehicleDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        self.classes = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])
        
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(self.classes)}
        self.images = []
        self.labels = []

        for class_name in self.classes:
            class_path = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_path):
                continue

            for image_name in os.listdir(class_path):
                image_path = os.path.join(class_path, image_name)

                self.images.append(image_path)
                self.labels.append(self.class_to_idx[class_name])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = self.images[idx]
        label_idx = self.labels[idx]

        image = Image.open(image_path)
        # Handle palette images with transparency
        if image.mode == 'P' and 'transparency' in image.info:
            image = image.convert('RGBA').convert('RGB')
        else:
            image = image.convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label_idx

from torchvision import transforms as T

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

PATH = 'dataset/Vehicles'
ds_train = VehicleDataset(root_dir=PATH, transform=transform)

print("Num train samples:", len(ds_train))

from torch.utils.data import DataLoader
loader = DataLoader(ds_train, batch_size=32, shuffle=True, num_workers=0)
images, labels = next(iter(loader))
print("Batch images shape:", images.shape)
print("Batch labels shape:", labels.shape)

# 2 Проведіть аналіз датасету (EDA)
def eda(ds_train):
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import Counter

    # Create plots directory if it doesn't exist
    os.makedirs('plots', exist_ok=True)

    class_counts = Counter(ds_train.labels)
    class_names = [ds_train.classes[i] for i in sorted(class_counts.keys())]
    counts = [class_counts[i] for i in sorted(class_counts.keys())]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].bar(range(len(class_names)), counts, color='steelblue', edgecolor='black')
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Number of Images')
    axes[0].set_title('Class Distribution')
    axes[0].set_xticks(range(len(class_names)))
    axes[0].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0].grid(axis='y', alpha=0.3)

    axes[1].pie(counts, labels=class_names, autopct='%1.1f%%', startangle=90)
    axes[1].set_title('Class Proportion')

    plt.tight_layout()
    plt.savefig('plots/eda_class_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    fig, axes = plt.subplots(len(ds_train.classes), 3, figsize=(9, 2 * len(ds_train.classes)))

    for class_idx, class_name in enumerate(ds_train.classes):
        class_indices = [i for i, label in enumerate(ds_train.labels) if label == class_idx]
        sample_indices = np.random.choice(class_indices, min(3, len(class_indices)), replace=False)

        for col_idx, img_idx in enumerate(sample_indices):
            img = Image.open(ds_train.images[img_idx])
            if img.mode == 'P' and 'transparency' in img.info:
                img = img.convert('RGBA').convert('RGB')
            else:
                img = img.convert('RGB')
            axes[class_idx, col_idx].imshow(img)
            axes[class_idx, col_idx].axis('off')
            if col_idx == 0:
                axes[class_idx, col_idx].set_title(f'{class_name}', fontsize=9, loc='left')

    plt.suptitle('Sample Images from Each Class', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/eda_sample_images.png', dpi=300, bbox_inches='tight')
    plt.close()

    widths = []
    heights = []

    for idx in range(len(ds_train)):
        img = Image.open(ds_train.images[idx])
        width, height = img.size
        widths.append(width)
        heights.append(height)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(widths, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0].axvline(np.mean(widths), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(widths):.0f}px')
    axes[0].set_xlabel('Width (pixels)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Image Width Distribution')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].hist(heights, bins=30, color='lightcoral', edgecolor='black', alpha=0.7)
    axes[1].axvline(np.mean(heights), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(heights):.0f}px')
    axes[1].set_xlabel('Height (pixels)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Image Height Distribution')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('plots/eda_image_dimensions.png', dpi=300, bbox_inches='tight')
    plt.close()

    brightness_by_class = {class_name: [] for class_name in ds_train.classes}
    color_by_class = {class_name: {'R': [], 'G': [], 'B': []} for class_name in ds_train.classes}

    sample_per_class = 100
    for class_idx, class_name in enumerate(ds_train.classes):
        class_indices = [i for i, label in enumerate(ds_train.labels) if label == class_idx]
        sample_indices = np.random.choice(class_indices, min(sample_per_class, len(class_indices)), replace=False)

        for idx in sample_indices:
            img = Image.open(ds_train.images[idx])
            if img.mode == 'P' and 'transparency' in img.info:
                img = img.convert('RGBA').convert('RGB')
            else:
                img = img.convert('RGB')
            img_array = np.array(img) / 255.0

            brightness = np.mean(img_array)
            brightness_by_class[class_name].append(brightness)

            color_by_class[class_name]['R'].append(np.mean(img_array[:, :, 0]))
            color_by_class[class_name]['G'].append(np.mean(img_array[:, :, 1]))
            color_by_class[class_name]['B'].append(np.mean(img_array[:, :, 2]))

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    mean_brightness = [np.mean(brightness_by_class[cls]) for cls in ds_train.classes]
    axes[0].bar(range(len(ds_train.classes)), mean_brightness, color='gold', edgecolor='black')
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Mean Brightness')
    axes[0].set_title('Average Brightness by Class')
    axes[0].set_xticks(range(len(ds_train.classes)))
    axes[0].set_xticklabels(ds_train.classes, rotation=45, ha='right')
    axes[0].grid(axis='y', alpha=0.3)

    x = np.arange(len(ds_train.classes))
    width = 0.25

    mean_r = [np.mean(color_by_class[cls]['R']) for cls in ds_train.classes]
    mean_g = [np.mean(color_by_class[cls]['G']) for cls in ds_train.classes]
    mean_b = [np.mean(color_by_class[cls]['B']) for cls in ds_train.classes]

    axes[1].bar(x - width, mean_r, width, label='Red', color='red', alpha=0.7, edgecolor='black')
    axes[1].bar(x, mean_g, width, label='Green', color='green', alpha=0.7, edgecolor='black')
    axes[1].bar(x + width, mean_b, width, label='Blue', color='blue', alpha=0.7, edgecolor='black')

    axes[1].set_xlabel('Class')
    axes[1].set_ylabel('Mean Channel Value')
    axes[1].set_title('RGB Channel Statistics by Class')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ds_train.classes, rotation=45, ha='right')
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('plots/eda_color_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f'EDA plots saved to plots/ directory')
    

# eda(ds_train)

# 3. Оберіть необхідні функції втрат та метрик
# Loss Function - CrossEntropyLoss
# Metric - Accuracy, Precision, Recall, F1 Score, ROC AUC, Confusion Matrix, Top-K Accuracy

from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, roc_auc_score, classification_report, top_k_accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 4. Оберіть алгоритм згорткової мережі, а саме реалізуйте LeNet5 та AlexNet з BatchNorm та порівняйте результати.
# https://en.wikipedia.org/wiki/LeNet#/media/File:Comparison_image_neural_networks.svg

## LeNet5

import torch.nn.functional as F
import torch.nn as nn

class LeNet(nn.Module):
    def __init__(self, num_classes=10, in_channels=3):
        super().__init__()

        # Conv Layer 1: 3 channels (RGB) -> 6 filters
        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size = 5, padding=2)
        self.bn1 = nn.BatchNorm2d(6)

        # Conv Layer 2: 6 filters -> 16 filters
        self.conv2 = nn.Conv2d(6, 16, kernel_size = 5)
        self.bn2 = nn.BatchNorm2d(16)

        # Fully connected layers
        # After conv1 (224->224) + pool (224->112)
        # After conv2 (112->108) + pool (108->54)
        # Final size: 54x54x16
        self.fc1 = nn.Linear(54 * 54 * 16, 120)
        self.bn3 = nn.BatchNorm1d(120)

        self.fc2 = nn.Linear(120, 84)
        self.bn4 = nn.BatchNorm1d(84)

        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        # Conv1 -> BN -> AvgPool -> Sigmoid
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.sigmoid(F.avg_pool2d(x, kernel_size = 2, stride = 2))

        # Conv2 -> BN -> AvgPool -> Sigmoid
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.sigmoid(F.avg_pool2d(x, kernel_size = 2, stride = 2))

        # Flatten
        x = x.view(x.size(0), -1)

        # FC1 -> BN -> Sigmoid
        x = self.fc1(x)
        x = self.bn3(x)
        x = F.sigmoid(x)

        # FC2 -> BN -> Sigmoid
        x = self.fc2(x)
        x = self.bn4(x)
        x = F.sigmoid(x)

        # FC3 (Output)
        x = self.fc3(x)
        return x  

## AlexNet
class AlexNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # Conv Layer 1: 224x224x3 -> 54x54x96
        self.conv1 = nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=0)
        self.bn1 = nn.BatchNorm2d(96)

        # Pool 1: 54x54x96 -> 26x26x96
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2)

        # Conv Layer 2: 26x26x96 -> 26x26x256
        self.conv2 = nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm2d(256)

        # Pool 2: 26x26x256 -> 12x12x256
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2)

        # Conv Layer 3: 12x12x256 -> 12x12x384
        self.conv3 = nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(384)

        # Conv Layer 4: 12x12x384 -> 12x12x384
        self.conv4 = nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(384)

        # Conv Layer 5: 12x12x384 -> 12x12x256
        self.conv5 = nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(256)

        # Pool 3: 12x12x256 -> 5x5x256
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2)

        # Fully connected layers
        self.fc1 = nn.Linear(256 * 5 * 5, 4096)
        self.bn6 = nn.BatchNorm1d(4096)
        self.dropout1 = nn.Dropout(0.5)

        self.fc2 = nn.Linear(4096, 4096)
        self.bn7 = nn.BatchNorm1d(4096)
        self.dropout2 = nn.Dropout(0.5)

        self.fc3 = nn.Linear(4096, num_classes)

    def forward(self, x):
        # Conv1 -> BN -> ReLU -> Pool1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)

        # Conv2 -> BN -> ReLU -> Pool2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)

        # Conv3 -> BN -> ReLU
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)

        # Conv4 -> BN -> ReLU
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)

        # Conv5 -> BN -> ReLU -> Pool3
        x = self.conv5(x)
        x = self.bn5(x)
        x = F.relu(x)
        x = self.pool3(x)

        # Flatten
        x = x.view(x.size(0), -1)

        # FC1 -> BN -> ReLU -> Dropout
        x = self.fc1(x)
        x = self.bn6(x)
        x = F.relu(x)
        x = self.dropout1(x)

        # FC2 -> BN -> ReLU -> Dropout
        x = self.fc2(x)
        x = self.bn7(x)
        x = F.relu(x)
        x = self.dropout2(x)

        # FC3 (Output)
        x = self.fc3(x)
        return x


from sklearn.preprocessing import label_binarize


def calculate_metrics(predictions, targets, probabilities, num_classes):
    metrics = {}

    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, average='weighted', zero_division=0
    )
    metrics['precision_weighted'] = precision
    metrics['recall_weighted'] = recall
    metrics['f1_weighted'] = f1

    precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
        targets, predictions, average=None, zero_division=0
    )
    metrics['precision_per_class'] = precision_per_class
    metrics['recall_per_class'] = recall_per_class
    metrics['f1_per_class'] = f1_per_class

    cm = confusion_matrix(targets, predictions)
    metrics['confusion_matrix'] = cm

    targets_bin = label_binarize(targets, classes=list(range(num_classes)))
    roc_auc = roc_auc_score(targets_bin, probabilities, multi_class='ovr', average='weighted')
    metrics['roc_auc'] = roc_auc

    top_k = min(3, num_classes)
    top_k_acc = top_k_accuracy_score(targets, probabilities, k=top_k)
    metrics['top_k_accuracy'] = top_k_acc

    return metrics


def train(epoch, log_interval, model, train_loader, optimizer, criterion, device):
    # Set model to training mode
    model.train()
    
    # Loop over each batch from the training set
    for batch_idx, (data, target) in enumerate(train_loader):
        data = data.to(device)
        target = target.to(device)

        # Zero gradient buffers
        optimizer.zero_grad()

        
        # Pass data through the network
        result_data = model(data)

        # Calculate loss
        loss = criterion(result_data, target)

        # Backpropagate
        loss.backward()
        
        # Update weights
        optimizer.step()
        
        if batch_idx % log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}\r'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.data.item()), end='')

def validate(loss_vector, accuracy_vector, model, validation_loader, criterion, device, num_classes, metrics_history):
    model.eval()
    val_loss, correct = 0, 0

    all_predictions = []
    all_targets = []
    all_probabilities = []

    with torch.no_grad():
        for data, target in validation_loader:
            data = data.to(device)
            target = target.to(device)
            output = model(data)
            val_loss += criterion(output, target).data.item()

            probabilities = torch.nn.functional.softmax(output, dim=1)
            pred = output.data.max(1)[1]  # get the index of the max log-probability
            correct += pred.eq(target.data).cpu().sum()

            all_predictions.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    val_loss /= len(validation_loader)
    loss_vector.append(val_loss)

    accuracy = 100. * correct / len(validation_loader.dataset)
    accuracy_vector.append(accuracy)

    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_probabilities = np.array(all_probabilities)

    metrics = calculate_metrics(all_predictions, all_targets, all_probabilities, num_classes)

    print(f'\nValidation Loss={val_loss:.4f}, Acc={accuracy:.2f}%, Prec={metrics["precision_weighted"]:.4f}, Rec={metrics["recall_weighted"]:.4f}, F1={metrics["f1_weighted"]:.4f}, ROC-AUC={metrics["roc_auc"]:.4f}, Top-3={metrics["top_k_accuracy"]:.4f}')
    metrics_history.append(metrics)
    return metrics


def plot_training_results(loss_history, acc_history, metrics_history, model_name, class_names):
    os.makedirs('plots', exist_ok=True)
    final_metrics = metrics_history[-1]

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(range(1, len(loss_history) + 1), loss_history, 'b-o', linewidth=2, markersize=6)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(range(1, len(acc_history) + 1), acc_history, 'g-o', linewidth=2, markersize=6)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Validation Accuracy')
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[0, 2])
    x = np.arange(len(class_names))
    width = 0.25

    ax3.bar(x - width, final_metrics['precision_per_class'], width, label='Precision', alpha=0.8)
    ax3.bar(x, final_metrics['recall_per_class'], width, label='Recall', alpha=0.8)
    ax3.bar(x + width, final_metrics['f1_per_class'], width, label='F1-Score', alpha=0.8)

    ax3.set_xlabel('Class')
    ax3.set_ylabel('Score')
    ax3.set_title('Per-Class Metrics (Final Epoch)')
    ax3.set_xticks(x)
    ax3.set_xticklabels(class_names, rotation=45, ha='right')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    ax4 = fig.add_subplot(gs[1:, :])
    cm = final_metrics['confusion_matrix']

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'}, ax=ax4)
    ax4.set_xlabel('Predicted')
    ax4.set_ylabel('True')
    ax4.set_title(f'Confusion Matrix - {model_name}')

    plt.suptitle(f'{model_name} Training Results', fontsize=16, fontweight='bold', y=0.995)
    plt.savefig(f'plots/{model_name.lower()}_training_results.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f'\n{model_name} Final: Acc={acc_history[-1]:.2f}%, Loss={loss_history[-1]:.4f}, Prec={final_metrics["precision_weighted"]:.4f}, Rec={final_metrics["recall_weighted"]:.4f}, F1={final_metrics["f1_weighted"]:.4f}, ROC-AUC={final_metrics["roc_auc"]:.4f}, Top-3={final_metrics["top_k_accuracy"]:.4f}\n')


from torch.utils.data import random_split
train_size = int(0.8 * len(ds_train))
val_size = len(ds_train) - train_size
train_dataset, val_dataset = random_split(ds_train, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

print("Device:", DEVICE)
device = torch.device(DEVICE)


def train_model(model, model_name, train_loader, val_loader, num_classes, class_names,
                epochs=10, lr=0.001, log_interval=10, device=device):
    print(f'Start train: {model_name}, device: {device}, epochs: {epochs}, learning rate: {lr}, log interval: {log_interval}')
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loss_history = []
    acc_history = []
    metrics_history = []

    for epoch in range(1, epochs + 1):
        print(f'Epoch {epoch}/{epochs}')
        train(epoch, log_interval, model, train_loader, optimizer, criterion, device)
        validate(loss_history, acc_history, model, val_loader, criterion, device,
                num_classes, metrics_history)

    print(f'Train done')
    plot_training_results(loss_history, acc_history, metrics_history, model_name, class_names)

    return model, loss_history, acc_history, metrics_history


def train_alex_net():
    alex_net_model = AlexNet(num_classes=len(ds_train.classes)).to(device)

    return train_model(
        model=alex_net_model,
        model_name='AlexNet',
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=len(ds_train.classes),
        class_names=ds_train.classes,
        epochs=10,
        lr=0.001,
        log_interval=10,
        device=device
    )


def train_lenet():
    lenet_model = LeNet(num_classes=len(ds_train.classes), in_channels=3).to(device)

    return train_model(
        model=lenet_model,
        model_name='LeNet',
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=len(ds_train.classes),
        class_names=ds_train.classes,
        epochs=10,
        lr=0.001,
        log_interval=10,
        device=device
    )


def compare_models(lenet_results, alexnet_results):
    os.makedirs('plots', exist_ok=True)
    _, lenet_loss, lenet_acc, lenet_metrics = lenet_results
    _, alexnet_loss, alexnet_acc, alexnet_metrics = alexnet_results

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(range(1, len(lenet_loss) + 1), lenet_loss, 'b-o', label='LeNet', linewidth=2, markersize=6)
    axes[0, 0].plot(range(1, len(alexnet_loss) + 1), alexnet_loss, 'r-o', label='AlexNet', linewidth=2, markersize=6)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Loss Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(range(1, len(lenet_acc) + 1), lenet_acc, 'b-o', label='LeNet', linewidth=2, markersize=6)
    axes[0, 1].plot(range(1, len(alexnet_acc) + 1), alexnet_acc, 'r-o', label='AlexNet', linewidth=2, markersize=6)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Accuracy Comparison')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']
    lenet_final = lenet_metrics[-1]
    alexnet_final = alexnet_metrics[-1]

    lenet_values = [
        lenet_acc[-1],
        lenet_final['precision_weighted'] * 100,
        lenet_final['recall_weighted'] * 100,
        lenet_final['f1_weighted'] * 100,
        lenet_final['roc_auc'] * 100 if lenet_final['roc_auc'] is not None else 0
    ]

    alexnet_values = [
        alexnet_acc[-1],
        alexnet_final['precision_weighted'] * 100,
        alexnet_final['recall_weighted'] * 100,
        alexnet_final['f1_weighted'] * 100,
        alexnet_final['roc_auc'] * 100 if alexnet_final['roc_auc'] is not None else 0
    ]

    x = np.arange(len(metrics_names))
    width = 0.35

    axes[1, 0].bar(x - width/2, lenet_values, width, label='LeNet', alpha=0.8)
    axes[1, 0].bar(x + width/2, alexnet_values, width, label='AlexNet', alpha=0.8)
    axes[1, 0].set_xlabel('Metrics')
    axes[1, 0].set_ylabel('Score (%)')
    axes[1, 0].set_title('Final Metrics Comparison')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(metrics_names, rotation=45, ha='right')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    axes[1, 1].axis('off')

    comparison_data = [
        ['Metric', 'LeNet', 'AlexNet', 'Winner'],
        ['Final Accuracy', f'{lenet_acc[-1]:.2f}%', f'{alexnet_acc[-1]:.2f}%',
         'LeNet' if lenet_acc[-1] > alexnet_acc[-1] else 'AlexNet'],
        ['Final Loss', f'{lenet_loss[-1]:.4f}', f'{alexnet_loss[-1]:.4f}',
         'LeNet' if lenet_loss[-1] < alexnet_loss[-1] else 'AlexNet'],
        ['Precision', f'{lenet_final["precision_weighted"]:.4f}', f'{alexnet_final["precision_weighted"]:.4f}',
         'LeNet' if lenet_final["precision_weighted"] > alexnet_final["precision_weighted"] else 'AlexNet'],
        ['Recall', f'{lenet_final["recall_weighted"]:.4f}', f'{alexnet_final["recall_weighted"]:.4f}',
         'LeNet' if lenet_final["recall_weighted"] > alexnet_final["recall_weighted"] else 'AlexNet'],
        ['F1-Score', f'{lenet_final["f1_weighted"]:.4f}', f'{alexnet_final["f1_weighted"]:.4f}',
         'LeNet' if lenet_final["f1_weighted"] > alexnet_final["f1_weighted"] else 'AlexNet'],
    ]

    if lenet_final['roc_auc'] is not None and alexnet_final['roc_auc'] is not None:
        comparison_data.append([
            'ROC AUC', f'{lenet_final["roc_auc"]:.4f}', f'{alexnet_final["roc_auc"]:.4f}',
            'LeNet' if lenet_final["roc_auc"] > alexnet_final["roc_auc"] else 'AlexNet'
        ])

    table = axes[1, 1].table(cellText=comparison_data, cellLoc='center', loc='center',
                             colWidths=[0.25, 0.2, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)

    for i in range(4):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    plt.suptitle('LeNet vs AlexNet - Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/models_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()


lenet_results = train_lenet()
alexnet_results = train_alex_net()

compare_models(lenet_results, alexnet_results)

# Висновок: Порівняння LeNet vs AlexNet без підбору гіперпараметрів

# LeNet демонструє нестабільність: loss коливається (1.15-1.5), accuracy 46-60% без чіткого прогресу
# AlexNet показує стабільну конвергенцію: плавне зниження loss до 0.62, зростання accuracy до 84%

# LeNet: найкращі класи Bikes (F1 = 0.78), найгірші Cars (F1 = 0.41) та Motorcycles (F1 = 0.46)
# AlexNet: стабільно високі результати по всіх класах (F1 0.68-0.91), найкращі Bikes та Motorcycles

# LeNet має значну кількість помилкових класифікацій, особливо для Cars (71 правильних)
# AlexNet демонструє чітку діагональ, >115 правильних передбачень для більшості класів

# Переваги AlexNet
# 1. 5 згорткових шарів проти 2 у LeNet
# 2. 64→192→384→256→256 для екстракції складних features
# 3. ReLU активації та dropout для кращої генералізації
# 4. Краще підходить для зображень 96×96 з датасету

# LeNet, розроблена для простих зображень MNIST (28×28), не справляється зі складними природними зображеннями високої роздільності.
# AlexNet є переможцем, показуючи на 23.5% вищу точність, стабільніше навчання та кращу генералізацію (ROC AUC 0.98). 
# Для складних задач класифікації природних зображень глибокі мережі типу AlexNet значно ефективніші за класичні архітектури типу LeNet.


# -------------------
# 5. Зробіть автоматичний підбір гіперпараметрів за допомогою бібліотеки типу Ray Tune, optuna, skorch, hyperopt абощо.

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler


def train_for_optimization(model, train_loader, val_loader, epochs, lr, device, trial=None, weight_decay=0):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_accuracy = 0.0
    patience = 3
    no_improve_count = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for data, target in train_loader:
            data = data.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in val_loader:
                data = data.to(device)
                target = target.to(device)
                output = model(data)
                pred = output.data.max(1)[1]
                correct += pred.eq(target.data).cpu().sum().item()
                total += target.size(0)

        accuracy = 100. * correct / total

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            no_improve_count = 0
        else:
            no_improve_count += 1

        if trial is not None:
            trial.report(accuracy, epoch)

            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        # Early stopping
        if no_improve_count >= patience:
            break

    return best_accuracy


def objective_lenet(trial):
    lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
    epochs = trial.suggest_int('epochs', 5, 10)

    train_loader_opt = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader_opt = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model = LeNet(num_classes=len(ds_train.classes), in_channels=3).to(device)

    accuracy = train_for_optimization(model, train_loader_opt, val_loader_opt, epochs, lr, device, trial)
    return accuracy


def objective_alexnet(trial):
    lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
    dropout = trial.suggest_float('dropout', 0.3, 0.7)
    epochs = trial.suggest_int('epochs', 5, 10)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)

    train_loader_opt = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader_opt = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = AlexNet(num_classes=len(ds_train.classes)).to(device)
    model.dropout1.p = dropout
    model.dropout2.p = dropout

    accuracy = train_for_optimization(model, train_loader_opt, val_loader_opt, epochs, lr, device, trial, weight_decay)
    return accuracy


def run_hyperparameter_optimization():
    lenet_study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=2)
    )

    lenet_study.optimize(objective_lenet, n_trials=20, show_progress_bar=True)

    print(f"LeNet Optimization Results: Best accuracy: {lenet_study.best_value:.2f}%")

    alexnet_study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=2)
    )

    alexnet_study.optimize(objective_alexnet, n_trials=20, show_progress_bar=True)

    print(f"AlexNet Optimization Results: Best accuracy: {alexnet_study.best_value:.2f}%")

    return lenet_study, alexnet_study


def visualize_optimization_results(lenet_study, alexnet_study):
    import optuna.visualization as vis

    os.makedirs('plots', exist_ok=True)

    print("Generating LeNet optimization visualizations")
    fig = vis.plot_optimization_history(lenet_study)
    fig.write_image('plots/lenet_optimization_history.png', width=1000, height=600)

    fig = vis.plot_param_importances(lenet_study)
    fig.write_image('plots/lenet_param_importance.png', width=1000, height=600)

    fig = vis.plot_parallel_coordinate(lenet_study)
    fig.write_image('plots/lenet_parallel_coordinate.png', width=1200, height=600)

    print("Generating AlexNet optimization visualizations")

    fig = vis.plot_optimization_history(alexnet_study)
    fig.write_image('plots/alexnet_optimization_history.png', width=1000, height=600)

    fig = vis.plot_param_importances(alexnet_study)
    fig.write_image('plots/alexnet_param_importance.png', width=1000, height=600)

    fig = vis.plot_parallel_coordinate(alexnet_study)
    fig.write_image('plots/alexnet_parallel_coordinate.png', width=1200, height=600)


def train_optimized_models(lenet_study, alexnet_study):
    print("Training optimized LeNet")
    lenet_params = lenet_study.best_params

    train_loader_opt = DataLoader(train_dataset, batch_size=lenet_params['batch_size'],
                                  shuffle=True, num_workers=0)
    val_loader_opt = DataLoader(val_dataset, batch_size=lenet_params['batch_size'],
                               shuffle=False, num_workers=0)

    lenet_optimized = LeNet(num_classes=len(ds_train.classes), in_channels=3).to(device)

    lenet_results = train_model(
        model=lenet_optimized,
        model_name='LeNet_Optimized',
        train_loader=train_loader_opt,
        val_loader=val_loader_opt,
        num_classes=len(ds_train.classes),
        class_names=ds_train.classes,
        epochs=lenet_params['epochs'],
        lr=lenet_params['lr'],
        log_interval=10,
        device=device
    )

    print("Training optimized AlexNet")
    alexnet_params = alexnet_study.best_params

    train_loader_opt = DataLoader(train_dataset, batch_size=alexnet_params['batch_size'],
                                  shuffle=True, num_workers=0)
    val_loader_opt = DataLoader(val_dataset, batch_size=alexnet_params['batch_size'],
                               shuffle=False, num_workers=0)

    alexnet_optimized = AlexNet(num_classes=len(ds_train.classes)).to(device)
    alexnet_optimized.dropout1.p = alexnet_params['dropout']
    alexnet_optimized.dropout2.p = alexnet_params['dropout']

    alexnet_results = train_model(
        model=alexnet_optimized,
        model_name='AlexNet_Optimized',
        train_loader=train_loader_opt,
        val_loader=val_loader_opt,
        num_classes=len(ds_train.classes),
        class_names=ds_train.classes,
        epochs=alexnet_params['epochs'],
        lr=alexnet_params['lr'],
        log_interval=10,
        device=device
    )

    return lenet_results, alexnet_results


def compare_optimized_vs_baseline(baseline_lenet, baseline_alexnet, optimized_lenet, optimized_alexnet):
    os.makedirs('plots', exist_ok=True)

    _, bl_loss, bl_acc, bl_metrics = baseline_lenet
    _, ba_loss, ba_acc, ba_metrics = baseline_alexnet
    _, ol_loss, ol_acc, ol_metrics = optimized_lenet
    _, oa_loss, oa_acc, oa_metrics = optimized_alexnet

    _, axes = plt.subplots(2, 2, figsize=(16, 12))

    models = ['LeNet\nBaseline', 'LeNet\nOptimized', 'AlexNet\nBaseline', 'AlexNet\nOptimized']
    accuracies = [bl_acc[-1], ol_acc[-1], ba_acc[-1], oa_acc[-1]]
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

    bars = axes[0, 0].bar(models, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    axes[0, 0].set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    axes[0, 0].set_title('Accuracy Comparison: Baseline vs Optimized', fontsize=14, fontweight='bold')
    axes[0, 0].grid(axis='y', alpha=0.3)
    axes[0, 0].set_ylim([0, max(accuracies) * 1.2])

    for bar in bars:
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}%', ha='center', va='bottom', fontweight='bold')

    losses = [bl_loss[-1], ol_loss[-1], ba_loss[-1], oa_loss[-1]]
    bars = axes[0, 1].bar(models, losses, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    axes[0, 1].set_ylabel('Loss', fontsize=12, fontweight='bold')
    axes[0, 1].set_title('Loss Comparison: Baseline vs Optimized', fontsize=14, fontweight='bold')
    axes[0, 1].grid(axis='y', alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}', ha='center', va='bottom', fontweight='bold')

    metric_names = ['Precision', 'Recall', 'F1-Score', 'ROC AUC']
    x = np.arange(len(metric_names))
    width = 0.2

    bl_values = [bl_metrics[-1]['precision_weighted'], bl_metrics[-1]['recall_weighted'],
                 bl_metrics[-1]['f1_weighted'], bl_metrics[-1]['roc_auc']]
    ba_values = [ba_metrics[-1]['precision_weighted'], ba_metrics[-1]['recall_weighted'],
                 ba_metrics[-1]['f1_weighted'], ba_metrics[-1]['roc_auc']]
    ol_values = [ol_metrics[-1]['precision_weighted'], ol_metrics[-1]['recall_weighted'],
                 ol_metrics[-1]['f1_weighted'], ol_metrics[-1]['roc_auc']]
    oa_values = [oa_metrics[-1]['precision_weighted'], oa_metrics[-1]['recall_weighted'],
                 oa_metrics[-1]['f1_weighted'], oa_metrics[-1]['roc_auc']]

    axes[1, 0].bar(x - 1.5*width, bl_values, width, label='LeNet Baseline', alpha=0.8, color=colors[0])
    axes[1, 0].bar(x - 0.5*width, ol_values, width, label='LeNet Optimized', alpha=0.8, color=colors[1])
    axes[1, 0].bar(x + 0.5*width, ba_values, width, label='AlexNet Baseline', alpha=0.8, color=colors[2])
    axes[1, 0].bar(x + 1.5*width, oa_values, width, label='AlexNet Optimized', alpha=0.8, color=colors[3])

    axes[1, 0].set_xlabel('Metrics', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Score', fontsize=12, fontweight='bold')
    axes[1, 0].set_title('Detailed Metrics Comparison', fontsize=14, fontweight='bold')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(metric_names)
    axes[1, 0].legend(loc='lower right')
    axes[1, 0].grid(axis='y', alpha=0.3)
    axes[1, 1].axis('off')

    comparison_data = [
        ['Model', 'Accuracy', 'Loss', 'F1-Score', 'Improvement'],
        ['LeNet Baseline', f'{bl_acc[-1]:.2f}%', f'{bl_loss[-1]:.4f}', f'{bl_metrics[-1]["f1_weighted"]:.4f}', '-'],
        ['LeNet Optimized', f'{ol_acc[-1]:.2f}%', f'{ol_loss[-1]:.4f}', f'{ol_metrics[-1]["f1_weighted"]:.4f}',
         f'+{ol_acc[-1] - bl_acc[-1]:.2f}%'],
        ['AlexNet Baseline', f'{ba_acc[-1]:.2f}%', f'{ba_loss[-1]:.4f}', f'{ba_metrics[-1]["f1_weighted"]:.4f}', '-'],
        ['AlexNet Optimized', f'{oa_acc[-1]:.2f}%', f'{oa_loss[-1]:.4f}', f'{oa_metrics[-1]["f1_weighted"]:.4f}',
         f'+{oa_acc[-1] - ba_acc[-1]:.2f}%'],
    ]

    table = axes[1, 1].table(cellText=comparison_data, cellLoc='center', loc='center',
                            colWidths=[0.25, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.5)

    for i in range(5):
        table[(0, i)].set_facecolor('#2c3e50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    for i in [2, 4]:
        for j in range(5):
            table[(i, j)].set_facecolor('#d5f4e6')

    plt.suptitle('Baseline vs Optimized Models - Complete Comparison',
                fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('plots/baseline_vs_optimized_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()


lenet_study, alexnet_study = run_hyperparameter_optimization()
visualize_optimization_results(lenet_study, alexnet_study)
optimized_lenet_results, optimized_alexnet_results = train_optimized_models(lenet_study, alexnet_study)
compare_optimized_vs_baseline(
    lenet_results,
    alexnet_results,
    optimized_lenet_results,
    optimized_alexnet_results
)


# 6. Провести експерименти та дослідити на яких класах/зображеннях модель помиляється найбільше
def analyze_errors_and_visualize(model, val_loader, device, class_names, model_name, dataset):
    model.eval()

    all_preds = []
    all_targets = []
    all_probs = []
    wrong_examples = []  # (img_idx, true_label, pred_label, confidence)

    with torch.no_grad():
        sample_idx = 0
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            probs = torch.nn.functional.softmax(output, dim=1)
            pred = output.max(1)[1]

            for i in range(len(target)):
                all_preds.append(pred[i].item())
                all_targets.append(target[i].item())
                all_probs.append(probs[i].cpu().numpy())

                if pred[i] != target[i]:
                    wrong_examples.append((
                        sample_idx,
                        target[i].item(),
                        pred[i].item(),
                        probs[i][pred[i]].item()
                    ))
                sample_idx += 1

    metrics = calculate_metrics(np.array(all_preds), np.array(all_targets),
                                np.array(all_probs), len(class_names))

    cm = metrics['confusion_matrix']
    class_accuracy = []
    for i in range(len(class_names)):
        total = cm[i].sum()
        correct = cm[i][i]
        class_accuracy.append(correct / total if total > 0 else 0)

    wrong_examples.sort(key=lambda x: x[3], reverse=True)

    num_show = min(12, len(wrong_examples))
    if num_show > 0:
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        axes = axes.flatten()

        for i in range(num_show):
            img_idx, true_label, pred_label, conf = wrong_examples[i]
            img_path = dataset.dataset.images[img_idx] if hasattr(dataset, 'dataset') else dataset.images[img_idx]

            img = Image.open(img_path)
            if img.mode == 'P' and 'transparency' in img.info:
                img = img.convert('RGBA').convert('RGB')
            else:
                img = img.convert('RGB')

            axes[i].imshow(img)
            axes[i].axis('off')
            axes[i].set_title(f'True: {class_names[true_label]}\nPred: {class_names[pred_label]}\nConf: {conf:.2%}',
                            fontsize=9, color='red')

        for i in range(num_show, 12):
            axes[i].axis('off')

        plt.suptitle(f'{model_name} - Most Confident Mistakes', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'plots/{model_name.lower()}_mistakes.png', dpi=300, bbox_inches='tight')
        plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = ['green' if acc > 0.8 else 'orange' if acc > 0.6 else 'red' for acc in class_accuracy]
    axes[0].bar(range(len(class_names)), class_accuracy, color=colors, alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Per-Class Accuracy')
    axes[0].set_xticks(range(len(class_names)))
    axes[0].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0].axhline(np.mean(class_accuracy), color='blue', linestyle='--', linewidth=2,
                    label=f'Mean: {np.mean(class_accuracy):.2%}')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)

    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='RdYlGn',
                xticklabels=class_names, yticklabels=class_names, ax=axes[1], vmin=0, vmax=1)
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True')
    axes[1].set_title('Confusion Matrix (Normalized)')

    plt.suptitle(f'{model_name} - Error Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'plots/{model_name.lower()}_error_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

    return {
        'class_accuracy': class_accuracy,
        'best_class': (class_names[np.argmax(class_accuracy)], max(class_accuracy)),
        'worst_class': (class_names[np.argmin(class_accuracy)], min(class_accuracy)),
        'total_errors': len(wrong_examples)
    }


# 7. Візуалізація результатів для оптимізованих моделей (використовуємо існуючі функції)

lenet_analysis = analyze_errors_and_visualize(
    optimized_lenet_results[0], val_loader, device,
    ds_train.classes, 'LeNet_Optimized', val_dataset
)

alexnet_analysis = analyze_errors_and_visualize(
    optimized_alexnet_results[0], val_loader, device,
    ds_train.classes, 'AlexNet_Optimized', val_dataset
)

# 8. Написати висновки щодо отриманих результатів.

#  Оптимізація гіперпараметрів через Optuna покращила AlexNet з 82.29% до 86.94%
#  accuracy (+4.65%), знизивши loss з 0.65 до 0.48 та підвищивши ROC-AUC до
#  0.9818. 
# 
# Критичним виявився підбір learning rate (1.3×10⁻⁵ - у 77 разів менше baseline) 
# у комбінації з weight decay (4.52×10⁻⁵) та оптимальним dropout (0.412),
#  що забезпечило стабільне навчання без переобладнання. 
# 
# Всі метрики якості покращились: Precision +3.7%, Recall +4.9%, F1-Score +4.5%

# AlexNet Optimized найкраще розпізнає Bikes (96.75%), Planes (94.16%) та Auto Rickshaws (94.05%),
# але має труднощі з Cars (72.41%) та Trains (72.67%), які візуально схожі на Auto Rickshaws через подібність форм.
# 
# Візуалізація помилок показала, що модель плутається на нестандартних ракурсах (велосипеди зверху схожі на мотоцикли),
# яскравих розфарбуваннях та зображеннях з водяними знаками. 
# 
# LeNet демонструє критичну confusion: 53.45% Cars класифікуються як Ships,
# а середня accuracy лише 54.78%, що робить цю архітектуру непридатною для даної задачі.
