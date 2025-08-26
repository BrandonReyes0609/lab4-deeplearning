# ============================================================
# Laboratorio 4 - CNN (MNIST) con Benchmark vs MLP (Lab 3)
# ============================================================
# Contenido:
# 1) Investigación (comentarios) sobre Conv2d, MaxPool2d, AvgPool2d y normalización
# 2) Dataset y DataLoaders con normalización para MNIST
# 3) Modelos: MLP (baseline) y CNN (requisito)
# 4) Funciones: contar parámetros, entrenar, evaluar, matriz de confusión
# 5) Experimentos: variar filtros, capas FC, optimizador (SGD/Adam)
# 6) Benchmark: comparación de accuracy y parámetros + confusión para ambos
#
# Nota de estilo: Código escrito de forma explícita para principiantes (sin "trucos"),
# sin f-strings, con prints sencillos y comentarios detallados.

# =========================
# 1) Investigación (breve)
# =========================
# Conv2d:
# - Entrada: Tensor con forma (batch, canales, alto, ancho)
# - Parámetros clave: in_channels, out_channels (cantidad de filtros),
#   kernel_size, stride, padding, bias. Produce mapas de características.
# - Uso: extraer patrones espaciales locales (bordes, texturas).
#
# MaxPool2d:
# - Entrada: mapas de características (salida de Conv/activación).
# - Parámetros: kernel_size, stride, padding.
# - Uso: reduce dimensionalidad tomando el valor máximo por ventana.
#
# AvgPool2d:
# - Igual que MaxPool, pero toma el promedio; suaviza características.
#
# Normalización en MNIST:
# - Escalar intensidades de [0, 255] a [0, 1] con ToTensor().
# - Estandarizar con media y desviación del dataset: mean=0.1307, std=0.3081.
# - Beneficia la estabilidad del entrenamiento, acelera convergencia y ayuda contra overfitting.

import os
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# =========================
# CONFIGURACIÓN
# =========================
SEED = 42
BATCH_SIZE = 128
EPOCHS = 5              # Puedes subir a 10-15 para mejores resultados
LEARNING_RATE = 0.001
USE_ADAM_FOR_CNN = True # True: Adam, False: SGD
USE_ADAM_FOR_MLP = True # Puedes variar esto
SGD_MOMENTUM = 0.9
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Hiperparámetros de la CNN (experimenta con estos):
CNN_CONV1_OUT = 16      # filtros de la capa conv1 (ej: 16, 32)
CNN_CONV2_OUT = 32      # filtros de la capa conv2 (ej: 32, 64)
FC_HIDDEN_UNITS = 128   # neuronas en la capa totalmente conectada

# Semilla para reproducibilidad simple
def set_seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)

set_seed(SEED)

print("Dispositivo: " + str(DEVICE))

# =========================
# 2) DATASET + DATALOADERS
# =========================
# Normalización típica de MNIST:
# mean=0.1307, std=0.3081
transform_train = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

data_dir = "./data_mnist"

train_dataset = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform_train)
test_dataset  = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

print("Tamaño train: " + str(len(train_dataset)))
print("Tamaño test: " + str(len(test_dataset)))

# =========================
# 3) MODELOS
# =========================

# 3.1) MLP baseline (tipo Lab 3)
class SimpleMLP(nn.Module):
    """
    MLP sencillo para MNIST:
    - Entrada: 28*28 = 784
    - Dos capas ocultas con ReLU
    - Salida: 10 clases
    """
    def __init__(self, hidden1=256, hidden2=128):
        super(SimpleMLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28*28, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

# 3.2) CNN requerida
class SimpleCNN(nn.Module):
    """
    CNN para MNIST que cumple requisitos:
    - Al menos 2 Conv2d
    - Al menos 2 Pooling
    - FC final con 10 neuronas
    """
    def __init__(self, conv1_out, conv2_out, fc_hidden):
        super(SimpleCNN, self).__init__()
        # Entrada MNIST: (1, 28, 28)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=conv1_out, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 28->14

        self.conv2 = nn.Conv2d(in_channels=conv1_out, out_channels=conv2_out, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 14->7

        # Tamaño después de 2 poolings: 7x7, canales = conv2_out
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(conv2_out * 7 * 7, fc_hidden)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(fc_hidden, 10)

    def forward(self, x):
        x = self.conv1(x)   # -> (conv1_out, 28, 28)
        x = self.relu1(x)
        x = self.pool1(x)   # -> (conv1_out, 14, 14)

        x = self.conv2(x)   # -> (conv2_out, 14, 14)
        x = self.relu2(x)
        x = self.pool2(x)   # -> (conv2_out, 7, 7)

        x = self.flatten(x) # -> (conv2_out * 7 * 7)
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.fc2(x)
        return x

# =========================
# 4) UTILIDADES DE ENTRENAMIENTO
# =========================
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(dataloader):
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss = total_loss + loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total = total + targets.size(0)
        correct = correct + (predicted == targets).sum().item()

    avg_loss = total_loss / float(total)
    accuracy = 100.0 * float(correct) / float(total)
    return avg_loss, accuracy

def evaluate(model, dataloader, criterion, device, compute_confusion=False):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    all_targets = []
    all_preds = []

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss = total_loss + loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total = total + targets.size(0)
            correct = correct + (predicted == targets).sum().item()

            if compute_confusion:
                all_targets.extend(targets.cpu().numpy().tolist())
                all_preds.extend(predicted.cpu().numpy().tolist())

    avg_loss = total_loss / float(total)
    accuracy = 100.0 * float(correct) / float(total)

    cm = None
    if compute_confusion:
        cm = confusion_matrix(all_targets, all_preds)

    return avg_loss, accuracy, cm

def plot_history(train_losses, val_losses, train_accs, val_accs, title_prefix):
    # Gráfica de pérdidas
    plt.figure()
    plt.plot(range(1, len(train_losses)+1), train_losses, label="train_loss")
    plt.plot(range(1, len(val_losses)+1), val_losses, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title_prefix + " - Loss")
    plt.legend()
    plt.show()

    # Gráfica de accuracy
    plt.figure()
    plt.plot(range(1, len(train_accs)+1), train_accs, label="train_acc")
    plt.plot(range(1, len(val_accs)+1), val_accs, label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title(title_prefix + " - Accuracy")
    plt.legend()
    plt.show()

def plot_confusion_matrix(cm, title_text):
    # cm es una matriz 10x10 para MNIST
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title_text)
    plt.colorbar()
    tick_marks = np.arange(10)
    plt.xticks(tick_marks, tick_marks)
    plt.yticks(tick_marks, tick_marks)
    plt.xlabel("Predicho")
    plt.ylabel("Verdadero")
    plt.tight_layout()
    plt.show()

# =========================
# 5) EXPERIMENTOS
# =========================

# 5.1) ENTRENAR MLP (baseline)
mlp_model = SimpleMLP(hidden1=256, hidden2=128).to(DEVICE)
mlp_params = count_parameters(mlp_model)
print("Parámetros MLP: " + str(mlp_params))

criterion = nn.CrossEntropyLoss()

if USE_ADAM_FOR_MLP:
    optimizer_mlp = optim.Adam(mlp_model.parameters(), lr=LEARNING_RATE)
else:
    optimizer_mlp = optim.SGD(mlp_model.parameters(), lr=LEARNING_RATE, momentum=SGD_MOMENTUM)

mlp_train_losses = []
mlp_val_losses = []
mlp_train_accs = []
mlp_val_accs = []

print("Entrenando MLP...")
for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(mlp_model, train_loader, criterion, optimizer_mlp, DEVICE)
    val_loss, val_acc, _ = evaluate(mlp_model, test_loader, criterion, DEVICE, compute_confusion=False)

    mlp_train_losses.append(train_loss)
    mlp_val_losses.append(val_loss)
    mlp_train_accs.append(train_acc)
    mlp_val_accs.append(val_acc)

    print("Epoch " + str(epoch+1) + "/" + str(EPOCHS) + " | Train Loss: " + str(round(train_loss, 4)) + " | Val Loss: " + str(round(val_loss, 4)) + " | Train Acc: " + str(round(train_acc, 2)) + "% | Val Acc: " + str(round(val_acc, 2)) + "%")

# 5.2) ENTRENAR CNN
cnn_model = SimpleCNN(conv1_out=CNN_CONV1_OUT, conv2_out=CNN_CONV2_OUT, fc_hidden=FC_HIDDEN_UNITS).to(DEVICE)
cnn_params = count_parameters(cnn_model)
print("Parámetros CNN: " + str(cnn_params))

if USE_ADAM_FOR_CNN:
    optimizer_cnn = optim.Adam(cnn_model.parameters(), lr=LEARNING_RATE)
else:
    optimizer_cnn = optim.SGD(cnn_model.parameters(), lr=LEARNING_RATE, momentum=SGD_MOMENTUM)

cnn_train_losses = []
cnn_val_losses = []
cnn_train_accs = []
cnn_val_accs = []

print("Entrenando CNN...")
for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(cnn_model, train_loader, criterion, optimizer_cnn, DEVICE)
    val_loss, val_acc, _ = evaluate(cnn_model, test_loader, criterion, DEVICE, compute_confusion=False)

    cnn_train_losses.append(train_loss)
    cnn_val_losses.append(val_loss)
    cnn_train_accs.append(train_acc)
    cnn_val_accs.append(val_acc)

    print("Epoch " + str(epoch+1) + "/" + str(EPOCHS) + " | Train Loss: " + str(round(train_loss, 4)) + " | Val Loss: " + str(round(val_loss, 4)) + " | Train Acc: " + str(round(train_acc, 2)) + "% | Val Acc: " + str(round(val_acc, 2)) + "%")

# =========================
# 6) BENCHMARK Y MATRICES DE CONFUSIÓN
# =========================
print("\n=== EVALUACIÓN FINAL (MLP) ===")
mlp_test_loss, mlp_test_acc, mlp_cm = evaluate(mlp_model, test_loader, criterion, DEVICE, compute_confusion=True)
print("MLP - Test Loss: " + str(round(mlp_test_loss, 4)) + " | Test Acc: " + str(round(mlp_test_acc, 2)) + "%")

print("\n=== EVALUACIÓN FINAL (CNN) ===")
cnn_test_loss, cnn_test_acc, cnn_cm = evaluate(cnn_model, test_loader, criterion, DEVICE, compute_confusion=True)
print("CNN - Test Loss: " + str(round(cnn_test_loss, 4)) + " | Test Acc: " + str(round(cnn_test_acc, 2)) + "%")

print("\n=== COMPARACIÓN DE PARÁMETROS ===")
print("Parámetros MLP: " + str(mlp_params))
print("Parámetros CNN: " + str(cnn_params))

# Graficar historia de entrenamiento
plot_history(mlp_train_losses, mlp_val_losses, mlp_train_accs, mlp_val_accs, "MLP")
plot_history(cnn_train_losses, cnn_val_losses, cnn_train_accs, cnn_val_accs, "CNN")

# Matrices de confusión
plot_confusion_matrix(mlp_cm, "Matriz de Confusión - MLP")
plot_confusion_matrix(cnn_cm, "Matriz de Confusión - CNN")

# Guardar matrices como imágenes (opcional)
os.makedirs("resultados_lab4", exist_ok=True)
plt.imsave("resultados_lab4/confusion_mlp.png", mlp_cm)
plt.imsave("resultados_lab4/confusion_cnn.png", cnn_cm)

# Resumen textual para tu informe
print("\n===== RESUMEN =====")
print("Accuracy MLP (%): " + str(round(mlp_test_acc, 2)))
print("Accuracy CNN (%): " + str(round(cnn_test_acc, 2)))
print("Parámetros MLP: " + str(mlp_params))
print("Parámetros CNN: " + str(cnn_params))
print("Observa las curvas de loss/accuracy y las matrices de confusión para analizar errores.\n")
