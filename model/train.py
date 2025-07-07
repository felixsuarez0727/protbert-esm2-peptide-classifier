import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
import seaborn as sns
import os

from model.dataset import PepDataset
from model.model import FeatureFusionClassifier

"""
Entrenamiento y evaluación de un clasificador de péptidos usando modelos preentrenados ProtBERT y ESM2.
Incluye división estratificada, early stopping, ajuste de learning rate y visualización de métricas.
"""

# Configuración
SEED = 42
BATCH_SIZE = 16
MAX_EPOCHS = 40
PATIENCE = 5
SPLIT_RATIOS = [0.81, 0.09, 0.10]  # Train, Val, Test

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def load_data():
    """
    Carga y divide los datos en conjuntos de entrenamiento, validación y test de forma estratificada.
    Returns:
        tuple: ((train_seq, train_lbl), (val_seq, val_lbl), (test_seq, test_lbl))
    """
    df = pd.read_csv('data/custom_data.csv')
    sequences = df['sequence'].values
    labels = df['label'].values
    
    # División estratificada
    split = StratifiedShuffleSplit(n_splits=1, test_size=SPLIT_RATIOS[2], random_state=SEED)
    train_val_idx, test_idx = next(split.split(sequences, labels))
    
    train_val_sequences = sequences[train_val_idx]
    train_val_labels = labels[train_val_idx]
    
    split2 = StratifiedShuffleSplit(n_splits=1, test_size=SPLIT_RATIOS[1]/(1-SPLIT_RATIOS[2]), random_state=SEED)
    train_idx, val_idx = next(split2.split(train_val_sequences, train_val_labels))
    
    return (
        (train_val_sequences[train_idx], train_val_labels[train_idx]), 
        (train_val_sequences[val_idx], train_val_labels[val_idx]),
        (sequences[test_idx], labels[test_idx])   
    )

def main():
    """
    Ejecuta el ciclo de entrenamiento, validación y test del modelo, mostrando métricas y guardando el mejor modelo.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Cargar datos
    (train_seq, train_lbl), (val_seq, val_lbl), (test_seq, test_lbl) = load_data()
    
    # Crear datasets y dataloaders
    train_dataset = PepDataset(train_seq, train_lbl)
    val_dataset = PepDataset(val_seq, val_lbl)
    test_dataset = PepDataset(test_seq, test_lbl)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    
    # Modelo y optimizador
    model = FeatureFusionClassifier().to(device)
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.1)
    criterion = nn.CrossEntropyLoss()
    
    # Entrenamiento
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    for epoch in range(MAX_EPOCHS):
        model.train()
        train_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            
            bert_input = {k: v.to(device) for k, v in batch['bert_input'].items()}
            esm_input = {k: v.to(device) for k, v in batch['esm_input'].items()}
            labels = batch['label'].to(device)
            
            outputs = model(bert_input, esm_input)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validación
        model.eval()
        val_loss = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_loader:
                bert_input = {k: v.to(device) for k, v in batch['bert_input'].items()}
                esm_input = {k: v.to(device) for k, v in batch['esm_input'].items()}
                labels = batch['label'].to(device)
                
                outputs = model(bert_input, esm_input)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        val_acc = accuracy_score(all_labels, all_preds)
        val_f1 = f1_score(all_labels, all_preds)
        
        print(f'Epoch {epoch+1}/{MAX_EPOCHS}')
        print(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')
        print(f'Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}')
        
        # Early stopping y LR scheduling
        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), 'best_model.pt')
        else:
            epochs_no_improve += 1
            if epochs_no_improve == PATIENCE:
                print(f'Early stopping at epoch {epoch+1}')
                break
    
    # Evaluación final
    model.load_state_dict(torch.load('best_model.pt'))
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            bert_input = {k: v.to(device) for k, v in batch['bert_input'].items()}
            esm_input = {k: v.to(device) for k, v in batch['esm_input'].items()}
            labels = batch['label'].to(device)
            
            outputs = model(bert_input, esm_input)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Métricas
    print('\nTest Results:')
    print(classification_report(all_labels, all_preds))
    
    # Matriz de confusión
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicho')
    plt.ylabel('Real')
    plt.title('Matriz de Confusión')
    plt.savefig('confusion_matrix.png')
    plt.close()

if __name__ == '__main__':
    main()
