import torchaudio
import soundfile as sf
import torch
import argparse
import os, sys, inspect
import matplotlib.pyplot as plt
import numpy as np
import random
from bird import BIRD
from torchaudio.datasets import LIBRISPEECH
from augment import RT60
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# =================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#print(device)

def custom_load(filepath, **kwargs):
    # Legge il file usando soundfile (stabile su Windows)
    data, sr = sf.read(filepath)
    # Lo trasforma in un formato che PyTorch capisce
    tensor = torch.from_numpy(data).float()
    # Sistema le dimensioni dell'audio (canali, tempo)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    elif tensor.shape[0] > tensor.shape[1]:
        tensor = tensor.transpose(0, 1)
    return tensor, sr

# Sovrascriviamo la funzione originale di torchaudio
torchaudio.load = custom_load
# =================================================================

# Import degli altri moduli del progetto BIRD
current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 

# Configurazione argomenti
parser = argparse.ArgumentParser()
parser.add_argument('--root', default='', type=str, help='Root to save the datasets')
parser.add_argument('--folds_train', default=list(range(1, 81)), type=int, nargs='+', help='List of BIRD folds for training')
parser.add_argument('--folds_eval', default=list(range(81, 91)), type=int, nargs='+', help='List of BIRD folds for validation')
parser.add_argument('--folds_test', default=list(range(91, 101)), type=int, nargs='+', help='List of BIRD folds for test')

args = parser.parse_args()

# Caricamento Dataset RIR (BIRD)
folder_in_archive_rir = 'Bird'
rir_train = BIRD(root=args.root, folder_in_archive=folder_in_archive_rir, folds=args.folds_train)
rir_eval = BIRD(root=args.root, folder_in_archive=folder_in_archive_rir, folds=args.folds_eval)
rir_test = BIRD(root=args.root, folder_in_archive=folder_in_archive_rir, folds=args.folds_test)

# Caricamento Dataset Speech (LibriSpeech)
folder_in_archive_speech = 'LibriSpeech'
speech_train = LIBRISPEECH(root=args.root, folder_in_archive=folder_in_archive_speech, url='train-clean-100', download=False)
speech_eval = LIBRISPEECH(root=args.root, folder_in_archive=folder_in_archive_speech, url='dev-clean', download=False)
speech_test = LIBRISPEECH(root=args.root, folder_in_archive=folder_in_archive_speech, url='test-clean', download=False)

augmented_train = RT60(rir=rir_train, speech=speech_train, samples_count=50000)
augmented_val = RT60(rir=rir_eval, speech=speech_eval, samples_count=5000)
augmented_test = RT60(rir=rir_test, speech=speech_test, samples_count=5000)

batch_size = 64
num_workers = 0
train_loader = DataLoader(
    augmented_train, 
    batch_size=batch_size, 
    shuffle=True, 
    num_workers=num_workers,
    pin_memory=(device == "cuda")
)
# Forma del batch (spettrogrammi): torch.Size([32, 2, 257, 313])
# Forma del batch (etichette): torch.Size([32])

val_loader = torch.utils.data.DataLoader(
    augmented_val,
    batch_size=batch_size,
    shuffle=False,
    drop_last=False,
    num_workers=num_workers,
    pin_memory=(device == "cuda")
)


test_loader = torch.utils.data.DataLoader(
    augmented_test,
    batch_size=batch_size,
    shuffle=False,
    drop_last=False,
    num_workers=num_workers,
    pin_memory=(device == "cuda")
)

class RT60_CNN(nn.Module):
    def __init__(self):
        super(RT60_CNN, self).__init__()
        
        # Strati Convoluzionali con i parametri del PDF e il padding calcolato
        self.conv1 = nn.Conv2d(2, 16, kernel_size=(1, 10), stride=(1, 2), padding=(0, 5))
        self.conv2 = nn.Conv2d(16, 16, kernel_size=(1, 10), stride=(1, 3), padding=(0, 5))
        self.conv3 = nn.Conv2d(16, 16, kernel_size=(1, 11), stride=(1, 3), padding=(0, 5))
        self.conv4 = nn.Conv2d(16, 16, kernel_size=(1, 11), stride=(1, 2), padding=(0, 5))
        self.conv5 = nn.Conv2d(16, 16, kernel_size=(3, 8), stride=(2, 2), padding=(1, 4))
        self.conv6 = nn.Conv2d(16, 16, kernel_size=(4, 7), stride=(2, 1), padding=(2, 4))

        # Strati Fully Connected
        self.head_t60 = nn.Sequential(nn.Linear(7280, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.head_edt = nn.Sequential(nn.Linear(7280, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.head_c50 = nn.Sequential(nn.Linear(7280, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.head_d50 = nn.Sequential(nn.Linear(7280, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
        
     

    def forward(self, x):
        # Passaggio convoluzionale
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.relu(self.conv5(x))
        x = F.relu(self.conv6(x))

        # Flattening (da 4D a 2D per i livelli Dense)
        x = x.view(x.size(0), -1) 
        
        t60 = self.head_t60(x)
        edt = self.head_edt(x)
        c50 = self.head_c50(x)
        d50 = self.head_d50(x)
        
        # Uniamo i risultati in un unico tensore [Batch, 4]
        return torch.cat([t60, edt, c50, d50], dim=1)
    

def init_weights(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)



# FUNZIONE DI TRAINING
def train(model, criterion, optimizer, epoch, log_interval):
    model.train()  # Imposta il modello in modalità addestramento
    running_loss = 0.0

    for batch_idx, (data, target) in enumerate(train_loader):
        # Spostiamo i dati sulla GPU (se disponibile) o CPU
        # data: [32, 2, 257, 313], target: [32]

        # 1. Ottieni il modulo (magnitudo) dai numeri complessi
        magnitude = torch.abs(data) 
    
        # 2. Trasforma in Log-Power Spectrogram (in dB)
        log_power_spec = 20 * torch.log10(magnitude + 1e-8)

        # Questo porta i dati ad avere Media 0 e Varianza 1
        data = (log_power_spec - log_power_spec.mean(dim=(1,2,3), keepdim=True)) / (log_power_spec.std(dim=(1,2,3), keepdim=True) + 1e-8)
        # 3. Sposta sul device
        data = data.to(device)
        target = target.to(device).float() # Assicuriamoci che il target sia float per la loss

        # 1. Forward pass: calcola la previsione del modello
        output = model(data)

        # 2. Calcolo della perdita (Loss)
        loss_t60 = criterion(output[:, 0], target[:, 0])
        loss_edt = criterion(output[:, 1], target[:, 1])
        loss_c50 = criterion(output[:, 2], target[:, 2])
        loss_d50 = criterion(output[:, 3], target[:, 3])

        # Somma pesata (tutti i parametri sono acusticamente correlati)
        loss = loss_t60 + loss_edt + (loss_c50*8) + loss_d50

        # 3. Backpropagation (il "cuore" dell'apprendimento)
        optimizer.zero_grad() # Reset dei gradienti precedenti
        loss.backward()       # Calcola quanto ogni peso ha sbagliato
        optimizer.step()      # Aggiorna i pesi per ridurre l'errore

        running_loss += loss.item()

        # 4. Statistiche di log
        if batch_idx % log_interval == 0:
            print(f"Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} "
                  f"({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}")
            
    # Registriamo la loss per i grafici finali
    train_losses.append(running_loss / len(train_loader))
        
    


def evaluate(model, loader, criterion, device):
    model.eval()  # 1. Fondamentale: disattiva Dropout e BatchNormalization
    mse_total = 0
    mse_t60, mse_edt, mse_c50, mse_d50 = 0, 0, 0, 0
    
    # 2. Disabilita il calcolo dei gradienti (risparmia memoria e tempo)
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(loader):
            # Stesso preprocessing del training
            magnitude = torch.abs(data) 
            log_power_spec = 20 * torch.log10(magnitude + 1e-8)
            # Normalizzazione (deve essere identica a quella del train)
            data = (log_power_spec - log_power_spec.mean(dim=(1,2,3), keepdim=True)) / (log_power_spec.std(dim=(1,2,3), keepdim=True) + 1e-8)            
            data, target = data.to(device), target.to(device).float()
            
            # Predizione
            output = model(data)
            
            if batch_idx == 0:
                print("\n--- Esempi di Predizione (Primi 5 del Test Set) ---")
                for i in range(5):
                    print(f"Esempio {i+1}:")
                    print(f"  T60  -> Reale: {target[i,0]:.2f}s | Pred: {output[i,0]:.2f}s")
                    print(f"  EDT  -> Reale: {target[i,1]:.2f}s | Pred: {output[i,1]:.2f}s")
                    print(f"  C50  -> Reale: {target[i,2]*20:.1f}dB | Pred: {output[i,2]*20:.1f}dB") # Denormalizzato
                    print(f"  D50  -> Reale: {target[i,3]:.2f} | Pred: {output[i,3]:.2f}")
                print("--------------------------------------------------\n")


            # Calcolo MSE per ogni parametro
            mse_t60 += F.mse_loss(output[:, 0], target[:, 0]).item()
            mse_edt += F.mse_loss(output[:, 1], target[:, 1]).item()
            mse_c50 += F.mse_loss(output[:, 2], target[:, 2]).item()
            mse_d50 += F.mse_loss(output[:, 3], target[:, 3]).item()

    n_batches = len(loader)
    print(f"\n--- RISULTATI TEST SET (RMSE) ---")
    print(f"T60  : {(mse_t60/n_batches)**0.5:.4f} s")
    print(f"EDT  : {(mse_edt/n_batches)**0.5:.4f} s")
    # Moltiplichiamo per 20 per avere l'errore reale in dB
    print(f"C50  : {((mse_c50/n_batches)**0.5)*20:.2f} dB") 
    print(f"D50  : {(mse_d50/n_batches)**0.5:.4f} (0-1)")
    
    avg_loss = (mse_t60 + mse_edt + mse_c50 + mse_d50) / n_batches
    
    
    val_losses_detailed['t60'].append((mse_t60/n_batches)**0.5)
    val_losses_detailed['edt'].append((mse_edt/n_batches)**0.5)
    val_losses_detailed['c50'].append(((mse_c50/n_batches)**0.5)*20) # In dB
    val_losses_detailed['d50'].append((mse_d50/n_batches)**0.5)
    
    return avg_loss, (mse_t60/n_batches)**0.5


model = RT60_CNN().to(device)
model.apply(init_weights) # Applica l'inizializzazione

# Criterio: Mean Squared Error (MSE) per la regressione
criterion = nn.MSELoss()
# Ottimizzatore: Adam con un learning rate iniziale standard
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=2, factor=0.5)

# -----configurazione per Early Stopping-----
best_val_loss = float('inf')
patience_counter = 0
early_stop_patience = 7  # Si ferma se non migliora per 7 epoche

train_losses = []
eval_losses = []
val_losses_detailed = {'t60': [], 'edt': [], 'c50': [], 'd50': []}

log_interval = 10
n_epoch = 10

name_model = "MultiParameters_model_50K_64.pth"
print(f"Inizio addestramento su {device}...")
for epoch in range(1, n_epoch + 1):
    train(model, criterion, optimizer, epoch, log_interval)
    val_loss, val_rmsert60 = evaluate(model, val_loader, criterion, device)
    eval_losses.append(val_loss)
    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]['lr']
    print(f"Fine Epoca {epoch} - LR attuale: {current_lr:.6f}")

    # LOGICA EARLY STOPPING E SALVATAGGIO BEST MODEL
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        # Salviamo il modello migliore (non l'ultimo)
        torch.save(model.state_dict(), name_model)
        print(f" >>> Record! Modello salvato (Val Loss migliorata)")
    else:
        patience_counter += 1
        print(f" >>> Nessun miglioramento per {patience_counter}/{early_stop_patience} epoche")

    if patience_counter >= early_stop_patience:
        print("\n[EARLY STOPPING] Il modello ha smesso di imparare. Interruzione preventiva.")
        break


# Al termine del loop, carichiamo il modello migliore per il test finale
model = RT60_CNN().to(device)
model.load_state_dict(torch.load(name_model))
print("\nModello ottimale caricato per la valutazione finale.")


def plot_loss(train, test):
    plt.figure(figsize=(10, 6))
    # Disegna la curva di training
    plt.plot(train, label='Training Loss', color='blue', linewidth=2)
    # Disegna la curva di test
    plt.plot(test, label='Validation Loss', color='red', linestyle='--', linewidth=2)
    plt.title('Confronto Loss: Training vs Validation')
    plt.xlabel('Epoche')
    plt.ylabel('Errore (MSE)')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    # plt.savefig('andamento_training.png')
    plt.show()

def plot_loss_detailed(history):
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Andamento Errore (RMSE) per Singolo Parametro', fontsize=16)
    # T60
    axs[0, 0].plot(history['t60'], color='blue', marker='o')
    axs[0, 0].set_title('T60 (Secondi)')
    axs[0, 0].grid(True)
    # EDT
    axs[0, 1].plot(history['edt'], color='green', marker='o')
    axs[0, 1].set_title('EDT (Secondi)')
    axs[0, 1].grid(True)
    # C50
    axs[1, 0].plot(history['c50'], color='red', marker='o')
    axs[1, 0].set_title('C50 (Decibel)')
    axs[1, 0].grid(True)
    # D50
    axs[1, 1].plot(history['d50'], color='purple', marker='o')
    axs[1, 1].set_title('D50 (0-1)')
    axs[1, 1].grid(True)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# Chiamata alla funzione
plot_loss(train_losses, eval_losses)
plot_loss_detailed(val_losses_detailed)


evaluate(model, test_loader, criterion, device)
