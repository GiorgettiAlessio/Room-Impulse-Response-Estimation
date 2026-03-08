import torchaudio
import soundfile as sf
import torch
import argparse
import os, sys, inspect
import numpy as np
import random
from bird import BIRD
from torchaudio.datasets import LIBRISPEECH
from augment import RIR
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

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

print("scarico bird")

# Caricamento Dataset RIR (BIRD)
folder_in_archive_rir = 'Bird'
rir_train = BIRD(root=args.root, folder_in_archive=folder_in_archive_rir, folds=args.folds_train)
rir_eval = BIRD(root=args.root, folder_in_archive=folder_in_archive_rir, folds=args.folds_eval)
rir_test = BIRD(root=args.root, folder_in_archive=folder_in_archive_rir, folds=args.folds_test)

print("scarico libri")


# Caricamento Dataset Speech (LibriSpeech)
folder_in_archive_speech = 'LibriSpeech'
speech_train = LIBRISPEECH(root=args.root, folder_in_archive=folder_in_archive_speech, url='train-clean-100', download=False)
speech_eval = LIBRISPEECH(root=args.root, folder_in_archive=folder_in_archive_speech, url='dev-clean', download=False)
speech_test = LIBRISPEECH(root=args.root, folder_in_archive=folder_in_archive_speech, url='test-clean', download=False)

augmented_train = RIR(rir=rir_train, speech=speech_train, samples_count=20000)
augmented_val = RIR(rir=rir_eval, speech=speech_eval, samples_count=2000)
augmented_test = RIR(rir=rir_test, speech=speech_test, samples_count=5000)


print("parto test")
batch_size = 32
num_workers = 0
train_loader = DataLoader(
    augmented_train, 
    batch_size=batch_size, 
    shuffle=True, 
    num_workers=num_workers,
    pin_memory=(device == "cuda")
)
#Forma del batch (spettrogrammi): torch.Size([32, 2, 257, 313])
#Forma del batch (etichette): torch.Size([32])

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

# --- INIZIO TRAINING ---
print(f"Dati caricati nei batch")

class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(UpBlock, self).__init__()
        # Parametri dal paper: kernel=41, padding=20 (r=41, 21-r/2=1)
        # La formula nel paper per il padding è (kernel-1)/2 [cite: 348, 378]
        self.conv = nn.ConvTranspose1d(
            in_channels, out_channels, 
            kernel_size=41, stride=stride, padding=20, output_padding=stride-1
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.PReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))
    


class S2IR_Generator(nn.Module):
    def __init__(self):
        super(S2IR_Generator, self).__init__()
        
        # --- ENCODER (Adattato alla tua CNN) ---
        # Supponendo che il tuo spettrogramma passi attraverso 
        # i tuoi strati attuali fino a un collo di bottiglia
        self.encoder = nn.Sequential(
            
            nn.Conv2d(4, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64), # Aggiunto per stabilità
            
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), # Nuovo strato per estrarre più feature
            nn.ReLU(),
            
            nn.AdaptiveAvgPool2d((8, 8)), 
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 2048) # Raddoppiato lo spazio latente a 2048
            # nn.Flatten(),
            # nn.Linear(128 * 65 * 79, 1024) 
        )

        # --- DECODER (Dallo schema del paper) [cite: 348, 380] ---
        # Passiamo dalle feature latenti (Length 16) alla RIR (Length 16384)
        self.decoder_input = nn.Linear(2048, 1024 * 16)
        
        self.decoder = nn.Sequential(
            UpBlock(1024, 512, stride=4),  # Length: 16 -> 64 [cite: 354]
            UpBlock(512, 256, stride=4),   # Length: 64 -> 256 [cite: 354]
            UpBlock(256, 128, stride=4),   # Length: 256 -> 1024 [cite: 360]
            UpBlock(128, 64, stride=4),    # Length: 1024 -> 4096 [cite: 360]
            UpBlock(64, 32, stride=2),     # 4096 -> 8192  (Nuovo strato)
            UpBlock(32, 32, stride=2),     # 8192 -> 16384 (Nuovo strato)
            
            # Layer finale per collassare i canali a 1 [cite: 367, 383]
            nn.ConvTranspose1d(32, 1, kernel_size=41, stride=1, padding=20),
            nn.Tanh() # Fondamentale perché la RIR ha valori positivi e negativi 
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder_input(x).view(-1, 1024, 16)
        rir = self.decoder(x)
        return rir.squeeze(1) # Ritorna (Batch, 16384)
    

class S2IR_Discriminator(nn.Module):
    def __init__(self):
        super(S2IR_Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=41, stride=4, padding=20),
            nn.LeakyReLU(0.2),

            nn.Conv1d(64, 128, kernel_size=41, stride=4, padding=20),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            
            nn.Conv1d(128, 256, kernel_size=41, stride=4, padding=20),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),

            nn.Flatten(),
            nn.Linear(256 * 256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x.unsqueeze(1))




def plot_rir_comparison(rir_true, rir_pred, epoch, folder="rir_comparison", sample_rate=16000):
    rir_true_np = rir_true.detach().cpu().numpy().flatten()
    rir_pred_np = rir_pred.detach().cpu().numpy().flatten()
    
    # 1. Calcolo Inviluppi (per visualizzare la densità)
    def get_env(sig):
        return np.convolve(np.abs(sig), np.ones(51)/51, mode='same')
    
    env_true = get_env(rir_true_np)
    env_pred = get_env(rir_pred_np)

    # 2. Calcolo EDR
    def get_edr(sig):
        en = sig**2
        edr = np.flip(np.cumsum(np.flip(en)))
        return 10 * np.log10(edr / (np.max(edr) + 1e-10) + 1e-10)

    edr_true = get_edr(rir_true_np)
    edr_pred = get_edr(rir_pred_np)
    
    time_axis = np.linspace(0, len(rir_true_np)/sample_rate, len(rir_true_np))

    # 3. Creazione Grafico a 3 Subplot
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15))
    fig.suptitle(f'Analisi Dettagliata S2IR-GAN - Epoca {epoch}', fontsize=16)

    # Time Domain
    ax1.plot(time_axis, rir_true_np, label='Target', alpha=0.5, color='#1f77b4')
    ax1.plot(time_axis, rir_pred_np, label='Generata', alpha=0.5, color='#ff7f0e')
    ax1.set_title('Risposta all\'Impulso (Raw)')
    ax1.legend()

    # Inviluppo (Densità)
    ax2.plot(time_axis, env_true, label='Inviluppo Reale', color='#1f77b4', linewidth=2)
    ax2.plot(time_axis, env_pred, label='Inviluppo Generato', color='#d62728', linestyle='--')
    ax2.set_title('Densità Energetica (Smoothing Envelope)')
    ax2.legend()

    # EDR (Decadimento)
    ax3.plot(time_axis, edr_true, label='EDR Reale', color='#1f77b4')
    ax3.plot(time_axis, edr_pred, label='EDR Generata', color='#2ca02c', linestyle='--')
    ax3.set_ylim([-60, 5])
    ax3.set_title('Curva di Schroeder (EDR)')
    ax3.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    if not os.path.exists(folder): os.makedirs(folder)
    epoch_str = f"{epoch:03d}" if isinstance(epoch, int) else str(epoch)
    plt.savefig(f"{folder}/epoch_{epoch_str}.png")
    plt.close()
    
    # Salvataggio Audio
    sf.write(f"{folder}/epoch_{epoch_str}_pred.wav", rir_pred_np/np.max(np.abs(rir_pred_np)), sample_rate)



def edr_loss(y_true, y_pred):
    # Calcolo energia al quadrato
    true_en = torch.pow(y_true, 2)
    pred_en = torch.pow(y_pred, 2)
    
    # Integrazione di Schroeder (cumulativa inversa)
    # Cambiato dim=[-1] in dim=-1
    true_edr = torch.flip(torch.cumsum(torch.flip(true_en, dims=[-1]), dim=-1), dims=[-1])
    pred_edr = torch.flip(torch.cumsum(torch.flip(pred_en, dims=[-1]), dim=-1), dims=[-1])
    
    # Normalizzazione e log-scale (0 dB al picco)
    true_edr_log = torch.log10(true_edr / (true_edr[:, :1] + 1e-6) + 1e-6)
    pred_edr_log = torch.log10(pred_edr / (pred_edr[:, :1] + 1e-6) + 1e-6)
    
    return F.mse_loss(pred_edr_log, true_edr_log)

def weighted_mse_loss(y_pred, y_true, sample_rate=16000):
    seq_len = y_true.size(-1)
    device = y_true.device
    
    # 1. Zona critica: primi 150ms costanti per forzare la densità delle riflessioni
    critical_zone_len = int(0.150 * sample_rate)
    
    weights = torch.ones(seq_len, device=device)
    # Plateau iniziale a 10.0
    weights[:critical_zone_len] = 10.0
    
    # Decadimento lineare verso 1.0 per la coda
    decay_len = seq_len - critical_zone_len
    if decay_len > 0:
        decay_weights = torch.linspace(10.0, 1.0, steps=decay_len, device=device)
        weights[critical_zone_len:] = decay_weights

    loss = (y_pred - y_true)**2
    return (loss * weights).mean()

def envelope_loss(y_pred, y_true):
    # Estrazione inviluppo tramite Moving Average (kernel 51 ~= 3ms)
    # Aiuta a ricostruire la "nuvola" di riflessioni invece di singoli click
    pred_env = F.avg_pool1d(torch.abs(y_pred).unsqueeze(1), kernel_size=51, stride=1, padding=25)
    true_env = F.avg_pool1d(torch.abs(y_true).unsqueeze(1), kernel_size=51, stride=1, padding=25)
    return F.mse_loss(pred_env, true_env)


def peak_location_loss(h_pred, h_true):
    peak_pred = torch.argmax(torch.abs(h_pred), dim=-1).float()
    peak_true = torch.argmax(torch.abs(h_true), dim=-1).float()
    # Usa l'errore assoluto medio invece del quadratico
    return torch.mean(torch.abs(peak_pred - peak_true))


def rms_loss(h_fake, h_true):
    # Calcolo dell'RMS per ogni segnale nel batch
    rms_fake = torch.sqrt(torch.mean(h_fake**2, dim=-1))
    rms_true = torch.sqrt(torch.mean(h_true**2, dim=-1))
    
    # La loss è la differenza tra i due volumi energetici
    return torch.mean((rms_fake - rms_true)**2)


def get_acoustic_parameters(rir, sr=16000):
    """
    Calcola parametri acustici da una RIR singola con protezioni numeriche.
    """
    if hasattr(rir, 'numpy'): rir = rir.numpy()
    rir = rir.flatten()
    
    # Energia al quadrato
    energy = rir**2
    total_energy = np.sum(energy)
    
    # Protezione: se la RIR è praticamente silenziosa
    if total_energy < 1e-12:
        return {"t60": 0.0, "edt": 0.0, "c50": 0.0, "d50": 0.0}
    
    # --- CLARITY (C50) e DEFINITION (D50) ---
    t_50ms = int(0.05 * sr)
    early_energy = np.sum(energy[:t_50ms])
    late_energy = np.sum(energy[t_50ms:])
    
    # Clip a 1e-10 per evitare log10(0) se late_energy è zero
    ratio_c50 = early_energy / (late_energy + 1e-10)
    c50 = 10 * np.log10(np.clip(ratio_c50, 1e-10, None))
    
    d50 = early_energy / (total_energy + 1e-10)
    
    # --- SCHROEDER DECAY (T60 e EDT) ---
    # Integrale invertito
    schroeder = np.cumsum(energy[::-1])[::-1]
    
    # Normalizzazione con protezione
    # Usiamo np.clip per assicurarci che il rapporto non sia mai 0 o negativo
    ratio_schroeder = schroeder / (schroeder[0] + 1e-10)
    sch_db = 10 * np.log10(np.clip(ratio_schroeder, 1e-10, 1.0))
    
    # Funzione interna per trovare il tempo di decadimento a X dB
    def find_time(db_limit):
        # Cerchiamo il primo indice dove il decadimento supera il limite
        indices = np.where(sch_db <= db_limit)[0]
        return indices[0] / sr if len(indices) > 0 else (len(rir) / sr)

    # EDT: tempo per scendere di 10dB, normalizzato a T60 (*6)
    edt = find_time(-10) * 6
    
    # T60: stimato su T30 (da -5dB a -35dB) per maggiore stabilità
    t30_start = find_time(-5)
    t30_end = find_time(-35)
    t60 = (t30_end - t30_start) * 2
    
    # Limiti fisici di sicurezza (es. non ha senso un T60 di 100 secondi o negativo)
    t60 = np.clip(t60, 0.0, 10.0)
    edt = np.clip(edt, 0.0, 10.0)

    return {
        "t60": t60,
        "edt": edt,
        "c50": c50,
        "d50": d50
    }




# Loss Avversariale (Binary Cross Entropy)
criterion_gan = nn.BCELoss()
criterion_mse = nn.MSELoss()

generator = S2IR_Generator().to(device)
discriminator = S2IR_Discriminator().to(device)

optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

log_interval = 10  # Stampa ogni 10 batch
epochs = 20
# --- CONFIGURAZIONE LOSS ---
lambda_mse = 40  
lambda_env = 20  
lambda_edr = 1    
lambda_rms = 10   
lambda_peak = 0.001   

# --- CONFIGURAZIONE EARLY STOPPING ---
early_stop_patience = 10  # Numero di epoche da aspettare prima di fermarsi
patience_counter = 0

best_g_loss = float('inf')
model_path = "OldGanWeights.pth"

# --- INIZIO TRAINING ---
print(f"Inizio addestramento su {device}...")
for epoch in range(epochs):
    print(f"epoca {epoch+1}/{epochs} - Inizio epoca...")
    generator.train()
    discriminator.train()

    running_loss_G = 0.0
    running_loss_D = 0.0
    
    for i, (Ys, hs_true) in enumerate(train_loader):
        
        mag = torch.abs(Ys)    # [Batch, 2, 257, 313]
        phase = torch.angle(Ys) # [Batch, 2, 257, 313]
        Ys = torch.cat([mag, phase], dim=1) # Risultato: [Batch, 2, 257, 313]

        Ys, hs_true = Ys.to(device), hs_true.to(device)
        batch_size = Ys.size(0)

        # trova il picco della RIR reale per ogni esempio del batch

        
        
        # Etichette GAN
        # Invece di 1.0 e 0.0 secchi (Hard Labels)
        real_label = torch.full((batch_size, 1), 0.8).to(device) # Label "morbida"
        fake_label = torch.full((batch_size, 1), 0.2).to(device)

        # ---------------------
        #  FASE 1: DISCRIMINATORE (D)
        # ---------------------
        optimizer_D.zero_grad()
        
        # Loss su RIR reali
        output_real = discriminator(hs_true)
        loss_D_real = criterion_gan(output_real, real_label)
        
        # Loss su RIR generate (fake)
        hs_fake = generator(Ys).detach() 
        output_fake = discriminator(hs_fake)
        loss_D_fake = criterion_gan(output_fake, fake_label)
        
        loss_D = (loss_D_real + loss_D_fake) / 2
        loss_D.backward()
        optimizer_D.step()

        # ---------------------
        #  FASE 2: GENERATORE (G)
        # ---------------------
        optimizer_G.zero_grad()
        
        # Generazione (Ys_input è quello a 4 canali: Mag_L, Mag_R, Phase_L, Phase_R)
        hs_fake = generator(Ys)
        output_fake = discriminator(hs_fake)
        
        # 1. Adversarial Loss (Ingannare D) 
        loss_adv = criterion_gan(output_fake, real_label)
        
        # 2. MSE Loss (Forma d'onda nel tempo)
        loss_mse = weighted_mse_loss(hs_fake, hs_true)
        
        # 3. EDR Loss (Decadimento energetico) 
        loss_edr = edr_loss(hs_true, hs_fake)

        loss_env = envelope_loss(hs_fake, hs_true)

        # 4. Peak Location Loss (Posizione del picco principale)
        l_peak = peak_location_loss(hs_fake, hs_true)

        loss_rms = rms_loss(hs_fake, hs_true)
        
        # Total Loss combinata
        loss_G = loss_adv + (lambda_mse * loss_mse) + (lambda_env * loss_env) + (lambda_edr * loss_edr) + (lambda_rms * loss_rms) + (lambda_peak * l_peak)
        
        loss_G.backward()
        optimizer_G.step()
        # --- LOG INTERNO ALL'EPOCA ---
        running_loss_G += loss_G.item()
        running_loss_D += loss_D.item()

        if i % log_interval == 0:
            print(f"Epoca [{epoch+1}] Batch [{i}/{len(train_loader)}] "
                  f"| Loss_G: {running_loss_G/(i+1):.4f} (MSE: {loss_mse.item():.6f}, ENV: {loss_env.item():.6f}, EDR: {loss_edr.item():.4f}, RMS: {loss_rms.item():.6f}, PEAK: {l_peak.item():.6f}) "
                  f"| Loss_D: {running_loss_D/(i+1):.4f}")

    print(f"Epoch [{epoch+1}] D_Loss: {loss_D.item():.4f} G_Loss: {loss_G.item():.4f}")
    print(f"--- Fine Epoca {epoch+1}: Generazione grafico di controllo ---")
    
    
    # --- FASE DI VALUTAZIONE COMPLETA ---
    generator.eval()
    val_loss_mse_acc = 0.0
    val_loss_env_acc = 0.0
    val_loss_edr_acc = 0.0
    val_loss_rms_acc = 0.0
    val_loss_peak_acc = 0.0
    
    # Prepariamo delle variabili per salvare un esempio da plottare
    sample_to_plot_Ys = None
    sample_to_plot_hs = None

    with torch.no_grad():
        for batch_idx, (val_Ys, val_hs_true) in enumerate(val_loader):
            # Preprocessing
            v_mag = torch.abs(val_Ys)
            v_phase = torch.angle(val_Ys)
            val_Ys_input = torch.cat([v_mag, v_phase], dim=1).to(device)
            val_hs_true = val_hs_true.to(device)
            
            # Generazione
            val_hs_fake = generator(val_Ys_input)
            
            # Se è il primo batch, salviamo il primo esempio per il grafico
            if batch_idx == 0:
                sample_to_plot_Ys = val_hs_fake[0] # RIR generata
                sample_to_plot_hs = val_hs_true[0] # RIR reale
            
            # Accumulo Loss
            val_loss_mse_acc += weighted_mse_loss(val_hs_fake, val_hs_true).item()
            val_loss_env_acc += envelope_loss(val_hs_fake, val_hs_true).item()
            val_loss_edr_acc += edr_loss(val_hs_true, val_hs_fake).item()
            val_loss_rms_acc += rms_loss(val_hs_fake, val_hs_true).item()
            val_loss_peak_acc += peak_location_loss(val_hs_fake, val_hs_true).item()

    # GENERAZIONE GRAFICO 
    n_val = len(val_loader)
    avg_val_mse = val_loss_mse_acc / n_val
    avg_val_env = val_loss_env_acc / n_val
    avg_val_edr = val_loss_edr_acc / n_val
    avg_val_rms = val_loss_rms_acc / n_val
    avg_val_peak = val_loss_peak_acc / n_val
    # Metrica pesata per Early Stopping (riflette il training)
    current_val_metric = (lambda_mse * avg_val_mse) + (lambda_env * avg_val_env) + (lambda_edr * avg_val_edr) + (lambda_rms * avg_val_rms) + (lambda_peak * avg_val_peak)

    plot_rir_comparison(sample_to_plot_hs, sample_to_plot_Ys, epoch + 1, "rir_comparison")

    # Calcolo medie
    print(f"--- Risultati Validazione Epoca {epoch+1} ---")
    print(f"MSE Medio: {avg_val_mse:.6f} | EDR Medio: {avg_val_edr:.4f} | ENV Medio: {avg_val_env:.4f} | RMS Medio: {avg_val_rms:.4f} | PEAK Medio: {avg_val_peak:.4f}")
    
    
    # --- SALVATAGGIO BEST MODEL ---
    # Monitoriamo la Loss del Generatore (o una combinazione MSE+EDR)
    if current_val_metric < best_g_loss:
        best_g_loss = current_val_metric
        patience_counter = 0  
        
        torch.save({
            'epoch': epoch + 1,
            'generator_state_dict': generator.state_dict(),
            'loss_mse': avg_val_mse,
            'loss_env': avg_val_env,
            'loss_edr': avg_val_edr,
            'loss_rms': avg_val_rms,
            'loss_peak': avg_val_peak,
            'loss_total': best_g_loss,
        }, model_path)
        print(f" >>> [EPOCA {epoch+1}] RECORD! Val_MSE: {avg_val_mse:.6f}, Val_ENV: {avg_val_env:.6f}, Val_EDR: {avg_val_edr:.4f}, Val_RMS: {avg_val_rms:.4f}, Val_PEAK: {avg_val_peak:.4f}. Modello salvato.")
    else:
        patience_counter += 1
        print(f" >>> [EPOCA {epoch+1}] No miglioramento (Metrica: {current_val_metric:.4f}). Patience: {patience_counter}/{early_stop_patience}")

    # Controllo interruzione
    if patience_counter >= early_stop_patience:
        print(f"\n [EARLY STOPPING] Interruzione alla epoca {epoch+1}.")
        break

    generator.train() # Riportiamo in modalità train per l'epoca successiva



# =================================================================
# FASE FINALE: TEST SET CON PARAMETRI ACUSTICI
# =================================================================
print("\n" + "="*30)
print("AVVIO TEST FINALE CON ANALISI PARAMETRI ACUSTICI")
print("="*30)

# Carichiamo i pesi del miglior modello salvato
checkpoint = torch.load(model_path)
generator.load_state_dict(checkpoint['generator_state_dict'])

generator.eval()

# Liste per accumulare gli errori relativi
errors = {
    "t60": [],
    "edt": [],
    "c50": [],
    "d50": []
}

# Loss standard
test_metrics = {"mse": 0, "env": 0, "edr": 0, "rms": 0, "peak": 0}

test_folder = "test_results"
if not os.path.exists(test_folder): os.makedirs(test_folder)

with torch.no_grad():
    for batch_idx, (test_Ys, test_hs_true) in enumerate(test_loader):
        # Preprocessing
        t_mag = torch.abs(test_Ys)
        t_phase = torch.angle(test_Ys)
        test_Ys_input = torch.cat([t_mag, t_phase], dim=1).to(device)
        test_hs_true = test_hs_true.to(device)
        
        # Generazione
        test_hs_fake = generator(test_Ys_input)
        
        # 1. Calcolo Loss standard per il batch
        test_metrics["mse"] += weighted_mse_loss(test_hs_fake, test_hs_true).item()
        test_metrics["env"] += envelope_loss(test_hs_fake, test_hs_true).item()
        test_metrics["edr"] += edr_loss(test_hs_true, test_hs_fake).item()
        test_metrics["rms"] += rms_loss(test_hs_fake, test_hs_true).item()
        test_metrics["peak"] += peak_location_loss(test_hs_fake, test_hs_true).item()

        # 2. Calcolo parametri acustici ESEMPIO PER ESEMPIO
        # Passiamo alla CPU e a numpy per la funzione get_acoustic_parameters
        hs_true_np = test_hs_true.cpu().numpy()
        hs_fake_np = test_hs_fake.cpu().numpy()

        for j in range(hs_true_np.shape[0]):
            params_true = get_acoustic_parameters(hs_true_np[j])
            params_fake = get_acoustic_parameters(hs_fake_np[j])

            # Calcolo Errore Relativo Medio: |True - Fake| / (|True| + epsilon)
            for p in ["t60", "edt", "c50", "d50"]:
                val_true = params_true[p]
                val_fake = params_fake[p]
                
                # Per C50 (che è in dB) usiamo la differenza assoluta 
                # Per gli altri usiamo l'errore relativo
                if p == "c50":
                    rel_err = np.abs(val_true - val_fake) 
                else:
                    rel_err = np.abs(val_true - val_fake) / (np.abs(val_true) + 1e-10)
                
                errors[p].append(rel_err)

        # Salvataggio grafici (primi 5 esempi del primo batch)
        if batch_idx == 0:
            for j in range(min(5, test_hs_true.size(0))):
                plot_rir_comparison(test_hs_true[j], test_hs_fake[j], f"TEST_sample_{j}", test_folder)

# --- STAMPA RISULTATI FINALI ---
num_batches = len(test_loader)

print(f"\n" + "-"*30)
print(f"METRICHE DI SEGNALE (Medie):")
print(f"Weighted MSE:  {test_metrics['mse']/num_batches:.6f}")
print(f"Envelope Loss: {test_metrics['env']/num_batches:.6f}")
print(f"EDR Loss:      {test_metrics['edr']/num_batches:.4f}")
print(f"RMS Loss:      {test_metrics['rms']/num_batches:.4f}")
print(f"PEAK Loss:     {test_metrics['peak']/num_batches:.4f}")

print(f"\nPARAMETRI ACUSTICI (Errore Relativo Medio):")
print(f"MRE T60:  {np.mean(errors['t60']):.4f}")
print(f"MRE EDT:  {np.mean(errors['edt']):.4f}")
print(f"MAE C50:  {np.mean(errors['c50']):.4f} dB  <-- (Errore Assoluto)")
print(f"MRE D50:  {np.mean(errors['d50']):.4f}")
print("-"*30)