
# Author: Francois Grondin
# Date: October 19, 2020
# Affiliation: Universite de Sherbrooke
# Contact: francois.grondin2@usherbrooke.ca


from mix import MIX
from bird import BIRD
import torchaudio
import torch
import csv
import numpy as np

def get_acoustic_parameters_multi(hs, sr=16000):
    # hs ha forma (canali, campioni)
    all_params = []
    
    # Calcoliamo i parametri per ogni microfono disponibile
    for i in range(hs.shape[0]):
        rir = hs[i].numpy() if hasattr(hs[i], 'numpy') else hs[i]
        p = get_acoustic_parameters(rir, sr) 
        all_params.append(p)
    
    # Facciamo la media dei risultati tra tutti i canali
    avg_t60 = np.mean([x['t60'] for x in all_params])
    avg_edt = np.mean([x['edt'] for x in all_params])
    avg_c50 = np.mean([x['c50'] for x in all_params])
    avg_d50 = np.mean([x['d50'] for x in all_params])

    # --- FILTRO DI PLAUSIBILITÀ ACUSTICA ---
    # Se l'EDT medio diverge troppo dal T60 medio, lo ancoriamo.
    # Questo corregge gli errori di integrazione di Schroeder.
    if avg_edt > (avg_t60 * 1.5) or avg_edt < (avg_t60 * 0.5):
        avg_edt = avg_t60
    
    # Protezione aggiuntiva per parametri limitati fisicamente
    avg_d50 = np.clip(avg_d50, 0, 1)        # Il D50 deve essere tra 0 e 1
    avg_c50 = np.clip(avg_c50, -20, 25)    # Evita picchi assurdi di C50 (dB)

    avg_params = {
        "t60": avg_t60,
        "edt": avg_edt,
        "c50": avg_c50,
        "d50": avg_d50
    }
    
    return avg_params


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

class SSL:

    # This dataset uses a room impulse response and a speech datasets, to create augmented
    # data to perform sound source localization.
    #
    # rir                   Room impulse response dataset (e.g. BIRD).
    # speech                Speech dataset (e.g. LibriSpeech).
    # samples_count         Number of augmented segments to generate.

    def __init__(self, rir, speech, samples_count):

        self.mix = MIX(rir=rir, speech=speech, count=[2,2], duration=80000, samples_count=samples_count)

    # Return the number of samples.

    def __len__(self):

        return len(self.mix)

    # Return the item at index idx. This returns the STFTs of microphones 1 and 2, and the 
    # TDOAs of sources 1 and 2

    def __getitem__(self, idx):

        ys, meta, _, _ = self.mix[idx]

        ys = torch.from_numpy(ys)

        Ys = torchaudio.functional.spectrogram(waveform=torch.transpose(ys, 0, 1),
                                               pad=0,
                                               window=torch.hann_window(400),
                                               n_fft=512, 
                                               hop_length=256,
                                               win_length=400, 
                                               power=None,
                                               normalized=False)

        taus = BIRD.getTDOA(meta)
        taus = torch.tensor(taus[0:2])

        return Ys, taus

class RT60:

    # This dataset uses a room impulse response and a speech datasets, to create augmented
    # data to estimate the reverberation time RT60.
    #
    # rir                   Room impulse response dataset (e.g. BIRD).
    # speech                Speech dataset (e.g. LibriSpeech).
    # samples_count         Number of augmented segments to generate.

    def __init__(self, rir, speech, samples_count):

        self.mix = MIX(rir=rir, speech=speech, count=[1,1], duration=80000, samples_count=samples_count)

    # Return the number of samples.

    def __len__(self):

        return len(self.mix)

    # Return the item at index idx. This returns the STFTs of microphones 1 and 2, and the 
    # RT60 value for the room

    def __getitem__(self, idx):

        ys, meta, hs, _, _ = self.mix[idx]

        # Target: T60, EDT, C50, D50
        # Nota: normalizziamo C50 (che è in dB) per tenerlo in un range gestibile
        params = get_acoustic_parameters_multi(hs, sr=16000)
        target = torch.tensor([
            params['t60'],         # sec (es. 0.2 - 1.5)
            params['edt'],         # sec (es. 0.1 - 1.2)
            params['c50'] / 20.0,  # normalizzato (es. -0.5 a +0.7)
            params['d50']          # 0 a 1
        ], dtype=torch.float32)

        ys = torch.from_numpy(ys)

        Ys = torchaudio.functional.spectrogram(waveform=torch.transpose(ys, 0, 1),
                                               pad=0,
                                               window=torch.hann_window(400),
                                               n_fft=512, 
                                               hop_length=256,
                                               win_length=400, 
                                               power=None,
                                               normalized=False)

        
        return Ys, target       


class RIR:

    # This dataset uses a room impulse response and a speech datasets, to create augmented
    # data to estimate the RIR.
    #
    # rir                   Room impulse response dataset (e.g. BIRD).
    # speech                Speech dataset (e.g. LibriSpeech).
    # samples_count         Number of augmented segments to generate.

    def __init__(self, rir, speech, samples_count):

        self.mix = MIX(rir=rir, speech=speech, count=[1,1], duration=80000, samples_count=samples_count)

    # Return the number of samples.

    def __len__(self):

        return len(self.mix)

    # Return the item at index idx. This returns the STFTs of microphones 1 and 2, and the 
    # RT60 value for the room

    def __getitem__(self, idx):

        ys, meta, hs, _, _ = self.mix[idx]

        # 1. Trasformazione Input (Spettrogramma)
        ys = torch.from_numpy(ys)
        Ys = torchaudio.functional.spectrogram(waveform=torch.transpose(ys, 0, 1),
                                               pad=0,
                                               window=torch.hann_window(400),
                                               n_fft=512, 
                                               hop_length=256,
                                               win_length=400, 
                                               power=None,
                                               normalized=False)


          # Ys avrà forma [Canali, Freq, Tempo] (es. [2, 257, 313])

        # 2. Elaborazione Target RIR (hs)
        # hs solitamente ha forma [Canali, Campioni]. Prendiamo il primo canale.
        rir_target = hs[0] 
        
        # Taglio/Padding a 4096 campioni (0.25s a 16kHz) come nel paper
        target_len = 16384
        if len(rir_target) > target_len:
            rir_target = rir_target[:target_len]
        else:
            rir_target = np.pad(rir_target, (0, target_len - len(rir_target)), 'constant')
        
        rir_target = torch.from_numpy(rir_target).float()
        # Normalizzazione tra -1 e 1 per la Tanh finale del generatore
        max_val = rir_target.abs().max()
        if max_val > 0:
            rir_target = rir_target / max_val

        return Ys, rir_target.float()  
        
    

class CNT:

    # This dataset uses a room impulse response and a speech datasets, to create augmented
    # data to count the number of sources (between 1 and 4).
    #
    # rir                   Room impulse response dataset (e.g. BIRD)
    # speech                Speech dataset (e.g. LibriSpeech)
    # samples_count         Number of augmented segments to generate

    def __init__(self, rir, speech, samples_count):

        self.mix = MIX(rir=rir, speech=speech, count=[1,4], duration=80000, samples_count=samples_count)

    # Return the number of samples.

    def __len__(self):

        return len(self.mix)

    # Return the item at index idx. This returns the STFTs of microphones 1 and 2, and the 
    # number of active sources (between 1 and 4)

    def __getitem__(self, idx):

        ys, _, count, _ = self.mix[idx]

        ys = torch.from_numpy(ys)

        Ys = torchaudio.functional.spectrogram(waveform=torch.transpose(ys, 0, 1),
                                               pad=0,
                                               window=torch.hann_window(400),
                                               n_fft=512, 
                                               hop_length=256,
                                               win_length=400, 
                                               power=None,
                                               normalized=False)

        return Ys, count

class IRM:

    # This dataset uses a room impulse response and a speech datasets, to create augmented
    # data to estimate an ideal ratio mask for the target sound source.
    #
    # rir                   Room impulse response dataset (e.g. BIRD)
    # speech                Speech dataset (e.g. LibriSpeech)
    # samples_count         Number of augmented segments to generate

    def __init__(self, rir, speech, samples_count):

        self.mix = MIX(rir=rir, speech=speech, count=[2,2], duration=80000, samples_count=samples_count)

    # Return the number of samples.

    def __len__(self):

        return len(self.mix)

    # Return the item at index idx. This returns the STFTs of microphones 1 and 2, the 
    # ideal ratio masks for microphones 1 and 2, and the TDOA of source 1 (the target source)

    def __getitem__(self, idx):

        ys, meta, _, xs = self.mix[idx]

        xs = torch.from_numpy(xs)
        ys = torch.from_numpy(ys)

        X1s = torchaudio.functional.spectrogram(waveform=torch.transpose(xs[0,:,:], 0, 1),
                                                pad=0,
                                                window=torch.hann_window(400),
                                                n_fft=512, 
                                                hop_length=256,
                                                win_length=400, 
                                                power=None,
                                                normalized=False)

        X2s = torchaudio.functional.spectrogram(waveform=torch.transpose(xs[1,:,:], 0, 1),
                                                pad=0,
                                                window=torch.hann_window(400),
                                                n_fft=512, 
                                                hop_length=256,
                                                win_length=400, 
                                                power=None,
                                                normalized=False)

        Ys = torchaudio.functional.spectrogram(waveform=torch.transpose(ys, 0, 1),
                                               pad=0,
                                               window=torch.hann_window(400),
                                               n_fft=512, 
                                               hop_length=256,
                                               win_length=400, 
                                               power=None,
                                               normalized=False)

        M1s = (X1s[0,:,:,0] ** 2 + X1s[0,:,:,1] ** 2) / (X1s[0,:,:,0] ** 2 + X1s[0,:,:,1] ** 2 + X2s[0,:,:,0] ** 2 + X2s[0,:,:,1] ** 2)
        M2s = (X1s[1,:,:,0] ** 2 + X1s[1,:,:,1] ** 2) / (X1s[1,:,:,0] ** 2 + X1s[1,:,:,1] ** 2 + X2s[1,:,:,0] ** 2 + X2s[1,:,:,1] ** 2)
        Ms = torch.cat((torch.unsqueeze(M1s, dim=0), torch.unsqueeze(M2s, dim=0)), 0)

        tau = BIRD.getTDOA(meta)[0]

        return Ys, Ms, tau

