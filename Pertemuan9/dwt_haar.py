
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.fftpack import dct
from pathlib import Path

# Menentukan lokasi folder
folder = Path(__file__).resolve().parent
folder_hasil = folder / "hasil"
folder_hasil.mkdir(exist_ok=True)

# Membaca file audio
sample_rate, audio = wavfile.read(
    folder / "input_audio.wav"
)

# Mengubah stereo menjadi mono
if audio.ndim > 1:
    audio = audio.astype(float).mean(axis=1)

audio = audio.astype(float)

# Mengambil segmen audio selama 2 detik
jumlah_sampel = min(
    len(audio),
    sample_rate * 2
)
audio = audio[:jumlah_sampel]

# Normalisasi sinyal
if np.max(np.abs(audio)) > 0:
    audio = audio / np.max(np.abs(audio))

print("Audio berhasil dibaca")
print("Sample Rate:", sample_rate, "Hz")
print("Jumlah Sampel:", len(audio))

# Melakukan DCT 1D
koefisien_dct = dct(
    audio,
    type=2,
    norm="ortho"
)

print("\nHASIL DCT 1D")
print("Jumlah Koefisien DCT:", len(koefisien_dct))

# Menghitung energi setiap koefisien DCT
energi = np.square(koefisien_dct)

# Menghitung total energi
total_energi = np.sum(energi)

# Menghitung kompaksi energi kumulatif
if total_energi > 0:
    kompaksi_energi = (
        np.cumsum(energi) / total_energi
    ) * 100
else:
    kompaksi_energi = np.zeros_like(energi)

print("Total Energi DCT:", total_energi)
print(
    "Kompaksi Energi 50 Koefisien Pertama:",
    kompaksi_energi[min(49, len(kompaksi_energi) - 1)],
    "%"
)

# Membuat visualisasi
plt.figure(figsize=(12, 9))

# Grafik sinyal audio asli
plt.subplot(3, 1, 1)
plt.plot(audio)
plt.title("Sinyal Audio Asli")
plt.xlabel("Indeks Sampel")
plt.ylabel("Amplitudo")
plt.grid(True)

# Grafik koefisien DCT 1D
plt.subplot(3, 1, 2)
plt.plot(koefisien_dct)
plt.title("Koefisien DCT 1D")
plt.xlabel("Indeks Koefisien")
plt.ylabel("Nilai Koefisien")
plt.grid(True)

# Grafik kompaksi energi DCT
plt.subplot(3, 1, 3)
plt.plot(kompaksi_energi)
plt.title("Kompaksi Energi DCT")
plt.xlabel("Jumlah Koefisien")
plt.ylabel("Energi Kumulatif (%)")
plt.ylim(0, 105)
plt.grid(True)

plt.tight_layout()

# Menyimpan grafik
plt.savefig(
    folder_hasil / "dct_1d_audio.png",
    dpi=300
)

plt.show()

print("\nProses DCT 1D berhasil diselesaikan!")
print("Grafik berhasil disimpan di folder hasil.")
