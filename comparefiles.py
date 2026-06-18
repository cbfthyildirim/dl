import os

# Klasör yollarını tanımlıyoruz
image_dir = "brain-tumor/images/train"
label_dir = "brain-tumor/labels/train"

# Görsel ve etiketlerin isimlerini (uzantısız hallerini) set (küme) olarak alıyoruz
image_files = {os.path.splitext(f)[0] for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))}
label_files = {os.path.splitext(f)[0] for f in os.listdir(label_dir) if f.lower().endswith('.txt')}

# Etiketi (.txt) olmayan görselleri küme farkı ile buluyoruz
missing_labels = image_files - label_files

print(f"Toplam etiketlenmemiş görsel sayısı: {len(missing_labels)}\n")
print("❌ ETİKETİ BULUNMAYAN GÖRSELLERİN LİSTESİ:")
print("-" * 45)

missing_file_paths = []
for name in sorted(missing_labels):
    # Orijinal uzantısıyla dosyayı buluyoruz (.jpg, .png vs.)
    orig_file = [f for f in os.listdir(image_dir) if os.path.splitext(f)[0] == name][0]
    missing_file_paths.append(os.path.join(image_dir, orig_file))
    print(orig_file)

# --- İSTEĞE BAĞLI: SİLME İŞLEMİ ---
# Eğer bu 15 görseli klasörden tamamen silmek istersen, 
# aşağıdaki 3 satırın başındaki '#' işaretlerini kaldırıp hücreyi tekrar çalıştırman yeterlidir:

# for file_path in missing_file_paths:
#     os.remove(file_path)
# print("\n✅ Etiketi olmayan 15 görsel klasörden başarıyla silindi!")