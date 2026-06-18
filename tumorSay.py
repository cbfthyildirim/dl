import os

def count_ground_truth_boxes(labels_path):
    total_files = 0
    total_boxes = 0
    
    # Sadece txt dosyalarını oku
    for file in os.listdir(labels_path):
        if file.endswith(".txt"):
            total_files += 1
            with open(os.path.join(labels_path, file), 'r') as f:
                # Boşlukları temizleyerek dolu satırları say
                lines = [line for line in f.readlines() if line.strip()]
                total_boxes += len(lines)
                
    return total_files, total_boxes

# DİKKAT: Buraya kendi validation labels klasörünün yolunu yaz
labels_dir = "brain-tumor/labels/val" 

files, boxes = count_ground_truth_boxes(labels_dir)
print(f"Toplam Etiket Dosyası (Resim Sayısı): {files}")
print(f"Toplam Gerçek Tümör Kutusu (Gerçek N Değeri): {boxes}")