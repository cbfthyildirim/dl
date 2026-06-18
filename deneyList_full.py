import pandas as pd
import os
import yaml
from ultralytics import YOLO
from tabulate import tabulate

def generate_multiclass_report(base_path="runs/detect", data_yaml_yolu="brain-tumor/brain-tumor.yaml"):
    data_list = []
    
    # Klasörleri oluşturulma tarihine göre sırala
    raw_folders = [f for f in os.listdir(base_path) if f.startswith("train")]
    folders = sorted(raw_folders, key=lambda x: os.path.getctime(os.path.join(base_path, x)))
    
    print(f"Toplam {len(folders)} model değerlendiriliyor. Lütfen bekleyin...\n")
    
    for folder in folders:
        args_path = os.path.join(base_path, folder, "args.yaml")
        results_path = os.path.join(base_path, folder, "results.csv")
        best_weights = os.path.join(base_path, folder, "weights", "best.pt")
        
        if os.path.exists(results_path) and os.path.exists(args_path) and os.path.exists(best_weights):
            with open(args_path, 'r') as f:
                args = yaml.safe_load(f)
            
            df = pd.read_csv(results_path)
            df.columns = df.columns.str.strip()
            
            # Tamamlanan Epoch Sayısı: CSV'deki toplam satır sayısıdır
            tamamlanan_epoch = len(df)
            
            fitness = (df["metrics/mAP50(B)"] * 0.1) + (df["metrics/mAP50-95(B)"] * 0.9)
            best_row = df.iloc[fitness.idxmax()]
            
            avg_p = best_row.get("metrics/precision(B)", 0)
            avg_r = best_row.get("metrics/recall(B)", 0)
            avg_f1 = 2 * (avg_p * avg_r) / (avg_p + avg_r) if (avg_p + avg_r) > 0 else 0
            
            try:
                model = YOLO(best_weights)
                metrics = model.val(data=data_yaml_yolu, split="val", verbose=False, workers=0)
                
                class_indices = metrics.box.ap_class_index
                
                neg_p, neg_r, neg_map50 = 0, 0, 0
                pos_p, pos_r, pos_map50 = 0, 0, 0
                
                for i, c in enumerate(class_indices):
                    class_name = metrics.names[c]
                    if class_name == "negative":
                        neg_p = metrics.box.p[i]
                        neg_r = metrics.box.r[i]
                        neg_map50 = metrics.box.ap50[i]
                    elif class_name == "positive":
                        pos_p = metrics.box.p[i]
                        pos_r = metrics.box.r[i]
                        pos_map50 = metrics.box.ap50[i]
            except Exception as e:
                print(f"Uyarı: {folder} için sınıf metrikleri çekilemedi. Hata: {e}")
                neg_p, neg_r, neg_map50 = "N/A", "N/A", "N/A"
                pos_p, pos_r, pos_map50 = "N/A", "N/A", "N/A"

            data_list.append({
                "Deney": folder,
                "Model": os.path.basename(args.get("model", "N/A")),
                "Opt": args.get("optimizer", "auto"),
                "Conf": args.get("conf", "N/A"),
                "Early Stop": args.get("patience", 50), # Eğitim durdurma sabrı (patience)
                "Epoch": tamamlanan_epoch,              # Yeni eklenen tamamlanan epoch sütunu
                "Ort. Prec": round(avg_p, 3),
                "Ort. Recall": round(avg_r, 3),
                "Ort. F1": round(avg_f1, 3),
                "Ort. mAP@0.5": round(best_row.get("metrics/mAP50(B)", 0), 3),
                "|": "|",
                "NEG Prec": round(neg_p, 3) if isinstance(neg_p, float) else neg_p,
                "NEG Recall": round(neg_r, 3) if isinstance(neg_r, float) else neg_r,
                "NEG mAP50": round(neg_map50, 3) if isinstance(neg_map50, float) else neg_map50,
                "| ": "|",
                "POS Prec": round(pos_p, 3) if isinstance(pos_p, float) else pos_p,
                "POS Recall": round(pos_r, 3) if isinstance(pos_r, float) else pos_r,
                "POS mAP50": round(pos_map50, 3) if isinstance(pos_map50, float) else pos_map50
            })
            
    return pd.DataFrame(data_list)

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    
    df = generate_multiclass_report()

    print("--- ORTALAMA VE SINIF BAZLI MODEL PERFORMANS RAPORU ---")
    print(tabulate(df, headers='keys', tablefmt='grid', showindex=False))

    df.to_excel("Cok_Sinifli_Performans_Raporu.xlsx", index=False)
    print("\n✅ Excel dosyası başarıyla oluşturuldu: Cok_Sinifli_Performans_Raporu.xlsx")