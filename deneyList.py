import pandas as pd
import os
import yaml
from tabulate import tabulate

def generate_full_report(base_path="runs/detect"):
    data_list = []
    
    # 1. KLASÖRLERİ TARİHE GÖRE SIRALAMA
    # Önce sadece 'train' ile başlayan klasörleri bul
    raw_folders = [f for f in os.listdir(base_path) if f.startswith("train")]
    
    # Sonra bu klasörleri oluşturulma tarihine (ctime) göre eskiden yeniye sırala
    folders = sorted(raw_folders, key=lambda x: os.path.getctime(os.path.join(base_path, x)))
    
    TOTAL_GROUND_TRUTH = 241 
    
    for folder in folders:
        args_path = os.path.join(base_path, folder, "args.yaml")
        results_path = os.path.join(base_path, folder, "results.csv")
        
        if os.path.exists(results_path) and os.path.exists(args_path):
            with open(args_path, 'r') as f:
                args = yaml.safe_load(f)
            
            df = pd.read_csv(results_path)
            df.columns = df.columns.str.strip()
            last = df.iloc[-1]
            
            p = last.get("metrics/precision(B)", 0)
            r = last.get("metrics/recall(B)", 0)
            
            f1_score = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
            
            tp = int(round(r * TOTAL_GROUND_TRUTH)) 
            fn = TOTAL_GROUND_TRUTH - tp
            fp = int(round((tp / p) - tp)) if p > 0 else 0

            data_list.append({
                "Deney": folder,
                "Model": os.path.basename(args.get("model", "N/A")),
                "Opt": args.get("optimizer", "SGD"),
                "Conf": args.get("conf", 0.25),
                "Prec": round(p, 3),
                "Recall": round(r, 3),
                "F1-Score": round(f1_score, 3),
                "mAP@0.5": round(last.get("metrics/mAP50(B)", 0), 3),
                "mAP@0.5:0.95": round(last.get("metrics/mAP50-95(B)", 0), 3),
                "TP": tp,
                "FP": fp,
                "FN": fn
            })
            
    return pd.DataFrame(data_list)

# Tabloyu oluştur ve ekrana yazdır
df = generate_full_report()
print("--- MODEL PERFORMANS VE HİPERPARAMETRE ANALİZ RAPORU (KRONOLOJİK) ---")
print(tabulate(df, headers='keys', tablefmt='grid'))

# Doğrudan Excel'e de aktarır
df.to_excel("Model_Performans_Raporu.xlsx", index=False)
print("\n✅ Excel dosyası başarıyla oluşturuldu: Model_Performans_Raporu.xlsx")