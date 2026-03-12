import os
import random
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import torch
from transformers import ViTImageProcessor, ViTModel, AutoImageProcessor, SwinModel
from PIL import Image
import numpy as np
from torch.nn.functional import cosine_similarity

class VisualSearchEngineApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fase 2: Buscador Visual (Corrigido)")
        self.root.geometry("600x650")
        
        self.dataset_path = tk.StringVar()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.models_config = {
            "ViT": {
                "name": "google/vit-base-patch16-224-in21k",
                "proc_class": ViTImageProcessor,
                "model_class": ViTModel
            },
            "Swin": {
                "name": "microsoft/swin-tiny-patch4-window7-224",
                "proc_class": AutoImageProcessor,
                "model_class": SwinModel
            }
        }
        
        self.index = {} 
        self.setup_ui()

    def setup_ui(self):
        tk.Label(self.root, text="1. Caminho do Dataset (Selecione a pasta 'tiny-imagenet-200'):", font=('Arial', 10, 'bold')).pack(pady=5)
        frame_path = tk.Frame(self.root)
        frame_path.pack()
        tk.Entry(frame_path, textvariable=self.dataset_path, width=50).pack(side=tk.LEFT, padx=5)
        tk.Button(frame_path, text="Procurar", command=self.browse_folder).pack(side=tk.LEFT)

        frame_cfg = tk.LabelFrame(self.root, text=" Configurações ", padx=10, pady=10)
        frame_cfg.pack(pady=15, fill="x", padx=20)
        
        tk.Label(frame_cfg, text="Imagens por classe:").grid(row=0, column=0)
        self.imgs_limit = tk.IntVar(value=10)
        tk.Entry(frame_cfg, textvariable=self.imgs_limit, width=5).grid(row=0, column=1, padx=5)

        self.btn_index = tk.Button(self.root, text="PASSO 1: Indexar Dataset", 
                                   command=self.run_indexing, bg="#2196F3", fg="white", font=("Arial", 9, "bold"))
        self.btn_index.pack(pady=5, fill="x", padx=100)
        
        self.btn_eval = tk.Button(self.root, text="PASSO 2: Calcular P@K e R@K", 
                                  command=self.run_evaluation, bg="#4CAF50", fg="white", state="disabled")
        self.btn_eval.pack(pady=5, fill="x", padx=100)

        self.btn_search = tk.Button(self.root, text="PASSO 3: Buscar Imagem Manualmente", 
                                    command=self.manual_search, bg="#FF9800", fg="white", state="disabled")
        self.btn_search.pack(pady=5, fill="x", padx=100)

        self.progress = ttk.Progressbar(self.root, orient="horizontal", length=400, mode="determinate")
        self.progress.pack(pady=10)
        
        self.result_text = tk.Text(self.root, height=12, width=75, font=("Courier", 9))
        self.result_text.pack(pady=10, padx=10)

    def browse_folder(self):
        folder = filedialog.askdirectory()
        if folder: self.dataset_path.set(folder)

    def load_models(self):
        for k in self.models_config:
            cfg = self.models_config[k]
            if 'model' not in cfg: # Carrega apenas se não estiver carregado
                self.models_config[k]['processor'] = cfg['proc_class'].from_pretrained(cfg['name'])
                self.models_config[k]['model'] = cfg['model_class'].from_pretrained(cfg['name']).to(self.device)
                self.models_config[k]['model'].eval()

    def extract_features(self, model_key, image):
        cfg = self.models_config[model_key]
        inputs = cfg['processor'](images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = cfg['model'](**inputs)
        
        if model_key == "ViT":
            return outputs.last_hidden_state[:, 0, :] # CLS Token
        else:
            return outputs.last_hidden_state.mean(dim=1) # Global Average Pooling para Swin

    def run_indexing(self):
        path = self.dataset_path.get()
        train_path = os.path.join(path, "train")
        
        # Correção: Se o usuário já selecionou a pasta 'train' diretamente
        if not os.path.exists(train_path) and os.path.basename(path) == "train":
            train_path = path

        if not os.path.exists(train_path):
            messagebox.showerror("Erro", "Pasta 'train' não encontrada. Selecione a pasta raiz do Tiny ImageNet.")
            return

        self.load_models()
        classes = [d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))][:20]
        
        self.index = {"ViT": [], "Swin": [], "labels": []}
        
        for cls in classes:
            # Tenta encontrar a pasta de imagens dentro da classe
            img_dir = os.path.join(train_path, cls, "images")
            if not os.path.exists(img_dir):
                img_dir = os.path.join(train_path, cls)

            img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:self.imgs_limit.get()]
            
            for f in img_files:
                try:
                    img_path = os.path.join(img_dir, f)
                    img = Image.open(img_path).convert("RGB")
                    
                    self.index["ViT"].append(self.extract_features("ViT", img))
                    self.index["Swin"].append(self.extract_features("Swin", img))
                    self.index["labels"].append(cls)
                except Exception as e:
                    print(f"Erro na imagem {f}: {e}")

        # VERIFICAÇÃO CRÍTICA: Se a lista estiver vazia, não chama o torch.cat
        if len(self.index["ViT"]) == 0:
            messagebox.showerror("Erro", "Nenhuma imagem foi encontrada! Verifique se a pasta selecionada contém as subpastas de classes.")
            return

        self.index["ViT"] = torch.cat(self.index["ViT"])
        self.index["Swin"] = torch.cat(self.index["Swin"])
        
        self.btn_eval.config(state="normal")
        self.btn_search.config(state="normal")
        messagebox.showinfo("Sucesso", f"Indexado! {len(self.index['labels'])} imagens processadas.")

    def run_evaluation(self, k=5):
        self.result_text.delete('1.0', tk.END)
        self.result_text.insert(tk.END, f"{'Modelo':<10} | {'P@'+str(k):<10} | {'R@'+str(k):<10}\n")
        self.result_text.insert(tk.END, "-"*40 + "\n")

        for m_name in ["ViT", "Swin"]:
            feats = self.index[m_name]
            labels = np.array(self.index["labels"])
            p_list, r_list = [], []
            
            for i in range(len(feats)):
                query = feats[i].unsqueeze(0)
                sims = cosine_similarity(query, feats)
                top_idx = torch.topk(sims, k + 1).indices[1:].cpu().numpy()
                
                hits = np.sum(labels[top_idx] == labels[i])
                p_list.append(hits / k)
                
                total_cls = np.sum(labels == labels[i]) - 1
                r_list.append(hits / total_cls if total_cls > 0 else 0)

            self.result_text.insert(tk.END, f"{m_name:<10} | {np.mean(p_list):<10.4f} | {np.mean(r_list):<10.4f}\n")

    def manual_search(self):
        file_path = filedialog.askopenfilename()
        if not file_path: return
        
        img = Image.open(file_path).convert("RGB")
        query_feat = self.extract_features("ViT", img)
        sims = cosine_similarity(query_feat, self.index["ViT"])
        
        top_k = torch.topk(sims, 5)
        indices = top_k.indices.cpu().numpy()
        
        res_win = tk.Toplevel(self.root)
        res_win.title("Resultados")
        for i, idx in enumerate(indices):
            tk.Label(res_win, text=f"{i+1}º: Classe {self.index['labels'][idx]} - Sim: {sims[idx].item():.4f}").pack()

if __name__ == "__main__":
    root = tk.Tk()
    app = VisualSearchEngineApp(root)
    root.mainloop()