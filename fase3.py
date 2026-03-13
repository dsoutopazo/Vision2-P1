import os
import torch
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
import torch.nn.functional as F

class UnifiedSearchEngine:
    def __init__(self, root):
        self.root = root
        self.root.title("Fase 3: Comparador de Modelos (ViT vs Swin vs DINO)")
        self.root.geometry("500x450")
        
        self.data = {"ViT": [], "Swin": [], "DINO": [], "labels": []}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.model_names = {
            "ViT": "google/vit-base-patch16-224-in21k",
            "Swin": "microsoft/swin-tiny-patch4-window7-224",
            "DINO": "facebook/dino-vitb16"
        }
        
        # Interface
        tk.Label(root, text="Buscador e Comparador Visual", font=('Arial', 14, 'bold')).pack(pady=15)
        
        # Botão Indexar
        tk.Button(root, text="1. Indexar Dataset (ViT, Swin, DINO)", command=self.index_data, 
                  bg="#2196F3", fg="white", width=35, height=2).pack(pady=5)
        
        # Frame de Busca
        search_frame = tk.LabelFrame(root, text="Busca Específica", padx=10, pady=10)
        search_frame.pack(pady=10)
        
        tk.Button(search_frame, text="Buscar com ViT", command=lambda: self.search("ViT"), width=15).grid(row=0, column=0, padx=5)
        tk.Button(search_frame, text="Buscar com Swin", command=lambda: self.search("Swin"), width=15).grid(row=0, column=1, padx=5)
        tk.Button(search_frame, text="Buscar com DINO", command=lambda: self.search("DINO"), width=15).grid(row=0, column=2, padx=5)
        
        # Botão Comparativo
        tk.Button(root, text="3. COMPARAR OS 3 MODELOS", command=self.compare_all, 
                  bg="#FF9800", fg="white", width=35, height=2).pack(pady=15)
        
        # Carregamento
        self.processors = {k: AutoImageProcessor.from_pretrained(v) for k, v in self.model_names.items()}
        self.models = {k: AutoModel.from_pretrained(v).to(self.device).eval() for k, v in self.model_names.items()}

    def index_data(self):
        root_dir = filedialog.askdirectory(title="Selecione a pasta 'tiny-imagenet-200'")
        if not root_dir: return
        self.data = {"ViT": [], "Swin": [], "DINO": [], "labels": []}
        train_path = os.path.join(root_dir, 'train') if os.path.exists(os.path.join(root_dir, 'train')) else root_dir
        
        classes = [d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))][:5]
        for cls in classes:
            cls_path = os.path.join(train_path, cls, 'images')
            if not os.path.exists(cls_path): cls_path = os.path.join(train_path, cls)
            for f in os.listdir(cls_path)[:5]:
                img = Image.open(os.path.join(cls_path, f)).convert("RGB")
                for k in self.model_names:
                    inputs = self.processors[k](images=img, return_tensors="pt").to(self.device)
                    with torch.no_grad():
                        feat = self.models[k](**inputs).last_hidden_state.mean(dim=1).squeeze(0)
                        self.data[k].append(feat.cpu())
                self.data["labels"].append(cls)
        for k in self.model_names: self.data[k] = torch.stack(self.data[k])
        messagebox.showinfo("Sucesso", "Dataset indexado com sucesso!")

    def search(self, model_key):
        if len(self.data[model_key]) == 0: return messagebox.showwarning("Aviso", "Indexe antes!")
        f = filedialog.askopenfilename()
        if not f: return
        
        img = Image.open(f).convert("RGB")
        inputs = self.processors[model_key](images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            q_feat = self.models[model_key](**inputs).last_hidden_state.mean(dim=1)
        sims = F.cosine_similarity(q_feat, self.data[model_key])
        top_k = torch.topk(sims, 3)
        res = f"Resultados {model_key}:\n" + "\n".join([f"{self.data['labels'][i]} (Sim: {s:.4f})" for i, s in zip(top_k.indices, top_k.values)])
        messagebox.showinfo(f"Busca {model_key}", res)

    def compare_all(self):
        if len(self.data["DINO"]) == 0: return messagebox.showwarning("Aviso", "Indexe antes!")
        f = filedialog.askopenfilename()
        if not f: return
        img = Image.open(f).convert("RGB")
        
        comp_res = "Comparação: Top 3 Resultados por Modelo\n" + "-"*40 + "\n"
        
        for k in ["ViT", "Swin", "DINO"]:
            # Processa a imagem para o modelo atual
            inputs = self.processors[k](images=img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                q_feat = self.models[k](**inputs).last_hidden_state.mean(dim=1)
            
            # Calcula similaridade com todo o banco daquele modelo
            sims = F.cosine_similarity(q_feat, self.data[k])
            
            # Pega o Top 3 (em vez de apenas o 1º)
            top_k = torch.topk(sims, 3)
            
            comp_res += f"\nModelo {k}:\n"
            for i in range(3):
                idx = top_k.indices[i]
                score = top_k.values[i]
                comp_res += f"  {i+1}º: {self.data['labels'][idx]} (Sim: {score:.4f})\n"
        
        messagebox.showinfo("Comparação Geral (Top 3)", comp_res)

if __name__ == "__main__":
    root = tk.Tk()
    UnifiedSearchEngine(root)
    root.mainloop()