import os
import torch
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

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
        self.data = {"ViT": [], "Swin": [], "DINO": [], "labels": [], "paths": []}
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
                        outputs = self.models[k](**inputs)
                        if hasattr(outputs, 'last_hidden_state'):
                            feat = outputs.last_hidden_state.mean(dim=1)
                        else:
                            feat = outputs[0].mean(dim=1)
                        self.data[k].append(feat.squeeze(0).cpu())
                self.data["labels"].append(cls)
                self.data["paths"].append(os.path.join(cls_path, f))
        for k in self.model_names: self.data[k] = torch.stack(self.data[k])
        messagebox.showinfo("Sucesso", "Dataset indexado com sucesso!")

    def search(self, model_key):
        if len(self.data[model_key]) == 0: return messagebox.showwarning("Aviso", "Indexe antes!")
        f = filedialog.askopenfilename()
        if not f: return
        
        img = Image.open(f).convert("RGB")
        inputs = self.processors[model_key](images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.models[model_key](**inputs)
            if hasattr(outputs, 'last_hidden_state'):
                q_feat_global = outputs.last_hidden_state.mean(dim=1).squeeze(0).cpu()
            else:
                q_feat_global = outputs[0].mean(dim=1).squeeze(0).cpu()
            
        sims = F.cosine_similarity(q_feat_global.unsqueeze(0), self.data[model_key])
        top_k = torch.topk(sims, 3)
        
        # Plotar mapas de similaridade con Matplotlib
        fig, axes = plt.subplots(3, 3, figsize=(12, 12))
        fig.suptitle(f"Mapas de Similaridade - {model_key}", fontsize=14)
        
        # Fila superior (Query)
        for ax in axes[0]: ax.axis("off")
        
        axes[0, 1].imshow(img)
        axes[0, 1].set_title("Imaxe de Consulta")
        axes[0, 1].axis("on")
        axes[0, 1].set_xticks([])
        axes[0, 1].set_yticks([])

        for i, idx in enumerate(top_k.indices):
            idx = idx.item()
            score = top_k.values[i].item()
            ret_path = self.data["paths"][idx]
            ret_img = Image.open(ret_path).convert("RGB")
            
            # Fila media (Imaxe normal recuperada)
            axes[1, i].imshow(ret_img)
            axes[1, i].set_title(f"Top {i+1}: {self.data['labels'][idx]}\nSimilitude: {score:.4f}")
            axes[1, i].axis("off")
            
            # Extraer características espaciais da imaxe recuperada
            r_inputs = self.processors[model_key](images=ret_img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                r_outputs = self.models[model_key](**r_inputs)
                if hasattr(r_outputs, 'last_hidden_state'):
                    r_feats = r_outputs.last_hidden_state.squeeze(0).cpu()
                else:
                    r_feats = r_outputs[0].squeeze(0).cpu()
                
            if model_key in ["ViT", "DINO"]:
                # Excluíndo CLS token
                spatial_feats = r_feats[1:] 
                grid_size = int(np.sqrt(spatial_feats.shape[0]))
            else: # Swin
                spatial_feats = r_feats
                grid_size = int(np.sqrt(spatial_feats.shape[0]))
                
            # Calcular similitude espacial
            sim_map = F.cosine_similarity(q_feat_global.unsqueeze(0), spatial_feats)
            sim_map = sim_map.view(grid_size, grid_size).numpy()
            
            # Normalizar para mapa de calor
            sim_map = np.clip((sim_map - sim_map.min()) / (sim_map.max() - sim_map.min() + 1e-8), 0, 1)

            # Fila inferior (Imaxe con mapa de calor superposto)
            axes[2, i].imshow(ret_img)
            axes[2, i].imshow(sim_map, cmap='jet', alpha=0.5, extent=(0, ret_img.size[0], ret_img.size[1], 0), interpolation='bilinear')
            axes[2, i].set_title(f"Mapa Térmico (Top {i+1})")
            axes[2, i].axis("off")
            
        plt.tight_layout()
        print(">> Amosando mapa de calor de", model_key)
        plt.show()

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
                outputs = self.models[k](**inputs)
                if hasattr(outputs, 'last_hidden_state'):
                    q_feat = outputs.last_hidden_state.mean(dim=1)
                else:
                    q_feat = outputs[0].mean(dim=1)
            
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