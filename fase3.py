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
        
        # Botón para Cargar o Indexado
        tk.Button(root, text="1. Cargar Base de Datos Rápida (indices.pkl)", command=self.load_cached_index, 
                  bg="#2196F3", fg="white", width=40, height=2).pack(pady=5)
        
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

    def load_cached_index(self):
        import pickle
        if not os.path.exists("indices.pkl"):
            return messagebox.showerror("Erro", "O ficheiro 'indices.pkl' non existe. Executa primeiro 'creador_de_indices.py' para fabricalo.")
        try:
            with open("indices.pkl", "rb") as f:
                self.data = pickle.load(f)
            messagebox.showinfo("Éxito", f"O teu 'Data Warehouse' con {len(self.data['paths'])} imaxes visuais xa foi volcado en RAM en menos dun segundo!")
        except Exception as e:
            messagebox.showerror("Erro de lectura", f"Non se deron recuperadas as imaxes: {e}")

    def search(self, model_key):
        if len(self.data[model_key]) == 0: return messagebox.showwarning("Aviso", "Indexe antes!")
        f = filedialog.askopenfilename()
        if not f: return
        
        img = Image.open(f).convert("RGB")
        inputs = self.processors[model_key](images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.models[model_key](**inputs)
            if hasattr(outputs, 'last_hidden_state'):
                q_feats = outputs.last_hidden_state.squeeze(0).cpu()
            else:
                q_feats = outputs[0].squeeze(0).cpu()
                
            q_feat_global = q_feats.mean(dim=0)
            
            if model_key in ["ViT", "DINO"]:
                q_spatial_feats = q_feats[1:]
            else:
                q_spatial_feats = q_feats
            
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
                r_spatial_feats = r_feats[1:] 
                grid_size = int(np.sqrt(r_spatial_feats.shape[0]))
            else: # Swin
                r_spatial_feats = r_feats
                grid_size = int(np.sqrt(r_spatial_feats.shape[0]))
                
            # Método 'Dense Patch Matching' para mapas de calor ultra-precisos:
            # En lugar de usar a media global ou o token CLS (cuxa topoloxía ás veces dá a volta),
            # comparamos TODAS AS ZONAS (parches) da imaxe de entrada contra todas as zonas da imaxe de saída.
            # O que fai match brutal queda en VERMELLO porque son os obxectos esenciais compartidos.
            
            # Expandimos matrices para colisionar os parches (N, 1, 768) x (1, N, 768)
            S = F.cosine_similarity(q_spatial_feats.unsqueeze(1), r_spatial_feats.unsqueeze(0), dim=2)
            
            # Para cada zona da imaxe recuperada, escollemos o seu mofelo da imaxe de consulta que mellor se lle pareza.
            sim_map, _ = S.max(dim=0)
            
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