import os
import torch
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
from transformers import AutoImageProcessor, AutoModel, CLIPProcessor, CLIPModel
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import pickle

class BuscadorMestre:
    def __init__(self, root):
        self.root = root
        self.root.title("Buscador Multimodal - Proxecto Final")
        self.root.geometry("900x600")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Estrutura para os embeddings de todo o dataset (cargaranse do disco)
        self.data = None
        
        self.model_names = {
            "ViT": "google/vit-base-patch16-224-in21k",
            "Swin": "microsoft/swin-tiny-patch4-window7-224",
            "DINO": "facebook/dino-vitb16"
        }
        
        self.clip_model_name = "openai/clip-vit-base-patch32"
        
        # Variables de control
        self.query_image_path = None
        self.query_text = tk.StringVar()
        
        self.setup_ui()
        
        # Cargar os modelos localmente ao iniciar (ou podería ser baixo demanda)
        self.load_models()

    def load_models(self):
        self.status_label.config(text="1. Cargando modelos na memoria (Isto pode tardar un pouco)...", fg="orange")
        self.root.update()
        
        try:
            # Modelos para extraer características da imaxe/texto de busca
            self.processors = {k: AutoImageProcessor.from_pretrained(v) for k, v in self.model_names.items()}
            self.models = {k: AutoModel.from_pretrained(v).to(self.device).eval() for k, v in self.model_names.items()}
            
            self.clip_processor = CLIPProcessor.from_pretrained(self.clip_model_name)
            self.clip_model = CLIPModel.from_pretrained(self.clip_model_name).to(self.device).eval()
            
            self.status_label.config(text="2. Crendo arquivo de índices (indices.pkl)...", fg="orange")
            self.root.update()
            
            # Cargar a base de datos de características
            if os.path.exists("indices.pkl"):
                with open("indices.pkl", "rb") as f:
                    self.data = pickle.load(f)
                self.status_label.config(text=f"✅ Listo! Modelos e {len(self.data['paths'])} imaxes do dataset cargadas na RAM.", fg="green")
            else:
                self.status_label.config(text="❌ Faltan os índices. Por favor, executa primeiro 'creador_de_indices.py'.", fg="red")
                messagebox.showerror("Erro de Índices", "Non se atopou 'indices.pkl'. Asegúrate de executar primeiro o script indexador para analizar o dataset.")
                
        except Exception as e:
            messagebox.showerror("Erro cargando modelos", str(e))
            self.status_label.config(text="Erro ao cargar modelos.", fg="red")

    def setup_ui(self):
        # Título principal
        tk.Label(self.root, text="Buscador Visual e Textual Combinado", font=('Arial', 18, 'bold')).pack(pady=15)
        
        # 1. Zona de Consulta (Texto e Imaxe)
        query_frame = tk.LabelFrame(self.root, text="A túa Consulta", padx=10, pady=10)
        query_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=5)
        
        # Texto
        tk.Label(query_frame, text="Busca por texto (ex: 'a dog in the grass'):").grid(row=0, column=0, sticky=tk.W, pady=5)
        tk.Entry(query_frame, textvariable=self.query_text, width=60, font=('Arial', 12)).grid(row=0, column=1, columnspan=2, padx=5, pady=5)
        
        # Imaxe
        tk.Label(query_frame, text="Ou sube unha imaxe de referencia:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.btn_img = tk.Button(query_frame, text="Seleccionar Imaxe", command=self.select_query_image)
        self.btn_img.grid(row=1, column=1, sticky=tk.W, padx=5, pady=5)
        
        self.lbl_img_preview = tk.Label(query_frame, text="Ningunha imaxe seleccionada")
        self.lbl_img_preview.grid(row=1, column=2, sticky=tk.W, padx=5)
        
        # Limpar imaxe
        tk.Button(query_frame, text="Limpar Imaxe", command=self.clear_query_image).grid(row=2, column=1, sticky=tk.W, padx=5)

        # 3. Zona de Acción
        action_frame = tk.Frame(self.root)
        action_frame.pack(pady=20)
        
        tk.Button(action_frame, text=" Buscar (Top 4 Resultados por Modelo) ", command=self.perform_search, 
                  bg="#4CAF50", fg="white", font=("Arial", 12, "bold"), height=2).pack()
                  
        self.status_label = tk.Label(self.root, text="Agardando...", fg="gray")
        self.status_label.pack(pady=5)

    def select_query_image(self):
        f = filedialog.askopenfilename(filetypes=[("Imaxes", "*.png *.jpg *.jpeg")])
        if f:
            self.query_image_path = f
            self.lbl_img_preview.config(text=os.path.basename(f))

    def clear_query_image(self):
        self.query_image_path = None
        self.lbl_img_preview.config(text="Ningunha imaxe seleccionada")

    def perform_search(self):
        if not self.data or len(self.data["paths"]) == 0:
            return messagebox.showwarning("Aviso", "Non se atoparon os índices. Executaches o indexador primeiro?")
            
        txt_query = self.query_text.get().strip()
        img_query = self.query_image_path
        
        if not txt_query and not img_query:
            return messagebox.showwarning("Aviso", "Debes introducir texto, unha imaxe, ou ambos para buscar.")

        self.status_label.config(text="Buscando...", fg="orange")
        self.root.update()
        
        results = {}
        
        # 1. Procesar a imaxe obxectivo
        q_feats = {"ViT": None, "Swin": None, "DINO": None, "CLIP_img": None}
        if img_query:
            img = Image.open(img_query).convert("RGB")
            
            # Modelos puros de visión
            for k in self.model_names:
                inputs = self.processors[k](images=img, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    outputs = self.models[k](**inputs)
                    if hasattr(outputs, 'last_hidden_state'):
                        feat = outputs.last_hidden_state.mean(dim=1)
                    else:
                        feat = outputs[0].mean(dim=1)
                    q_feats[k] = feat.squeeze(0).cpu()
                    
            # CLIP imaxe
            clip_inputs = self.clip_processor(images=img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                clip_outputs = self.clip_model.get_image_features(**clip_inputs)
                if torch.is_tensor(clip_outputs):
                    feat = clip_outputs
                elif hasattr(clip_outputs, 'image_embeds'):
                    feat = clip_outputs.image_embeds
                elif hasattr(clip_outputs, 'pooler_output'):
                    feat = self.clip_model.visual_projection(clip_outputs.pooler_output)
                else:
                    feat = clip_outputs[0]
                feat = feat.squeeze(0).cpu()
                q_feats["CLIP_img"] = feat / feat.norm(dim=-1, keepdim=True)
                
        # 2. Procesar o texto obxectivo
        q_clip_txt = None
        if txt_query:
            clip_inputs = self.clip_processor(text=[txt_query], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                clip_outputs = self.clip_model.get_text_features(**clip_inputs)
                if torch.is_tensor(clip_outputs):
                    feat = clip_outputs
                elif hasattr(clip_outputs, 'text_embeds'):
                    feat = clip_outputs.text_embeds
                elif hasattr(clip_outputs, 'pooler_output'):
                    feat = self.clip_model.text_projection(clip_outputs.pooler_output)
                else:
                    feat = clip_outputs[0]
                    
                feat = feat.squeeze(0).cpu()
                q_clip_txt = feat / feat.norm(dim=-1, keepdim=True)

        # 3. Calcular similitudes
        try:
            # Modelos puramente visuais só funcionan se hai imaxe (Non teñen texto)
            if img_query:
                for k in ["ViT", "Swin", "DINO"]:
                    sims = F.cosine_similarity(q_feats[k].unsqueeze(0), self.data[k])
                    top_k = torch.topk(sims, 4)
                    results[k] = {"indices": top_k.indices.numpy(), "scores": top_k.values.numpy()}
            else:
                for k in ["ViT", "Swin", "DINO"]:
                    results[k] = None # Non aplicable só con texto

            # CLIP (Busca visual, textual, ou combinada)
            if img_query and txt_query:
                # Combinada (Fase 5)
                # Ponderación 50/50 ou sumar e normalizar
                combined_feat = (q_feats["CLIP_img"] + q_clip_txt) / 2.0
                combined_feat = combined_feat / combined_feat.norm(dim=-1, keepdim=True)
                sims = F.cosine_similarity(combined_feat.unsqueeze(0), self.data["CLIP"])
                model_lbl = "CLIP (Imaxe + Texto)"
            elif img_query:
                sims = F.cosine_similarity(q_feats["CLIP_img"].unsqueeze(0), self.data["CLIP"])
                model_lbl = "CLIP (Imaxe orixinal)"
            else:
                sims = F.cosine_similarity(q_clip_txt.unsqueeze(0), self.data["CLIP"])
                model_lbl = "CLIP (Só Texto)"
                
            top_k_clip = torch.topk(sims, 4)
            results["CLIP"] = {"indices": top_k_clip.indices.numpy(), "scores": top_k_clip.values.numpy(), "label": model_lbl}
            
        except Exception as e:
            messagebox.showerror("Erro calculando similitude", str(e))
            self.status_label.config(text="Erro.", fg="red")
            return

        # 4. Debuxar resultados cos 4 modelos
        self.plot_results(results, img_query, txt_query)
        self.status_label.config(text="Busca completada!", fg="green")

    def plot_results(self, results, img_query_path, txt_query):
        # Vai ser unha táboa grande: 4 filas (modelos), 5 columnas (Q + 4 tops)
        models_to_plot = ["ViT", "Swin", "DINO", "CLIP"]
        
        fig, axes = plt.subplots(4, 5, figsize=(15, 10))
        fig.suptitle(f"Top 4 Resultados por Modelo\nConsulta Texto: '{txt_query}'", fontsize=16)

        query_img_loaded = None
        if img_query_path:
            query_img_loaded = Image.open(img_query_path).convert("RGB")

        for row_idx, mod_name in enumerate(models_to_plot):
            res_data = results.get(mod_name)
            
            # Columna 0: Representación da Query
            ax_q = axes[row_idx, 0]
            ax_q.axis("off")
            if row_idx == 0:
                ax_q.set_title("QUERYS INPUTS")
                
            if mod_name in ["ViT", "Swin", "DINO"]:
                if img_query_path:
                    ax_q.imshow(query_img_loaded)
                    ax_q.text(0.5, -0.1, f"Visión Base: {mod_name}", ha='center', transform=ax_q.transAxes)
                else:
                    ax_q.text(0.5, 0.5, f"{mod_name}\nnon admite\nsó texto", ha='center', va='center')
                    
            elif mod_name == "CLIP":
                lbl_clip = res_data["label"] if res_data else "CLIP"
                if query_img_loaded:
                    ax_q.imshow(query_img_loaded)
                else:
                    ax_q.text(0.5, 0.5, "Só Texto", ha='center', va='center', fontsize=14)
                ax_q.text(0.5, -0.1, lbl_clip, ha='center', transform=ax_q.transAxes, color='blue', weight='bold')

            # Columnas 1 a 4: Top 4 resultados
            for col_idx in range(1, 5):
                ax_res = axes[row_idx, col_idx]
                ax_res.axis("off")
                if row_idx == 0:
                    ax_res.set_title(f"Top {col_idx}")
                
                if not res_data:
                    # Non se puido procesar con este modelo (ex. só texto en ViT)
                    continue
                
                # O índice do array de top-k (0 a 3)
                top_i = col_idx - 1 
                idx_dataset = res_data["indices"][top_i]
                score = res_data["scores"][top_i]
                match_path = self.data["paths"][idx_dataset]
                
                try:
                    res_img = Image.open(match_path).convert("RGB")
                    ax_res.imshow(res_img)
                    ax_res.text(0.5, -0.1, f"Sim: {score:.3f}\nClase: {self.data['labels'][idx_dataset]}", ha='center', transform=ax_res.transAxes, fontsize=9)
                except Exception as e:
                    print(f"Imaxe non cargada {match_path}: {e}")

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    root = tk.Tk()
    BuscadorMestre(root)
    root.mainloop()
