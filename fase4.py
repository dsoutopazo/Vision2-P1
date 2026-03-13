import os
import torch
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPProcessor, CLIPModel
import torch.nn.functional as F

class UnifiedSearchEngine:
    def __init__(self, root):
        self.root = root
        self.root.title("Fase 4: Comparador ViT, Swin, DINO e CLIP")
        self.root.geometry("550x550")
        
        # Estrutura de dados atualizada para incluir CLIP
        self.data = {"ViT": [], "Swin": [], "DINO": [], "CLIP": [], "labels": [], "paths": []}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Modelos Visuais da Fase 3
        self.model_names = {
            "ViT": "google/vit-base-patch16-224-in21k",
            "Swin": "microsoft/swin-tiny-patch4-window7-224",
            "DINO": "facebook/dino-vitb16"
        }
        # Modelo CLIP da Fase 4
        self.clip_name = "openai/clip-vit-base-patch32"
        
        # Interface
        tk.Label(root, text="Buscador e Comparador Visual - Fase 4", font=('Arial', 14, 'bold')).pack(pady=15)
        
        # Botão Indexar
        tk.Button(root, text="1. Indexar Dataset (ViT, Swin, DINO, CLIP)", command=self.index_data, 
                  bg="#2196F3", fg="white", width=40, height=2).pack(pady=5)
        
        # Frame de Busca Visual (Imagem para Imagem)
        search_frame = tk.LabelFrame(root, text="Busca por Imagem", padx=10, pady=10)
        search_frame.pack(pady=10)
        
        tk.Button(search_frame, text="ViT", command=lambda: self.search("ViT"), width=10).grid(row=0, column=0, padx=5)
        tk.Button(search_frame, text="Swin", command=lambda: self.search("Swin"), width=10).grid(row=0, column=1, padx=5)
        tk.Button(search_frame, text="DINO", command=lambda: self.search("DINO"), width=10).grid(row=0, column=2, padx=5)
        tk.Button(search_frame, text="CLIP (Img)", command=lambda: self.search("CLIP"), width=10).grid(row=0, column=3, padx=5)
        
        # Frame de Busca Textual (Texto para Imagem)
        text_frame = tk.LabelFrame(root, text="Busca por Texto (CLIP)", padx=10, pady=10)
        text_frame.pack(pady=10)
        tk.Button(text_frame, text="Digitar Prompt e Buscar", command=self.search_text, 
                  bg="#FF9800", fg="white", width=40).pack()
        
        # Botão Comparativo Final
        tk.Button(root, text="3. COMPARAR OS 4 MODELOS", command=self.compare_all, 
                  bg="#4CAF50", fg="white", width=40, height=2).pack(pady=15)
        
        # Carregamento dos Modelos
        self.processors = {k: AutoImageProcessor.from_pretrained(v) for k, v in self.model_names.items()}
        self.models = {k: AutoModel.from_pretrained(v).to(self.device).eval() for k, v in self.model_names.items()}
        
        # Carregamento específico do CLIP
        self.clip_model = CLIPModel.from_pretrained(self.clip_name).to(self.device).eval()
        self.clip_processor = CLIPProcessor.from_pretrained(self.clip_name)

    def index_data(self):
        root_dir = filedialog.askdirectory(title="Selecione a pasta 'tiny-imagenet-200'")
        if not root_dir: return
        
        self.data = {"ViT": [], "Swin": [], "DINO": [], "CLIP": [], "labels": [], "paths": []}
        train_path = os.path.join(root_dir, 'train') if os.path.exists(os.path.join(root_dir, 'train')) else root_dir
        
        classes = [d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))][:5]
        
        for cls in classes:
            cls_path = os.path.join(train_path, cls, 'images')
            if not os.path.exists(cls_path): cls_path = os.path.join(train_path, cls)
            
            for f in os.listdir(cls_path)[:5]:
                img = Image.open(os.path.join(cls_path, f)).convert("RGB")
                
                # Extração Fase 3 (ViT, Swin, DINO)
                for k in self.model_names:
                    inputs = self.processors[k](images=img, return_tensors="pt").to(self.device)
                    with torch.no_grad():
                        feat = self.models[k](**inputs).last_hidden_state.mean(dim=1).squeeze(0)
                        self.data[k].append(feat.cpu())
                
                # Extração Fase 4 (CLIP) - CORRIGIDO
                clip_inputs = self.clip_processor(images=img, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    # Capturamos a saída completa
                    clip_output = self.clip_model.get_image_features(**clip_inputs)
                    
                    # Verificamos se o retorno é o objeto ou já é o tensor
                    if hasattr(clip_output, "pooler_output"):
                        clip_feat = clip_output.pooler_output
                    else:
                        clip_feat = clip_output # Já é um tensor
                    
                    # Agora podemos usar squeeze, norm e cpu com segurança
                    clip_feat = clip_feat.squeeze(0)
                    clip_feat = clip_feat / clip_feat.norm(p=2, dim=-1, keepdim=True)
                    self.data["CLIP"].append(clip_feat.cpu())
                
                
                self.data["labels"].append(cls)
                self.data["paths"].append(os.path.join(cls_path, f))
        
        for k in ["ViT", "Swin", "DINO", "CLIP"]: 
            self.data[k] = torch.stack(self.data[k])
            
        messagebox.showinfo("Sucesso", f"Dataset indexado com sucesso! ({len(self.data['labels'])} imagens)")

    def search(self, model_key):
        if len(self.data[model_key]) == 0: return messagebox.showwarning("Aviso", "Indexe antes!")
        f = filedialog.askopenfilename()
        if not f: return
        
        img = Image.open(f).convert("RGB")
        
        with torch.no_grad():
            if model_key == "CLIP":
                inputs = self.clip_processor(images=img, return_tensors="pt").to(self.device)
                q_feat = self.clip_model.get_image_features(**inputs)
                if hasattr(q_feat, "pooler_output"):
                    q_feat = q_feat.pooler_output
                q_feat = q_feat / q_feat.norm(p=2, dim=-1, keepdim=True)
            else:
                inputs = self.processors[model_key](images=img, return_tensors="pt").to(self.device)
                q_feat = self.models[model_key](**inputs).last_hidden_state.mean(dim=1)
        
        sims = F.cosine_similarity(q_feat.cpu(), self.data[model_key])
        top_k = torch.topk(sims, 3)
        res = f"Resultados {model_key}:\n" + "\n".join([f"{self.data['labels'][i]} (Sim: {s:.4f})" for i, s in zip(top_k.indices, top_k.values)])
        messagebox.showinfo(f"Busca {model_key}", res)

    def search_text(self):
        if len(self.data["CLIP"]) == 0: return messagebox.showwarning("Aviso", "Indexe antes!")
        prompt = simpledialog.askstring("Busca Textual", "O que você deseja procurar?")
        if not prompt: return
        
        # Extração de características textuais
        inputs = self.clip_processor(text=[prompt], return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            text_feat = self.clip_model.get_text_features(**inputs)
            if hasattr(text_feat, "pooler_output"):
                text_feat = text_feat.pooler_output
            text_feat = text_feat / text_feat.norm(p=2, dim=-1, keepdim=True)
            
        sims = F.cosine_similarity(text_feat.cpu(), self.data["CLIP"])
        top_k = torch.topk(sims, 3)
        
        # Display the actual images in a new window
        top = tk.Toplevel(self.root)
        top.title(f"Resultados para: '{prompt}'")
        
        for idx_rank, i in enumerate(top_k.indices):
            # i is a 0D tensor, we need the integer value
            idx_int = i.item()
            score = top_k.values[idx_rank].item()
            label = self.data['labels'][idx_int]
            img_path = self.data['paths'][idx_int]
            
            frame = tk.Frame(top)
            frame.pack(side=tk.LEFT, padx=10, pady=10)
            
            try:
                # Open, resize and display image
                img_path_str = str(img_path)
                img = Image.open(img_path_str)
                img = img.resize((150, 150))
                from PIL import ImageTk
                photo = ImageTk.PhotoImage(img)
                
                img_label = tk.Label(frame, image=photo)
                setattr(img_label, "image", photo) # Keep a reference!
                img_label.pack()
            except Exception as e:
                tk.Label(frame, text="Erro ao carregar\nimagem").pack()
                
            tk.Label(frame, text=f"{label}\nSim: {score:.4f}").pack()

    def compare_all(self):
        if len(self.data["CLIP"]) == 0: return messagebox.showwarning("Aviso", "Indexe antes!")
        f = filedialog.askopenfilename()
        if not f: return
        img = Image.open(f).convert("RGB")
        
        comp_res = "Comparação: Top 3 Resultados por Modelo\n" + "-"*40 + "\n"
        
        for k in ["ViT", "Swin", "DINO", "CLIP"]:
            with torch.no_grad():
                if k == "CLIP":
                    inputs = self.clip_processor(images=img, return_tensors="pt").to(self.device)
                    q_feat = self.clip_model.get_image_features(**inputs)
                    if hasattr(q_feat, "pooler_output"):
                        q_feat = q_feat.pooler_output
                    q_feat = q_feat / q_feat.norm(p=2, dim=-1, keepdim=True)
                else:
                    inputs = self.processors[k](images=img, return_tensors="pt").to(self.device)
                    q_feat = self.models[k](**inputs).last_hidden_state.mean(dim=1)
            
            sims = F.cosine_similarity(q_feat.cpu(), self.data[k])
            top_k = torch.topk(sims, 3)
            
            comp_res += f"\nModelo {k}:\n"
            for i in range(3):
                idx = top_k.indices[i]
                score = top_k.values[i]
                comp_res += f"  {i+1}º: {self.data['labels'][idx]} (Sim: {score:.4f})\n"
        
        messagebox.showinfo("Comparação Geral (Fase 4)", comp_res)

if __name__ == "__main__":
    root = tk.Tk()
    UnifiedSearchEngine(root)
    root.mainloop()