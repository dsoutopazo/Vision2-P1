import os
import torch
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, Toplevel
from PIL import Image, ImageTk
from transformers import AutoImageProcessor, AutoModel, CLIPProcessor, CLIPModel
import torch.nn.functional as F

class UnifiedSearchEngine:
    def __init__(self, root):
        self.root = root
        self.root.title("Fase 5: Buscador Visual Multimodal")
        self.root.geometry("600x500")
        
        self.data = {"ViT": [], "Swin": [], "DINO": [], "CLIP": [], "labels": [], "paths": []}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.model_names = {
            "ViT": "google/vit-base-patch16-224-in21k",
            "Swin": "microsoft/swin-tiny-patch4-window7-224",
            "DINO": "facebook/dino-vitb16"
        }
        self.clip_name = "openai/clip-vit-base-patch32"
        
        # Carregamento
        self.processors = {k: AutoImageProcessor.from_pretrained(v) for k, v in self.model_names.items()}
        self.models = {k: AutoModel.from_pretrained(v).to(self.device).eval() for k, v in self.model_names.items()}
        self.clip_model = CLIPModel.from_pretrained(self.clip_name).to(self.device).eval()
        self.clip_processor = CLIPProcessor.from_pretrained(self.clip_name)

        # UI
        tk.Label(root, text="Buscador Multimodal Completo", font=('Arial', 14, 'bold')).pack(pady=20)
        tk.Button(root, text="1. Indexar Dataset", command=self.index_data, bg="#2196F3", fg="white", width=40).pack(pady=5)
        
        f_search = tk.LabelFrame(root, text="Operações de Busca", padx=15, pady=15)
        f_search.pack(pady=20)
        
        tk.Button(f_search, text="Busca Combinada (Img + Txt)", command=self.search_combined, bg="#9C27B0", fg="white", width=30).pack(pady=5)
        tk.Button(f_search, text="Comparar Todos os Modelos", command=self.compare_all, bg="#4CAF50", fg="white", width=30).pack(pady=5)

    def get_clip_features(self, img=None, text=None):
        with torch.no_grad():
            if img is not None:
                inputs = self.clip_processor(images=img, return_tensors="pt").to(self.device)
                feat = self.clip_model.get_image_features(**inputs)
            elif text is not None:
                inputs = self.clip_processor(text=[text], return_tensors="pt", padding=True).to(self.device)
                feat = self.clip_model.get_text_features(**inputs)
            feat = feat.pooler_output if hasattr(feat, "pooler_output") else feat
            return feat / feat.norm(p=2, dim=-1, keepdim=True)

    def index_data(self):
        root_dir = filedialog.askdirectory()
        if not root_dir: return
        self.data = {"ViT": [], "Swin": [], "DINO": [], "CLIP": [], "labels": [], "paths": []}
        
        train_path = os.path.join(root_dir, 'train') if os.path.exists(os.path.join(root_dir, 'train')) else root_dir
        classes = [d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))][:5]
        
        for cls in classes:
            cls_path = os.path.join(train_path, cls, 'images')
            if not os.path.exists(cls_path): cls_path = os.path.join(train_path, cls)
            for f in os.listdir(cls_path)[:5]:
                path = os.path.join(cls_path, f)
                img = Image.open(path).convert("RGB")
                
                for k in self.model_names:
                    inputs = self.processors[k](images=img, return_tensors="pt").to(self.device)
                    with torch.no_grad():
                        feat = self.models[k](**inputs).last_hidden_state.mean(dim=1).squeeze(0).cpu()
                        self.data[k].append(feat)
                
                c_feat = self.get_clip_features(img=img)
                self.data["CLIP"].append(c_feat.squeeze(0).cpu())
                self.data["labels"].append(cls)
                self.data["paths"].append(path)
                
        for k in ["ViT", "Swin", "DINO", "CLIP"]: self.data[k] = torch.stack(self.data[k])
        messagebox.showinfo("Sucesso", "Dataset indexado!")

    def show_results(self, title, top_indices):
        """Cria uma janela para mostrar as imagens resultantes"""
        win = Toplevel(self.root)
        win.title(title)
        for i, idx in enumerate(top_indices):
            path = self.data["paths"][idx]
            img = Image.open(path).resize((150, 150))
            img_tk = ImageTk.PhotoImage(img)
            
            lbl = tk.Label(win, image=img_tk, text=f"Top {i+1}: {self.data['labels'][idx]}", compound="top")
            lbl.image = img_tk 
            lbl.grid(row=0, column=i, padx=10, pady=10)

    def search_combined(self):
        if not self.data["CLIP"].any(): return
        img_path = filedialog.askopenfilename(title="Escolha a Imagem")
        prompt = simpledialog.askstring("Texto", "Digite o modificador de texto:")
        if not img_path or not prompt: return

        img = Image.open(img_path).convert("RGB")
        img_feat = self.get_clip_features(img=img)
        text_feat = self.get_clip_features(text=prompt)
        
        combined = (img_feat + text_feat) / 2
        combined = combined / combined.norm(p=2, dim=-1, keepdim=True)
        
        sims = F.cosine_similarity(combined.cpu(), self.data["CLIP"])
        top_k = torch.topk(sims, 3).indices.tolist()
        self.show_results(f"Busca Combinada: {prompt}", top_k)

    def compare_all(self):
        if not self.data["CLIP"].any(): return
        img_path = filedialog.askopenfilename(title="Imagem para Comparação")
        prompt = simpledialog.askstring("Texto", "Texto para o CLIP (Swin/ViT/DINO usarão apenas a imagem):")
        if not img_path: return

        img = Image.open(img_path).convert("RGB")
        win = Toplevel(self.root)
        win.title("Comparação de Modelos")

        for col, k in enumerate(["ViT", "Swin", "DINO", "CLIP"]):
            if k == "CLIP":
                img_f = self.get_clip_features(img=img)
                txt_f = self.get_clip_features(text=prompt) if prompt else img_f
                q_feat = (img_f + txt_f) / 2
                q_feat = q_feat / q_feat.norm(p=2, dim=-1, keepdim=True)
            else:
                inputs = self.processors[k](images=img, return_tensors="pt").to(self.device)
                with torch.no_grad(): q_feat = self.models[k](**inputs).last_hidden_state.mean(dim=1)
            
            sims = F.cosine_similarity(q_feat.cpu(), self.data[k])
            best_idx = torch.argmax(sims).item()
            
            # Mostrar o melhor resultado de cada modelo
            path = self.data["paths"][best_idx]
            res_img = Image.open(path).resize((120, 120))
            res_tk = ImageTk.PhotoImage(res_img)
            
            lbl = tk.Label(win, image=res_tk, text=f"Modelo: {k}\n{self.data['labels'][best_idx]}", compound="top", font=("Arial", 10, "bold"))
            lbl.image = res_tk
            lbl.grid(row=0, column=col, padx=10, pady=20)

if __name__ == "__main__":
    root = tk.Tk()
    UnifiedSearchEngine(root)
    root.mainloop()