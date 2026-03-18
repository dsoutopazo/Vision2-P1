import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import random
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import torch
from transformers import AutoImageProcessor, AutoModel, CLIPProcessor, CLIPModel
from PIL import Image
import umap
import matplotlib.pyplot as plt
import numpy as np

def load_class_names(word_file_path=None):
    mapping = {}
    if not word_file_path: return mapping
    if not os.path.exists(word_file_path):
        parent_path = os.path.join(os.path.dirname(os.path.dirname(word_file_path)), "words.txt")
        if os.path.exists(parent_path):
            word_file_path = parent_path
        else:
            return mapping
            
    with open(word_file_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                cid, desc = parts[0], parts[1].strip()
                first = desc.split(",")[0].strip().split(" ")[0]
                mapping[cid] = first if first else cid
    return mapping

class UMAPMultimodeloApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Extraer e Comparar UMAPs de 4 Modelos")
        self.root.geometry("600x650")
        
        self.dataset_path = tk.StringVar()
        self.num_images = tk.IntVar(value=15)
        self.reverse_name_map = {}
        self.models_loaded = False
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_names = {
            "ViT": "google/vit-base-patch16-224-in21k",
            "Swin": "microsoft/swin-tiny-patch4-window7-224",
            "DINO": "facebook/dino-vitb16"
        }
        self.clip_name = "openai/clip-vit-base-patch32"
        
        self.setup_ui()

    def setup_ui(self):
        tk.Label(self.root, text="1. Carpeta do Dataset (ex: tiny-imagenet-200/train):", font=('Arial', 10, 'bold')).pack(pady=(10, 0))
        frame_path = tk.Frame(self.root)
        frame_path.pack(pady=5)
        tk.Entry(frame_path, textvariable=self.dataset_path, width=45).pack(side=tk.LEFT, padx=5)
        tk.Button(frame_path, text="Buscar Cartafol", command=self.browse_folder).pack(side=tk.LEFT)

        tk.Label(self.root, text="2. Selecciona as categorías a comparar xuntas:", font=('Arial', 10, 'bold')).pack(pady=(10, 0))
        frame_list = tk.Frame(self.root)
        frame_list.pack(pady=5, padx=20, fill=tk.BOTH, expand=True)
        
        self.scrollbar = tk.Scrollbar(frame_list, orient=tk.VERTICAL)
        self.class_listbox = tk.Listbox(frame_list, selectmode=tk.MULTIPLE, yscrollcommand=self.scrollbar.set)
        self.scrollbar.config(command=self.class_listbox.yview)
        
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.class_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        frame_params = tk.Frame(self.root)
        frame_params.pack(pady=10)
        tk.Label(frame_params, text="Imaxes escaneadas por Categoría:").pack(side=tk.LEFT)
        tk.Entry(frame_params, textvariable=self.num_images, width=6).pack(side=tk.LEFT, padx=5)

        self.btn_run = tk.Button(self.root, text="Procesar Todos os Modelos e Debuxar UMAP 2x2", command=self.run_process, bg="#9C27B0", fg="white", font=("Arial", 11, "bold"), height=2)
        self.btn_run.pack(pady=15, padx=20, fill=tk.X)
        
        self.status_label = tk.Label(self.root, text="Selecciona o cartafol das imaxes para comezar...", fg="gray")
        self.status_label.pack(pady=5)

    def browse_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.dataset_path.set(folder)
            self.update_list(folder)

    def update_list(self, base_path):
        target = os.path.join(base_path, "train") if os.path.exists(os.path.join(base_path, "train")) else base_path
        try:
            name_map = load_class_names(os.path.join(base_path, "words.txt"))
            cids = sorted([d for d in os.listdir(target) if os.path.isdir(os.path.join(target, d))])
            
            self.class_listbox.delete(0, tk.END)
            self.reverse_name_map = {}
            for cid in cids:
                dname = name_map.get(cid, cid)
                if dname in self.reverse_name_map: dname = f"{dname} ({cid})"
                self.class_listbox.insert(tk.END, dname)
                self.reverse_name_map[dname] = cid 
            self.status_label.config(text=f"{len(cids)} categorías dispoñibles. Selecciona unhas cantas!", fg="blue")
        except Exception as e:
            messagebox.showerror("Erro de lectura", str(e))

    def load_models(self):
        if self.models_loaded: return
        self.status_label.config(text="1. Cargando aos 4 Xigantes na Memoria... (Agarda)", fg="orange")
        self.root.update()
        
        self.processors = {k: AutoImageProcessor.from_pretrained(v) for k, v in self.model_names.items()}
        self.models = {k: AutoModel.from_pretrained(v).to(self.device).eval() for k, v in self.model_names.items()}
        self.clip_processor = CLIPProcessor.from_pretrained(self.clip_name)
        self.clip_model = CLIPModel.from_pretrained(self.clip_name).to(self.device).eval()
        
        self.models_loaded = True

    def run_process(self):
        idxs = self.class_listbox.curselection()
        if not idxs: return messagebox.showwarning("Aviso", "Selecciona algunha clase da lista facendo clic!")
        
        sel_names = [self.class_listbox.get(i) for i in idxs]
        sel_cids = [self.reverse_name_map[n] for n in sel_names]
        path = self.dataset_path.get()
        target = os.path.join(path, "train") if os.path.exists(os.path.join(path, "train")) else path
        
        try:
            self.load_models()
            
            self.status_label.config(text="2. Pasando as imaxes seleccionadas polas 'Nerviosas Neurales'...", fg="orange")
            self.root.update()
            
            data = {k: [] for k in ["ViT", "Swin", "DINO", "CLIP"]}
            labels, paths = [], []
            
            n_imgs = self.num_images.get()
            total_procesadas = 0
            
            for cid in sel_cids:
                img_dir = os.path.join(target, cid, "images")
                if not os.path.exists(img_dir): img_dir = os.path.join(target, cid)
                
                todas = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                if not todas: continue
                escollidas = random.sample(todas, min(n_imgs, len(todas)))
                
                for img_name in escollidas:
                    fpath = os.path.join(img_dir, img_name)
                    try:
                        img = Image.open(fpath).convert("RGB")
                        
                        # Vision puras
                        for k in self.model_names:
                            inp = self.processors[k](images=img, return_tensors="pt").to(self.device)
                            with torch.no_grad():
                                out = self.models[k](**inp)
                                feat = out.last_hidden_state.mean(dim=1) if hasattr(out, 'last_hidden_state') else out[0].mean(dim=1)
                                data[k].append(feat.squeeze(0).cpu().numpy())
                                
                        # CLIP multimodal
                        cinp = self.clip_processor(images=img, return_tensors="pt").to(self.device)
                        with torch.no_grad():
                            cout = self.clip_model.get_image_features(**cinp)
                            if torch.is_tensor(cout):
                                cfeat = cout
                            elif hasattr(cout, 'image_embeds'):
                                cfeat = cout.image_embeds
                            elif hasattr(cout, 'pooler_output'):
                                cfeat = self.clip_model.visual_projection(cout.pooler_output)
                            else:
                                cfeat = cout[0]
                                
                            cfeat = cfeat / cfeat.norm(dim=-1, keepdim=True)
                            data["CLIP"].append(cfeat.squeeze(0).cpu().numpy())
                            
                        labels.append(cid)
                        paths.append(fpath)
                        total_procesadas += 1
                        
                    except Exception as e:
                        print(f"Erro analizando {fpath}: {e}")
                        
            if not labels:
                return messagebox.showwarning("Aviso", "A extracción fallou en todas as fotos.")
                
            self.status_label.config(text="3. Executando Redución UMAP para visualizar... (último paso!)", fg="blue")
            self.root.update()
            
            umaps = {}
            for k in ["ViT", "Swin", "DINO", "CLIP"]:
                reducer = umap.UMAP(n_components=2, random_state=42)
                umaps[k] = reducer.fit_transform(np.array(data[k]))
                
            self.status_label.config(text=f"Rematado! {total_procesadas} imaxes mapeadas na xanela.", fg="green")
            self.plot_all_umaps(umaps, labels, paths, path)
            
        except Exception as e:
            messagebox.showerror("Erro Crítico", str(e))
            self.status_label.config(text="Execución detida por fallo.", fg="red")

    def plot_all_umaps(self, umaps, labels, paths, base_path):
        name_map = load_class_names(os.path.join(base_path, "words.txt"))
        
        # Xanela Cuádruple 2x2
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Dispersión Xeométrica: Como separa cada Cerebro o Mundo", fontsize=16, fontweight='bold')
        
        termos = ["ViT", "Swin", "DINO", "CLIP"]
        unique_labels = list(set(labels))
        
        # Almacén de interactividade para o PickEvent doato aso 4 plots.
        point_data = [] 
        cmap = plt.get_cmap("tab10") # Cores unificadas

        for i, mod in enumerate(termos):
            ax = axes[i//2, i%2]
            ax.set_title(f"Aglutinación Xeométrica do Espazo de {mod}", fontweight='bold')
            ax.grid(True, linestyle='--', alpha=0.5)
            
            emb = umaps[mod]
            
            # Debuxar por cores
            for cls_id in unique_labels:
                idx = [j for j, label in enumerate(labels) if label == cls_id]
                display_name = name_map.get(cls_id, cls_id)
                
                scatter = ax.scatter(
                    emb[idx, 0], emb[idx, 1], 
                    label=display_name, alpha=0.8, s=60, edgecolors='white', picker=True
                )
                
                paths_for_class = [paths[j] for j in idx]
                point_data.append((scatter, paths_for_class)) # Asignar a foto
                
            # Poñer a lenda global soamente na esquina superior dereira do Swin as far as required
            if i == 1: 
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Clases Extraídas")
                
        # Función para interactuar: Pica nunha boliña nalgunha das 4 gráficas abres a foto orixinal
        def on_pick(event):
            scatter_artist = event.artist
            for artist, class_paths in point_data:
                if artist == scatter_artist:
                    ind = event.ind[0]
                    img_to_show = class_paths[ind]
                    try:
                        im = Image.open(img_to_show)
                        im.show(title=f"Verificación: {os.path.basename(img_to_show)}")
                    except Exception as e:
                        print("Fallo abriendo a lenda:", e)
                        
        fig.canvas.mpl_connect('pick_event', on_pick)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    root = tk.Tk()
    app = UMAPMultimodeloApp(root)
    root.mainloop()
