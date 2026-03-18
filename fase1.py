import os
import random
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import torch
from transformers import ViTImageProcessor, ViTModel
from PIL import Image
import umap
import matplotlib.pyplot as plt
import numpy as np


def load_class_names(first_word_only=True, word_file_path=None):
    """Carga labels de words.txt """
    if not word_file_path:
        raise ValueError("word_file_path e requerido")
    mapping = {}
    if not os.path.exists(word_file_path):
        # Por se o usuario selecciona a carpeta 'train' no canto da carpeta pai
        word_file_path_parent = os.path.join(os.path.dirname(os.path.dirname(word_file_path)), "words.txt")
        if os.path.exists(word_file_path_parent):
            word_file_path = word_file_path_parent
        else:
            print(f"Aviso: Non se atopou {word_file_path} nin na carpeta pai.")
            return mapping
    with open(word_file_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            class_id, desc = parts[0], parts[1].strip()
            if first_word_only:
                first = desc.split(",")[0].strip()
                first = first.split(" ")[0] if first else class_id
                mapping[class_id] = first
            else:
                mapping[class_id] = desc
    return mapping


def task1_load_model(model_name="google/vit-base-patch16-224-in21k"):
    """Tarefa 1: Descargar un modelo ViT preadestrado"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cargando modelo {model_name} en {device}...")
    processor = ViTImageProcessor.from_pretrained(model_name)
    model = ViTModel.from_pretrained(model_name).to(device)
    model.eval()
    print("Modelo cargado correctamente.")
    return processor, model, device


def task2_extract_features(processor, model, device, base_path, selected_classes, imgs_per_class=20):
    """Tarefa 2: Extraer as características (CLS token) dun subconxunto de imaxes"""
    train_path = os.path.join(base_path, "train")
    root_dir = train_path if os.path.exists(train_path) else base_path
    
    features, labels, image_paths = [], [], []
    
    print(f"Extraendo características de {len(selected_classes)} categorías...")
    for class_name in selected_classes:
        img_dir = os.path.join(root_dir, class_name, "images")
        if not os.path.exists(img_dir):
            img_dir = os.path.join(root_dir, class_name)
            
        if not os.path.exists(img_dir):
            print(f"Aviso: Non se atopou a carpeta para a clase {class_name}")
            continue

        img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not img_files:
            continue
            
        selected_imgs = random.sample(img_files, min(imgs_per_class, len(img_files)))

        for img_name in selected_imgs:
            img_path = os.path.join(img_dir, img_name)
            try:
                image = Image.open(img_path).convert("RGB")
                inputs = processor(images=image, return_tensors="pt").to(device)
                
                with torch.no_grad():
                    outputs = model(**inputs)
                
                cls_token = outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()
                features.append(cls_token)
                labels.append(class_name)
                image_paths.append(img_path)
            except Exception as e:
                print(f"Erro coa imaxe {img_path}: {e}")
                continue

    if not features:
        raise Exception("Ningunha imaxe procesada con éxito.")

    return np.array(features), labels, image_paths


def task3_plot_umap(features, labels, image_paths, base_path):
    """Tarefa 3: Comparar visualmente con UMAP e interactividade"""
    print("Xerando a proxección UMAP...")
    word_file = os.path.join(base_path, "words.txt")
    class_name_map = load_class_names(first_word_only=True, word_file_path=word_file)
    
    reducer = umap.UMAP(n_components=2, random_state=42)
    embedding = reducer.fit_transform(features)

    fig, ax = plt.subplots(figsize=(10, 8))
    unique_labels = list(set(labels))
    cmap = plt.get_cmap("tab10")

    point_data = []

    for class_name in unique_labels:
        idx = [j for j, label in enumerate(labels) if label == class_name]
        display_name = class_name_map.get(class_name, class_name)
        
        scatter = ax.scatter(
            embedding[idx, 0], 
            embedding[idx, 1], 
            label=display_name, 
            alpha=0.8,
            s=60,
            edgecolors='white',
            linewidths=0.5,
            picker=True  
        )
        paths_for_class = [image_paths[j] for j in idx]
        point_data.append((scatter, paths_for_class))

    def on_pick(event):
        scatter_artist = event.artist
        for artist, paths in point_data:
            if artist == scatter_artist:
                ind = event.ind[0]
                img_to_show = paths[ind]
                try:
                    img = Image.open(img_to_show)
                    img.show(title=f"Imaxe: {os.path.basename(img_to_show)}")
                except Exception as e:
                    print(f"Erro ao abrir a imaxe: {e}")

    fig.canvas.mpl_connect('pick_event', on_pick)

    ax.set_title("ViT Features (UMAP) - Fai clic nun punto para ver a imaxe")
    ax.set_xlabel("Dimensión 1")
    ax.set_ylabel("Dimensión 2")
    ax.legend(title="Clases Seleccionadas", bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    print("Amosando gráfico...")
    plt.show()


# UI INTERACTIVA (App Tkinter)

class ViTFeatureExtractorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ViT - Selección de Categorías e UMAP")
        self.root.geometry("550x600")
        
        self.dataset_path = tk.StringVar()
        self.num_images = tk.IntVar(value=20)
        self.all_found_classes = []
        self.class_name_map = {}
        self.reverse_name_map = {}
        
        # Opcional: manter o modelo xa cargado na UI se queremos facer múltiples test
        self.processor = None
        self.model = None
        self.device = None
        
        self.setup_ui()

    def setup_ui(self):
        tk.Label(self.root, text="1. Carpeta do Dataset (ex: tiny-imagenet-200):", font=('Arial', 10, 'bold')).pack(pady=(10, 0))
        frame_path = tk.Frame(self.root)
        frame_path.pack(pady=5)
        tk.Entry(frame_path, textvariable=self.dataset_path, width=40).pack(side=tk.LEFT, padx=5)
        tk.Button(frame_path, text="Buscar", command=self.browse_folder).pack(side=tk.LEFT)

        tk.Label(self.root, text="2. Selecciona as categorías (Ctrl para varias):", font=('Arial', 10, 'bold')).pack(pady=(10, 0))
        frame_list = tk.Frame(self.root)
        frame_list.pack(pady=5, padx=10, fill=tk.BOTH, expand=True)
        
        self.scrollbar = tk.Scrollbar(frame_list, orient=tk.VERTICAL)
        self.class_listbox = tk.Listbox(frame_list, selectmode=tk.MULTIPLE, yscrollcommand=self.scrollbar.set)
        self.scrollbar.config(command=self.class_listbox.yview)
        
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.class_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        frame_params = tk.Frame(self.root)
        frame_params.pack(pady=10)
        tk.Label(frame_params, text="Imaxes por Categoría:").pack(side=tk.LEFT)
        tk.Entry(frame_params, textvariable=self.num_images, width=5).pack(side=tk.LEFT, padx=5)

        self.btn_run = tk.Button(self.root, text="Extraer e Xerar UMAP", command=self.run_process, bg="#4CAF50", fg="white", font=("Arial", 10, "bold"))
        self.btn_run.pack(pady=15)
        
        self.status_label = tk.Label(self.root, text="Agardando...", fg="gray")
        self.status_label.pack(pady=5)

    def browse_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.dataset_path.set(folder)
            self.update_class_list(folder)

    def update_class_list(self, base_path):
        train_path = os.path.join(base_path, "train")
        target = train_path if os.path.exists(train_path) else base_path
        
        try:
            word_file = os.path.join(base_path, "words.txt")
            self.class_name_map = load_class_names(first_word_only=True, word_file_path=word_file)
            
            class_ids = [d for d in os.listdir(target) if os.path.isdir(os.path.join(target, d))]
            class_ids.sort()
            
            self.class_listbox.delete(0, tk.END)
            self.reverse_name_map = {}
            
            for cid in class_ids:
                display_name = self.class_name_map.get(cid, cid)
                if display_name in self.reverse_name_map:
                    display_name = f"{display_name} ({cid})"
                
                self.class_listbox.insert(tk.END, display_name)
                self.reverse_name_map[display_name] = cid 
                
            self.status_label.config(text=f"{len(class_ids)} categorías atopadas.", fg="blue")
        except Exception as e:
            messagebox.showerror("Erro", f"Non foi posible ler as carpetas: {e}")

    def run_process(self):
        selected_indices = self.class_listbox.curselection()
        if not selected_indices:
            messagebox.showwarning("Aviso", "Por favor, selecciona ao menos unha categoría!")
            return
            
        selected_display_names = [self.class_listbox.get(i) for i in selected_indices]
        selected_classes = [self.reverse_name_map[name] for name in selected_display_names]
        path = self.dataset_path.get()
        
        if not path or not os.path.exists(path):
            messagebox.showerror("Erro", "A carpeta non é válida.")
            return

        self.status_label.config(text="Procesando... (pode tardar uns intres)", fg="orange")
        self.root.update()

        try:
            # Reutilizamos as funcións das tarefas!
            if self.processor is None:
                self.processor, self.model, self.device = task1_load_model()
                
            features, labels, image_paths = task2_extract_features(
                self.processor, self.model, self.device, 
                path, selected_classes, self.num_images.get()
            )
            
            self.status_label.config(text="Xerando gráfico...", fg="orange")
            self.root.update()
            
            task3_plot_umap(features, labels, image_paths, path)
            
            self.status_label.config(text="Proceso rematado con éxito!", fg="green")
        except Exception as e:
            messagebox.showerror("Erro na Execución", str(e))
            self.status_label.config(text="Erro ao procesar.", fg="red")


if __name__ == "__main__":
    print("Iniciando a aplicación interactiva...")
    root = tk.Tk()
    app = ViTFeatureExtractorApp(root)
    root.mainloop()