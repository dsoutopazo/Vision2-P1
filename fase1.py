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

class ViTFeatureExtractorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ViT - Seleção de Categorias e UMAP")
        self.root.geometry("500x600")
        
        # Variáveis
        self.dataset_path = tk.StringVar()
        self.num_images = tk.IntVar(value=20)
        self.all_found_classes = []
        
        self.setup_ui()

    def setup_ui(self):
        # 1. Seleção de Pasta
        tk.Label(self.root, text="1. Pasta do Dataset (ex: tiny-imagenet-200):", font=('Arial', 10, 'bold')).pack(pady=(10, 0))
        frame_path = tk.Frame(self.root)
        frame_path.pack(pady=5)
        tk.Entry(frame_path, textvariable=self.dataset_path, width=40).pack(side=tk.LEFT, padx=5)
        tk.Button(frame_path, text="Procurar", command=self.browse_folder).pack(side=tk.LEFT)

        # 2. Lista de Categorias (Onde você "passeia" e escolhe)
        tk.Label(self.root, text="2. Selecione as categorias (Segure CTRL para selecionar várias):", font=('Arial', 10, 'bold')).pack(pady=(10, 0))
        frame_list = tk.Frame(self.root)
        frame_list.pack(pady=5, padx=10, fill=tk.BOTH, expand=True)
        
        self.scrollbar = tk.Scrollbar(frame_list, orient=tk.VERTICAL)
        self.class_listbox = tk.Listbox(frame_list, selectmode=tk.MULTIPLE, yscrollcommand=self.scrollbar.set)
        self.scrollbar.config(command=self.class_listbox.yview)
        
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.class_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 3. Parâmetros extras
        frame_params = tk.Frame(self.root)
        frame_params.pack(pady=10)
        tk.Label(frame_params, text="Imagens por Categoria:").pack(side=tk.LEFT)
        tk.Entry(frame_params, textvariable=self.num_images, width=5).pack(side=tk.LEFT, padx=5)

        # 4. Botão de Execução
        self.btn_run = tk.Button(self.root, text="Extrair e Gerar UMAP", command=self.run_process, bg="#4CAF50", fg="white", font=("Arial", 10, "bold"))
        self.btn_run.pack(pady=15)
        
        # Status
        self.status_label = tk.Label(self.root, text="Aguardando...", fg="gray")
        self.status_label.pack(pady=5)

    def browse_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.dataset_path.set(folder)
            self.update_class_list(folder)

    def update_class_list(self, base_path):
        # Tenta localizar a pasta 'train'
        train_path = os.path.join(base_path, "train")
        target = train_path if os.path.exists(train_path) else base_path
        
        try:
            # Lista apenas pastas
            self.all_found_classes = [d for d in os.listdir(target) if os.path.isdir(os.path.join(target, d))]
            self.all_found_classes.sort()
            
            self.class_listbox.delete(0, tk.END)
            for item in self.all_found_classes:
                self.class_listbox.insert(tk.END, item)
                
            self.status_label.config(text=f"{len(self.all_found_classes)} categorias encontradas.", fg="blue")
        except Exception as e:
            messagebox.showerror("Erro", f"Não foi possível ler as pastas: {e}")

    def run_process(self):
        # Pega as categorias selecionadas manualmente na lista
        selected_indices = self.class_listbox.curselection()
        if not selected_indices:
            messagebox.showwarning("Aviso", "Por favor, selecione ao menos uma categoria na lista!")
            return
            
        selected_classes = [self.class_listbox.get(i) for i in selected_indices]
        path = self.dataset_path.get()
        
        if not path or not os.path.exists(path):
            messagebox.showerror("Erro", "Selecione uma pasta válida.")
            return

        self.status_label.config(text="Processando imagens... (Isso pode demorar)", fg="orange")
        self.root.update()

        try:
            self.extract_and_plot(path, selected_classes, self.num_images.get())
            self.status_label.config(text="Gráfico gerado com sucesso!", fg="green")
        except Exception as e:
            messagebox.showerror("Erro na Execução", str(e))
            self.status_label.config(text="Erro ao processar.", fg="red")

    def extract_and_plot(self, base_path, selected_classes, imgs_per_class):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_name = "google/vit-base-patch16-224-in21k"
        
        processor = ViTImageProcessor.from_pretrained(model_name)
        model = ViTModel.from_pretrained(model_name).to(device)
        model.eval() #isso indica que o modelo está usando so as caracteristicas que ele ja aprendeu, não está treinando

        train_path = os.path.join(base_path, "train")
        root_dir = train_path if os.path.exists(train_path) else base_path

        features, labels = [], []

        for class_name in selected_classes:
            # Padrão Tiny ImageNet: pasta_classe/images/
            img_dir = os.path.join(root_dir, class_name, "images")
            if not os.path.exists(img_dir):
                img_dir = os.path.join(root_dir, class_name) # Caso as imagens estejam direto na pasta

            img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            # Seleciona um subconjunto aleatório da categoria escolhida
            selected_imgs = random.sample(img_files, min(imgs_per_class, len(img_files)))

            for img_name in selected_imgs:
                img_path = os.path.join(img_dir, img_name)
                try:
                    image = Image.open(img_path).convert("RGB")
                    inputs = processor(images=image, return_tensors="pt").to(device)
                    
                    with torch.no_grad():
                        outputs = model(**inputs)
                    
                    # CLS token extraído
                    cls_token = outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()
                    features.append(cls_token)
                    labels.append(class_name)
                except:
                    continue

        if not features:
            raise Exception("Nenhuma imagem processada. Verifique se as pastas contêm imagens.")

        features = np.array(features)
        
        # UMAP
        reducer = umap.UMAP(n_components=2, random_state=42)
        embedding = reducer.fit_transform(features)

        # Gráfico
        plt.figure(figsize=(10, 8))
        unique_labels = list(set(labels))
        
        # Correção para colormaps modernos do Matplotlib
        cmap = plt.get_cmap("tab10")

        for i, class_name in enumerate(unique_labels):
            idx = [j for j, label in enumerate(labels) if label == class_name]
            plt.scatter(
                embedding[idx, 0], 
                embedding[idx, 1], 
                label=class_name, 
                alpha=0.8,
                s=60,
                edgecolors='white',
                linewidths=0.5
            )

        plt.title("Espaço de Características ViT (UMAP)")
        plt.xlabel("Dimensão 1")
        plt.ylabel("Dimensão 2")
        plt.legend(title="Classes Selecionadas", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    root = tk.Tk()
    app = ViTFeatureExtractorApp(root)
    root.mainloop()