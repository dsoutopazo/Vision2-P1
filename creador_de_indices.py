import os
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPProcessor, CLIPModel
from tqdm import tqdm
import pickle

def extract_features(dataset_path="dataset/tiny-imagenet-200/train", output_file="indices.pkl", batch_size=32):
    print("Iniciando indexación ultra-rápida do dataset (Por lotes)...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Usando hardware: {device.upper()}")

    model_names = {
        "ViT": "google/vit-base-patch16-224-in21k",
        "Swin": "microsoft/swin-tiny-patch4-window7-224",
        "DINO": "facebook/dino-vitb16"
    }
    clip_model_name = "openai/clip-vit-base-patch32"

    print("\nCargando modelos...")
    processors = {k: AutoImageProcessor.from_pretrained(v) for k, v in model_names.items()}
    models = {k: AutoModel.from_pretrained(v).to(device).eval() for k, v in model_names.items()}
    
    clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
    clip_model = CLIPModel.from_pretrained(clip_model_name).to(device).eval()

    database = {
        "ViT": [], "Swin": [], "DINO": [], "CLIP": [],
        "labels": [], "paths": []
    }

    all_images = []
    classes = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])
    
    # Se quixeras indexar só a metade das imaxes para que acabe antes, 
    # poderiamos poñer: max_imaxes_por_clase = 250
    # e logo facer un img_files = img_files[:max_imaxes_por_clase]

    print("\nRecopilando rutas das imaxes (Máximo 5 por categoría)...")
    for cls in classes:
        cls_path = os.path.join(dataset_path, cls, 'images')
        if not os.path.exists(cls_path): 
            cls_path = os.path.join(dataset_path, cls)
            
        # Pega todas as imaxes da clase
        valid_files = [f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Queda só cas primeiras 5
        for f in valid_files[:5]:
            all_images.append((cls, os.path.join(cls_path, f)))

    print(f"Atopadas {len(all_images)} imaxes en total. Procesando en lotes de {batch_size}")

    for i in tqdm(range(0, len(all_images), batch_size), desc="Procesando Lotes"):
        batch_info = all_images[i:i+batch_size]
        images = []
        valid_info = []
        
        for cls, path in batch_info:
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
                valid_info.append((cls, path))
            except Exception as e:
                pass
                
        if not images:
            continue
            
        # Visión (Procesa 32 de golpe!)
        for k in model_names:
            try:
                inputs = processors[k](images=images, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = models[k](**inputs)
                    if hasattr(outputs, 'last_hidden_state'):
                        feat = outputs.last_hidden_state.mean(dim=1)
                    else:
                        feat = outputs[0].mean(dim=1)
                    database[k].append(feat.cpu())
            except Exception as e:
                print(f"Erro Visión en Lote: {e}")
                
        # CLIP (Procesa 32 de golpe!)
        try:
            clip_inputs = clip_processor(images=images, return_tensors="pt").to(device)
            with torch.no_grad():
                clip_outputs = clip_model.get_image_features(**clip_inputs)
                if torch.is_tensor(clip_outputs):
                    clip_feat = clip_outputs
                elif hasattr(clip_outputs, 'image_embeds'):
                    clip_feat = clip_outputs.image_embeds
                elif hasattr(clip_outputs, 'pooler_output'):
                    # Proxección manual cando CLIP devolve o obxecto base en certa versión de HF
                    clip_feat = clip_model.visual_projection(clip_outputs.pooler_output)
                else:
                    clip_feat = clip_outputs[0]
                    
                clip_feat = clip_feat / clip_feat.norm(dim=-1, keepdim=True)
                database["CLIP"].append(clip_feat.cpu())
                
            for cls, path in valid_info:
                database["labels"].append(cls)
                database["paths"].append(path)
        except Exception as e:
            print(f"Erro CLIP en Lote: {e}")

    print("\nConvertendo a mapas continuos...")
    for k in ["ViT", "Swin", "DINO", "CLIP"]:
        if len(database[k]) > 0:
            database[k] = torch.cat(database[k], dim=0) # Concatenar lotes

    print(f"Gardando {output_file} ...")
    with open(output_file, 'wb') as f:
        pickle.dump(database, f)
        
    print("\n✅ Indexación completada con éxito!")

if __name__ == "__main__":
    # AXUSTE VITAL: Se ves que ao executar morrete a memoria RAM (sexa a de gráfica ou a de sistema) 
    # baixa o batch_size de 32 a 16 ou a 8. Se ves que vai como un foguete e consome pouca, súbeo a 64!
    extract_features(dataset_path="dataset/tiny-imagenet-200/train", output_file="indices.pkl", batch_size=32)
