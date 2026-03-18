import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pickle
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import Counter

def avaliar_metricas(arquivo_base="indices.pkl", n_buscas=100, k=10):
    print(f"Cargando os índices desde '{arquivo_base}'...")
    try:
        with open(arquivo_base, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        print(f"Erro ao abrir o ficheiro de índices. Asegúrate de habelo creado antes.")
        print(f"Detalle: {e}")
        return
        
    modelos = ["ViT", "Swin", "DINO", "CLIP"]
    labels = np.array(data["labels"])
    total_imaxes = len(labels)
    
    if total_imaxes == 0:
        print("A base de datos semella estar baleira!")
        return
        
    print(f"Dataset cargado correctamente: {total_imaxes} imaxes dispoñíbeis.")
    
    # Precalcular cantas imaxes hai de cada clase por defecto para simplificar cálculos de Recall
    contabilidade_clases = Counter(labels)
    
    # Asegurar que non tratamos de buscar máis imaxes das existentes
    n_buscas = min(n_buscas, total_imaxes)
    
    # Escoller N índices puramente ao chou
    indices_consulta = random.sample(range(total_imaxes), n_buscas)
    
    resultados = {mod: {"precision": [], "recall": []} for mod in modelos}
    
    print(f"\nIniciando medición con {n_buscas} buscas aleatorias...\n")
    
    # Avaliar para cada modelo
    for mod in modelos:
        print(f"Avaliando motor de busca visual con {mod} ...")
        
        # Obter a matriz [Total_Imaxes, Dimensións] en CPU
        matriz_caracteristicas = data[mod].cpu()
        
        for q_idx in indices_consulta:
            clase_obxectivo = labels[q_idx]
            vector_consulta = matriz_caracteristicas[q_idx]
            
            # Calcular as similitudes (do 1 ata o N) dunha vez grazas a tensores pytorch
            # A forma é [1, Dim] contra [Total, Dim], así logramos un vector [Total] de similitudes
            similitudes = F.cosine_similarity(vector_consulta.unsqueeze(0), matriz_caracteristicas)
            
            # **O paso crítico**: Como a imaxe atópase en base de datos, 
            # excluímos que se atope a si mesma poñéndolle unha nota negativa (-infinito)
            similitudes[q_idx] = -float('inf')
            
            # Extraer e ordenar os Top 4 máis parecidos
            top_k_vals, top_k_indices = torch.topk(similitudes, k)
            
            # Calcular o número de imaxes do Top 4 cando si pertencen á clase requirida
            acertos = 0
            for hipotese_idx in top_k_indices:
                if labels[hipotese_idx.item()] == clase_obxectivo:
                    acertos += 1
            
            # Precisón@4: Do que recuperei, cánto é útil? (acertos / K)
            prec_K = acertos / k
            
            # Recall@4: De todo o útil na base de datos, canto tiven a capacidade de recuperar?
            # En base ás túas instrucións, como hai 5 x clase e restamos a orixinal, no mundo perfecto habería 4 relevantes.
            total_relevantes_posibles = contabilidade_clases[clase_obxectivo] - 1
            
            # Evitar divisións por cero imprevistas no caso raro dalgunha clase test só con 1 sample
            if total_relevantes_posibles > 0:
                rec_K = acertos / total_relevantes_posibles
            else:
                rec_K = 0.0
                
            resultados[mod]["precision"].append(prec_K)
            resultados[mod]["recall"].append(rec_K)
            
    # ------ Estatísticas finais -------
    medias_prec = []
    medias_rec = []
    
    print(f"\n{"="*40}")
    print(f"RESUMO DOS ACERTOS: MEDIA GLOBAL OBTIDA")
    print(f"{"="*40}")
    
    for mod in modelos:
        p_avg = np.mean(resultados[mod]["precision"])
        r_avg = np.mean(resultados[mod]["recall"])
        medias_prec.append(p_avg)
        medias_rec.append(r_avg)
        
        print(f"-> {mod}:")
        print(f"     Precisión@{k}: {p_avg:.4f} ({p_avg*100:.2f}%) das veces.")
        print(f"     Recall@{k}   : {r_avg:.4f} ({r_avg*100:.2f}%) das veces recuperadas do dataset.")
        print("-" * 25)

    # Nota teórica: Tendo unicamente 4 relevantes totais e buscando 4, 
    # matemáticamente en "Macro Average" a Precisión e o Recall teñen que saírte idénticos.
    
    # Trazar Histograma 
    x = np.arange(len(modelos))
    ancho_barra = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Deseñamos a parella agrupada e con cor.
    barras_prec = ax.bar(x - ancho_barra/2, medias_prec, ancho_barra, label=f'Precisión@{k}', color='#3498db', edgecolor='black')
    barras_rec = ax.bar(x + ancho_barra/2, medias_rec, ancho_barra, label=f'Recall@{k}', color='#2ecc71', edgecolor='black')
    
    # Decoración do gráfico 
    ax.set_ylabel('Eficacia (Escala 0.0 - 1.0)', fontweight="bold")
    ax.set_title(f'Rendemento Comparativo en {n_buscas} Mostras (Métricas @{k})', fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(modelos, fontsize=12, fontweight="bold")
    ax.set_ylim([0, 1.1]) # Un extra polo de marxe superior
    ax.legend(fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Engádanse as porcentaxes e o nivel por riba do corpo das barras
    def etiqueta_automatizada(barras):
        for b in barras:
            altura = b.get_height()
            ax.annotate(f'{altura:.2f}',
                        xy=(b.get_x() + b.get_width() / 2, altura),
                        xytext=(0, 5),  
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=11, fontweight="bold")
                        
    etiqueta_automatizada(barras_prec)
    etiqueta_automatizada(barras_rec)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    avaliar_metricas(n_buscas=100, k=10)
