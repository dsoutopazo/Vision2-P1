# Obxectivo do proxecto

Desenvolver un buscador de imaxes, que permita utilizar tanto prompts visuais como textuais. As funcionalidades principais serán:

*   Buscar imaxes similares a unha imaxe de entrada
*   Buscar imaxes a partir dunha descrición textual do seu contido
*   Combinar ambas as dúas entradas para refinar a busca

## Dataset

O dataset recomendado para desenvolver este proxecto é Tiny ImageNet, unha versión reducida de ImageNet que contén 200 categorías. Utilizaremos unicamente a partición de adestramento (train), que contén 500 imaxes por categoría (100.000 imaxes en total) cunha resolución de 64x64 píxeles.

Podedes atopalo no seguinte repositorio de GitHub: [https://github.com/seshuad/IMagenet/tree/master](https://github.com/seshuad/IMagenet/tree/master).

As imaxes de adestramento están organizadas en carpetas segundo a súa categoría. Para coñecer o nome da categoría, pódese consultar o ficheiro `words.txt`, que contén unha descrición textual de cada categoría.

# Planificación

A este proxecto adicarémoslle 5 semanas, e constará de 5 fases de execución:

1. **Extracción de características con ViT**
2. **Implementación do buscador visual**
3. **Introdución do modelo DINO**
4. **Busca multimodal con CLIP**
5. **Busca combinada**

## Fase 1: Extracción de características con ViT

**Tarefas:**
*   Descargar un modelo ViT preadestrado.
*   Escoller un subconxunto pequeno de imaxes de cada categoría do dataset, e extraer as súas características (CLS token).
*   Comparar visualmente (mediante gráficos bidimensionais estilo uMap) se as imaxes da mesma categoría teñen características similares e diferentes ás doutras categorías.

## Fase 2: Implementación do buscador visual

**Tarefas:**
*   Crear unha función que indexe todo o dataset utilizando dous modelos distintos (por exemplo, ViT e SwinTransformer).
*   Implementar a busca visual utilizando a distancia coseno para medir a similitude entre características.
*   Avaliar o rendemento do buscador visual utilizando métricas como precisión@K e recall@K (entendendo que un resultado é relevante se pertence á mesma categoría que a imaxe de consulta).

## Fase 3: Introdución do modelo DINO

**Tarefas:**
*   Extraer as características das imaxes con DINO e introducilo no buscador visual.
*   Comparar cos modelos anteriores.
*   Obter os mapas de similaridade entre a imaxe de consulta e as imaxes recuperadas para visualizar as rexións máis relevantes.

## Fase 4: Busca multimodal con CLIP

**Tarefas:**
*   Utilizar unha versión preadestrada de CLIP para extraer as características visuais de todo o dataset.
*   Engadir CLIP no buscador visual e comparalo cos modelos anteriores.
*   Implementar a busca textual mediante a extracción das características textuais dos prompts.

## Fase 5: Busca combinada

**Tarefas:**
*   Implementar a busca combinada, utilizando como prompt unha imaxe e unha descrición textual.
*   Avaliar o rendemento do buscador combinado fronte aos anteriores (só imaxe e só texto).
*   Realizar unha análise comparativa dos distintos modelos empregados no buscador visual.

## Aclaracións importantes

Os buscadores utilizan indexación previa para acelerar as consultas:
1. Pásanse todas as imaxes do dataset polo extractor de características e gárdanse os vectores resultantes (normalmente nunha matriz $N \times D$, onde $N$ é o número de imaxes e $D$ a dimensión das características).
2. Cando se recibe unha consulta (imaxe ou texto), extráense as súas características.
3. Calcúlase a distancia (por exemplo, coseno) entre os vectores da consulta e os vectores indexados.
4. Devólvense as imaxes correspondentes aos vectores máis próximos segundo a métrica de distancia empregada.

## Aclaracións importantes (II)

Paralelamente ao desenvolvemento das tarefas requiridas en cada fase, é recomendable desenvolver unha ferramenta software que permita probar o buscador de xeito interactivo, por exemplo, mediante unha interface gráfica ou unha aplicación web simple.
Para iso pódense empregar librarías como Streamlit ou Gradio, ou empregar ferramentas de xeración de código como Claude Code, Copilot ou Google Antigravity.

## Aclaracións importantes (III)

*   Non é necesario adestrar ningún modelo desde cero. Empregaranse modelos preadestrados dispoñibles en librarías como `huggingface` ou `transformers`.
*   O foco do proxecto está na implementación do buscador e na análise comparativa dos distintos modelos empregados.

## Desenvolvemento do proxecto

Traballaredes en grupos de 3 persoas.
A entrega consistirá nun informe escrito (máximo 8 páxinas) e unha presentación oral (máximo 15 minutos) na que, como mínimo, terá que cubrirse o seguinte:

1.  Análise comparativa dos distintos modelos empregados no buscador visual.
2.  Xustificación das eleccións feitas durante o desenvolvemento do proxecto.
3.  Interpretación dos fallos obtidos e posibles melloras futuras.

## Avaliación

Este proxecto constituirá un 30% da cualificación total da materia, que se divide en:
*   **Informe escrito**: 15% (cualificación común a todos os membros do grupo).
*   **Presentación oral**: 15% (cualificación individual).