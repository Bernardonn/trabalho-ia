from ultralytics import YOLO
import cv2
import glob
import os
import numpy as np

# Carrega o modelo treinado
model = YOLO("runs/segment/train4/weights/best.pt")

# Caminho da pasta com as imagens
pasta_imagens = r"datasets/carparts-seg/carros"

# Pega todas as imagens da pasta (qualquer formato comum)
imagens = glob.glob(os.path.join(pasta_imagens, "*.jpg")) + \
          glob.glob(os.path.join(pasta_imagens, "*.png")) + \
          glob.glob(os.path.join(pasta_imagens, "*.jpeg"))

print(f"🔍 {len(imagens)} imagens encontradas.")

# Loop para passar por todas as imagens
for imagem_path in imagens:
    print(f"🔹 Processando: {os.path.basename(imagem_path)}")

    # Faz a predição
    resultados = model.predict(source=imagem_path, conf=0.25, show=False)
    resultado = resultados[0]

    # Gera imagem com as detecções
    imagem_segmentada = resultado.plot()

    # Extrai as informações das detecções
    nomes = model.names
    boxes = resultado.boxes
    classes = boxes.cls.cpu().numpy().astype(int) if boxes is not None else []
    confs = boxes.conf.cpu().numpy() if boxes is not None else []

    # Cria uma imagem branca para listar as detecções
    altura, largura, _ = imagem_segmentada.shape
    painel = np.ones((altura, 400, 3), dtype=np.uint8) * 255

    # Adiciona título
    cv2.putText(painel, "Itens Detectados:", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    # Pega as cores das detecções (usadas pelo YOLO)
    cores = resultado.plot(line_width=2, labels=False, boxes=False)  # para sincronizar as cores

    # Mostra cada item na listagem
    for i, (classe, conf) in enumerate(zip(classes, confs)):
        y = 70 + i * 30
        nome = nomes[classe]
        cor = tuple(np.random.randint(0, 255, 3).tolist())  # gera cor (simples e leve)
        cv2.circle(painel, (20, y - 10), 6, cor, -1)
        cv2.putText(painel, f"{nome} ({conf*100:.1f}%)", (40, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Junta a imagem e o painel lado a lado
    imagem_final = np.hstack((imagem_segmentada, painel))

    # Mostra na tela
    cv2.imshow("Resultado", imagem_final)

    # Espera o usuário pressionar uma tecla pra passar pra próxima
    print("Pressione qualquer tecla para continuar, ou 'q' para sair...")
    tecla = cv2.waitKey(0)

    if tecla == ord('q'):  # se apertar 'q', sai do loop
        break

cv2.destroyAllWindows()
print("✅ Finalizado.")
