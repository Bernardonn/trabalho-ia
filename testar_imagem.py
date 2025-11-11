from ultralytics import YOLO
import cv2
import glob
import os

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
    resultados = model.predict(source=imagem_path, conf=0.2, show=False)
    
    # Mostra o resultado na tela
    imagem_segmentada = resultados[0].plot()
    cv2.imshow("Resultado", imagem_segmentada)

    # Espera o usuário pressionar uma tecla pra passar pra próxima
    print("Pressione qualquer tecla para continuar, ou 'q' para sair...")
    tecla = cv2.waitKey(0)

    if tecla == ord('q'):  # se apertar 'q', sai do loop
        break

cv2.destroyAllWindows()
print("✅ Finalizado.")
