from ultralytics import YOLO
import cv2
import glob
import os
import numpy as np

model = YOLO("runs/segment/train4/weights/best.pt")

pasta_imagens = r"datasets/carparts-seg/carros"

imagens = glob.glob(os.path.join(pasta_imagens, "*.jpg")) + \
          glob.glob(os.path.join(pasta_imagens, "*.png")) + \
          glob.glob(os.path.join(pasta_imagens, "*.jpeg"))

print(f"🔍 {len(imagens)} imagens encontradas.")

for imagem_path in imagens:
    print(f"🔹 Processando: {os.path.basename(imagem_path)}")

    resultados = model.predict(source=imagem_path, conf=0.25, show=False)
    resultado = resultados[0]

    imagem_segmentada = resultado.plot()

    nomes = model.names
    boxes = resultado.boxes
    classes = boxes.cls.cpu().numpy().astype(int) if boxes is not None else []
    confs = boxes.conf.cpu().numpy() if boxes is not None else []


    altura, largura, _ = imagem_segmentada.shape
    painel = np.ones((altura, 400, 3), dtype=np.uint8) * 255


    cv2.putText(painel, "Itens Detectados:", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)


    cores = resultado.plot(line_width=2, labels=False, boxes=False) 


    for i, (classe, conf) in enumerate(zip(classes, confs)):
        y = 70 + i * 30
        nome = nomes[classe]
        cor = tuple(np.random.randint(0, 255, 3).tolist())
        cv2.circle(painel, (20, y - 10), 6, cor, -1)
        cv2.putText(painel, f"{nome} ({conf*100:.1f}%)", (40, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)


    imagem_final = np.hstack((imagem_segmentada, painel))


    cv2.imshow("Resultado", imagem_final)


    print("Pressione qualquer tecla para continuar, ou 'q' para sair...")
    tecla = cv2.waitKey(0)

    if tecla == ord('q'): 
        break

cv2.destroyAllWindows()
print("✅ Finalizado.")
