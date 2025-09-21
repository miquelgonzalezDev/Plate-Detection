import os
import random
import shutil

# Ruta de origen (donde tienes todas las imágenes y labels juntos)
origen = "fotos"

# Ruta destino (estructura YOLO)
destino = "dataset"

# Crear carpetas destino
for split in ["train", "val"]:
    os.makedirs(os.path.join(destino, "images", split), exist_ok=True)
    os.makedirs(os.path.join(destino, "labels", split), exist_ok=True)

# Extensiones de imagen válidas
ext_imagenes = [".jpg", ".jpeg", ".png"]

# Listar todas las imágenes en /fotos
imagenes = [f for f in os.listdir(origen) if os.path.splitext(f)[1].lower() in ext_imagenes]

# Mezclar aleatoriamente
random.shuffle(imagenes)

# Split 80/20
n_train = int(len(imagenes) * 0.8)
train_imgs = imagenes[:n_train]
val_imgs = imagenes[n_train:]

def mover_archivos(lista, split):
    for img in lista:
        nombre, _ = os.path.splitext(img)
        label = nombre + ".txt"

        # mover imagen
        shutil.copy(
            os.path.join(origen, img),
            os.path.join(destino, "images", split, img)
        )

        # mover label si existe
        if os.path.exists(os.path.join(origen, label)):
            shutil.copy(
                os.path.join(origen, label),
                os.path.join(destino, "labels", split, label)
            )

# Mover train y val
mover_archivos(train_imgs, "train")
mover_archivos(val_imgs, "val")

print(f"Total imágenes: {len(imagenes)}")
print(f"Train: {len(train_imgs)}  |  Val: {len(val_imgs)}")
print(f"Estructura creada en {destino}")
