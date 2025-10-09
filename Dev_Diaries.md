# Diario de Trabajo
## En este documento los desarolladores del trabajo documentarán el trabajo realizado por cada uno de ellos
### A la hora de usar el "Diario de Trabajo" sugerimos seguir las siguientes indicaciones:
- Añade contenido siempre que vayas a hacer el último commit de tu sesión de trabajo para que todo el mundo sepa que ha sido modificado.
- Usa tu nombre/inicial/acrónimo y fecha de sesion al lado de las tareas que modifiques para que todos sepan quien ha sido el último en trabajar en ellas y pueda preguntar dudas directamente.
- Pese a que las explicaciones no sean malas, siempre es mejor dar detalles sobre el funcionamiento del código en el mismo codigo. Utiliza el diario para datos generales, indicaciones de posibles acciones para el futuro y comentarios sobre los resultados obtenidos.

### Lista de tareas:
-Funncion que guarde las coordenadas de todas las matrículas en un json (o que guarde una por una y las vaya añadiendo al json) M-23/09
- Funcion que segmente una por na las matriculasy  guarde los segmentos para depsues hacer OCR M-23/09
- Funcion que haga reconcimiento de texto usando SVM, KNN y otros modelos M-07/10
#### Tareas empezadas:
- Función de Encontrar mátriculas C-19/09
- Mejoras en la binarización, definición de contornos y disminución de ruido C-19/09
- Funcion de segmentación matrícula M-23/09
- Función de OCR M-07/10
- Modelos simples de SVM y KNN y rf M-08/10
#### Tareas Completadas:
- Función de Encontrar mátriculas C-19/09
- Mejoras en la binarización, definición de contornos y disminución de ruido C-19/09
- Funcion de segmentación matrícula M-23/09
- Función de OCR M-07/10
#### Tareas Testeadas:
- Binarización básica de las imagenes C-19/09
- Modelo básico de YOLO
- Funcion de segmentación matrícula M-23/09 / M-24/09
- Función de OCR M-07/10

#### Tareas Terminadas

### Diario de Trabajo:

#### Sesión Cristian 19/09:
He estado trabajando en mejorar la binarización y la búsqueda de contornos para disminuir el ruido al buscar la matricula. He implementado 3 funciones que funcionan juntas para mejorar la imagen binaria, con buenos resultados observables pero sin pruebas de mejor eficiencia a la hora de encontrar matrículas y con grandes costos de rendimiento. También he implementado la función de busqueda de matrículas (lo siento Miquel pero está debajo de las otras funciones asi que tendrás que scrollear). Funciona? Sí. Bien? No. Encuentra matriculas pero se distrae fácilmente, he estado tocando parámetros y cambiando cosas, no se si lo he apuntado todo en la función. También he dejado la primera versión de la función por si quereis intentar mejorarla desde el baseline. 

### Sesión Adri 21/09:
pip install labelImg
pip install ultralytics
creo que no instalé ninguna más

-dentro de yolo:
fotos_split es para hacer train (80%) y test (20%) en la carpeta dataset/images. Se necesita hacer el label de license_plate, entonces eso también va dentro de dataset, pero en labels.para crear las labels me instalé labelImg, el programa está mal hecho default así que un video de yt random me explicó como solucionarlo. Estoy ahora mismo diciéndole al modelo lo que son las license plate pa que lo sepa. Una vez hechos los XML, se pasan a txt para que los lea YOLO, y ahora sí procedo a hacer un primer train del modelo.
-dentro de dataset:
imágenes y labels por separado, repartidas en train y test.
-dentro de runs: 
info. de qué tal ha ido el train (métricas, resultados de predicciones como ejemplos, etc.)
-runs/detect/train/train/weights/best.pt --> modelo entrenadito papi, lo siguiente es hacer fotos completamente nuevas a modo de test (ya que solo teníamos train/val porque había pocas imágenes). En fin, tras un rato de averiguar cosas, cambio los paths a paths relativos y hago push. NOTA: el YOLOv11.1.pt es el base de YOLO con los labels default del COCO database (car, person, etc.). Se llama así pq pensaba que era el bueno pero no es, en vdd se llamaba yolov11n.pt.

P.D. MUCHÍSIMO CÓDIGO CON ASISTENCIA DE IA... por ejemplo, a la hora de guardar una imagen random con la que porbar si funciona el modelo, cambiaba los colores y eso me ha ayudado a resolverlo. 

### Sesión Miquel 23/09:
He trabajado en segmentar matrículas. Primero cree una funcion en probar_imagen.py que guarda las coordenadas de las matrículas en un json.
Después hice las funciones de segmentar experimentales y visuales. No están bien del todo, ya que no se adaptan bien a las matrículas al tener un espacio
grande entre la primera letra y las demás.

Explicaré mas a fondo en la siguiente sesión o editaré este mismo comentario cuando este finalizado correctamente.

### Sesión Miquel 24/09:
Arreglado la función de segmentar matrículas. Falta transfomrar las imagenes para quitar el angulado(o usar yolo para la segmentación).
Es imperativo hacer un buen proceso main que haga todo linearmente. La función que crea los jsons con las coordenadas esta en probar_imagen.py del Diaz.

### Mini-sesión en clase de todos :3 26/09
Aspect ratio añadido en los criterios de las áreas segmentadas.

#### Sesión Cristian 04/10:
He juntado todo el trabajo antiguo hecho en una versión 1.0 (he cambiado los paths para que todo funcione) y he creado una versión 2.0 con archivos modificados de la primera para que todo funcione alrededor de un "main.py". Las funciones en la 2.0 están cambiadas, he cogido el probar imagen de la carpeta "YOLO" de la primera versión y lo he convertido en una función. Después he cogido la segmentación y he cambiado un par de cosas para que funcione mejor (todos los cambios se pueden ver comparando las dos versiones). También he eliminado la necesidad de usar JSONs entre funciones y ahora es todo un pipeline. En la versión 2.0 solo estan los archivos y funcoines necesarios para el funcionamiento del "main.py".

#### Sesión Miquel 06-07/10:
He craedo la funcion de ocr. Utiliza easyocr. Instalar con pip install easyocr.
He creadlo la version 3.0 del proyecto. En esta version se encuentra todo el codigo necesario para hacer todo el proceso de detección, segmentación y ocr. En el
main normal esta el proceso de Cristian mas el ocr nuevo. En fullmain esta el proceso para todas las imagenes y guardando la imagen con el ocr en cada matricula para 
ver como funciona(en general bien)
Las imagenes segmentedas ahora son 100x50 en vez de 40x20 para que el ocr funcione mejor.(esto es lo que mas diferencia hizo)

Queda por hacer: Funcion de test/ Funcion entrenando SVM u otro modelo para comparar resultados y ver si mejora el ocr.
#### Sesión Miquel 08/10:
Avanzada V3. Creada la funcion para generar el dataset artifdicial mediante la tipografa (en charactersplate). Entrenados los modelos
con el dataset en create_models. El main ahora te deja escoger si quieres usar easyocr o los modelos entrenados.
En segmentacion cambie la forma de las imagenes a 22*36 ya que era el tamaño de la tipografia y asi no se deforman las letras.

#### Sesión Adri 08/10:
He creado el license_plat_truth que tiene el filename y la matricula real para poder compararlas con las predicciones y poder generar todas las métricas. También hice la validacion para el ocr y los 3 otros modelos.

#### Sesión Cristian 09/10:
He hecho la version 3.1 para cambiar el main.py. Los cambios más generales ha sido eliminar la necesidad de cambiar código en varias partes para que funcione con una red o con otra y cosas así. Tambien le he metido al main() un atributo verbose para que si es falso no muestre los resultados en directo, a parte de haber ordenado mejor los prints que había, haber quitado prints innecesarios que daban las funciones de ocr y pytorch y haber añadido algún print extra para mejor salida al usuario. Otro gran cambio realizado ha sido a la funcion de segmentación donde he añadido un atributo "size" el cual le pasa el main como (100, 50) si el modelo es OCR o como (22, 36) si el modelo es de sklearn. Todos estos cambios estan pensados con el objetivo de eliminar el FullMain.py y hacer que haya una opción previa a la del modelo de reconocimiento que te permita pasar por todas las imagenes, por una aleatoria o por la seleccionada en el código. La idea seria la misma, guardar imagenes en una carpeta resultados y hacer un txt en el que se guarden los resultados. No he lleguado a mirar metrics.py, pero por lo que he visto tiene mucho codigo repetido con main.py, creo que es simplemente mejor adaptar main() para que devuelva la prediccion y así poder testear los modelos con la función main() directamente (basícamente sería hacer que devuelva la predicción que creo que ya lo he hecho y que no cargue el modelo la funcion main si no que se cargue fuera). Por último he añadido un cronómetro en main.py que cuenta cuanto tarda la ejecución de main(). Para que funcione correctamente creo que también seria beneficiario mover la carga del modelo fuera del main(), porque en una máquina real el modelo ya estaría cargado y se puede hacer la carga antes de llamar a main().

#### Sesión Miquel 09/10:
Función OCR sobre matrícula directamente sin segmentar