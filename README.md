# Clasificación de enfermedades en hojas de yuca

Proyecto de Procesamiento Digital de Imágenes: clasificación de fotografías de hojas de yuca en cinco categorías con EfficientNet-B0 y PyTorch. El modelo pretende apoyar la identificación visual; su predicción debe interpretarse teniendo en cuenta los errores por clase y las características de los datos de entrenamiento.

## Datos y particiones

El cuaderno utiliza el proyecto de Roboflow `cleysons-workspace/cassava-disease-2lsan`, versión 1, formato `folder`. En la ejecución guardada se muestran 3.696 imágenes de entrenamiento, 1.056 de validación y 528 de prueba. Las clases, en orden alfabético, son `cbb`, `cbsd`, `cgm`, `cmd` y `healthy`. Se debe verificar el origen, la licencia, los duplicados y la independencia entre particiones antes de sacar conclusiones sobre generalización. Esta ejecución usa la versión de Roboflow; no se afirma que use todas las imágenes de la competencia de Kaggle.

## Modelo y entrenamiento

Se adapta EfficientNet-B0 preentrenada a cinco salidas. Las imágenes se procesan a 224 × 224 píxeles. El entrenamiento aplica transformaciones aleatorias, optimizador AdamW, 15 épocas configuradas y una implementación de Focal Loss con pesos de clase. El mejor checkpoint se selecciona según el promedio de recall por clase en validación, llamado `MacroAcc` en el cuaderno; esta métrica también se conoce como balanced accuracy para clasificación multiclase.

**Nota técnica:** la Focal Loss del cuaderno calcula el factor focal a partir de la entropía cruzada ya ponderada. No equivale necesariamente a la formulación estándar con pesos aplicados por separado; para repetir estos resultados usa la implementación incluida y documenta cualquier cambio.

## Resultados guardados

En el notebook suministrado, el reporte de 528 imágenes de test indica accuracy global 83,90 %, balanced accuracy 80,03 % y F1 macro 77,79 %. El recall de CBB es 55,26 % (21 de 38); el F1 de CBB es 55,26 %. Estas cifras son las salidas guardadas, no una nueva ejecución. Las métricas se deben interpretar junto con la matriz de confusión y el tamaño de cada clase. No está comprobada la ausencia de duplicados entre particiones.

La salida de entrenamiento visible en la copia original termina durante la época 13, aunque existen salidas posteriores y un historial en Hugging Face. Antes de la entrega, comprueben que todos los artefactos corresponden a la misma ejecución y al mismo checkpoint.

![Distribución de clases](resultados/distribucion_clases.png)
![Matriz de confusión en test](resultados/matriz_confusion_test.png)

Modelo y más resultados: https://huggingface.co/celyson/cassava-leaf-disease-efficientnet-b0/tree/main

## Ejecución en Google Colab

1. Abre `notebooks/entrenamiento_yuca.ipynb` en Colab y selecciona GPU si está disponible.
2. Ejecuta las celdas en orden. El cuaderno instala sus dependencias y solicita la clave de Roboflow de forma privada. El acceso al proyecto y la descarga dependen de sus permisos.
3. La ejecución descarga los datos, entrena el modelo, guarda los mejores pesos y genera curvas y métricas. El reentrenamiento puede producir resultados diferentes.
4. La última celda permite cargar el checkpoint público desde Hugging Face sin volver a entrenar. La descarga requiere acceso a Internet.

El notebook se preparó a partir de una copia con resultados guardados; las versiones exactas de la ejecución original no quedaron registradas. `requirements.txt` enumera las dependencias principales, pero aún debe probarse en un entorno limpio y fijar versiones compatibles para reproducibilidad estricta.

## Trabajo pendiente

- Exportar el modelo entrenado a ExecuTorch, verificar las predicciones y medir tamaño de archivo, memoria y latencia en condiciones comparables.
- Crear y verificar un Hugging Face Space con la demo interactiva.
- Confirmar que la corrida completa, los pesos, gráficas y métricas corresponden a la misma versión.
- Completar la presentación con los resultados medidos y los enlaces definitivos.

## Estructura

- `notebooks/entrenamiento_yuca.ipynb`: entrenamiento y evaluación.
- `resultados/`: imágenes extraídas de las salidas guardadas del notebook.
- `requirements.txt`: dependencias principales sin versiones fijadas.

## Seguridad

La copia original del notebook contenía credenciales de Roboflow y Hugging Face. Fueron retiradas de esta copia. Sus titulares deben revocarlas y reemplazarlas; si se publicaron en otro lugar, revisar también el historial. No guardar credenciales nuevas dentro del repositorio.
