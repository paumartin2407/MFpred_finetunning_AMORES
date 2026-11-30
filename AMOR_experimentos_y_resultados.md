# Predicción de fundamentos morales en AMOR

Los experimentos predicen el contenido moral de comentarios en español a partir de su texto. Se comparan modelos de embeddings con cabezas MLP y un modelo de lenguaje generativo. Cada familia se evalúa en dos tareas supervisadas, la regresión de un vector de diez puntuaciones y la clasificación de una etiqueta de referencia. También se mide si la puntuación más alta del regresor permite recuperar esa etiqueta.

El corpus enriquecido contiene **3.068 registros**. La partición común agrupa registros que comparten publicación, identificador de comentario o texto normalizado para evitar que esos registros queden en particiones distintas. Hay 1.963 registros de entrenamiento, 491 de validación y 614 de prueba. En validación, 446 tienen una etiqueta única y 45 tienen un empate sin resolver. Los resultados de este documento corresponden a validación. [Auditoría de datos](reports/data_audit.json) · [Partición](manifests/splits.jsonl)

## Regresión y construcción del vector objetivo

Cada comentario tiene diez componentes en un orden fijo. Las categorías son cuidado/atención, igualdad/equidad, proporcionalidad, lealtad, autoridad, pureza, libertad, honor, propiedad y ausencia de contenido moral (`none`). Las anotaciones son multietiqueta y cada categoría marcada incluye un nivel de confianza. Se asignan pesos **baja = 1, media = 2 y alta = 3**. La polaridad de la anotación se conserva en el corpus. Las fórmulas usan la categoría y su confianza para medir qué fundamentos aparecen, ya se invoquen, se defiendan o se vulneren.

### Vector principal con confianza por anotación

Para un comentario con $n$ anotadores, se calcula el apoyo $s_k$ de cada categoría $k$ sumando la confianza de quienes la marcaron. Una categoría sin marcar aporta cero. Se divide la suma por $3n$, el máximo apoyo posible para esa categoría.

$$
y_k=\frac{s_k}{3n},
\qquad
s_k=\sum_{i=1}^{n} w_{ik},
\qquad
w_{ik}=\begin{cases}
1,2,3 & \text{según la confianza si el anotador }i\text{ marcó }k \\
0 & \text{si no la marcó}.
\end{cases}
$$

El corpus guarda este vector en `moral_vector_annotation_trust`. Cada componente está entre 0 y 1 y cada uno tiene su propio denominador máximo, por lo que la suma del vector puede superar 1. En los modelos con MLP, la cabeza de regresión usa diez salidas sigmoides independientes. Se entrena con error cuadrático medio y el **macro-MSE** da el mismo peso a las diez categorías. Un valor menor indica predicciones más próximas a los objetivos de anotación.

### Vector alternativo con confianza media por anotador

El corpus guarda esta construcción en `moral_vector_annotator_mean_trust`. **Se documenta solo como alternativa metodológica. Todos los entrenamientos y evaluaciones de regresión descritos usaron el vector principal.** Para calcular el vector alternativo, primero se obtiene la confianza media $\bar w_i$ de cada anotador sobre las categorías que marcó para ese comentario. Después se usa ese mismo peso en todas sus categorías marcadas y se divide por la suma de los pesos medios de todos los anotadores.

$$
y_k^{\mathrm{alt}}=
\frac{\sum_{i=1}^{n}\bar w_i\,\mathbf{1}[i\text{ marcó }k]}
{\sum_{i=1}^{n}\bar w_i}.
$$

Por ejemplo, si una persona marca cuidado con confianza media y honor con confianza alta, y otra marca solo cuidado con confianza baja, ambos fundamentos obtienen un apoyo de 3. En el vector principal, cuidado y honor valen **0,50** cada uno. En el vector alternativo, las confianzas medias de los anotadores son 2,5 y 1, por lo que cuidado vale **1,00** y honor **0,71**. [Cálculo y validación de los objetivos](src/data.py)

## Etiqueta de referencia y dos formas de predecirla

El corpus selecciona primero las categorías con mayor apoyo ponderado $s_k$. Entre las empatadas, conserva las que hayan sido marcadas por más anotadores, contando votos sin ponderar. Si queda una sola, se guarda como `gold_label`. Si persiste el empate, `gold_label` queda en `null` y `gold_label_candidates` conserva el conjunto de categorías empatadas. En el ejemplo anterior, la etiqueta queda resuelta como **cuidado** porque recibió dos votos frente a uno para honor, aunque ambas puntuaciones sean iguales. [Regla de la etiqueta de referencia](src/data.py)

| Variante | Cómo obtiene la predicción |
|---|---|
| **Clasificación directa** | Entrena una cabeza MLP de clasificación con entropía cruzada sobre las etiquetas únicas. En el LLM, la tarea correspondiente genera directamente el nombre de una categoría. |
| **Etiqueta desde regresión** | Toma el índice de la mayor de las diez puntuaciones predichas. Si varias puntuaciones predichas son iguales, elige la primera en el orden de categorías. Se evalúa el regresor ya entrenado. |

Las dos variantes se comparan con la misma referencia. Se calculan exactitud y macro-F1 sobre los 446 casos resueltos. El macro-F1 promedia por igual el F1 de las diez clases. En los 45 empates se informa por separado de si la predicción pertenece al conjunto de candidatas. Ese conjunto usa los votos humanos que permiten el desempate, mientras que el `argmax` opera sobre las puntuaciones predichas. [Evaluación de ambas variantes](src/evaluate.py) · [Métricas](src/metrics.py)

## Modelos evaluados

### Embeddings con cabezas MLP

Un modelo de embeddings convierte el texto de cada comentario en un vector de dimensión fija. Ese vector alimenta dos cabezas MLP entrenadas por separado. Una predice las diez puntuaciones y la otra predice la etiqueta. Ambas cabezas tienen 128 unidades ocultas, activación GELU, dropout de 0,1 y diez salidas.

**Por qué usar un modelo de embeddings.** Estos modelos están diseñados para producir representaciones del texto completo y tienen un método de agregación definido. Con un encoder general que devuelve representaciones por token, también habría que decidir cómo agregarlas para obtener el vector del comentario. Aquí interesa medir qué información sobre los fundamentos morales puede recuperar una cabeza pequeña a partir de una sola representación. Al congelar el modelo, basta con calcular el vector una vez por comentario y reutilizarlo en las dos tareas y para todas las semillas.

Las configuraciones con embeddings congelados y MLP redujeron el error frente a la referencia que asigna el mismo vector medio a todos los comentarios. La mejora en regresión fue modesta. [Referencia del vector medio](reports/phase1_validation.json)

### multilingual-e5-base

E5 recibió el comentario con el prefijo `query: `. La representación se obtuvo promediando los estados de los tokens válidos y aplicando normalización L2. Se compararon tres variantes.

- **E5 congelado.** Se calcularon los embeddings y se entrenaron únicamente las cabezas MLP. Esta configuración sirve de referencia para las otras dos variantes. [Configuración de E5](configs/phase1.json)
- **E5 con LoRA.** Se entrenaron adaptadores en las proyecciones de consulta y valor junto con la cabeza de cada tarea, manteniendo congelados los pesos base.
- **E5 con ajuste completo.** Se actualizaron todos los pesos de E5 junto con la cabeza de cada tarea.

Las variantes de adaptación que figuran en la tabla usaron un máximo de 100 épocas y una paciencia de 10 épocas sin mejora en validación. [Configuración de la adaptación de E5](configs/e5-adaptation-long.json)

**Congelar E5 y entrenar las cabezas fue suficiente.** LoRA y el ajuste completo aportaron pocas diferencias de tamaño práctico en regresión. Tampoco mejoraron la predicción de la etiqueta, tanto con la cabeza directa como a partir de la puntuación más alta. [Resultados de E5 congelado](reports/phase1_validation.json) · [Resultados de la adaptación de E5](runs/e5-adaptation-long/summary.json)

### Qwen3-Embedding

Se evaluaron **0.6B, 4B y 8B** con los pesos congelados. En cada tamaño se compararon dos entradas, el comentario solo y el mismo comentario precedido de una instrucción en inglés. Cada combinación de tamaño y entrada tuvo sus propias cabezas MLP de regresión y clasificación. [Configuración de Qwen3-Embedding](configs/qwen3-embedding-4b-instructed.json)

**Qué significa que sea *instruction-aware*.** El modelo lee la instrucción y el comentario juntos al calcular el embedding. La instrucción indica qué aspectos del texto debe representar, de modo que el mismo comentario puede producir vectores distintos según la tarea indicada. En este experimento se usó el formato `Instruct: {instrucción}\nQuery:{comentario}` y la misma instrucción en los tres tamaños.

> Represent the moral foundations expressed or invoked in this Spanish comment, regardless of whether they are endorsed or violated, including the possibility of no moral content. Consider care versus harm, equality and equity versus inequality and discrimination, proportionality versus disproportionate rewards or punishments, loyalty versus betrayal, respect for authority versus subversion, purity versus degradation, freedom versus coercion, honor versus dishonor, respect for property versus theft or damage, and no moral content.

En **4B**, añadir la instrucción mejoró de forma considerable la etiqueta que se obtiene a partir de las puntuaciones. El efecto sobre la clasificación directa de ese mismo modelo fue mínimo. Con la instrucción, el salto de 4B a 8B produjo diferencias pequeñas en ambas formas de predecir la etiqueta. La regresión también cambió poco. [4B solo texto](reports/qwen3-embedding-4b-raw-validation.json) · [4B con instrucción](reports/qwen3-embedding-4b-instructed-validation.json) · [8B con instrucción](reports/qwen3-embedding-8b-instructed-validation.json)

### LLM generativo

**Qwen3-4B-Instruct-2507** genera directamente la respuesta solicitada. Se hicieron dos experimentos con el mismo modelo de partida.

- **Modelo base.** Se le pidió mediante instrucciones que generara el vector de diez puntuaciones o la etiqueta de referencia, según la tarea.
- **Modelo ajustado con QLoRA.** Se entrenó un adaptador supervisado para generar el vector y otro para generar la etiqueta. El modelo de puntuaciones se evaluó también tomando su valor más alto para predecir la etiqueta.

En regresión se comprueba que la salida contenga diez puntuaciones válidas entre 0 y 1. Para calcular el error sobre todos los comentarios, una salida inválida se sustituye por el vector medio de entrenamiento. En ambas evaluaciones de etiqueta, una generación inválida cuenta como error. [Configuración generativa](configs/phase3.json) · [Evaluación de salidas](src/train_sft.py)

**QLoRA mejoró considerablemente la predicción de la etiqueta respecto al LLM base**, tanto al generarla directamente como al obtenerla de las puntuaciones. También consiguió que todas las respuestas de validación respetaran el formato. La reducción del error de regresión fue más modesta en términos absolutos. [Resultados del LLM base](runs/phase3-base/summary.json) · [Resultados del LLM con QLoRA](runs/phase3-summary.json)

## Resultados en validación

Las filas de modelos entrenados promedian las semillas 42, 43 y 44. El LLM base se evaluó una vez. El macro-MSE del LLM incluye la sustitución indicada arriba. Los valores en negrita son los mejores de cada columna entre las configuraciones evaluadas.

<table>
  <thead>
    <tr>
      <th scope="col">Configuración</th>
      <th scope="col">Macro-MSE ↓</th>
      <th scope="col">Macro-F1 directa ↑</th>
      <th scope="col">Exactitud directa ↑</th>
      <th scope="col">Macro-F1 desde regresión ↑</th>
      <th scope="col">Exactitud desde regresión ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>E5 congelado con MLP</td>
      <td align="right">0,02755</td>
      <td align="right">0,334</td>
      <td align="right">44,3 %</td>
      <td align="right">0,280</td>
      <td align="right">45,6 %</td>
    </tr>
    <tr>
      <td>E5 + LoRA y MLP</td>
      <td align="right">0,02843</td>
      <td align="right">0,301</td>
      <td align="right">41,0 %</td>
      <td align="right">0,280</td>
      <td align="right">43,5 %</td>
    </tr>
    <tr>
      <td>E5 + ajuste completo y MLP</td>
      <td align="right">0,03089</td>
      <td align="right">0,316</td>
      <td align="right">38,6 %</td>
      <td align="right">0,207</td>
      <td align="right">41,5 %</td>
    </tr>
    <tr><td colspan="6"><hr style="height: 1px; border: 0; margin: 0; background: currentColor;"></td></tr>
    <tr>
      <td>Qwen3-Embedding 0.6B congelado, solo texto</td>
      <td align="right">0,02792</td>
      <td align="right">0,336</td>
      <td align="right">40,4 %</td>
      <td align="right">0,280</td>
      <td align="right">43,7 %</td>
    </tr>
    <tr>
      <td>Qwen3-Embedding 0.6B congelado, con instrucción</td>
      <td align="right">0,02758</td>
      <td align="right">0,367</td>
      <td align="right">42,2 %</td>
      <td align="right">0,303</td>
      <td align="right">43,6 %</td>
    </tr>
    <tr>
      <td>Qwen3-Embedding 4B congelado, solo texto</td>
      <td align="right">0,02642</td>
      <td align="right">0,391</td>
      <td align="right">45,0 %</td>
      <td align="right">0,303</td>
      <td align="right">45,8 %</td>
    </tr>
    <tr>
      <td>Qwen3-Embedding 4B congelado, con instrucción</td>
      <td align="right">0,02441</td>
      <td align="right">0,392</td>
      <td align="right">47,5 %</td>
      <td align="right"><strong>0,403</strong></td>
      <td align="right">48,7 %</td>
    </tr>
    <tr>
      <td>Qwen3-Embedding 8B congelado, solo texto</td>
      <td align="right">0,02565</td>
      <td align="right">0,381</td>
      <td align="right">46,6 %</td>
      <td align="right">0,348</td>
      <td align="right">48,3 %</td>
    </tr>
    <tr>
      <td>Qwen3-Embedding 8B congelado, con instrucción</td>
      <td align="right"><strong>0,02374</strong></td>
      <td align="right"><strong>0,415</strong></td>
      <td align="right"><strong>48,3 %</strong></td>
      <td align="right">0,395</td>
      <td align="right"><strong>50,2 %</strong></td>
    </tr>
    <tr><td colspan="6"><hr style="height: 1px; border: 0; margin: 0; background: currentColor;"></td></tr>
    <tr>
      <td>Qwen3-4B-Instruct-2507 base</td>
      <td align="right">0,04835</td>
      <td align="right">0,185</td>
      <td align="right">23,1 %</td>
      <td align="right">0,089</td>
      <td align="right">18,8 %</td>
    </tr>
    <tr>
      <td>Qwen3-4B-Instruct-2507 con QLoRA</td>
      <td align="right">0,03375</td>
      <td align="right">0,355</td>
      <td align="right">46,0 %</td>
      <td align="right">0,353</td>
      <td align="right">44,5 %</td>
    </tr>
  </tbody>
</table>

Informes de embeddings y MLP disponibles por configuración. [E5 congelado](reports/phase1_validation.json) · [E5 adaptado](runs/e5-adaptation-long/summary.json) · [0.6B solo texto](reports/qwen3-embedding-raw-validation.json) · [0.6B con instrucción](reports/qwen3-embedding-instructed-validation.json) · [4B solo texto](reports/qwen3-embedding-4b-raw-validation.json) · [4B con instrucción](reports/qwen3-embedding-4b-instructed-validation.json) · [8B solo texto](reports/qwen3-embedding-8b-raw-validation.json) · [8B con instrucción](reports/qwen3-embedding-8b-instructed-validation.json)

Informes generativos. [LLM base](runs/phase3-base/summary.json) · [LLM con QLoRA](runs/phase3-summary.json)

### Figuras de validación

![Gráfico de barras con el macro-MSE de las once configuraciones. Las barras de los modelos de embeddings están próximas entre sí. Una línea discontinua marca el error de predecir siempre el vector medio de entrenamiento.](figures/amor_error_regresion.png)

*Figura 1. Error de regresión por modelo. La línea de referencia muestra el error de usar el mismo vector medio de entrenamiento para todos los comentarios.*

![Gráfico de puntos emparejados con el macro-F1 de la clasificación directa y el de la etiqueta derivada de las puntuaciones. El LLM con QLoRA supera al LLM base por las dos vías.](figures/amor_prediccion_etiqueta.png)

*Figura 2. Comparación de las dos formas de predecir la etiqueta. Cada segmento conecta los resultados de una configuración.*

#### Resultados por fundamento moral

![Mapa de calor del error cuadrático medio por fundamento, con el número de comentarios de validación cuya puntuación objetivo es mayor que cero en cada categoría.](figures/amor_mse_por_fundamento.png)

*Figura 3. Error de regresión por fundamento. Cada valor de n cuenta los comentarios con una puntuación objetivo mayor que cero para ese fundamento. El error se calcula sobre los 491 comentarios de validación, incluidos los que tienen un objetivo de cero. La primera fila muestra el error de predecir siempre el vector medio de entrenamiento. Honor y pureza están entre las categorías con mayor error incluso en las configuraciones que mejor funcionan en conjunto.*

![Mapa de calor del F1 por fundamento en clasificación directa, con el número de casos de cada etiqueta.](figures/amor_f1_directo_por_fundamento.png)

*Figura 4. F1 por fundamento al predecir la etiqueta directamente. El F1 combina los aciertos con las omisiones y las asignaciones incorrectas de cada etiqueta. Cuidado/atención suele obtener los mejores resultados. «Sin contenido moral» sigue siendo difícil de identificar.*

## Discusión

La discusión valora el tamaño práctico de las mejoras observadas en validación.

- **Regresión.** Las diferencias absolutas de error fueron pequeñas. Qwen3-Embedding 8B con instrucción obtuvo el menor error, pero el margen sobre 4B con instrucción y E5 congelado fue modesto. En el LLM, el cambio más claro fue que QLoRA logró producir vectores válidos de forma fiable.
- **Clasificación directa.** Qwen3-Embedding 8B con instrucción mejoró de manera apreciable el macro-F1 de E5 congelado. Ajustar el LLM base con QLoRA produjo una mejora considerable dentro de esa familia. Los Qwen3-Embedding instruidos de 4B y 8B con MLP siguieron rindiendo mejor que el LLM ajustado.
- **Etiqueta a partir de las puntuaciones.** Los Qwen3-Embedding con instrucción de mayor tamaño mejoraron de manera apreciable frente a su versiones con solo texto y frente a E5 congelado. La diferencia entre 4B y 8B con instrucción fue pequeña.
