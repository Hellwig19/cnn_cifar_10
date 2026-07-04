import tensorflow as tf
import matplotlib.pyplot as plt

print("Carregando o dataset CIFAR-10...")
(x_treino, y_treino), (x_teste, y_teste) = tf.keras.datasets.cifar10.load_data()

nomes_classes = ['Avião', 'Automóvel', 'Pássaro', 'Gato', 'Cervo', 
                 'Cachorro', 'Sapo', 'Cavalo', 'Navio', 'Caminhão']

x_treino = x_treino / 255.0
x_teste = x_teste / 255.0

modelo = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    
    tf.keras.layers.Flatten(),
    
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

modelo.compile(optimizer='adam',
               loss='sparse_categorical_crossentropy',
               metrics=['accuracy'])

print("Iniciando o treinamento da rede neural...")
historico = modelo.fit(x_treino, y_treino, epochs=10, validation_data=(x_teste, y_teste))

perda, acuracia = modelo.evaluate(x_teste, y_teste, verbose=0)
print(f"\n---> Acurácia final no conjunto de teste: {acuracia * 100:.2f}%")

plt.plot(historico.history['accuracy'], label='Acurácia no Treino', color='blue')
plt.plot(historico.history['val_accuracy'], label='Acurácia na Validação', color='orange')
plt.title('Evolução da Acurácia')
plt.xlabel('Época')
plt.ylabel('Acurácia')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

print("\nGerando previsões visuais...")
previsoes = modelo.predict(x_teste[:5])

plt.figure(figsize=(12, 3))
for i in range(5):
    plt.subplot(1, 5, i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(x_teste[i])
    
    indice_previsto = previsoes[i].argmax()
    classe_real = y_teste[i][0]
    
    cor = 'green' if indice_previsto == classe_real else 'red'
    plt.xlabel(f"Rede: {nomes_classes[indice_previsto]}\nReal: {nomes_classes[classe_real]}", color=cor, fontweight='bold')

plt.tight_layout()
plt.show()