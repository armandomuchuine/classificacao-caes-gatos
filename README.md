# Classificação de Imagens: Cães vs Gatos

Projeto pessoal de Machine Learning e Visão Computacional desenvolvido em Python.

## Objetivo
Treinar um modelo simples de classificação de imagens capaz de identificar se uma imagem representa um cão ou um gato.

## Tecnologias
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib

## Estrutura
```text
projeto_classificacao_caes_gatos/
├── train.py
├── predict.py
├── requirements.txt
├── README.md
└── data/
    ├── train/
    │   ├── cats/
    │   └── dogs/
    └── test/
        ├── cats/
        └── dogs/
```

## Como executar

1. Instalar as dependências:
```bash
pip install -r requirements.txt
```

2. Organizar as imagens nas pastas `data/train` e `data/test`.

3. Treinar o modelo:
```bash
python train.py
```

4. Fazer uma previsão:
```bash
python predict.py caminho/para/imagem.jpg
```

## Competências demonstradas
- Preparação de dados
- Processamento de imagens
- Treino e avaliação de modelos
- Classificação de imagens
- Programação em Python
