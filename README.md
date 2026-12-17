# 🧠 Data Mining com Redes Neurais: Bank Marketing

> 🎓 **Trabalho acadêmico.** Projeto desenvolvido para a disciplina **Banco de Dados 2**, do curso de Ciência da Computação da **Universidade Federal de Catalão (UFCAT)**, para uma apresentação sobre Data Mining. O objetivo é didático: não se trata de um sistema pronto para produção.

| | |
|---|---|
| **Discentes** | Jônatas Lima e Nicholas Trovo |
| **Docente** | Márcio Duarte |
| **Tema** | Data Mining com Redes Neurais |
| **Ferramentas** | Python, Jupyter, pandas, scikit-learn, imbalanced-learn |

## Sumário
- [O problema](#o-problema)
- [Fundamentação](#fundamentação)
- [Base de dados](#base-de-dados)
- [Metodologia](#metodologia)
- [Resultados](#resultados)
- [Limitações e próximos passos](#limitações-e-próximos-passos)
- [Como executar](#como-executar)
- [Referências](#referências)

## O problema

Um banco português oferece depósitos a prazo por telemarketing. Ligar para todos os clientes custa caro, então a pergunta é: **é possível prever quem tem mais chance de aderir?** É um problema de classificação binária (`yes` / `no`).

## Fundamentação

**Data Mining** é a busca por padrões em grandes volumes de dados. Enquanto uma consulta SQL costuma responder *o que aconteceu*, a mineração pode estimar *o que tende a acontecer*. Ela é uma das etapas do **KDD** (*Knowledge Discovery in Databases*):

```mermaid
flowchart LR
    A[Banco de dados] --> B[Limpeza] --> C[Seleção] --> D[Transformação] --> E[Data Mining] --> F[Avaliação] --> G[Conhecimento]
```

A técnica escolhida foi uma **rede neural MLP** (*Multilayer Perceptron*): uma camada de entrada recebe os atributos, camadas ocultas aprendem relações não lineares entre eles e a camada de saída produz a classificação.

## Base de dados

[Bank Marketing, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing): **45.211 registros** e **16 atributos**.

| Grupo | Atributos |
|---|---|
| Perfil | `age`, `job`, `marital`, `education` |
| Situação financeira | `default`, `balance`, `housing`, `loan` |
| Contato atual | `contact`, `day_of_week` (dia do mês), `month`, `duration`, `campaign` |
| Campanhas anteriores | `pdays`, `previous`, `poutcome` |
| **Alvo** | `y`: aderiu ao depósito a prazo? |

A base é **desbalanceada**: apenas cerca de 12% dos clientes aderiram.

<img src="docs/img/distribuicao_alvo.png" alt="Distribuição da variável alvo" width="450">

## Metodologia

| Etapa | O que foi feito | Notebook |
|---|---|---|
| 1. Exploração | Tipos, valores ausentes, distribuições e outliers | [01](notebooks/01_analise_exploratoria.ipynb) |
| 2. Pré-processamento | Limpeza, divisão e transformação | [02](notebooks/02_preprocessamento.ipynb) |
| 3. Treinamento | Busca de hiperparâmetros | [03](notebooks/03_treinamento.ipynb) |
| 4. Avaliação | Métricas e comparação com UnderSampling | [04](notebooks/04_avaliacao_e_undersampling.ipynb) |

**Decisões de pré-processamento**
- Ausentes em `job`, `education`, `contact` e `poutcome` (categóricos) viraram `unknown`.
- Um outlier extremo (`previous = 275`) foi removido.
- Divisão 80/20 estratificada: 36.168 registros de treino e 9.042 de teste.
- One-Hot Encoding e `StandardScaler`, ajustados só no treino, resultando em 51 variáveis de entrada.

**Busca de hiperparâmetros:** `RandomizedSearchCV` com 20 combinações e validação cruzada de 5 partes. Melhor configuração (acurácia média de 90,66% na validação):

| Camadas ocultas | Ativação | Otimizador | Taxa de aprendizado | Alpha | Máx. de iterações |
|---|---|---|---|---|---|
| (100, 50) | tanh | SGD | 0,001 | 0,001 | 300 |

## Resultados

Métricas no conjunto de teste; precisão, recall e F1 referem-se à classe `yes`.

| Métrica | Modelo original | UnderSampling |
|---|---:|---:|
| Acurácia | **90,86%** | 82,66% |
| Precisão | **66%** | 39% |
| Recall | 46% | **86%** |
| F1-Score | 54% | 54% |

| Modelo original | Com UnderSampling |
|:---:|:---:|
| <img src="docs/img/matriz_original.png" alt="Matriz de confusão do modelo original" width="400"> | <img src="docs/img/matriz_undersampling.png" alt="Matriz de confusão com UnderSampling" width="400"> |

### O que aprendemos
- **Acurácia sozinha engana.** Responder sempre `no` já acertaria cerca de 88% no teste.
- **O balanceamento muda o comportamento.** Os interessados não identificados caíram de 570 para 148, mas os falsos positivos subiram de 256 para 1.420.
- **A escolha depende do objetivo.** Para evitar ligações desnecessárias, o modelo original é melhor. Para alcançar o máximo de interessados, o UnderSampling é mais indicado.
- **Sem sinal forte de overfitting:** acurácia de 91,20% no treino e 90,86% no teste (modelo original).

## Limitações e próximos passos

| Limitação | Possível melhoria |
|---|---|
| `duration` só é conhecida após a ligação, o que torna os resultados otimistas | Treinar sem essa variável |
| A busca otimizou acurácia em uma base desbalanceada | Otimizar F1 ou recall |
| Houve treinamento que atingiu o limite de iterações sem convergir | Aumentar `max_iter` ou usar *early stopping* |
| Só o UnderSampling foi testado | Comparar com SMOTE e ajuste do limiar de decisão |
| Apenas um algoritmo | Comparar com regressão logística e árvores |

## Como executar

```bash
pip install -r requirements.txt
jupyter notebook
```

Execute os notebooks na ordem, de 01 a 04. A base é baixada automaticamente na primeira execução. O treinamento (03) pode demorar vários minutos.

```
├── notebooks/          # as quatro etapas
├── src/preparacao.py   # carga, limpeza e transformação
├── docs/img/           # imagens deste README
└── requirements.txt
```

## Referências

- HAN, J.; KAMBER, M.; PEI, J. *Data Mining: Concepts and Techniques*. 3. ed. Morgan Kaufmann, 2011.
- LEMAÎTRE, G.; NOGUEIRA, F.; ARIDAS, C. K. Imbalanced-learn: A Python Toolbox to Tackle the Curse of Imbalanced Datasets in Machine Learning. *JMLR*, v. 18, n. 17, p. 1–5, 2017.
- MORO, S.; CORTEZ, P.; RITA, P. A Data-Driven Approach to Predict the Success of Bank Telemarketing. *Decision Support Systems*, v. 62, p. 22–31, 2014.
- MORO, S.; RITA, P.; CORTEZ, P. *Bank Marketing* [Dataset]. UCI Machine Learning Repository, 2014. https://doi.org/10.24432/C5K306
- PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. *JMLR*, v. 12, p. 2825–2830, 2011.
