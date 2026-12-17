# Data Mining com Redes Neurais: Bank Marketing

Previsão de adesão a depósito a prazo em campanhas de telemarketing de um banco português, usando uma rede neural (MLP, scikit-learn).

Trabalho da disciplina **Banco de Dados 2**, Ciência da Computação, Universidade Federal de Catalão.
**Autores:** Jônatas Lima e Nicholas Trovo. **Docente:** Márcio Duarte.

## Resultados (conjunto de teste)

| Métrica (classe "sim") | Modelo original | UnderSampling |
|---|---:|---:|
| Acurácia (geral) | 90,86% | 82,66% |
| Precisão | 66% | 39% |
| Recall | 46% | 86% |
| F1-Score | 54% | 54% |

Prever sempre "não" já daria cerca de 88% de acurácia, por isso recall e precisão são mais informativos aqui. O UnderSampling encontra muito mais interessados, ao custo de mais falsos positivos.

## Estrutura

```
├── notebooks/
│   ├── 01_analise_exploratoria.ipynb
│   ├── 02_preprocessamento.ipynb
│   ├── 03_treinamento.ipynb
│   └── 04_avaliacao_e_undersampling.ipynb
├── src/preparacao.py   # carga, limpeza e transformação
├── data/               # cache da base (não versionado)
├── models/             # modelo treinado (não versionado)
└── requirements.txt
```

## Como executar

```bash
pip install -r requirements.txt
jupyter notebook
```

Execute os notebooks em ordem. A base é baixada automaticamente na primeira execução.

## Limitações

- A variável `duration` só é conhecida depois da ligação. Ela foi mantida para fins acadêmicos, então os resultados são otimistas para um uso real de seleção de clientes.
- A busca de hiperparâmetros otimizou acurácia, que não é a melhor métrica para base desbalanceada.
- Alguns treinamentos atingiram o limite de iterações sem convergir.

## Referência

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
