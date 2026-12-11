# predicao-falhas-industria40

Pipeline de Ciência de Dados desenvolvido em Python para prever falhas mecânicas (`falha_maquina`) em equipamentos industriais a partir de dados de sensores e operação, com foco em reprodutibilidade, prevenção de *Data Leakage* e análise de *overfitting*.

## Problema Resolvido

Na manutenção preditiva industrial, falhas mecânicas inesperadas geram paradas de linha, custos elevados e riscos operacionais. Além disso, falhas reais costumam ser raras em relação à operação normal (forte desbalanceamento de classes), o que exige avaliar modelos além de uma única métrica global e evitar que vazamentos de dados ou ajustes excessivos ao treino comprometam a generalização.

## Tecnologias e Técnicas Utilizadas

* **Linguagem e Bibliotecas:** Python, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn` e `imbalanced-learn`.
* **Preparação e Engenharia de Dados:**
  * Análise exploratória (dimensões, estatísticas descritivas, distribuições e *boxplots*).
  * Verificação de duplicatas, tratamento de valores ausentes (imputação por média ou mediana conforme o comportamento da variável) e criação da variável `potencia` (`velocidade_rotacao_rpm * torque_nm`).
  * Remoção de identificadores e colunas de causa de falha do conjunto de atributos (`X`) para evitar *Data Leakage*, codificação ordinal de `tipo` (`L`, `M`, `H`) e divisão estratificada (`80%` treino / `20%` teste).
  * Balanceamento com `SMOTE` aplicado **exclusivamente** no conjunto de treino.
  * Escalonamento com `StandardScaler` aplicado **apenas** às variáveis contínuas para o KNN (`fit_transform` no treino e `transform` no teste), mantendo a Árvore de Decisão sem escalonamento.
* **Modelagem e Avaliação:**
  * Exploração de hiperparâmetros para `KNeighborsClassifier` (`n_neighbors`) e `DecisionTreeClassifier` (`max_depth`), acompanhando a diferença entre acurácia de treino e teste para monitorar *overfitting*.
  * Comparação no conjunto de teste frente ao *baseline* da classe majoritária (`~0,9660`), complementada por matriz de confusão e métricas da classe de falha (`1`).

## Estrutura do Repositório

```text
predicao-falhas-industria40/
├── data/
│   └── manutencao_preditiva.csv
├── notebook.ipynb
├── requirements.txt
└── README.md

```

## Como Executar

1. **Clone o repositório:**
```bash
git clone <URL_DO_REPOSITORIO>
cd predicao-falhas-industria40

```


2. **Verifique o arquivo de dados:**
Certifique-se de que `manutencao_preditiva.csv` esteja dentro da pasta `data/` (o notebook utiliza caminho relativo `data/manutencao_preditiva.csv`).
3. **Crie e ative um ambiente virtual (opcional, recomendado) e instale as dependências:**
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt

```


4. **Execute o notebook:**
Abra `notebook.ipynb` no Jupyter Notebook ou VS Code, selecione o kernel Python do ambiente e execute as células em ordem da Fase 1 à Fase 7.

## Melhorias Futuras

* Avaliar modelos de *ensemble* (como *Random Forest* e *Gradient Boosting*) e validar com *Cross-Validation*.
* Investigar técnicas de regularização/poda e ajuste de limiar de decisão para equilibrar *recall* e falsos positivos na detecção de falhas (`1`).
* Evoluir o pipeline para monitoramento contínuo e alertas em tempo real no ambiente industrial.
