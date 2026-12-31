# Previsão do Consumo Energético Doméstico

**Projeto final — Inteligência Artificial | Licenciatura em Engenharia Informática, ISLA Gaia (2026/2027)**  
**Autor:** Abel Ferreira · **Docente:** Jorge Duque

## Objetivo

Desenvolver e avaliar uma solução em **Python** que prevê o consumo energético dos eletrodomésticos de uma habitação no **intervalo seguinte de 10 minutos**, seguindo as fases da metodologia **CRISP-DM**. O problema é de **regressão**: a saída é um valor de energia, em watt-hora (Wh), e não uma categoria.

## Dados e metodologia

- Fonte: [Appliances Energy Prediction — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction), com **19 735 registos** recolhidos aproximadamente de 10 em 10 minutos.
- Após preparação temporal: **19 722 exemplos válidos**.
- Características: **40 atributos originais/derivados na preparação** e **12 atributos temporais adicionais**, num total de **52** no modelo consolidado.
- Separação cronológica: os primeiros **85% (16 763)** são utilizados para treino/seleção e os últimos **15% (2 959)** para avaliação histórica exploratória. As escolhas de modelos e atributos foram comparadas com **três janelas de validação temporal** nos primeiros 85%.
- Modelos estudados: **Baseline** (persistência), Regressão Linear, Ridge, KNN, SVR, Árvore de Decisão e Random Forest.
- Métricas: **MAE**, **RMSE** (Wh; quanto menor, melhor) e **R²** (quanto maior, melhor).

## Resultados principais

### Validação temporal dos atributos

| Modelo | 40 atributos: RMSE (Wh) | 52 atributos: RMSE (Wh) |
|---|---:|---:|
| Random Forest ajustado | 64,902 | **64,038** |
| Ridge (α = 10) | 65,496 | **64,875** |

As médias resultam de **três janelas temporais de validação**, e não de um teste final independente.

### Avaliação histórica exploratória

| Modelo | MAE (Wh) | RMSE (Wh) | R² |
|---|---:|---:|---:|
| Baseline | **26,756** | 66,859 | 0,459 |
| Random Forest com 52 atributos | 29,352 | **59,293** | **0,575** |

**Limitação metodológica:** os últimos 15% dos dados **já tinham sido inspecionados durante o desenvolvimento**. Estes números são uma avaliação **histórica/exploratória**, não evidência de desempenho confirmado num conjunto de teste completamente independente. Os picos de consumo aumentam o RMSE e os dados abrangem apenas uma habitação.

## Gráficos do projeto

**Previsões históricas dos 10 minutos seguintes** — comparação visual entre consumo real, Random Forest final e Baseline:

![Consumo real e previsões no período histórico](resultados_modelo_final/grafico_previsoes_modelo_final.png)

**Comparação dos modelos estudados nas aulas:**

![Comparação de métricas dos modelos](resultados_modelos_aulas/comparacao_modelos_aulas.png)

## Estrutura do repositório

| Ficheiro ou pasta | Função |
|---|---|
| `modelo_final_energia.py` | **Programa principal**: Random Forest com 52 atributos, comparação com Baseline e gráfico. |
| `prototipo_energia.py` | Primeira implementação e funções partilhadas para carregar/preparar os dados. |
| `comparar_modelos_aulas.py` | Compara os algoritmos de regressão estudados na unidade curricular. |
| `testar_novos_atributos.py` | Compara a utilização de 40 e 52 atributos nas três janelas. |
| `validar_modelos_e_atributos.py` | Validação temporal anterior e análise da importância dos atributos. |
| `analisar_erros.py`, `analisar_horas_fins_semana.py` | Diagnósticos exploratórios das previsões. |
| `testar_*.py` | Testes automáticos da preparação, dos modelos e das previsões. |
| `resultados*/` | Métricas, previsões e gráficos que apoiam o relatório. |
| `energydata_complete.csv` | Conjunto de dados original, com atribuição à UCI. |
| `Relatorio_Final_IA_Abel_Ferreira.pdf` | Relatório académico completo (e `.docx` editável). |

Os scripts mantêm-se na **raiz do projeto** porque os testes e os programas partilham funções por importação direta.

## Instalação e execução

Requer **Python 3** e as dependências indicadas em `requirements.txt`. Em Windows, abrir a pasta do repositório no VS Code e executar no terminal PowerShell:

```powershell
py -m pip install -r requirements.txt
py modelo_final_energia.py
```

O programa apresenta as métricas no terminal e escreve os resultados em `resultados_modelo_final/`.

### Testes automáticos

```powershell
py testar_prototipo.py
py testar_modelos_aulas.py
py testar_atributos_temporais.py
py testar_modelo_final_energia.py
```

### Reproduzir as outras experiências (opcional)

```powershell
py comparar_modelos_aulas.py
py testar_novos_atributos.py
py validar_modelos_e_atributos.py
py analisar_erros.py
py analisar_horas_fins_semana.py
```

As comparações treinam diversos modelos e podem exigir mais recursos do que o programa principal. Não é necessário executar todos os scripts para demonstrar a solução final.

## Origem e licença dos dados

Candanedo, L. (2017). *Appliances Energy Prediction* [Conjunto de dados]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G

O **dataset** é disponibilizado pela UCI sob a licença **Creative Commons Attribution 4.0 International (CC BY 4.0)**, que permite redistribuição com atribuição adequada. A licença do dataset não implica automaticamente a mesma licença para o código ou o relatório do estudante.

## Âmbito e limitações

Trata-se de um **protótipo académico**, sem ligação a sensores reais ou controlo de equipamentos. A utilização noutros edifícios requer novas avaliações, tendo em atenção alterações nos padrões de consumo, privacidade e segurança.
