# -*- coding: utf-8 -*-
"""Comparacao de modelos de REGRESSAO ensinados na unidade curricular.

Preve a energia em Wh para os 10 minutos seguintes.
Executa 3 janelas cronologicas NOS PRIMEIROS 85% dos dados.
Por defeito NAO consulta os 15% do teste historico, ja explorado anteriormente.

Uso:
    py comparar_modelos_aulas.py
    py comparar_modelos_aulas.py --rapido
    py comparar_modelos_aulas.py --teste-historico

Requer energydata_complete.csv na mesma pasta. O programa principal pode
obter automaticamente os dados da fonte identificada no README.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from prototipo_energia import obter_dados, preparar_dados

PASTA = Path(__file__).resolve().parent
SAIDA = PASTA / 'resultados_modelos_aulas'
LIMITE_TREINO_SVR = 6000  # custo computacional do SVM com kernel RBF


def construir_modelos(rapido=False):
    n_arvores = 35 if rapido else 80
    linear = lambda estimador: Pipeline([
        ('preencher', SimpleImputer(strategy='median')),
        ('normalizar', StandardScaler()),
        ('modelo', estimador),
    ])
    arvores = lambda estimador: Pipeline([
        ('preencher', SimpleImputer(strategy='median')),
        ('modelo', estimador),
    ])
    return {
        'Regressao Linear': linear(LinearRegression()),
        'Ridge alpha=10': linear(Ridge(alpha=10.0)),
        'KNN k=5 (distancia)': linear(KNeighborsRegressor(n_neighbors=5, weights='distance', n_jobs=-1)),
        'KNN k=15 (uniforme)': linear(KNeighborsRegressor(n_neighbors=15, weights='uniform', n_jobs=-1)),
        'SVR RBF C=10': linear(SVR(kernel='rbf', C=10.0, epsilon=10.0, gamma='scale', cache_size=400)),
        'Arvore de Decisao': arvores(DecisionTreeRegressor(max_depth=8, min_samples_leaf=10, random_state=42)),
        'Random Forest original': arvores(RandomForestRegressor(
            n_estimators=n_arvores, max_depth=16, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        )),
        'Random Forest ajustado': arvores(RandomForestRegressor(
            n_estimators=n_arvores, max_depth=16, min_samples_leaf=10,
            random_state=42, n_jobs=-1
        )),
    }


def obter_metricas(y, prev):
    return {
        'MAE_Wh': float(mean_absolute_error(y, prev)),
        'RMSE_Wh': float(np.sqrt(mean_squared_error(y, prev))),
        'R2': float(r2_score(y, prev)),
    }


def treinar_prever(nome, modelo, X_tr, y_tr, X_val, rapido=False):
    # Com SVR RBF limitamos de forma EXPLICITA o historico de treino.
    # Isto reduz o custo, mas NAO constitui comparacao em igualdade de dados.
    n_treino_efetivo = len(X_tr)
    if nome.startswith('SVR'):
        limite = 3500 if rapido else LIMITE_TREINO_SVR
        X_tr = X_tr.iloc[-limite:]
        y_tr = y_tr.iloc[-limite:]
        n_treino_efetivo = len(X_tr)
    fitted = clone(modelo)
    fitted.fit(X_tr, y_tr)
    return fitted.predict(X_val), n_treino_efetivo


def executar(rapido=False, teste_historico=False):
    SAIDA.mkdir(exist_ok=True, parents=True)
    base = obter_dados()
    dados, atributos = preparar_dados(base)
    n = len(dados)
    n_85 = int(n * 0.85)
    historico = dados.iloc[:n_85]
    teste = dados.iloc[n_85:]
    X = historico[atributos]
    y = historico['alvo_10min']
    # Gap de 1 observacao para separar o proximo alvo do ultimo treino.
    cv = TimeSeriesSplit(n_splits=3, gap=1)
    modelos = construir_modelos(rapido)
    resultados = []
    print('Exemplos: {} | Historico de selecao: {} | Teste reservado: {}'.format(n, n_85, len(teste)))
    print('3 janelas temporais com gap=1. SVR RBF usa no maximo {} treinos por janela.'.format(
        3500 if rapido else LIMITE_TREINO_SVR))
    print('Atenção: o teste historico ja foi inspecionado anteriormente.')
    for i, (tr, val) in enumerate(cv.split(X), 1):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_val, y_val = X.iloc[val], y.iloc[val]
        baseline = X_val['Appliances'].to_numpy()
        base_metrics = obter_metricas(y_val, baseline)
        resultados.append({'Janela': i, 'Modelo': 'Baseline', 'N_treino': 0, 'N_validacao': len(val), **base_metrics})
        print('Janela {} | Baseline: MAE {:.2f} | RMSE {:.2f}'.format(
            i, base_metrics['MAE_Wh'], base_metrics['RMSE_Wh']))
        for nome, modelo in modelos.items():
            prev, n_treino = treinar_prever(nome, modelo, X_tr, y_tr, X_val, rapido)
            met = obter_metricas(y_val, prev)
            resultados.append({'Janela': i, 'Modelo': nome, 'N_treino': n_treino, 'N_validacao': len(val), **met})
            print('Janela {} | {:25s} | MAE {:7.2f} | RMSE {:7.2f}'.format(
                i, nome, met['MAE_Wh'], met['RMSE_Wh']))
    bruto = pd.DataFrame(resultados)
    medias = (bruto.groupby('Modelo', as_index=False)[['MAE_Wh', 'RMSE_Wh', 'R2']]
              .mean().sort_values('RMSE_Wh', ascending=True))
    bruto.to_csv(SAIDA / 'metricas_por_janela.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    medias.to_csv(SAIDA / 'metricas_medias.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    print('\nMEDIAS DE VALIDACAO CRONOLOGICA (NAO SAO TESTE INDEPENDENTE):')
    print(medias.to_string(index=False, float_format=lambda x:'{:.3f}'.format(x)))
    vencedor = str(medias.iloc[0]['Modelo'])
    (SAIDA / 'configuracao_recomendada.txt').write_text(
        'Modelo com menor RMSE medio na validacao: '+vencedor+'\n'
        'Selecionado apenas com os primeiros 85% dos dados.\n'
        'O teste historico foi inspecionado previamente e nao e totalmente independente.\n'
        'O SVR usa menos exemplos de treino por limite computacional.\n', encoding='utf-8')
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ordem = medias.sort_values('RMSE_Wh', ascending=True)
    ax.barh(ordem['Modelo'], ordem['RMSE_Wh'], color='#2e537d')
    ax.set_xlabel('RMSE medio nas 3 janelas (Wh)')
    ax.set_title('Comparacao de algoritmos da unidade curricular - validacao temporal')
    ax.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    fig.savefig(SAIDA / 'comparacao_modelos_aulas.png', dpi=150)
    plt.close(fig)

    if teste_historico:
        print('\nTESTE HISTORICO EXPLORATORIO - JA INSPECIONADO NAS FASES ANTERIORES')
        Xtr, ytr = X, y
        Xte, yte = teste[atributos], teste['alvo_10min']
        linhas = [{'Modelo':'Baseline', **obter_metricas(yte, Xte['Appliances'].to_numpy())}]
        for nome, modelo in modelos.items():
            prev, _ = treinar_prever(nome, modelo, Xtr, ytr, Xte, rapido)
            linhas.append({'Modelo':nome, **obter_metricas(yte, prev)})
        hist = pd.DataFrame(linhas).sort_values('RMSE_Wh')
        hist.to_csv(SAIDA / 'metricas_teste_historico_exploratorio.csv', index=False,
                    encoding='utf-8-sig', float_format='%.4f')
        print(hist.to_string(index=False, float_format=lambda x:'{:.3f}'.format(x)))
        print('Nao apresentar estes resultados como confirmacao independente.')
    print('\nResultados guardados em:', SAIDA)
    return bruto, medias


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Comparar modelos de regressao ensinados nas aulas')
    parser.add_argument('--rapido', action='store_true', help='Menos arvores e menor historico SVR')
    parser.add_argument('--teste-historico', action='store_true', help='Teste exploratorio, nao independente')
    args = parser.parse_args()
    executar(rapido=args.rapido, teste_historico=args.teste_historico)
