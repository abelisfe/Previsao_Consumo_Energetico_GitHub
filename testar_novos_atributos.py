# -*- coding: utf-8 -*-
"""Experiencia final: atributos de variacao de consumo sem fuga de futuro.

Colocar junto a prototipo_energia.py e energydata_complete.csv.
Executar: py testar_novos_atributos.py
Nao utiliza os 15% do teste historico para escolher atributos/modelos.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from prototipo_energia import obter_dados, preparar_dados

PASTA = Path(__file__).resolve().parent
SAIDA = PASTA / 'resultados_novos_atributos'


def criar_atributos_novos(dados):
    """Cria atributos observaveis em t; nao altera y(t+10min)."""
    df = dados.copy()
    atual = df['Appliances'].astype(float)
    df['variacao_1'] = atual - atual.shift(1)
    df['variacao_2'] = atual - atual.shift(2)
    df['variacao_3'] = atual - atual.shift(3)
    df['variacao_6'] = atual - atual.shift(6)
    df['variacao_abs_1'] = df['variacao_1'].abs()
    df['media_rapida_menos_lenta'] = atual.rolling(3).mean() - atual.rolling(12).mean()
    for janela in (3, 6, 12):
        df['desvio_consumo_{}'.format(janela)] = atual.rolling(janela).std(ddof=0)
        df['amplitude_consumo_{}'.format(janela)] = (
            atual.rolling(janela).max() - atual.rolling(janela).min()
        )
    criados = [
        'variacao_1', 'variacao_2', 'variacao_3', 'variacao_6',
        'variacao_abs_1', 'media_rapida_menos_lenta',
        'desvio_consumo_3', 'desvio_consumo_6', 'desvio_consumo_12',
        'amplitude_consumo_3', 'amplitude_consumo_6', 'amplitude_consumo_12',
    ]
    return df, criados


def construir_modelos():
    rf = lambda: Pipeline([
        ('preencher', SimpleImputer(strategy='median')),
        ('modelo', RandomForestRegressor(
            n_estimators=80, max_depth=16, min_samples_leaf=10,
            random_state=42, n_jobs=-1
        )),
    ])
    ridge = lambda: Pipeline([
        ('preencher', SimpleImputer(strategy='median')),
        ('normalizar', StandardScaler()),
        ('modelo', Ridge(alpha=10.0)),
    ])
    return {
        'Random Forest ajustado': rf(),
        'Ridge alpha=10': ridge(),
    }


def avaliar(y, p):
    return {
        'MAE_Wh': float(mean_absolute_error(y, p)),
        'RMSE_Wh': float(np.sqrt(mean_squared_error(y, p))),
        'R2': float(r2_score(y, p)),
    }


def executar():
    original = obter_dados()
    dados_originais, atributos_originais = preparar_dados(original)
    dados_novos, criados = criar_atributos_novos(dados_originais)
    atributos_novos = atributos_originais + criados
    if not dados_novos['alvo_10min'].equals(dados_originais['alvo_10min']):
        raise AssertionError('Erro: alvo foi alterado pela engenharia de atributos')
    # As primeiras observacoes podem nao ter historico suficiente para lags e janelas.
    # Os valores em falta sao tratados pelo SimpleImputer no Pipeline, treinado
    # apenas nos dados de treino de cada janela, sem fuga de informacao.
    faltas = int(dados_novos[criados].isna().sum().sum())
    if faltas:
        print('Nota: {} valores iniciais sem historico; preenchidos no pipeline apenas com treino.'.format(faltas))
    if np.isinf(dados_novos[criados].to_numpy(dtype=float)).any():
        raise AssertionError('Erro: existem valores infinitos nos novos atributos')
    n_85 = int(len(dados_novos) * 0.85)
    hist = dados_novos.iloc[:n_85].copy()
    print('Exemplos: {} | selecao/validacao: {} | teste historico reservado: {}'.format(
        len(dados_novos), len(hist), len(dados_novos) - len(hist)))
    print('Atributos antigos: {} | novos atributos adicionais: {} | total: {}'.format(
        len(atributos_originais), len(criados), len(atributos_novos)))
    print('Tres janelas temporais com gap=1. Os ultimos 15% nao sao usados aqui.')
    modelos = construir_modelos()
    resultados = []
    cv = TimeSeriesSplit(n_splits=3, gap=1)
    for numero, (tr, val) in enumerate(cv.split(hist), start=1):
        treino = hist.iloc[tr]
        valida = hist.iloc[val]
        ytr, yval = treino['alvo_10min'], valida['alvo_10min']
        for nome, modelo in modelos.items():
            for conjunto, colunas in [('Originais', atributos_originais), ('Originais + novos', atributos_novos)]:
                m = clone(modelo)
                m.fit(treino[colunas], ytr)
                pred = m.predict(valida[colunas])
                met = avaliar(yval, pred)
                resultados.append({
                    'Janela': numero, 'Modelo': nome, 'Atributos': conjunto,
                    'N_treino': len(tr), 'N_validacao': len(val), **met,
                })
                print('Janela {} | {:23s} | {:17s} | MAE {:6.2f} | RMSE {:6.2f} | R2 {:.3f}'.format(
                    numero, nome, conjunto, met['MAE_Wh'], met['RMSE_Wh'], met['R2']))
    SAIDA.mkdir(exist_ok=True, parents=True)
    por_janela = pd.DataFrame(resultados)
    medias = por_janela.groupby(['Modelo', 'Atributos'], as_index=False)[['MAE_Wh', 'RMSE_Wh', 'R2']].mean()
    medias = medias.sort_values(['Modelo', 'RMSE_Wh'])
    por_janela.to_csv(SAIDA / 'metricas_por_janela.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    medias.to_csv(SAIDA / 'metricas_medias.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    diferencas = []
    for nome in modelos:
        a = medias[(medias.Modelo == nome) & (medias.Atributos == 'Originais')].iloc[0]
        b = medias[(medias.Modelo == nome) & (medias.Atributos == 'Originais + novos')].iloc[0]
        diferencas.append({
            'Modelo': nome, 'RMSE_originais': a.RMSE_Wh,
            'RMSE_novos': b.RMSE_Wh, 'Reducao_RMSE_percent': 100 * (a.RMSE_Wh - b.RMSE_Wh) / a.RMSE_Wh,
            'MAE_originais': a.MAE_Wh, 'MAE_novos': b.MAE_Wh,
        })
    dif = pd.DataFrame(diferencas)
    dif.to_csv(SAIDA / 'comparacao_impacto_atributos.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    print('\nMEDIAS DAS 3 JANELAS (VALIDACAO, NAO TESTE INDEPENDENTE):')
    print(medias.to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))
    print('\nIMPACTO DOS NOVOS ATRIBUTOS (POSITIVO = REDUCAO DO RMSE):')
    print(dif.to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))
    graf = medias.copy()
    graf['Nome'] = graf['Modelo'] + ' / ' + graf['Atributos']
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(graf['Nome'], graf['RMSE_Wh'])
    ax.invert_yaxis()
    ax.set_xlabel('RMSE medio de validacao (Wh)')
    ax.set_title('Efeito dos atributos temporais nas previsoes')
    ax.grid(axis='x', alpha=0.2)
    fig.tight_layout()
    fig.savefig(SAIDA / 'comparacao_atributos.png', dpi=150)
    plt.close(fig)
    print('\nResultados guardados em:', SAIDA)
    return medias, dif


if __name__ == '__main__':
    executar()
