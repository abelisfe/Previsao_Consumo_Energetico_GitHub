# -*- coding: utf-8 -*-
"""Modelo consolidado, projeto de IA: consumo energetico 10 minutos a frente.

Usa 52 atributos (40 originais + 12 temporais) e RF ajustado.
Avaliacao dos ultimos 15%: EXPLORATORIA, porque ja foram examinados.
Executar: py modelo_final_energia.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from prototipo_energia import obter_dados, preparar_dados

PASTA = Path(__file__).resolve().parent
SAIDA = PASTA / 'resultados_modelo_final'


def criar_atributos_temporais(dados):
    """Somente observacoes disponiveis no momento t."""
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
        df['amplitude_consumo_{}'.format(janela)] = atual.rolling(janela).max() - atual.rolling(janela).min()
    adicionais = [
        'variacao_1', 'variacao_2', 'variacao_3', 'variacao_6',
        'variacao_abs_1', 'media_rapida_menos_lenta',
        'desvio_consumo_3', 'amplitude_consumo_3',
        'desvio_consumo_6', 'amplitude_consumo_6',
        'desvio_consumo_12', 'amplitude_consumo_12',
    ]
    return df, adicionais


def construir_modelo():
    return Pipeline([
        ('preencher', SimpleImputer(strategy='median')),
        ('modelo', RandomForestRegressor(
            n_estimators=80, max_depth=16, min_samples_leaf=10,
            random_state=42, n_jobs=-1,
        )),
    ])


def calcular_metricas(real, previsto):
    return {
        'MAE_Wh': float(mean_absolute_error(real, previsto)),
        'RMSE_Wh': float(np.sqrt(mean_squared_error(real, previsto))),
        'R2': float(r2_score(real, previsto)),
    }


def executar():
    print('MODELO FINAL EXPERIMENTAL: RANDOM FOREST COM 52 ATRIBUTOS')
    original = obter_dados()
    base, antigos = preparar_dados(original)
    df, adicionais = criar_atributos_temporais(base)
    atributos = antigos + adicionais
    if len(antigos) != 40 or len(adicionais) != 12:
        raise ValueError('Esperados 40 atributos originais e 12 novos; verificar versoes dos ficheiros.')
    if np.isinf(df[atributos].to_numpy(dtype=float)).any():
        raise ValueError('Atributos com valores infinitos.')
    n_hist = int(len(df) * .85)
    historico, teste = df.iloc[:n_hist], df.iloc[n_hist:]
    modelo = construir_modelo()
    modelo.fit(historico[atributos], historico['alvo_10min'])
    previsto = modelo.predict(teste[atributos])
    baseline = teste['Appliances'].to_numpy(dtype=float)
    real = teste['alvo_10min'].to_numpy(dtype=float)
    met_rf = calcular_metricas(real, previsto)
    met_base = calcular_metricas(real, baseline)
    tabela = pd.DataFrame([
        {'Modelo': 'Baseline', **met_base},
        {'Modelo': 'Random Forest 52 atributos', **met_rf},
    ])
    print('Exemplos: {} | Historico (85%): {} | Avaliacao exploratoria (15%): {}'.format(
        len(df), len(historico), len(teste)))
    print('Atributos: {} originais + {} novos = {}'.format(len(antigos), len(adicionais), len(atributos)))
    print('\nAVALIACAO HISTORICA EXPLORATORIA (NAO E TESTE INDEPENDENTE):')
    print(tabela.to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))
    SAIDA.mkdir(exist_ok=True, parents=True)
    tabela.to_csv(SAIDA / 'metricas_historicas_exploratorias.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    previsoes = pd.DataFrame({
        'instante_previsao': teste['date'].to_numpy(),
        'consumo_real_seguinte_Wh': real,
        'baseline_Wh': baseline,
        'random_forest_52_Wh': previsto,
        'erro_abs_random_forest_Wh': np.abs(real - previsto),
    })
    previsoes.to_csv(SAIDA / 'previsoes_historicas.csv', index=False, encoding='utf-8-sig')
    ultimos = min(220, len(teste))
    fig, ax = plt.subplots(figsize=(11, 5))
    datas = teste['date'].iloc[-ultimos:]
    ax.plot(datas, real[-ultimos:], label='Consumo real', linewidth=1.6)
    ax.plot(datas, previsto[-ultimos:], label='Random Forest 52 atributos', linewidth=1.2)
    ax.plot(datas, baseline[-ultimos:], label='Baseline', linewidth=1.0, alpha=.7)
    ax.set_xlabel('Instante da previsao')
    ax.set_ylabel('Consumo (Wh por intervalo de 10 min)')
    ax.set_title('Previsoes historicas dos 10 minutos seguintes')
    ax.grid(alpha=.2)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(SAIDA / 'grafico_previsoes_modelo_final.png', dpi=150)
    plt.close(fig)
    with open(SAIDA / 'NOTA_METODOLOGICA.txt', 'w', encoding='utf-8') as f:
        f.write('Configuracao escolhida por validacao temporal nos primeiros 85% dos dados.\n')
        f.write('Os ultimos 15% foram previamente analisados no projeto.\n')
        f.write('Os resultados aqui guardados sao exploratorios, NAO teste independente.\n')
        f.write('Dataset: UCI Appliances Energy Prediction. Horizonte: 10 minutos.\n')
    print('\nExemplo:')
    print('Instante: {} | real: {:.2f} Wh | previsto: {:.2f} Wh'.format(
        teste['date'].iloc[-1], real[-1], previsto[-1]))
    print('\nFicheiros guardados em:', SAIDA)
    return tabela


if __name__ == '__main__':
    executar()
