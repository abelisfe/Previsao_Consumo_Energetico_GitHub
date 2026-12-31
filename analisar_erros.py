# -*- coding: utf-8 -*-
"""Analise exploratoria dos erros, fase 3 do projeto CRISP-DM.

Usa exclusivamente previsoes exportadas pelo prototipo ja treinado.
Nao retreina modelos nem utiliza os dados de teste para escolher parametros.
Executar: python analisar_erros.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PASTA = Path(__file__).resolve().parent
ENTRADA = PASTA / 'resultados' / 'previsoes_teste.csv'
SAIDA = PASTA / 'resultados_fase3'
MODELOS = ['Baseline', 'Ridge', 'Random_Forest']


def analisar():
    if not ENTRADA.is_file():
        raise FileNotFoundError('Coloca previsoes_teste.csv junto deste programa.')
    df = pd.read_csv(ENTRADA, parse_dates=['instante_previsao'])
    colunas = ['instante_previsao', 'real_proximos_10min_Wh'] + MODELOS
    if any(c not in df for c in colunas):
        raise ValueError('CSV sem as colunas obrigatorias de data, real ou previsoes.')
    if df[colunas].isna().any().any():
        raise ValueError('CSV contem valores em falta nas colunas utilizadas.')
    if not df['instante_previsao'].is_monotonic_increasing:
        raise ValueError('Os instantes de previsao nao estao ordenados.')
    df = df.copy()
    real = df['real_proximos_10min_Wh']
    limite_alto = float(real.quantile(0.90))
    # Subida repentina: consumo futuro - ultimo consumo conhecido >= 100 Wh.
    # A definicao usa o valor real futuro SOMENTE para avaliacao posterior.
    grupos = {
        'Todos os instantes': pd.Series(True, index=df.index),
        'Consumo elevado (>= P90)': real >= limite_alto,
        'Subida repentina (>= 100 Wh)': (real - df['Baseline']) >= 100,
        'Restantes (sem subida >= 100 Wh)': (real - df['Baseline']) < 100,
    }
    linhas = []
    for nome_grupo, mascara in grupos.items():
        for nome in MODELOS:
            erro = real.loc[mascara] - df.loc[mascara, nome]
            linhas.append({
                'Grupo': nome_grupo,
                'Modelo': nome.replace('_', ' '),
                'N': int(mascara.sum()),
                'MAE_Wh': round(float(erro.abs().mean()), 3),
                'RMSE_Wh': round(float(np.sqrt(np.mean(erro ** 2))), 3),
                'Erros_maiores_100_Wh_pct': round(float((erro.abs() > 100).mean() * 100), 2),
            })
    resultado = pd.DataFrame(linhas)
    SAIDA.mkdir(exist_ok=True)
    resultado.to_csv(SAIDA / 'erros_por_situacao.csv', index=False, encoding='utf-8-sig')

    # Grafico de comparacao de erros, sem fingir que houve novo treino.
    fig, ax = plt.subplots(figsize=(10.5, 5.3))
    nomes = ['Todos', 'Consumo elevado', 'Subida >= 100 Wh']
    chaves = list(grupos)[:3]
    posicoes = np.arange(3)
    largura = 0.25
    for i, nome in enumerate(MODELOS):
        valores = [resultado[(resultado.Grupo == g) & (resultado.Modelo == nome.replace('_',' '))].MAE_Wh.iloc[0] for g in chaves]
        ax.bar(posicoes + (i-1)*largura, valores, largura, label=nome.replace('_',' '))
    ax.set_xticks(posicoes, nomes)
    ax.set_ylabel('MAE (Wh) - erro absoluto medio')
    ax.set_title('Analise exploratoria de erros por situacao - teste final')
    ax.legend()
    ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(SAIDA / 'comparacao_erros.png', dpi=180)
    plt.close(fig)

    print('ANALISE EXPLORATORIA DOS ERROS (teste historico, 2959 previsoes)')
    print('Limiar do percentil 90 do consumo: %.1f Wh' % limite_alto)
    print(resultado.to_string(index=False))
    print('\nFicheiros: resultados_fase3/erros_por_situacao.csv e comparacao_erros.png')
    print('AVISO: a comparacao em subgrupos do teste e exploratoria, nao serve para afinar modelos.')


if __name__ == '__main__':
    analisar()
